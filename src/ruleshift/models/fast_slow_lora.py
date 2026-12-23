"""B1: Fast-LoRA + Sleep Consolidation (inspired by UC Berkeley FST / Fast-Slow Learning).

Architecture:
- Slow Trunk: standard Actor-Critic MLP storing general card-playing fundamentals.
- Fast LoRA Adapters: Zero-initialized low-rank residual matrices (DeltaW = scale * B @ A, B=0)
  attached to hidden layers and policy head, updated at a much higher learning rate (fast_lr).
- Wake / Sleep separation:
  * During meta-pretraining: Wake phase rapidly adapts Fast-LoRA on the active world;
    Sleep phase (consolidate_sleep) distills improved Fast-LoRA logits into Slow Trunk
    with a KL-divergence anchor on a replay buffer of prior states, then resets B=0.
  * During test-time adaptation: Slow Trunk stays FROZEN (zero catastrophic forgetting),
    while Fast-LoRA adapts aggressively every 2 episodes!
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM


class FastSlowLinear(nn.Module):
    """Linear layer with a zero-initialized Fast-LoRA residual adapter."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.slow = nn.Linear(in_features, out_features)
        self.rank = rank
        self.scale = alpha / float(rank)
        # Fast LoRA: A ~ N(0, 0.05), B = 0 (strict Zero-Init Surgery!)
        self.lora_a = nn.Parameter(torch.randn(rank, in_features) * 0.05)
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor, *, use_fast: bool = True) -> torch.Tensor:
        out = self.slow(x)
        if use_fast:
            fast_delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
            out = out + self.scale * fast_delta
        return out

    @torch.no_grad()
    def reset_fast(self) -> None:
        nn.init.normal_(self.lora_a, std=0.05)
        nn.init.zeros_(self.lora_b)

    def slow_parameters(self) -> list[nn.Parameter]:
        return list(self.slow.parameters())

    def fast_parameters(self) -> list[nn.Parameter]:
        return [self.lora_a, self.lora_b]


class FastSlowActorCritic(nn.Module):
    """Actor-Critic network with decoupled Slow Trunk and Fast-LoRA adapters."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
        rank: int = 8,
    ) -> None:
        super().__init__()
        self.fc1 = FastSlowLinear(obs_dim, hidden_dim, rank=rank)
        self.norm1 = nn.RMSNorm(hidden_dim)
        self.fc2 = FastSlowLinear(hidden_dim, hidden_dim, rank=rank)
        self.norm2 = nn.RMSNorm(hidden_dim)
        self.policy_head = FastSlowLinear(hidden_dim, num_actions, rank=min(rank, num_actions))
        self.value_head = FastSlowLinear(hidden_dim, 1, rank=min(rank, 4))

    def forward(self, x: torch.Tensor, *, use_fast: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.norm1(self.fc1(x, use_fast=use_fast)))
        h = F.silu(self.norm2(self.fc2(h, use_fast=use_fast)))
        logits = self.policy_head(h, use_fast=use_fast)
        value = self.value_head(h, use_fast=use_fast).squeeze(-1)
        return logits, value

    def slow_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in (self.fc1, self.fc2, self.policy_head, self.value_head):
            params.extend(mod.slow_parameters())
        params.extend(self.norm1.parameters())
        params.extend(self.norm2.parameters())
        return params

    def fast_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in (self.fc1, self.fc2, self.policy_head, self.value_head):
            params.extend(mod.fast_parameters())
        return params

    def reset_fast(self) -> None:
        for mod in (self.fc1, self.fc2, self.policy_head, self.value_head):
            mod.reset_fast()


class FastSlowLoRAAgent(BaseAgent):
    """Fast-LoRA + KL-Anchored Sleep Consolidation agent (FST paradigm)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        rank: int = 8,
        slow_lr: float = 1e-3,
        fast_lr: float = 8e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        fast_update_every: int = 2,
        ppo_epochs: int = 4,
        replay_capacity: int = 1024,
        seed: int = 0,
        name: str = "fast_slow_lora_fst",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.model = FastSlowActorCritic(OBS_DIM, hidden_dim, NUM_ACTIONS, rank=rank)

        self.slow_lr = slow_lr
        self.fast_lr = fast_lr
        self.slow_opt = torch.optim.Adam(self.model.slow_parameters(), lr=slow_lr)
        self.fast_opt = torch.optim.Adam(self.model.fast_parameters(), lr=fast_lr)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.fast_update_every = fast_update_every
        self.ppo_epochs = ppo_epochs
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._buf_obs: list[np.ndarray] = []
        self._buf_masks: list[np.ndarray] = []
        self._buf_actions: list[int] = []
        self._buf_logps: list[float] = []
        self._buf_values: list[float] = []
        self._buf_rewards: list[float] = []
        self._buf_dones: list[bool] = []
        self._episodes_in_buf: int = 0
        self._last_logp: float = 0.0
        self._last_value: float = 0.0

        # Wake-phase states & replay memory for KL-anchored Sleep Consolidation
        self._wake_obs: list[np.ndarray] = []
        self._wake_masks: list[np.ndarray] = []
        self._replay_obs: list[np.ndarray] = []
        self._replay_masks: list[np.ndarray] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def reset_fast_state(self) -> None:
        self.model.reset_fast()
        self.fast_opt = torch.optim.Adam(self.model.fast_parameters(), lr=self.fast_lr)
        self._clear_rollout()
        self._wake_obs.clear()
        self._wake_masks.clear()

    def _clear_rollout(self) -> None:
        self._buf_obs.clear()
        self._buf_masks.clear()
        self._buf_actions.clear()
        self._buf_logps.clear()
        self._buf_values.clear()
        self._buf_rewards.clear()
        self._buf_dones.clear()
        self._episodes_in_buf = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        x = torch.from_numpy(obs).unsqueeze(0)
        logits, value = self.model(x, use_fast=True)
        mask_t = torch.from_numpy(legal_mask).unsqueeze(0)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        probs = F.softmax(masked_logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)
        action = int(torch.argmax(masked_logits, dim=-1).item()) if deterministic else int(dist.sample().item())
        self._last_logp = float(dist.log_prob(torch.tensor(action)).item())
        self._last_value = float(value.item())
        return action

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        deltas: np.ndarray,
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        *,
        allow_adapt: bool = True,
    ) -> None:
        if not allow_adapt:
            return
        obs_c = obs.copy()
        mask_c = legal_mask.copy()
        self._buf_obs.append(obs_c)
        self._buf_masks.append(mask_c)
        self._buf_actions.append(action)
        self._buf_logps.append(self._last_logp)
        self._buf_values.append(self._last_value)
        self._buf_rewards.append(reward)
        self._buf_dones.append(done)

        if self.training_mode:
            self._wake_obs.append(obs_c)
            self._wake_masks.append(mask_c)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt:
            return
        self._episodes_in_buf += 1
        every = 4 if self.training_mode else self.fast_update_every
        if self._episodes_in_buf >= every and len(self._buf_actions) > 0:
            self._ppo_update(update_slow=self.training_mode)
            self._clear_rollout()

    def _ppo_update(self, *, update_slow: bool) -> None:
        n = len(self._buf_actions)
        obs_t = torch.from_numpy(np.asarray(self._buf_obs, dtype=np.float32))
        masks_t = torch.from_numpy(np.asarray(self._buf_masks, dtype=bool))
        actions_t = torch.tensor(self._buf_actions, dtype=torch.long)
        old_logps_t = torch.tensor(self._buf_logps, dtype=torch.float32)

        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            non_term = 0.0 if self._buf_dones[t] else 1.0
            next_v = 0.0 if (t == n - 1 or self._buf_dones[t]) else self._buf_values[t + 1]
            delta = self._buf_rewards[t] + self.gamma * next_v * non_term - self._buf_values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            adv[t] = last_gae

        returns = adv + np.asarray(self._buf_values, dtype=np.float32)
        adv_t = torch.from_numpy(adv)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        returns_t = torch.from_numpy(returns)

        for _ in range(self.ppo_epochs):
            logits, values = self.model(obs_t, use_fast=True)
            masked_logits = logits.masked_fill(~masks_t, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_logps = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns_t)

            # Mild L2 regularizer on Fast-LoRA prevents wild drift under noise
            fast_reg = sum((p ** 2).mean() for p in self.model.fast_parameters())
            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy + 1e-3 * fast_reg

            self.fast_opt.zero_grad()
            if update_slow:
                self.slow_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.fast_parameters(), 1.0)
            self.fast_opt.step()
            if update_slow:
                nn.utils.clip_grad_norm_(self.model.slow_parameters(), 0.5)
                self.slow_opt.step()

    def consolidate_sleep(self) -> None:
        """Sleep Consolidation: distill Fast-LoRA policy into Slow Trunk with KL replay anchor."""
        if not self.training_mode or len(self._wake_obs) < 16:
            return

        # Sample a mini-batch from wake states
        n_wake = len(self._wake_obs)
        idx = self.rng.choice(n_wake, size=min(128, n_wake), replace=False)
        wake_obs = torch.from_numpy(np.asarray([self._wake_obs[int(i)] for i in idx], dtype=np.float32))
        wake_masks = torch.from_numpy(np.asarray([self._wake_masks[int(i)] for i in idx], dtype=bool))

        with torch.no_grad():
            fast_logits, fast_vals = self.model(wake_obs, use_fast=True)
            fast_probs = F.softmax(fast_logits.masked_fill(~wake_masks, -1e9), dim=-1)

        # Replay KL anchor prevents Slow Trunk from forgetting earlier training worlds
        has_replay = len(self._replay_obs) >= 32
        if has_replay:
            r_idx = self.rng.choice(len(self._replay_obs), size=min(128, len(self._replay_obs)), replace=False)
            rep_obs = torch.from_numpy(np.asarray([self._replay_obs[int(i)] for i in r_idx], dtype=np.float32))
            rep_masks = torch.from_numpy(np.asarray([self._replay_masks[int(i)] for i in r_idx], dtype=bool))
            with torch.no_grad():
                anchor_logits, _ = self.model(rep_obs, use_fast=False)
                anchor_probs = F.softmax(anchor_logits.masked_fill(~rep_masks, -1e9), dim=-1)

        for _ in range(3):
            slow_logits, slow_vals = self.model(wake_obs, use_fast=False)
            slow_logp = F.log_softmax(slow_logits.masked_fill(~wake_masks, -1e9), dim=-1)
            distill_loss = -(fast_probs * slow_logp).sum(dim=-1).mean() + 0.5 * F.mse_loss(slow_vals, fast_vals)

            if has_replay:
                rep_slow_logits, _ = self.model(rep_obs, use_fast=False)
                rep_slow_logp = F.log_softmax(rep_slow_logits.masked_fill(~rep_masks, -1e9), dim=-1)
                kl_anchor = -(anchor_probs * rep_slow_logp).sum(dim=-1).mean()
                total_loss = distill_loss + 0.5 * kl_anchor
            else:
                total_loss = distill_loss

            self.slow_opt.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.model.slow_parameters(), 0.5)
            self.slow_opt.step()

        # Append a subset of wake states into bounded replay buffer
        for i in idx[:32]:
            if len(self._replay_obs) >= self.replay_capacity:
                drop = int(self.rng.integers(0, len(self._replay_obs)))
                self._replay_obs[drop] = self._wake_obs[int(i)]
                self._replay_masks[drop] = self._wake_masks[int(i)]
            else:
                self._replay_obs.append(self._wake_obs[int(i)])
                self._replay_masks.append(self._wake_masks[int(i)])

    def clone(self) -> FastSlowLoRAAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned.reset_fast_state()
        return cloned
