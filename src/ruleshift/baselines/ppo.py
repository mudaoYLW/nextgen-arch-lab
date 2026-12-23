"""Clean, minimal PyTorch PPO baseline for RuleShift-Card.

Serves as the honest scientific control baseline (pure static-weight RL)
against which Fast/Slow Weight, DeltaNet, Surprise-Memory, and novel
architectures are measured on the 4-exam benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM


class ActorCriticMLP(nn.Module):
    """Compact Actor-Critic MLP with RMSNorm + SiLU (~28K params at hidden=128)."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden_dim: int = 128, num_actions: int = NUM_ACTIONS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


@dataclass
class _RolloutBuffer:
    obs: list[np.ndarray]
    masks: list[np.ndarray]
    actions: list[int]
    logps: list[float]
    values: list[float]
    rewards: list[float]
    dones: list[bool]

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.obs = []
        self.masks = []
        self.actions = []
        self.logps = []
        self.values = []
        self.rewards = []
        self.dones = []

    def __len__(self) -> int:
        return len(self.actions)


class PurePPOAgent(BaseAgent):
    """Standard online PPO baseline with masked categorical policy."""

    def __init__(
        self,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        update_every_episodes: int = 4,
        ppo_epochs: int = 4,
        seed: int = 0,
        name: str = "pure_ppo_mlp",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.device = torch.device("cpu")
        self.model = ActorCriticMLP(OBS_DIM, hidden_dim, NUM_ACTIONS).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.update_every_episodes = update_every_episodes
        self.ppo_epochs = ppo_epochs
        self.training_mode: bool = False

        self.buffer = _RolloutBuffer()
        self._episodes_in_buf = 0
        self._last_logp: float = 0.0
        self._last_value: float = 0.0

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def reset_fast_state(self) -> None:
        self.buffer.clear()
        self._episodes_in_buf = 0

    def clone(self) -> PurePPOAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned.reset_fast_state()
        return cloned

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        logits, value = self.model(x)
        mask_t = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)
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
        self.buffer.obs.append(obs.copy())
        self.buffer.masks.append(legal_mask.copy())
        self.buffer.actions.append(action)
        self.buffer.logps.append(self._last_logp)
        self.buffer.values.append(self._last_value)
        self.buffer.rewards.append(reward)
        self.buffer.dones.append(done)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt:
            return
        self._episodes_in_buf += 1
        if self._episodes_in_buf >= self.update_every_episodes and len(self.buffer) > 0:
            self._ppo_update()
            self.buffer.clear()
            self._episodes_in_buf = 0

    def _ppo_update(self) -> None:
        n = len(self.buffer)
        obs_t = torch.from_numpy(np.asarray(self.buffer.obs, dtype=np.float32))
        masks_t = torch.from_numpy(np.asarray(self.buffer.masks, dtype=bool))
        actions_t = torch.tensor(self.buffer.actions, dtype=torch.long)
        old_logps_t = torch.tensor(self.buffer.logps, dtype=torch.float32)

        # Compute GAE advantages and returns
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 0.0 if self.buffer.dones[t] else 1.0
            next_val = 0.0 if (t == n - 1 or self.buffer.dones[t]) else self.buffer.values[t + 1]
            delta = self.buffer.rewards[t] + self.gamma * next_val * next_non_terminal - self.buffer.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            adv[t] = last_gae

        returns = adv + np.asarray(self.buffer.values, dtype=np.float32)
        adv_t = torch.from_numpy(adv)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        returns_t = torch.from_numpy(returns)

        for _ in range(self.ppo_epochs):
            logits, values = self.model(obs_t)
            masked_logits = logits.masked_fill(~masks_t, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_logps = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns_t)

            loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
