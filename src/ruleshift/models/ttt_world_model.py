"""B4: Test-Time Training Predictive World Model (inspired by Stanford TTT-Discover / TTRL).

Architecture:
- Fast Latent Rule Embedding `z` (shape `(latent_dim=16,)`, zero-initialized on `reset_fast_state()`):
  primary fast state adapted on EVERY environment step via Test-Time Gradient Descent (TTT) on dense
  8-dim observable combat transition deltas.
- Slow Predictive World Model `f_phi(obs (56), action_onehot (5), z (16)) -> pred_deltas (8)`:
  compact 2-layer MLP (`77 -> 64 -> 64 -> 8`, RMSNorm + SiLU) predicting exact normalized state deltas.
- Slow Policy & Value Backbone `pi_theta(obs (56), z (16)), V_theta(obs (56), z (16))`:
  compact 2-layer MLP (`72 -> 64 -> 64`, RMSNorm + SiLU) + policy head (`64 -> 5`) + value head (`64 -> 1`).
- Zero-Init Fast Policy Residual Head (`fast_delta_head`: `64 -> 5`, exact zero init):
  325 fast parameters adapted lazily via lightweight test-time PPO every 2 episodes to handle
  strictly OOD rule regimes not fully spanned by `z`, reset to exact zeros on `reset_fast_state()`.

Meta-Pretraining (`training_mode=True`):
- On every step, `z` adapts online via TTT on a bounded transition ring buffer (capacity 64).
- Every 4 episodes:
  1. Update `f_phi` (5 epochs) on current-world transitions mixed with a cross-world replay buffer
     of `(obs, action_onehot, z_world, deltas)` plus a small joint gradient into `z` so `f_phi`
     carves a clean, well-separated latent rule manifold without forgetting prior worlds.
  2. Update `pi_theta, V_theta` (3 PPO epochs) conditioned on `(obs, z.detach())`.

Test Time (`training_mode=False`):
- Slow weights (`f_phi`, `pi_theta`, `V_theta`) stay 100% FROZEN (0.0pp catastrophic forgetting).
- Online adaptation combines per-step TTT gradient descent on `z` with lightweight PPO refinement
  on the 325-param zero-init `fast_delta_head` every 2 episodes.
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM

DELTA_DIM: int = 8


class PredictiveWorldModel(nn.Module):
    """Slow predictive world model `f_phi(obs, action_onehot, z) -> pred_deltas`."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        delta_dim: int = DELTA_DIM,
    ) -> None:
        super().__init__()
        in_dim = obs_dim + num_actions + latent_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.RMSNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.RMSNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, delta_dim)

    def forward(
        self,
        obs: torch.Tensor,
        action_onehot: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([obs, action_onehot, z], dim=-1)
        h = F.silu(self.norm1(self.fc1(x)))
        h = F.silu(self.norm2(self.fc2(h)))
        return self.out_head(h)


class LatentActorCritic(nn.Module):
    """Slow policy & value backbone conditioned on `(obs, z)`."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        in_dim = obs_dim + latent_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.RMSNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.RMSNorm(hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, z], dim=-1)
        h = F.silu(self.norm1(self.fc1(x)))
        h = F.silu(self.norm2(self.fc2(h)))
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value, h


class TTTWorldModelAgent(BaseAgent):
    """Test-Time Training (TTT) Predictive World Model + Zero-Init Fast Residual Head."""

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        wm_lr: float = 2e-3,
        policy_lr: float = 1e-3,
        fast_lr: float = 5e-3,
        ttt_lr: float = 0.15,
        ttt_steps: int = 2,
        ttt_l2: float = 1e-3,
        z_clip: float = 3.0,
        joint_z_lr: float = 0.03,
        wm_buffer_capacity: int = 64,
        wm_replay_capacity: int = 1024,
        wm_epochs: int = 5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        train_update_every: int = 4,
        fast_update_every: int = 2,
        ppo_epochs: int = 3,
        fast_ppo_epochs: int = 3,
        seed: int = 0,
        name: str = "ttt_world_model",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Slow networks (frozen during test time)
        self.world_model = PredictiveWorldModel(
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            delta_dim=DELTA_DIM,
        )
        self.policy_net = LatentActorCritic(
            obs_dim=OBS_DIM,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_actions=NUM_ACTIONS,
        )

        # Fast parameters (reset on every world switch via reset_fast_state)
        self.z = nn.Parameter(torch.zeros(latent_dim, dtype=torch.float32))
        self.fast_delta_head = nn.Linear(hidden_dim, NUM_ACTIONS)
        nn.init.zeros_(self.fast_delta_head.weight)
        nn.init.zeros_(self.fast_delta_head.bias)

        # Optimizers
        self.wm_lr = wm_lr
        self.policy_lr = policy_lr
        self.fast_lr = fast_lr
        self.ttt_lr = ttt_lr
        self.wm_opt = torch.optim.Adam(self.world_model.parameters(), lr=wm_lr)
        self.policy_opt = torch.optim.Adam(self.policy_net.parameters(), lr=policy_lr)
        self.z_opt = torch.optim.Adam([self.z], lr=ttt_lr)
        self.fast_opt = torch.optim.Adam(self.fast_delta_head.parameters(), lr=fast_lr)

        # Hyperparameters
        self.ttt_steps = ttt_steps
        self.ttt_l2 = ttt_l2
        self.z_clip = z_clip
        self.joint_z_lr = joint_z_lr
        self.wm_buffer_capacity = wm_buffer_capacity
        self.wm_replay_capacity = wm_replay_capacity
        self.wm_epochs = wm_epochs

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.train_update_every = train_update_every
        self.fast_update_every = fast_update_every
        self.ppo_epochs = ppo_epochs
        self.fast_ppo_epochs = fast_ppo_epochs

        self.training_mode: bool = False

        # Bounded world transition ring buffer for per-step TTT on z
        self._ring_obs = torch.zeros((wm_buffer_capacity, OBS_DIM), dtype=torch.float32)
        self._ring_act = torch.zeros((wm_buffer_capacity, NUM_ACTIONS), dtype=torch.float32)
        self._ring_deltas = torch.zeros((wm_buffer_capacity, DELTA_DIM), dtype=torch.float32)
        self._ring_ptr: int = 0
        self._ring_size: int = 0
        self._last_ttt_loss: float = 0.0

        # Per-rollout buffers for PPO and meta-pretraining world-model updates
        self._buf_obs: list[np.ndarray] = []
        self._buf_masks: list[np.ndarray] = []
        self._buf_actions: list[int] = []
        self._buf_logps: list[float] = []
        self._buf_values: list[float] = []
        self._buf_rewards: list[float] = []
        self._buf_dones: list[bool] = []
        self._buf_zs: list[np.ndarray] = []
        self._rollout_wm_obs: list[np.ndarray] = []
        self._rollout_wm_act: list[np.ndarray] = []
        self._rollout_wm_deltas: list[np.ndarray] = []
        self._episodes_in_buf: int = 0

        self._last_logp: float = 0.0
        self._last_value: float = 0.0
        self._last_z: np.ndarray = np.zeros(latent_dim, dtype=np.float32)

        # Cross-world replay buffer for world-model meta-pretraining (anchors latent rule manifold)
        self._wm_replay_obs: list[np.ndarray] = []
        self._wm_replay_act: list[np.ndarray] = []
        self._wm_replay_z: list[np.ndarray] = []
        self._wm_replay_deltas: list[np.ndarray] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_slow_parameters(self) -> int:
        return sum(p.numel() for p in self.world_model.parameters() if p.requires_grad) + sum(
            p.numel() for p in self.policy_net.parameters() if p.requires_grad
        )

    def num_fast_parameters(self) -> int:
        return self.z.numel() + sum(
            p.numel() for p in self.fast_delta_head.parameters() if p.requires_grad
        )

    def num_parameters(self) -> int:
        return self.num_slow_parameters() + self.num_fast_parameters()

    def _clear_ring_buffer(self) -> None:
        self._ring_ptr = 0
        self._ring_size = 0
        self._last_ttt_loss = 0.0

    def _clear_rollout(self) -> None:
        self._buf_obs.clear()
        self._buf_masks.clear()
        self._buf_actions.clear()
        self._buf_logps.clear()
        self._buf_values.clear()
        self._buf_rewards.clear()
        self._buf_dones.clear()
        self._buf_zs.clear()
        self._rollout_wm_obs.clear()
        self._rollout_wm_act.clear()
        self._rollout_wm_deltas.clear()
        self._episodes_in_buf = 0

    def _clear_wm_replay(self) -> None:
        self._wm_replay_obs.clear()
        self._wm_replay_act.clear()
        self._wm_replay_z.clear()
        self._wm_replay_deltas.clear()

    def reset_fast_state(self) -> None:
        with torch.no_grad():
            self.z.zero_()
            nn.init.zeros_(self.fast_delta_head.weight)
            nn.init.zeros_(self.fast_delta_head.bias)
        self.z.grad = None
        self.z_opt = torch.optim.Adam([self.z], lr=self.ttt_lr)
        self.fast_opt = torch.optim.Adam(self.fast_delta_head.parameters(), lr=self.fast_lr)
        self._clear_ring_buffer()
        self._clear_rollout()
        self._last_z = np.zeros(self.latent_dim, dtype=np.float32)

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        x = torch.from_numpy(obs).unsqueeze(0)
        z_t = self.z.detach().unsqueeze(0)
        base_logits, value, h = self.policy_net(x, z_t)
        logits = base_logits + self.fast_delta_head(h)

        mask_t = torch.from_numpy(legal_mask).unsqueeze(0)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        action = int(torch.argmax(masked_logits, dim=-1).item()) if deterministic else int(dist.sample().item())

        self._last_logp = float(dist.log_prob(torch.tensor(action)).item())
        self._last_value = float(value.item())
        self._last_z = self.z.detach().cpu().numpy().copy()
        return action

    def _ttt_adapt_z(self) -> None:
        """Run Test-Time Gradient Descent on `z` ONLY (world model `f_phi` strictly frozen)."""
        n = self._ring_size
        if n <= 0:
            return

        buf_obs = self._ring_obs[:n]
        buf_act = self._ring_act[:n]
        buf_deltas = self._ring_deltas[:n]

        last_loss = 0.0
        for _ in range(self.ttt_steps):
            z_exp = self.z.unsqueeze(0).expand(n, -1)
            pred_deltas = self.world_model(buf_obs, buf_act, z_exp)
            loss = F.mse_loss(pred_deltas, buf_deltas) + self.ttt_l2 * (self.z ** 2).mean()
            (grad_z,) = torch.autograd.grad(loss, self.z)
            self.z.grad = grad_z.clamp(-5.0, 5.0)
            self.z_opt.step()
            self.z.grad = None
            with torch.no_grad():
                self.z.clamp_(-self.z_clip, self.z_clip)
            last_loss = float(loss.item())

        self._last_ttt_loss = last_loss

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

        # 1. Push (obs, action_onehot, actual_deltas) into bounded ring buffer
        idx = self._ring_ptr
        self._ring_obs[idx].copy_(torch.from_numpy(obs))
        self._ring_act[idx].zero_()
        self._ring_act[idx, action] = 1.0
        self._ring_deltas[idx].copy_(torch.from_numpy(deltas))
        self._ring_ptr = (idx + 1) % self.wm_buffer_capacity
        if self._ring_size < self.wm_buffer_capacity:
            self._ring_size += 1

        # 2. Immediate Test-Time Training (TTT) on latent rule embedding z ONLY
        self._ttt_adapt_z()

        # 3. Buffer rollout transition for periodic PPO / world-model updates
        obs_c = obs.copy()
        self._buf_obs.append(obs_c)
        self._buf_masks.append(legal_mask.copy())
        self._buf_actions.append(action)
        self._buf_logps.append(self._last_logp)
        self._buf_values.append(self._last_value)
        self._buf_rewards.append(reward)
        self._buf_dones.append(done)
        self._buf_zs.append(self._last_z.copy())

        if self.training_mode:
            act_oh = np.zeros(NUM_ACTIONS, dtype=np.float32)
            act_oh[action] = 1.0
            self._rollout_wm_obs.append(obs_c)
            self._rollout_wm_act.append(act_oh)
            self._rollout_wm_deltas.append(deltas.copy())

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt:
            return

        self._episodes_in_buf += 1
        if self.training_mode:
            if self._episodes_in_buf >= self.train_update_every and len(self._buf_actions) > 0:
                self._update_world_model()
                self._ppo_update_slow()
                self._clear_rollout()
        else:
            if self._episodes_in_buf >= self.fast_update_every and len(self._buf_actions) > 0:
                self._ppo_update_fast()
                self._clear_rollout()

    def _compute_gae(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self._buf_actions)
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
        return adv_t, returns_t

    def _update_world_model(self) -> None:
        """Meta-pretraining update for `f_phi` with cross-world replay + small joint gradient into `z`."""
        n_cur = len(self._rollout_wm_obs)
        if n_cur == 0:
            return

        cur_obs = torch.from_numpy(np.asarray(self._rollout_wm_obs, dtype=np.float32))
        cur_act = torch.from_numpy(np.asarray(self._rollout_wm_act, dtype=np.float32))
        cur_deltas = torch.from_numpy(np.asarray(self._rollout_wm_deltas, dtype=np.float32))

        n_rep = len(self._wm_replay_obs)
        has_replay = n_rep >= 16

        for _ in range(self.wm_epochs):
            z_exp = self.z.unsqueeze(0).expand(n_cur, -1)
            pred_cur = self.world_model(cur_obs, cur_act, z_exp)
            loss_cur = F.mse_loss(pred_cur, cur_deltas)

            if has_replay:
                r_idx = self.rng.choice(n_rep, size=min(128, n_rep), replace=False)
                rep_obs = torch.from_numpy(
                    np.asarray([self._wm_replay_obs[int(i)] for i in r_idx], dtype=np.float32)
                )
                rep_act = torch.from_numpy(
                    np.asarray([self._wm_replay_act[int(i)] for i in r_idx], dtype=np.float32)
                )
                rep_z = torch.from_numpy(
                    np.asarray([self._wm_replay_z[int(i)] for i in r_idx], dtype=np.float32)
                )
                rep_deltas = torch.from_numpy(
                    np.asarray([self._wm_replay_deltas[int(i)] for i in r_idx], dtype=np.float32)
                )
                pred_rep = self.world_model(rep_obs, rep_act, rep_z)
                loss_rep = F.mse_loss(pred_rep, rep_deltas)
                loss = loss_cur + loss_rep + self.ttt_l2 * (self.z ** 2).mean()
            else:
                loss = loss_cur + self.ttt_l2 * (self.z ** 2).mean()

            self.wm_opt.zero_grad()
            if self.z.grad is not None:
                self.z.grad.zero_()
            loss.backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), 1.0)
            self.wm_opt.step()

            # Small joint step into z helps f_phi carve a clean, separated latent rule manifold
            if self.z.grad is not None and self.joint_z_lr > 0.0:
                with torch.no_grad():
                    self.z.sub_(self.joint_z_lr * self.z.grad.clamp(-5.0, 5.0))
                    self.z.clamp_(-self.z_clip, self.z_clip)
                self.z.grad = None

        # Store a bounded subset of transitions tagged with the converged world latent z
        z_snap = self.z.detach().cpu().numpy().copy()
        sample_count = min(32, n_cur)
        chosen = self.rng.choice(n_cur, size=sample_count, replace=False)
        for i in chosen:
            ii = int(i)
            if len(self._wm_replay_obs) >= self.wm_replay_capacity:
                drop = int(self.rng.integers(0, len(self._wm_replay_obs)))
                self._wm_replay_obs[drop] = self._rollout_wm_obs[ii]
                self._wm_replay_act[drop] = self._rollout_wm_act[ii]
                self._wm_replay_z[drop] = z_snap
                self._wm_replay_deltas[drop] = self._rollout_wm_deltas[ii]
            else:
                self._wm_replay_obs.append(self._rollout_wm_obs[ii])
                self._wm_replay_act.append(self._rollout_wm_act[ii])
                self._wm_replay_z.append(z_snap)
                self._wm_replay_deltas.append(self._rollout_wm_deltas[ii])

    def _ppo_update_slow(self) -> None:
        """Meta-pretraining PPO update for slow policy & value backbone `pi_theta, V_theta`."""
        obs_t = torch.from_numpy(np.asarray(self._buf_obs, dtype=np.float32))
        masks_t = torch.from_numpy(np.asarray(self._buf_masks, dtype=bool))
        actions_t = torch.tensor(self._buf_actions, dtype=torch.long)
        old_logps_t = torch.tensor(self._buf_logps, dtype=torch.float32)
        z_t = torch.from_numpy(np.asarray(self._buf_zs, dtype=np.float32))
        adv_t, returns_t = self._compute_gae()

        for _ in range(self.ppo_epochs):
            logits, values, _ = self.policy_net(obs_t, z_t)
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
            self.policy_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            self.policy_opt.step()

    def _ppo_update_fast(self) -> None:
        """Test-time lightweight PPO update on the 325-param zero-init `fast_delta_head` ONLY."""
        obs_t = torch.from_numpy(np.asarray(self._buf_obs, dtype=np.float32))
        masks_t = torch.from_numpy(np.asarray(self._buf_masks, dtype=bool))
        actions_t = torch.tensor(self._buf_actions, dtype=torch.long)
        old_logps_t = torch.tensor(self._buf_logps, dtype=torch.float32)
        z_t = torch.from_numpy(np.asarray(self._buf_zs, dtype=np.float32))
        adv_t, _ = self._compute_gae()

        # Precompute frozen trunk features so slow weights never receive gradients
        with torch.no_grad():
            base_logits, _, h_frozen = self.policy_net(obs_t, z_t)

        for _ in range(self.fast_ppo_epochs):
            logits = base_logits + self.fast_delta_head(h_frozen)
            masked_logits = logits.masked_fill(~masks_t, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_logps = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            fast_reg = sum((p ** 2).mean() for p in self.fast_delta_head.parameters())

            loss = policy_loss - self.ent_coef * entropy + 1e-3 * fast_reg
            self.fast_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.fast_delta_head.parameters(), 1.0)
            self.fast_opt.step()

    def clone(self) -> TTTWorldModelAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned._clear_wm_replay()
        cloned.reset_fast_state()
        return cloned
