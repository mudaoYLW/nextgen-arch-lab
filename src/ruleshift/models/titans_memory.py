"""B3: Titans Neural Long-Term Memory Agent (faithful to Google Research 'Titans: Learning to Memorize at Test Time').

Architecture:
- Deep Neural Long-Term Memory M_t: a 2-layer fast MLP
    M_t(k) = W2 @ SiLU(W1 @ k + b1) + b2
  with key_dim=16, mem_hidden=32, val_dim=16 (1,072 fast neural weights), paired with a
  per-parameter Momentum buffer P_t and learnable slow initial memory M_0.
- Exact Surprise-Driven Test-Time Gradient Update (observe_transition):
  Computes the associative surprise loss L_t = 0.5 * ||M_t(k_t) - v_t||_2^2 via PyTorch
  autograd, clips the total gradient norm to 2.0, and updates M_t with data-dependent
  forget decay alpha_t, momentum retention eta_t, and step size theta_t:
    P_t <- eta_t * P_t - theta_t * grad_clipped
    M_t <- clamp((1 - alpha_t) * M_t + P_t, -5.0, 5.0)
- Policy Readout (act):
  Queries M_t with L2-normalized q_t = normalize(W_Q(obs)) and concatenates
  [obs (56), M_t(q_t) (16), surprise_ema (1)] into a compact RMSNorm+SiLU Actor-Critic trunk.
- Meta-Pretraining vs Test Time:
  * training_mode=True: PPO every 4 episodes (ppo_epochs=3) + auxiliary causal delta
    prediction & 2-step differentiable Titans meta-memory loss trains all slow weights
    (Actor-Critic, W_Q, W_K, W_V, transition gate encoder, M_0, auxiliary heads).
  * training_mode=False: Slow weights stay 100% FROZEN (0.0pp slow-weight forgetting);
    online adaptation runs purely through surprise-gradient + momentum updates to M_t.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM

DELTA_DIM: int = 8
TRANS_DIM: int = OBS_DIM + NUM_ACTIONS + DELTA_DIM + 2  # 56 + 5 + 8 + 2 = 71


def _apply_mem_mlp(k: torch.Tensor, params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Evaluate the 2-layer fast neural memory M_t(k) = W2 @ SiLU(W1 @ k + b1) + b2."""
    w1, b1, w2, b2 = params
    return F.linear(F.silu(F.linear(k, w1, b1)), w2, b2)


class TitansNetwork(nn.Module):
    """Slow meta-learned parameters for TitansMemoryAgent (~21K params)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        delta_dim: int = DELTA_DIM,
        key_dim: int = 16,
        mem_hidden: int = 32,
        val_dim: int = 16,
        gate_hidden: int = 32,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.delta_dim = delta_dim
        self.key_dim = key_dim
        self.mem_hidden = mem_hidden
        self.val_dim = val_dim

        # Learnable slow initial memory M_0 (1,072 params: 32*16 + 32 + 16*32 + 16)
        self.m0_w1 = nn.Parameter(torch.empty(mem_hidden, key_dim))
        self.m0_b1 = nn.Parameter(torch.zeros(mem_hidden))
        self.m0_w2 = nn.Parameter(torch.empty(val_dim, mem_hidden))
        self.m0_b2 = nn.Parameter(torch.zeros(val_dim))
        nn.init.normal_(self.m0_w1, mean=0.0, std=0.2)
        nn.init.normal_(self.m0_w2, mean=0.0, std=0.15)

        # Key encoder W_K: (obs + action_onehot) [61] -> key_dim [16]
        # 2-layer MLP lets W_K capture nonlinear (hand_slot, card_type) interactions
        self.w_k = nn.Sequential(
            nn.Linear(obs_dim + num_actions, 32),
            nn.RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, key_dim),
        )

        # Value encoder W_V: (deltas + reward + done) [10] -> val_dim [16]
        self.w_v = nn.Sequential(
            nn.Linear(delta_dim + 2, 24),
            nn.SiLU(),
            nn.Linear(24, val_dim),
        )

        # Query encoder W_Q: obs [56] -> key_dim [16]
        self.w_q = nn.Sequential(
            nn.Linear(obs_dim, 32),
            nn.RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, key_dim),
        )

        # Transition encoder for data-dependent Titans gates (alpha_t, eta_t, theta_t)
        trans_dim = obs_dim + num_actions + delta_dim + 2
        self.trans_fc = nn.Linear(trans_dim, gate_hidden)
        self.trans_norm = nn.RMSNorm(gate_hidden)
        self.w_alpha = nn.Linear(gate_hidden, 1)
        self.w_eta = nn.Linear(gate_hidden, 1)
        self.w_theta = nn.Linear(gate_hidden, 1)

        # Compact Actor-Critic trunk: [obs (56), mem_out (16), surprise_ema (1)] -> 73
        ac_in = obs_dim + val_dim + 1
        self.ac_fc1 = nn.Linear(ac_in, hidden_dim)
        self.ac_norm1 = nn.RMSNorm(hidden_dim)
        self.ac_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ac_norm2 = nn.RMSNorm(hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

        # Auxiliary heads (meta-pretraining only; shape M_t, W_Q, W_K, W_V to carry causal delta semantics)
        self.aux_head = nn.Sequential(
            nn.Linear(obs_dim + num_actions + val_dim, 32),
            nn.SiLU(),
            nn.Linear(32, delta_dim),
        )
        self.val_decoder = nn.Linear(val_dim, delta_dim)

    def m0_params(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter]:
        return (self.m0_w1, self.m0_b1, self.m0_w2, self.m0_b2)

    def encode_key(self, key_in: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.w_k(key_in), dim=-1, eps=1e-6)

    def encode_val(self, val_in: torch.Tensor) -> torch.Tensor:
        return self.w_v(val_in)

    def encode_query(self, obs: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.w_q(obs), dim=-1, eps=1e-6)

    def encode_gates(self, trans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.silu(self.trans_norm(self.trans_fc(trans)))
        alpha_t = 0.08 * torch.sigmoid(self.w_alpha(h).squeeze(-1) - 2.0)
        eta_t = 0.3 + 0.6 * torch.sigmoid(self.w_eta(h).squeeze(-1))
        theta_t = 0.25 * torch.sigmoid(self.w_theta(h).squeeze(-1))
        return alpha_t, eta_t, theta_t

    def forward_ac(
        self,
        obs: torch.Tensor,
        mem_out: torch.Tensor,
        surprise_ema: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, mem_out, surprise_ema], dim=-1)
        h = F.silu(self.ac_norm1(self.ac_fc1(x)))
        h = F.silu(self.ac_norm2(self.ac_fc2(h)))
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    def predict_aux_deltas(
        self,
        obs: torch.Tensor,
        action_onehot: torch.Tensor,
        mem_out: torch.Tensor,
    ) -> torch.Tensor:
        return self.aux_head(torch.cat([obs, action_onehot, mem_out], dim=-1))

    def decode_val_to_delta(self, val: torch.Tensor) -> torch.Tensor:
        return self.val_decoder(val)


@dataclass
class _TitansRolloutBuffer:
    obs: list[np.ndarray]
    mem_out: list[np.ndarray]
    surprise: list[float]
    masks: list[np.ndarray]
    actions: list[int]
    logps: list[float]
    values: list[float]
    rewards: list[float]
    dones: list[bool]
    deltas: list[np.ndarray]

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.obs = []
        self.mem_out = []
        self.surprise = []
        self.masks = []
        self.actions = []
        self.logps = []
        self.values = []
        self.rewards = []
        self.dones = []
        self.deltas = []

    def __len__(self) -> int:
        return len(self.actions)


class TitansMemoryAgent(BaseAgent):
    """B3: Titans Surprise-Driven Deep Neural Long-Term Memory agent."""

    def __init__(
        self,
        key_dim: int = 16,
        mem_hidden: int = 32,
        val_dim: int = 16,
        gate_hidden: int = 32,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        aux_coef: float = 0.25,
        update_every_episodes: int = 4,
        ppo_epochs: int = 3,
        max_mem_grad_norm: float = 2.0,
        surprise_ema_decay: float = 0.8,
        seed: int = 0,
        name: str = "titans_memory",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.device = torch.device("cpu")
        self.model = TitansNetwork(
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            delta_dim=DELTA_DIM,
            key_dim=key_dim,
            mem_hidden=mem_hidden,
            val_dim=val_dim,
            gate_hidden=gate_hidden,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.aux_coef = aux_coef
        self.update_every_episodes = update_every_episodes
        self.ppo_epochs = ppo_epochs
        self.max_mem_grad_norm = max_mem_grad_norm
        self.surprise_ema_decay = surprise_ema_decay

        self.training_mode: bool = False
        self.buffer = _TitansRolloutBuffer()
        self._episodes_in_buf: int = 0

        # Fast neural long-term memory M_t and momentum P_t (reset from learnable M_0)
        self._mem: list[torch.Tensor] = []
        self._mom: list[torch.Tensor] = []
        self._surprise_ema: float = 0.0
        self._last_surprise: float = 0.0

        # Snapshots from last act() call for rollout buffering
        self._last_mem_out: np.ndarray = np.zeros(val_dim, dtype=np.float32)
        self._last_surprise_snapshot: float = 0.0
        self._last_logp: float = 0.0
        self._last_value: float = 0.0

        self.reset_fast_state()

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def num_fast_parameters(self) -> int:
        return sum(p.numel() for p in self._mem)

    def reset_fast_state(self) -> None:
        """Reset M_t <- M_0.detach().clone(), P_t <- 0, surprise EMA <- 0, clear rollout buffer."""
        self._mem = [p.detach().clone().requires_grad_(True) for p in self.model.m0_params()]
        self._mom = [torch.zeros_like(p, requires_grad=False) for p in self.model.m0_params()]
        self._surprise_ema = 0.0
        self._last_surprise = 0.0
        self._last_mem_out = np.zeros(self.model.val_dim, dtype=np.float32)
        self._last_surprise_snapshot = 0.0
        self.buffer.clear()
        self._episodes_in_buf = 0

    def clone(self) -> TitansMemoryAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned.reset_fast_state()
        return cloned

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
        q_t = self.model.encode_query(obs_t)
        mem_out = _apply_mem_mlp(q_t, self._mem)
        surp_t = torch.tensor([[self._surprise_ema]], dtype=torch.float32, device=self.device)

        logits, value = self.model.forward_ac(obs_t, mem_out, surp_t)
        mask_t = torch.from_numpy(np.asarray(legal_mask, dtype=bool)).unsqueeze(0).to(self.device)
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        probs = F.softmax(masked_logits, dim=-1)
        dist = torch.distributions.Categorical(probs=probs)

        action = int(torch.argmax(masked_logits, dim=-1).item()) if deterministic else int(dist.sample().item())
        self._last_logp = float(dist.log_prob(torch.tensor(action, device=self.device)).item())
        self._last_value = float(value.item())
        self._last_mem_out = mem_out.squeeze(0).cpu().numpy().astype(np.float32, copy=True)
        self._last_surprise_snapshot = self._surprise_ema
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

        obs_arr = np.asarray(obs, dtype=np.float32)
        deltas_arr = np.asarray(deltas, dtype=np.float32)

        # 1. Buffer transition for meta-pretraining PPO + auxiliary updates
        if self.training_mode:
            self.buffer.obs.append(obs_arr.copy())
            self.buffer.mem_out.append(self._last_mem_out.copy())
            self.buffer.surprise.append(self._last_surprise_snapshot)
            self.buffer.masks.append(np.asarray(legal_mask, dtype=bool).copy())
            self.buffer.actions.append(int(action))
            self.buffer.logps.append(self._last_logp)
            self.buffer.values.append(self._last_value)
            self.buffer.rewards.append(float(reward))
            self.buffer.dones.append(bool(done))
            self.buffer.deltas.append(deltas_arr.copy())

        # 2. Exact Surprise-Driven Test-Time Gradient Update on M_t (runs in both train & test!)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_arr).to(self.device)
            act_oh = torch.zeros(NUM_ACTIONS, dtype=torch.float32, device=self.device)
            act_oh[action] = 1.0
            deltas_t = torch.from_numpy(deltas_arr).to(self.device)
            rew_done_t = torch.tensor([float(reward), float(done)], dtype=torch.float32, device=self.device)

            key_in = torch.cat([obs_t, act_oh], dim=-1)      # dim 61
            val_in = torch.cat([deltas_t, rew_done_t], dim=-1)  # dim 10
            trans_t = torch.cat([key_in, val_in], dim=-1)    # dim 71

            k_t = self.model.encode_key(key_in)
            v_t = self.model.encode_val(val_in)
            alpha_t, eta_t, theta_t = self.model.encode_gates(trans_t)

        # Ensure autograd runs even if observe_transition is called under torch.no_grad()
        with torch.enable_grad():
            mem_leaf = [p.detach().requires_grad_(True) for p in self._mem]
            v_pred = _apply_mem_mlp(k_t.detach(), mem_leaf)
            surprise_loss = 0.5 * F.mse_loss(v_pred, v_t.detach(), reduction="sum")
            grads = torch.autograd.grad(surprise_loss, mem_leaf)

        with torch.no_grad():
            surprise_val = float(surprise_loss.item())
            self._last_surprise = surprise_val
            # Smooth, bounded surprise magnitude EMA for policy awareness
            self._surprise_ema = (
                self.surprise_ema_decay * self._surprise_ema
                + (1.0 - self.surprise_ema_decay) * math.log1p(max(0.0, surprise_val))
            )

            # Clip total gradient norm across all M_t parameters to max_mem_grad_norm (2.0)
            total_norm = math.sqrt(sum(float((g * g).sum().item()) for g in grads) + 1e-12)
            clip_coef = min(1.0, self.max_mem_grad_norm / total_norm)

            a = float(alpha_t.item())
            e = float(eta_t.item())
            th = float(theta_t.item())

            new_mem: list[torch.Tensor] = []
            new_mom: list[torch.Tensor] = []
            for m_i, p_i, g_i in zip(self._mem, self._mom, grads):
                g_clipped = g_i * clip_coef
                p_next = e * p_i - th * g_clipped
                m_next = ((1.0 - a) * m_i + p_next).clamp(-5.0, 5.0)
                new_mom.append(p_next.detach())
                new_mem.append(m_next.detach().requires_grad_(True))
            self._mom = new_mom
            self._mem = new_mem

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        # At test time (training_mode=False), slow weights stay 100% FROZEN!
        if not allow_adapt or not self.training_mode:
            return
        self._episodes_in_buf += 1
        if self._episodes_in_buf >= self.update_every_episodes and len(self.buffer) > 0:
            self._ppo_update()
            self.buffer.clear()
            self._episodes_in_buf = 0

    def _ppo_update(self) -> None:
        n = len(self.buffer)
        obs_t = torch.from_numpy(np.asarray(self.buffer.obs, dtype=np.float32)).to(self.device)
        mem_snap_t = torch.from_numpy(np.asarray(self.buffer.mem_out, dtype=np.float32)).to(self.device)
        surp_t = torch.tensor(self.buffer.surprise, dtype=torch.float32, device=self.device).unsqueeze(-1)
        masks_t = torch.from_numpy(np.asarray(self.buffer.masks, dtype=bool)).to(self.device)
        actions_t = torch.tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        act_oh_t = F.one_hot(actions_t, num_classes=NUM_ACTIONS).to(dtype=torch.float32)
        old_logps_t = torch.tensor(self.buffer.logps, dtype=torch.float32, device=self.device)
        deltas_t = torch.from_numpy(np.asarray(self.buffer.deltas, dtype=np.float32)).to(self.device)
        rewards_t = torch.tensor(self.buffer.rewards, dtype=torch.float32, device=self.device).unsqueeze(-1)
        dones_t = torch.tensor(
            [1.0 if d else 0.0 for d in self.buffer.dones], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)

        key_in_t = torch.cat([obs_t, act_oh_t], dim=-1)       # (n, 61)
        val_in_t = torch.cat([deltas_t, rewards_t, dones_t], dim=-1)  # (n, 10)
        trans_t = torch.cat([key_in_t, val_in_t], dim=-1)     # (n, 71)

        # Compute GAE advantages and returns
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            non_term = 0.0 if self.buffer.dones[t] else 1.0
            next_v = 0.0 if (t == n - 1 or self.buffer.dones[t]) else self.buffer.values[t + 1]
            delta = self.buffer.rewards[t] + self.gamma * next_v * non_term - self.buffer.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            adv[t] = last_gae

        returns = adv + np.asarray(self.buffer.values, dtype=np.float32)
        adv_t = torch.from_numpy(adv).to(self.device)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        returns_t = torch.from_numpy(returns).to(self.device)

        mem_detached = [p.detach() for p in self._mem]
        with torch.no_grad():
            q_init = self.model.encode_query(obs_t)
            mem_live_0 = _apply_mem_mlp(q_init, mem_detached)

        for _ in range(self.ppo_epochs):
            # 1. PPO Policy + Value + Entropy loss (straight-through anchored delta gives clean W_Q grads)
            q_t = self.model.encode_query(obs_t)
            mem_live = _apply_mem_mlp(q_t, mem_detached)
            mem_in = mem_snap_t + (mem_live - mem_live_0)

            logits, values = self.model.forward_ac(obs_t, mem_in, surp_t)
            masked_logits = logits.masked_fill(~masks_t, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_logps = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logps - old_logps_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns_t)

            # 2. Value semantic loss: ensure W_V encodes crisp causal delta semantics
            v_all = self.model.encode_val(val_in_t)
            val_sem_loss = (
                F.mse_loss(self.model.decode_val_to_delta(v_all), deltas_t)
                + 1e-3 * (v_all ** 2).mean()
            )

            # 3. Auxiliary delta prediction from (obs, action_onehot, mem_out)
            aux_delta_pred = self.model.predict_aux_deltas(obs_t, act_oh_t, mem_in)
            aux_delta_loss = F.mse_loss(aux_delta_pred, deltas_t)

            # 4. Prior M_0 + 2-step differentiable Titans meta-memory loss (trains M_0, W_K, W_Q, gates)
            k_all = self.model.encode_key(key_in_t)
            m0_params = self.model.m0_params()
            v_pred_m0 = _apply_mem_mlp(k_all, m0_params)
            m0_prior_loss = (
                F.mse_loss(self.model.decode_val_to_delta(v_pred_m0), deltas_t)
                + 0.5 * F.mse_loss(v_pred_m0, v_all.detach())
            )

            if n >= 6:
                s1 = n // 3
                s2 = (2 * n) // 3

                # Step 1 surprise gradient from M_0 on chunk 1
                m0_leaf = [p.detach().requires_grad_(True) for p in m0_params]
                s_loss_1 = (
                    0.5
                    * F.mse_loss(_apply_mem_mlp(k_all[:s1].detach(), m0_leaf), v_all[:s1].detach(), reduction="sum")
                    / float(s1)
                )
                g1 = torch.autograd.grad(s_loss_1, m0_leaf)
                g1_norm = math.sqrt(sum(float((g * g).sum().item()) for g in g1) + 1e-12)
                g1_scale = min(1.0, self.max_mem_grad_norm / g1_norm)
                alpha1, _, theta1 = self.model.encode_gates(trans_t[:s1])
                a1 = alpha1.mean()
                th1 = theta1.mean()
                p1 = [(-th1) * (g.detach() * g1_scale) for g in g1]
                m1 = [(1.0 - a1) * m0_i + p1_i for m0_i, p1_i in zip(m0_params, p1)]

                # Step 2 surprise gradient + momentum from M_1 on chunk 2
                m1_leaf = [p.detach().requires_grad_(True) for p in m1]
                s_loss_2 = (
                    0.5
                    * F.mse_loss(
                        _apply_mem_mlp(k_all[s1:s2].detach(), m1_leaf), v_all[s1:s2].detach(), reduction="sum"
                    )
                    / float(s2 - s1)
                )
                g2 = torch.autograd.grad(s_loss_2, m1_leaf)
                g2_norm = math.sqrt(sum(float((g * g).sum().item()) for g in g2) + 1e-12)
                g2_scale = min(1.0, self.max_mem_grad_norm / g2_norm)
                alpha2, eta2, theta2 = self.model.encode_gates(trans_t[s1:s2])
                a2 = alpha2.mean()
                e2 = eta2.mean()
                th2 = theta2.mean()
                p2 = [e2 * p1_i - th2 * (g.detach() * g2_scale) for p1_i, g in zip(p1, g2)]
                m2 = [(1.0 - a2) * m1_i + p2_i for m1_i, p2_i in zip(m1, p2)]

                # Evaluate adapted M_2 on held-out chunk 3 of the same world
                v_pred_m2 = _apply_mem_mlp(k_all[s2:], m2)
                mem_q_m2 = _apply_mem_mlp(q_t[s2:], m2)
                meta_mem_loss = (
                    F.mse_loss(v_pred_m2, v_all[s2:].detach())
                    + F.mse_loss(self.model.decode_val_to_delta(v_pred_m2), deltas_t[s2:])
                    + F.mse_loss(self.model.predict_aux_deltas(obs_t[s2:], act_oh_t[s2:], mem_q_m2), deltas_t[s2:])
                )
            else:
                meta_mem_loss = torch.zeros((), dtype=torch.float32, device=self.device)

            total_loss = (
                policy_loss
                + self.vf_coef * value_loss
                - self.ent_coef * entropy
                + self.aux_coef * (val_sem_loss + aux_delta_loss + 0.5 * m0_prior_loss + meta_mem_loss)
            )

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
