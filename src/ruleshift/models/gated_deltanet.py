"""B2: Gated DeltaNet online fast-weight memory agent.

Architecture:
- Fast-Weight Memory Matrix: S_t in R^{H x d_k x d_v} (default 4 x 16 x 16 = 1024 floats),
  persisting across turns AND episodes within the same hidden world, and reset ONLY via
  `reset_fast_state()`.
- Transition Encoder & Gated Delta Rule:
  On each transition `trans = [obs(56), action_onehot(5), deltas(8), reward, float(done)]` (71-d):
    * k_t = L2Norm(W_K(h_trans))             in R^{H x d_k}
    * v_t = W_V(h_trans)                     in R^{H x d_v}
    * alpha_t = sigmoid(W_alpha(h_trans) + 2.5)  in (0, 1)^{H x 1 x 1}  (init ~0.92)
    * beta_t  = sigmoid(W_beta(h_trans))         in (0, 1)^{H x 1 x 1}
    * v_old   = einsum('hk,hkv->hv', k_t, S)
    * delta_v = v_t - v_old
    * S <- clamp(alpha_t * S + beta_t * einsum('hk,hv->hkv', k_t, delta_v), -10, 10)
- Gated Memory Readout & Actor-Critic:
    * q_t = L2Norm(W_Q(obs))                 in R^{H x d_k}
    * mem = einsum('hk,hkv->hv', q_t, S).reshape(-1) * sigmoid(W_gate(obs))  in R^{H * d_v}
    * (logits, value) = ActorCritic([obs, mem])
- Training (`training_mode=True`):
  End-to-end Recurrent PPO with exact BPTT through the sequence of Gated Delta Rule updates
  starting from the buffer's initial fast state `S_init`, augmented by an auxiliary next-delta
  prediction head `aux_pred(obs, action_onehot, mem) -> deltas(8)` (MSE loss) that directly
  supervises `S_t` to store and overwrite the active world's hidden causal physics.
- Test Time (`training_mode=False`):
  Slow weights stay 100% FROZEN (0.0pp slow-weight forgetting); all adaptation occurs purely
  via forward-pass Gated DeltaNet updates to `S_t`.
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
TRANS_DIM: int = OBS_DIM + NUM_ACTIONS + DELTA_DIM + 2  # 56 + 5 + 8 + 2 = 71


class GatedDeltaNetNetwork(nn.Module):
    """Slow-weight neural modules driving Gated DeltaNet memory, readout, policy, value, and aux head."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        delta_dim: int = DELTA_DIM,
        num_heads: int = 4,
        head_dim: int = 16,
        hidden_dim: int = 64,
        trans_hidden: int = 24,
        aux_hidden: int = 16,
        alpha_bias: float = 2.5,
        state_clamp: float = 10.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.delta_dim = delta_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.mem_dim = num_heads * head_dim
        self.alpha_bias = float(alpha_bias)
        self.state_clamp = float(state_clamp)

        trans_dim = obs_dim + num_actions + delta_dim + 2

        # 1. Compact Transition Encoder -> (k_t, v_t, alpha_t, beta_t)
        self.trans_enc = nn.Linear(trans_dim, trans_hidden)
        self.trans_norm = nn.RMSNorm(trans_hidden)
        self.w_k = nn.Linear(trans_hidden, self.mem_dim, bias=False)
        self.w_v = nn.Linear(trans_hidden, self.mem_dim)
        self.w_alpha = nn.Linear(trans_hidden, num_heads)
        self.w_beta = nn.Linear(trans_hidden, num_heads)

        # Clean gate bias initialization: alpha_t ~ sigmoid(2.5) ~= 0.924, beta_t ~ 0.5
        nn.init.zeros_(self.w_alpha.bias)
        nn.init.zeros_(self.w_beta.bias)

        # 2. Query & Gated Output Readout
        self.w_q = nn.Linear(obs_dim, self.mem_dim, bias=False)
        self.w_gate = nn.Linear(obs_dim, self.mem_dim)

        # 3. Compact Actor-Critic Trunk fusing [obs, mem]
        trunk_mid = max(16, hidden_dim // 2)
        self.fc1 = nn.Linear(obs_dim + self.mem_dim, hidden_dim)
        self.norm1 = nn.RMSNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, trunk_mid)
        self.norm2 = nn.RMSNorm(trunk_mid)
        self.policy_head = nn.Linear(trunk_mid, num_actions)
        self.value_head = nn.Linear(trunk_mid, 1)

        # 4. Auxiliary next-delta prediction head: (obs, action_onehot, mem) -> deltas (8)
        aux_in = obs_dim + num_actions + self.mem_dim
        self.aux_fc1 = nn.Linear(aux_in, aux_hidden)
        self.aux_norm = nn.RMSNorm(aux_hidden)
        self.aux_fc2 = nn.Linear(aux_hidden, delta_dim)

    def init_fast_state(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Create a zero-initialized fast-weight memory matrix S in R^{H x d_k x d_v}."""
        return torch.zeros(self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)

    def encode_transitions(
        self, trans: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project transition vector(s) of shape (..., 71) to (k, v, alpha, beta).

        Returns:
            k: (..., H, d_k), L2-normalized per head
            v: (..., H, d_v)
            alpha: (..., H, 1, 1) in (0, 1)
            beta: (..., H, 1, 1) in (0, 1)
        """
        lead_shape = trans.shape[:-1]
        h = F.silu(self.trans_norm(self.trans_enc(trans)))
        k = self.w_k(h).view(*lead_shape, self.num_heads, self.head_dim)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        v = self.w_v(h).view(*lead_shape, self.num_heads, self.head_dim)
        alpha = torch.sigmoid(self.w_alpha(h) + self.alpha_bias).view(*lead_shape, self.num_heads, 1, 1)
        beta = torch.sigmoid(self.w_beta(h)).view(*lead_shape, self.num_heads, 1, 1)
        return k, v, alpha, beta

    def apply_delta_rule(
        self,
        S: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        alpha_t: torch.Tensor,
        beta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one exact Gated Delta Rule update step to S in R^{H x d_k x d_v}."""
        v_old = torch.einsum("hk,hkv->hv", k_t, S)
        delta_v = v_t - v_old
        S_next = alpha_t * S + beta_t * torch.einsum("hk,hv->hkv", k_t, delta_v)
        return S_next.clamp(-self.state_clamp, self.state_clamp)

    def update_memory(self, S: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        """Encode a single transition (71,) and update fast-weight matrix S."""
        k_t, v_t, alpha_t, beta_t = self.encode_transitions(trans)
        return self.apply_delta_rule(S, k_t, v_t, alpha_t, beta_t)

    def compute_query_and_gate(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L2-normalized query q (..., H, d_k) and output gate (..., H * d_v)."""
        lead_shape = obs.shape[:-1]
        q = self.w_q(obs).view(*lead_shape, self.num_heads, self.head_dim)
        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        gate = torch.sigmoid(self.w_gate(obs))
        return q, gate

    def read_memory(self, obs: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Read gated memory vector (H * d_v,) from fast-weight state S given single obs (56,)."""
        q_t, gate_t = self.compute_query_and_gate(obs)
        mem = torch.einsum("hk,hkv->hv", q_t, S).reshape(-1)
        return mem * gate_t

    def actor_critic(self, obs: torch.Tensor, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse [obs, mem] through Actor-Critic trunk -> (logits, value)."""
        x = torch.cat([obs, mem], dim=-1)
        h = F.silu(self.norm1(self.fc1(x)))
        h = F.silu(self.norm2(self.fc2(h)))
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    def aux_pred(self, obs: torch.Tensor, action_onehot: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """Predict 8-dim observable combat deltas from (obs, action_onehot, mem)."""
        x = torch.cat([obs, action_onehot, mem], dim=-1)
        h = F.silu(self.aux_norm(self.aux_fc1(x)))
        return self.aux_fc2(h)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_onehot_seq: torch.Tensor,
        trans_seq: torch.Tensor,
        S_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replay exact Gated Delta Rule step-by-step across a rollout for full BPTT.

        Args:
            obs_seq: (T, OBS_DIM)
            act_onehot_seq: (T, NUM_ACTIONS)
            trans_seq: (T, TRANS_DIM)
            S_init: (H, d_k, d_v) initial fast-weight state before step 0

        Returns:
            logits: (T, NUM_ACTIONS)
            values: (T,)
            pred_deltas: (T, DELTA_DIM)
            S_final: (H, d_k, d_v)
        """
        T = obs_seq.shape[0]
        k_all, v_all, alpha_all, beta_all = self.encode_transitions(trans_seq)
        q_all, gate_all = self.compute_query_and_gate(obs_seq)

        S = S_init
        raw_mems: list[torch.Tensor] = []
        for t in range(T):
            # Step t reads S_t BEFORE transition t updates memory to S_{t+1}
            raw_mems.append(torch.einsum("hk,hkv->hv", q_all[t], S).reshape(-1))
            S = self.apply_delta_rule(S, k_all[t], v_all[t], alpha_all[t], beta_all[t])

        mem_all = torch.stack(raw_mems, dim=0) * gate_all
        logits, values = self.actor_critic(obs_seq, mem_all)
        pred_deltas = self.aux_pred(obs_seq, act_onehot_seq, mem_all)
        return logits, values, pred_deltas, S


class GatedDeltaNetAgent(BaseAgent):
    """B2: Gated DeltaNet online fast-weight memory agent with Recurrent PPO + Aux Delta BPTT."""

    def __init__(
        self,
        num_heads: int = 4,
        head_dim: int = 16,
        hidden_dim: int = 64,
        trans_hidden: int = 24,
        aux_hidden: int = 16,
        lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        aux_coef: float = 1.0,
        update_every: int = 4,
        ppo_epochs: int = 3,
        grad_clip: float = 0.5,
        alpha_bias: float = 2.5,
        state_clamp: float = 10.0,
        seed: int = 0,
        name: str = "gated_deltanet",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.model = GatedDeltaNetNetwork(
            obs_dim=OBS_DIM,
            num_actions=NUM_ACTIONS,
            delta_dim=DELTA_DIM,
            num_heads=num_heads,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            trans_hidden=trans_hidden,
            aux_hidden=aux_hidden,
            alpha_bias=alpha_bias,
            state_clamp=state_clamp,
        )
        self.lr = lr
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.aux_coef = aux_coef
        self.update_every = update_every
        self.ppo_epochs = ppo_epochs
        self.grad_clip = grad_clip

        self.training_mode: bool = False

        # Fast-weight memory matrix S_t in R^{H x d_k x d_v} (persists across turns & episodes)
        self._S: torch.Tensor = self.model.init_fast_state()

        # Rollout buffer for Recurrent PPO BPTT (used ONLY when training_mode=True)
        self._S_init: torch.Tensor | None = None
        self._buf_obs: list[np.ndarray] = []
        self._buf_masks: list[np.ndarray] = []
        self._buf_actions: list[int] = []
        self._buf_logps: list[float] = []
        self._buf_values: list[float] = []
        self._buf_rewards: list[float] = []
        self._buf_dones: list[bool] = []
        self._buf_deltas: list[np.ndarray] = []
        self._buf_trans: list[np.ndarray] = []
        self._episodes_in_buf: int = 0

        self._last_logp: float = 0.0
        self._last_value: float = 0.0

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = bool(mode)
        if not self.training_mode:
            self._clear_rollout()

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def reset_fast_state(self) -> None:
        """Reset fast-weight matrix S to zero without modifying slow weights."""
        self._S = self.model.init_fast_state()
        self._clear_rollout()

    def _clear_rollout(self) -> None:
        self._S_init = None
        self._buf_obs.clear()
        self._buf_masks.clear()
        self._buf_actions.clear()
        self._buf_logps.clear()
        self._buf_values.clear()
        self._buf_rewards.clear()
        self._buf_dones.clear()
        self._buf_deltas.clear()
        self._buf_trans.clear()
        self._episodes_in_buf = 0

    @staticmethod
    def _build_transition_vec(
        obs: np.ndarray,
        action: int,
        deltas: np.ndarray,
        reward: float,
        done: bool,
    ) -> np.ndarray:
        trans = np.empty(TRANS_DIM, dtype=np.float32)
        trans[:OBS_DIM] = obs
        act_start = OBS_DIM
        act_end = act_start + NUM_ACTIONS
        trans[act_start:act_end] = 0.0
        trans[act_start + action] = 1.0
        delta_end = act_end + DELTA_DIM
        trans[act_end:delta_end] = deltas
        trans[delta_end] = float(reward)
        trans[delta_end + 1] = 1.0 if done else 0.0
        return trans

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32))
        mem_t = self.model.read_memory(obs_t, self._S)
        logits, value = self.model.actor_critic(obs_t, mem_t)

        mask_t = torch.from_numpy(np.asarray(legal_mask, dtype=bool))
        masked_logits = logits.masked_fill(~mask_t, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        action = int(torch.argmax(masked_logits, dim=-1).item()) if deterministic else int(dist.sample().item())
        self._last_logp = float(dist.log_prob(torch.tensor(action)).item())
        self._last_value = float(value.item())
        return action

    @torch.no_grad()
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

        trans_np = self._build_transition_vec(obs, action, deltas, reward, done)

        # Buffer transition BEFORE updating self._S so S_init matches what act(obs_0) read
        if self.training_mode:
            if self._S_init is None:
                self._S_init = self._S.detach().clone()
            self._buf_obs.append(np.asarray(obs, dtype=np.float32).copy())
            self._buf_masks.append(np.asarray(legal_mask, dtype=bool).copy())
            self._buf_actions.append(int(action))
            self._buf_logps.append(self._last_logp)
            self._buf_values.append(self._last_value)
            self._buf_rewards.append(float(reward))
            self._buf_dones.append(bool(done))
            self._buf_deltas.append(np.asarray(deltas, dtype=np.float32).copy())
            self._buf_trans.append(trans_np)

        # Online Gated DeltaNet fast-weight update (runs at both train and test time)
        trans_t = torch.from_numpy(trans_np)
        self._S = self.model.update_memory(self._S, trans_t).detach()

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        # At test time (training_mode=False), slow weights remain 100% FROZEN.
        if not allow_adapt or not self.training_mode:
            return
        self._episodes_in_buf += 1
        if self._episodes_in_buf >= self.update_every and len(self._buf_actions) > 0:
            self._ppo_bptt_update()
            self._clear_rollout()

    def _ppo_bptt_update(self) -> None:
        n = len(self._buf_actions)
        if n == 0 or self._S_init is None:
            return

        obs_t = torch.from_numpy(np.asarray(self._buf_obs, dtype=np.float32))
        masks_t = torch.from_numpy(np.asarray(self._buf_masks, dtype=bool))
        actions_t = torch.tensor(self._buf_actions, dtype=torch.long)
        act_onehot_t = F.one_hot(actions_t, num_classes=NUM_ACTIONS).to(torch.float32)
        old_logps_t = torch.tensor(self._buf_logps, dtype=torch.float32)
        deltas_t = torch.from_numpy(np.asarray(self._buf_deltas, dtype=np.float32))
        trans_t = torch.from_numpy(np.asarray(self._buf_trans, dtype=np.float32))
        S_init = self._S_init.detach()

        # Generalized Advantage Estimation (GAE)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            non_term = 0.0 if self._buf_dones[t] else 1.0
            next_v = 0.0 if (t == n - 1 or self._buf_dones[t]) else self._buf_values[t + 1]
            td = self._buf_rewards[t] + self.gamma * next_v * non_term - self._buf_values[t]
            last_gae = td + self.gamma * self.gae_lambda * non_term * last_gae
            adv[t] = last_gae

        returns = adv + np.asarray(self._buf_values, dtype=np.float32)
        adv_t = torch.from_numpy(adv)
        if adv_t.numel() > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        returns_t = torch.from_numpy(returns)

        for _ in range(self.ppo_epochs):
            logits, values, pred_deltas, _ = self.model.forward_sequence(
                obs_t, act_onehot_t, trans_t, S_init
            )
            masked_logits = logits.masked_fill(~masks_t, -1e9)
            dist = torch.distributions.Categorical(logits=masked_logits)
            new_logps = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp((new_logps - old_logps_t).clamp(-20.0, 20.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns_t)
            aux_loss = F.mse_loss(pred_deltas, deltas_t)

            loss = (
                policy_loss
                + self.vf_coef * value_loss
                - self.ent_coef * entropy
                + self.aux_coef * aux_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        # Re-sync live fast-weight matrix S with the freshly updated slow weights
        with torch.no_grad():
            _, _, _, S_final = self.model.forward_sequence(obs_t, act_onehot_t, trans_t, S_init)
            self._S = S_final.detach()

    def clone(self) -> GatedDeltaNetAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned.reset_fast_state()
        return cloned
