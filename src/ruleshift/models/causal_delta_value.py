"""A1: Causal Fast-Weight Dynamics x Slow Invariant Value (CDV-Net).

Original architecture addressing the core failure modes exposed in Diagnostic Report 01:
1. Why B1 (Fast-LoRA) collapsed: adapting policy directly from sparse +1/-1 RL poisons weights.
2. Why B2 (DeltaNet), B3 (Titans), and B4 (TTT) plateaued at 26-36%: their fast memory/latent
   captured new world physics, yet actions were still chosen by a frozen slow policy pi(a|s,m)
   that had never been trained on out-of-distribution rule laws (e.g., Mirror Curse).

CDV-Net factorizes decision-making into two orthogonal modules:
- **Fast-Weight Causal Transition Operator**:
      delta_hat(s, a) = f_slow(s_glob, e_a) + psi(s_glob, e_a)^T @ S_t
  where S_t in R^{K x 8} is a zero-initialized fast-weight residual matrix updated online
  on every transition via a 2nd-order Precision-Weighted Delta Rule (Sherman-Morrison RLS):
      g_t = (P_{t-1} psi_t) / (gamma + psi_t^T P_{t-1} psi_t)
      S_t = S_{t-1} + g_t (r_t)^T
      P_t = (P_{t-1} - g_t psi_t^T P_{t-1}) / gamma
  This provides 1-shot exact causal identification of newly observed card effects, automatic
  1/N variance damping under stochastic noise, and a built-in epistemic uncertainty bonus
  sigma(s, a) = sqrt(psi^T P_t psi) for principled exploration in Episode 1.
- **Slow World-Invariant Physical State Value V_slow(s_phys)**:
  Evaluates ONLY physical state variables (blind to card IDs in hand, eliminating prejudice
  from training worlds). At decision time, each legal action is scored by composing the
  fast causal dynamics (1-step + imagined end-of-turn rollout) with frozen V_slow.
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.cards import NUM_CARD_TYPES
from ruleshift.env import END_TURN_ACTION, GLOBAL_OBS_DIM, HAND_SIZE, NUM_ACTIONS, OBS_DIM

DELTA_DIM: int = 8
ACTION_TOKEN_DIM: int = NUM_CARD_TYPES + 1  # 10 card types + 1 is_end_turn flag = 11
PHYS_STATE_DIM: int = GLOBAL_OBS_DIM + 1    # 16 global scalars + remaining_hand_frac = 17
CORE_STATE_DIM: int = 9                     # obs[0..8]: 8 delta-tracked scalars + intent_dmg


def extract_action_token(obs: np.ndarray, action: int) -> np.ndarray:
    """Extract general option token e_a (dim 11) from (obs, action) with zero rule hardcoding."""
    tok = np.zeros(ACTION_TOKEN_DIM, dtype=np.float32)
    if action == END_TURN_ACTION:
        tok[NUM_CARD_TYPES] = 1.0
    else:
        start = GLOBAL_OBS_DIM + action * NUM_CARD_TYPES
        tok[:NUM_CARD_TYPES] = obs[start : start + NUM_CARD_TYPES]
    return tok


def extract_phys_state(obs: np.ndarray) -> np.ndarray:
    """Extract card-name-blind physical state s_phys (dim 17) from obs."""
    phys = np.empty(PHYS_STATE_DIM, dtype=np.float32)
    phys[:GLOBAL_OBS_DIM] = obs[:GLOBAL_OBS_DIM]
    # Fraction of hand slots currently occupied (0.0 .. 1.0)
    hand_slice = obs[GLOBAL_OBS_DIM : GLOBAL_OBS_DIM + HAND_SIZE * NUM_CARD_TYPES]
    phys[GLOBAL_OBS_DIM] = float(hand_slice.sum()) / float(HAND_SIZE)
    return phys


def apply_predicted_delta(
    phys: np.ndarray,
    delta: np.ndarray,
    is_end_turn: bool,
) -> np.ndarray:
    """Apply predicted 8-dim observable transition delta to 17-dim physical state.

    Note exact env.py channel correspondence:
      obs[0]=player_hp   <- deltas[0]
      obs[1]=player_blk  <- deltas[1]
      obs[2]=energy      <- deltas[3]
      obs[3]=player_str  <- deltas[2]
      obs[4]=enemy_hp    <- deltas[4]
      obs[5]=enemy_blk   <- deltas[5]
      obs[6]=enemy_psn   <- deltas[6]
      obs[7]=enemy_vuln  <- deltas[7]
    """
    nxt = phys.copy()
    nxt[0] = float(np.clip(phys[0] + delta[0], 0.0, 1.0))
    nxt[1] = float(np.clip(phys[1] + delta[1], 0.0, 1.5))
    nxt[2] = float(np.clip(phys[2] + delta[3], 0.0, 1.5))
    nxt[3] = float(np.clip(phys[3] + delta[2], 0.0, 1.5))
    nxt[4] = float(np.clip(phys[4] + delta[4], 0.0, 1.0))
    nxt[5] = float(np.clip(phys[5] + delta[5], 0.0, 1.5))
    nxt[6] = float(np.clip(phys[6] + delta[6], 0.0, 1.5))
    nxt[7] = float(np.clip(phys[7] + delta[7], 0.0, 1.6))

    if is_end_turn:
        nxt[11] = min(1.0, float(phys[11]) + 0.1)  # turn advances
        nxt[12] = 0.0                               # attacks_played resets
        nxt[13] = 0.0                               # blocks_played resets
        nxt[16] = 1.0                               # fresh 4-card hand drawn next turn
    else:
        nxt[16] = max(0.0, float(phys[16]) - 1.0 / float(HAND_SIZE))
    return nxt


class SlowBasePhysics(nn.Module):
    """Slow nonlinear baseline dynamics f_slow(s_glob, e_a) -> default 8-dim deltas + learned basis phi."""

    def __init__(
        self,
        in_dim: int = GLOBAL_OBS_DIM + ACTION_TOKEN_DIM,
        hidden_dim: int = 64,
        learned_basis_dim: int = 16,
    ) -> None:
        super().__init__()
        self.learned_basis_dim = learned_basis_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden_dim, DELTA_DIM)
        self.phi_head = nn.Sequential(
            nn.Linear(hidden_dim, learned_basis_dim),
            nn.Tanh(),
        )

    def forward(self, sa: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(sa)
        return self.delta_head(h), self.phi_head(h)


class SlowInvariantValue(nn.Module):
    """World-invariant physical state value function V_slow(s_phys) -> expected return."""

    def __init__(self, phys_dim: int = PHYS_STATE_DIM, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(phys_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s_phys: torch.Tensor) -> torch.Tensor:
        return self.net(s_phys).squeeze(-1)


class CausalDeltaValueAgent(BaseAgent):
    """A1: Causal Fast-Weight Dynamics (RLS-Delta) x Slow Invariant Value."""

    def __init__(
        self,
        phys_hidden: int = 64,
        value_hidden: int = 96,
        learned_basis_dim: int = 16,
        rls_lambda: float = 0.25,
        rls_gamma: float = 0.995,
        eot_blend: float = 0.40,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.08,
        lr: float = 1.5e-3,
        gamma: float = 0.99,
        replay_capacity: int = 6000,
        seed: int = 0,
        name: str = "A1_causal_delta_value",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.base_physics = SlowBasePhysics(
            in_dim=GLOBAL_OBS_DIM + ACTION_TOKEN_DIM,
            hidden_dim=phys_hidden,
            learned_basis_dim=learned_basis_dim,
        )
        self.value_net = SlowInvariantValue(phys_dim=PHYS_STATE_DIM, hidden_dim=value_hidden)

        self.phys_opt = torch.optim.Adam(self.base_physics.parameters(), lr=lr)
        self.val_opt = torch.optim.Adam(self.value_net.parameters(), lr=lr)

        self.learned_basis_dim = learned_basis_dim
        # Fast basis psi(s, a):
        #   [e_a (11), is_card * s_core (9), is_end_turn * s_core (9), learned_phi (16)] = 45 dims
        self.basis_dim: int = ACTION_TOKEN_DIM + 2 * CORE_STATE_DIM + learned_basis_dim

        self.rls_lambda = float(rls_lambda)
        self.rls_gamma = float(rls_gamma)
        self.eot_blend = float(eot_blend)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False

        # Fast-weight online causal residual matrix S_t (K, 8) and RLS precision P_t (K, K)
        self.fast_S: np.ndarray = np.zeros((self.basis_dim, DELTA_DIM), dtype=np.float32)
        self.fast_P: np.ndarray = np.eye(self.basis_dim, dtype=np.float32) / self.rls_lambda
        self._fast_steps: int = 0

        # Episode trajectory buffer for Monte-Carlo + TD value targets
        self._ep_phys: list[np.ndarray] = []
        self._ep_next_phys: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        # Bounded cross-world replay buffers used ONLY during meta-pretraining
        self._rep_sa: list[np.ndarray] = []
        self._rep_delta: list[np.ndarray] = []
        self._rep_phys: list[np.ndarray] = []
        self._rep_next_phys: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        p1 = sum(p.numel() for p in self.base_physics.parameters() if p.requires_grad)
        p2 = sum(p.numel() for p in self.value_net.parameters() if p.requires_grad)
        return p1 + p2

    def num_fast_parameters(self) -> int:
        return int(self.fast_S.size)

    def reset_fast_state(self) -> None:
        """Reset world-specific fast causal dynamics matrix S_t and precision P_t."""
        self.fast_S.fill(0.0)
        self.fast_P = (np.eye(self.basis_dim, dtype=np.float32) / self.rls_lambda)
        self._fast_steps = 0
        self._ep_phys.clear()
        self._ep_next_phys.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _build_sa_and_psi(
        self,
        phys_list: list[np.ndarray],
        tok_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch compute base_delta (B, 8) and fast basis psi (B, K)."""
        sa_arr = np.concatenate(
            [
                np.asarray([p[:GLOBAL_OBS_DIM] for p in phys_list], dtype=np.float32),
                np.asarray(tok_list, dtype=np.float32),
            ],
            axis=-1,
        )
        with torch.no_grad():
            base_d_t, phi_t = self.base_physics(torch.from_numpy(sa_arr))
            base_d = base_d_t.numpy()
            phi = phi_t.numpy()

        B = len(phys_list)
        psi = np.zeros((B, self.basis_dim), dtype=np.float32)
        for i in range(B):
            tok = tok_list[i]
            s_core = phys_list[i][:CORE_STATE_DIM]
            is_eot = tok[NUM_CARD_TYPES]
            is_card = 1.0 - is_eot

            psi[i, :ACTION_TOKEN_DIM] = tok
            off1 = ACTION_TOKEN_DIM
            psi[i, off1 : off1 + CORE_STATE_DIM] = is_card * s_core
            off2 = off1 + CORE_STATE_DIM
            psi[i, off2 : off2 + CORE_STATE_DIM] = is_eot * s_core
            off3 = off2 + CORE_STATE_DIM
            psi[i, off3 : off3 + self.learned_basis_dim] = 0.5 * phi[i]

        return base_d, psi

    def _predict_deltas(
        self,
        phys_list: list[np.ndarray],
        tok_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (pred_deltas (B, 8), epistemic_sigma (B,))."""
        base_d, psi = self._build_sa_and_psi(phys_list, tok_list)
        fast_res = psi @ self.fast_S  # (B, 8)
        pred_d = base_d + fast_res

        # Epistemic uncertainty sigma = sqrt(psi^T P_t psi)
        p_psi = psi @ self.fast_P  # (B, K)
        var = np.maximum(0.0, np.sum(psi * p_psi, axis=-1))
        sigma = np.sqrt(var)
        return pred_d, sigma

    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        s_phys = extract_phys_state(obs)
        phys_batch = [s_phys] * len(legal_actions)
        tok_batch = [extract_action_token(obs, a) for a in legal_actions]

        # Step 1: Fast causal dynamics prediction for every legal action
        pred_deltas, sigmas = self._predict_deltas(phys_batch, tok_batch)

        next_phys_list: list[np.ndarray] = []
        eot_phys_inputs: list[np.ndarray] = []
        eot_indices: list[int] = []
        eot_tok = np.zeros(ACTION_TOKEN_DIM, dtype=np.float32)
        eot_tok[NUM_CARD_TYPES] = 1.0

        for idx, a in enumerate(legal_actions):
            is_eot = (a == END_TURN_ACTION)
            nxt = apply_predicted_delta(s_phys, pred_deltas[idx], is_end_turn=is_eot)
            next_phys_list.append(nxt)
            # For non-terminal card plays, also imagine ending the turn so poison/block/retains show up!
            if not is_eot and nxt[0] > 0.015 and nxt[4] > 0.015:
                eot_phys_inputs.append(nxt)
                eot_indices.append(idx)

        # Step 2: Batched 2nd-step End-of-Turn imagination for card actions
        eot_after_list: list[np.ndarray | None] = [None] * len(legal_actions)
        if eot_phys_inputs:
            eot_deltas, _ = self._predict_deltas(eot_phys_inputs, [eot_tok] * len(eot_phys_inputs))
            for k, orig_idx in enumerate(eot_indices):
                eot_after_list[orig_idx] = apply_predicted_delta(
                    eot_phys_inputs[k], eot_deltas[k], is_end_turn=True
                )

        # Step 3: Evaluate all imagined states through the FROZEN World-Invariant Value V_slow
        eval_states = list(next_phys_list)
        eot_offset = len(eval_states)
        valid_eot_pos: list[tuple[int, int]] = []
        for idx, eot_s in enumerate(eot_after_list):
            if eot_s is not None:
                valid_eot_pos.append((idx, len(eval_states)))
                eval_states.append(eot_s)

        with torch.no_grad():
            vals = self.value_net(torch.from_numpy(np.asarray(eval_states, dtype=np.float32))).numpy()

        scores = np.empty(len(legal_actions), dtype=np.float32)
        eot_map = dict(valid_eot_pos)
        for idx, a in enumerate(legal_actions):
            v1 = float(vals[idx])
            nxt = next_phys_list[idx]

            # Clean terminal boundary consistency (matching exact reward sign when predicted HP hits 0)
            if nxt[4] <= 0.01 and nxt[0] > 0.01:
                v_comb = 1.15 + 0.25 * float(nxt[0])
            elif nxt[0] <= 0.01:
                v_comb = -1.15 - 0.25 * float(nxt[4])
            elif idx in eot_map:
                v_eot = float(vals[eot_map[idx]])
                v_comb = (1.0 - self.eot_blend) * v1 + self.eot_blend * v_eot
            else:
                v_comb = v1

            if not deterministic:
                # Decaying epistemic curiosity bonus helps test every card once in Episode 1!
                exp_scale = self.explore_bonus / (1.0 + 0.015 * self._fast_steps)
                v_comb += exp_scale * min(float(sigmas[idx]), 2.5)
            scores[idx] = v_comb

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        # Softmax Boltzmann sampling during adaptation/pretraining
        temp = 0.16 if self.training_mode else self.adapt_temp
        shifted = (scores - scores.max()) / max(temp, 1e-4)
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs / probs.sum()
        chosen_idx = int(self.rng.choice(len(legal_actions), p=probs))
        return legal_actions[chosen_idx]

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

        s_phys = extract_phys_state(obs)
        nxt_phys = extract_phys_state(next_obs)
        tok = extract_action_token(obs, action)

        # --- Online 2nd-Order Precision-Weighted Delta Rule (Sherman-Morrison RLS) ---
        base_d, psi_batch = self._build_sa_and_psi([s_phys], [tok])
        psi = psi_batch[0]  # (K,)
        pred_d = base_d[0] + psi @ self.fast_S  # (8,)
        surprise_err = deltas - pred_d  # (8,)

        p_psi = self.fast_P @ psi  # (K,)
        denom = self.rls_gamma + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)  # (K,)

        # Exact Delta-Rule fast-weight residual update + covariance update
        self.fast_S = np.clip(self.fast_S + np.outer(gain, surprise_err), -3.0, 3.0)
        self.fast_P = (self.fast_P - np.outer(gain, p_psi)) / self.rls_gamma
        # Enforce symmetry & bounded trace for lifelong numerical stability
        self.fast_P = 0.5 * (self.fast_P + self.fast_P.T)
        np.clip(self.fast_P, -20.0, 20.0, out=self.fast_P)
        self._fast_steps += 1

        if self.training_mode:
            sa = np.concatenate([obs[:GLOBAL_OBS_DIM], tok], axis=-1).astype(np.float32)
            self._append_physics_replay(sa, deltas.astype(np.float32))
            self._ep_phys.append(s_phys)
            self._ep_next_phys.append(nxt_phys)
            self._ep_rewards.append(float(reward))
            self._ep_dones.append(bool(done))

    def _append_physics_replay(self, sa: np.ndarray, delta: np.ndarray) -> None:
        if len(self._rep_sa) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_sa)))
            self._rep_sa[idx] = sa
            self._rep_delta[idx] = delta
        else:
            self._rep_sa.append(sa)
            self._rep_delta.append(delta)

    def _append_value_replay(
        self,
        s_phys: np.ndarray,
        nxt_phys: np.ndarray,
        reward: float,
        done: bool,
        mc_ret: float,
    ) -> None:
        if len(self._rep_phys) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_phys)))
            self._rep_phys[idx] = s_phys
            self._rep_next_phys[idx] = nxt_phys
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_phys.append(s_phys)
            self._rep_next_phys.append(nxt_phys)
            self._rep_reward.append(reward)
            self._rep_done.append(done)
            self._rep_mc_ret.append(mc_ret)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt or not self.training_mode:
            return

        # Compute exact discounted Monte-Carlo returns for this episode and push to replay
        G = 0.0
        n = len(self._ep_rewards)
        mc_returns = [0.0] * n
        for t in reversed(range(n)):
            G = self._ep_rewards[t] + (0.0 if self._ep_dones[t] else self.gamma * G)
            mc_returns[t] = G

        for t in range(n):
            self._append_value_replay(
                self._ep_phys[t],
                self._ep_next_phys[t],
                self._ep_rewards[t],
                self._ep_dones[t],
                mc_returns[t],
            )
            # Also explicitly store terminal physical state so V_slow learns exact HP=0 boundaries
            if self._ep_dones[t]:
                self._append_value_replay(
                    self._ep_next_phys[t],
                    self._ep_next_phys[t],
                    self._ep_rewards[t],
                    True,
                    self._ep_rewards[t],
                )

        self._ep_phys.clear()
        self._ep_next_phys.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_phys) >= 64:
            self._train_slow_models()
            self._episodes_since_update = 0

    def _train_slow_models(self) -> None:
        """Train SlowBasePhysics and SlowInvariantValue from cross-world replay."""
        batch_size = 128

        # 1. Train SlowBasePhysics on cross-world average transitions
        n_sa = len(self._rep_sa)
        for _ in range(4):
            idx = self.rng.integers(0, n_sa, size=min(batch_size, n_sa))
            sa_t = torch.from_numpy(np.asarray([self._rep_sa[int(i)] for i in idx], dtype=np.float32))
            d_t = torch.from_numpy(np.asarray([self._rep_delta[int(i)] for i in idx], dtype=np.float32))
            pred_d, phi = self.base_physics(sa_t)
            # MSE on base physics + mild variance-preserving regularizer on phi
            loss_p = F.mse_loss(pred_d, d_t) + 1e-3 * (phi ** 2).mean()
            self.phys_opt.zero_grad()
            loss_p.backward()
            nn.utils.clip_grad_norm_(self.base_physics.parameters(), 1.0)
            self.phys_opt.step()

        # 2. Train SlowInvariantValue with 50% MC + 50% TD(0) hybrid targets
        n_v = len(self._rep_phys)
        for _ in range(5):
            idx = self.rng.integers(0, n_v, size=min(batch_size, n_v))
            s_t = torch.from_numpy(np.asarray([self._rep_phys[int(i)] for i in idx], dtype=np.float32))
            ns_t = torch.from_numpy(np.asarray([self._rep_next_phys[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            with torch.no_grad():
                v_next = self.value_net(ns_t)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next
                # For explicit terminal states (s == ns and done), target = exact terminal reward
                target = 0.55 * mc_t + 0.45 * td_target

            v_pred = self.value_net(s_t)
            loss_v = F.smooth_l1_loss(v_pred, target)
            self.val_opt.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
            self.val_opt.step()

    def clone(self) -> CausalDeltaValueAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        # Drop replay buffers on clone to keep test-time copies ultra lightweight
        cloned._rep_sa.clear()
        cloned._rep_delta.clear()
        cloned._rep_phys.clear()
        cloned._rep_next_phys.clear()
        cloned._rep_reward.clear()
        cloned._rep_done.clear()
        cloned._rep_mc_ret.clear()
        cloned.reset_fast_state()
        return cloned
