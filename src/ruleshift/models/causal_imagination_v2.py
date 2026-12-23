"""A2: Confounder-Free Causal Imagination Network (CDV-Net v2).

Directly resolves the two structural failure modes uncovered by A1's trace diagnosis:
1. **Confounder-Free Canonical Value V_slow(s_core)**:
   In A1, feeding world-correlated nuisance scalars (`intent_dmg`, `attacks_played`,
   `blocks_played`, pile counts) into V_slow caused a severe spurious correlation:
   whenever `intent_dmg >= 14`, V_slow hallucinated "blocking loses (glass_cannon!)"
   and penalized IronWall (+13 block, +3 str) by -0.55 on Turn 1 of `shield_master`.
   In A2, V_slow receives ONLY the 10 pure causal outcome variables:
       [player_hp, player_block, energy, player_str,
        enemy_hp, enemy_block, enemy_poison, enemy_vuln, turn, cards_left]
   completely blind to `intent_dmg` and card IDs!
2. **Full-Turn Fast-Weight Causal Rollout**:
   Instead of heavily weighting unresolved mid-turn states (where block hasn't yet
   absorbed enemy damage and poison hasn't ticked), A2 imagines playing card `a`,
   greedily completes the remaining affordable cards in the current hand (up to 2
   follow-up plays), and imagines `END_TURN` through the fast causal operator
   `f_slow + psi^T S_t` — then evaluates the clean post-turn outcome with V_slow!
3. **True Meta-Learned Nonlinear Basis `phi_net`**:
   During meta-pretraining, each world's online fast residual matrix `S_t` is stored
   with transitions so gradients flow directly through `base_d + psi(phi_net) @ S_t`,
   allowing `phi_net` to learn nonlinear shift features (e.g., retained block after
   intent, combo triggers, vuln-heal interactions) end-to-end.
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.cards import NUM_CARD_TYPES
from ruleshift.env import END_TURN_ACTION, GLOBAL_OBS_DIM, HAND_SIZE, NUM_ACTIONS
from ruleshift.models.causal_delta_value import (
    ACTION_TOKEN_DIM,
    CORE_STATE_DIM,
    DELTA_DIM,
    PHYS_STATE_DIM,
    SlowBasePhysics,
    apply_predicted_delta,
    extract_action_token,
    extract_phys_state,
)

# 10 pure confounder-free outcome dims:
#   obs[0..7] (hp, blk, energy, str, ehp, eblk, epsn, evuln) + obs[11] (turn) + cards_left
CANON_VALUE_DIM: int = 10


def extract_canon_value_state(phys: np.ndarray) -> np.ndarray:
    """Slice strictly world-invariant physical outcome variables (no intent/world confounders)."""
    out = np.empty(CANON_VALUE_DIM, dtype=np.float32)
    out[:8] = phys[:8]
    out[8] = phys[11]   # turn / max_turns
    out[9] = phys[16]   # remaining hand fraction
    return out


class CanonicalValueNet(nn.Module):
    """Confounder-free physical outcome value network V_slow(s_canon) -> expected return."""

    def __init__(self, in_dim: int = CANON_VALUE_DIM, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s_canon: torch.Tensor) -> torch.Tensor:
        return self.net(s_canon).squeeze(-1)


class CausalImaginationV2Agent(BaseAgent):
    """A2: CDV-Net v2 — Meta-Learned RLS-Delta Dynamics x Confounder-Free Value + Turn Rollout."""

    def __init__(
        self,
        phys_hidden: int = 64,
        value_hidden: int = 96,
        learned_basis_dim: int = 16,
        rls_lambda: float = 0.20,
        rls_gamma: float = 0.995,
        mid_turn_blend: float = 0.15,
        rollout_depth: int = 2,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.08,
        lr: float = 1.5e-3,
        gamma: float = 0.99,
        replay_capacity: int = 6000,
        seed: int = 0,
        name: str = "A2_cdv_v2",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.base_physics = SlowBasePhysics(
            in_dim=GLOBAL_OBS_DIM + ACTION_TOKEN_DIM,
            hidden_dim=phys_hidden,
            learned_basis_dim=learned_basis_dim,
        )
        self.value_net = CanonicalValueNet(in_dim=CANON_VALUE_DIM, hidden_dim=value_hidden)
        self.target_value_net = copy.deepcopy(self.value_net)
        for p in self.target_value_net.parameters():
            p.requires_grad_(False)

        self.phys_opt = torch.optim.Adam(self.base_physics.parameters(), lr=lr)
        self.val_opt = torch.optim.Adam(self.value_net.parameters(), lr=lr)

        self.learned_basis_dim = learned_basis_dim
        self.basis_dim: int = ACTION_TOKEN_DIM + 2 * CORE_STATE_DIM + learned_basis_dim

        self.rls_lambda = float(rls_lambda)
        self.rls_gamma = float(rls_gamma)
        self.mid_turn_blend = float(mid_turn_blend)
        self.rollout_depth = int(rollout_depth)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False

        # Fast-weight online causal residual matrix S_t (K, 8) and provably SPD precision P_t (K, K)
        self._eye_k: np.ndarray = np.eye(self.basis_dim, dtype=np.float32)
        self.fast_S: np.ndarray = np.zeros((self.basis_dim, DELTA_DIM), dtype=np.float32)
        self.fast_P: np.ndarray = self._eye_k / self.rls_lambda
        self._fast_steps: int = 0

        # Precompute EOT token
        self._eot_tok = np.zeros(ACTION_TOKEN_DIM, dtype=np.float32)
        self._eot_tok[NUM_CARD_TYPES] = 1.0

        # Per-episode buffers for clean MC + TD value targets
        self._ep_canon: list[np.ndarray] = []
        self._ep_next_canon: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        # Bounded cross-world replay buffers (pretraining only)
        self._rep_sa: list[np.ndarray] = []
        self._rep_static_psi: list[np.ndarray] = []
        self._rep_fast_S: list[np.ndarray] = []
        self._rep_delta: list[np.ndarray] = []

        self._rep_canon: list[np.ndarray] = []
        self._rep_next_canon: list[np.ndarray] = []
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
        self.fast_S.fill(0.0)
        self.fast_P = (self._eye_k / self.rls_lambda).copy()
        self._fast_steps = 0
        self._ep_canon.clear()
        self._ep_next_canon.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _static_psi_part(self, phys: np.ndarray, tok: np.ndarray) -> np.ndarray:
        """First 29 dims of psi: [e_a (11), is_card * s_core (9), is_eot * s_core (9)]."""
        static_dim = ACTION_TOKEN_DIM + 2 * CORE_STATE_DIM
        out = np.zeros(static_dim, dtype=np.float32)
        s_core = phys[:CORE_STATE_DIM]
        is_eot = tok[NUM_CARD_TYPES]
        is_card = 1.0 - is_eot
        out[:ACTION_TOKEN_DIM] = tok
        off1 = ACTION_TOKEN_DIM
        out[off1 : off1 + CORE_STATE_DIM] = is_card * s_core
        off2 = off1 + CORE_STATE_DIM
        out[off2 : off2 + CORE_STATE_DIM] = is_eot * s_core
        return out

    def _build_sa_and_psi(
        self,
        phys_list: list[np.ndarray],
        tok_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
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

        static_dim = ACTION_TOKEN_DIM + 2 * CORE_STATE_DIM
        B = len(phys_list)
        psi = np.zeros((B, self.basis_dim), dtype=np.float32)
        for i in range(B):
            psi[i, :static_dim] = self._static_psi_part(phys_list[i], tok_list[i])
            psi[i, static_dim:] = 0.5 * phi[i]
        return base_d, psi

    def _predict_deltas(
        self,
        phys_list: list[np.ndarray],
        tok_list: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        base_d, psi = self._build_sa_and_psi(phys_list, tok_list)
        pred_d = base_d + (psi @ self.fast_S)
        p_psi = psi @ self.fast_P
        var = np.maximum(0.0, np.sum(psi * p_psi, axis=-1))
        return pred_d, np.sqrt(var)

    def _eval_canon_batch(self, phys_list: list[np.ndarray]) -> np.ndarray:
        """Pure learned neural evaluation of canonical physical state (zero hard-coded overrides)."""
        canon_arr = np.asarray([extract_canon_value_state(p) for p in phys_list], dtype=np.float32)
        with torch.no_grad():
            return self.value_net(torch.from_numpy(canon_arr)).numpy()

    def _imagine_rest_of_turn(
        self,
        cur_phys: np.ndarray,
        rem_toks: list[np.ndarray],
    ) -> np.ndarray:
        """Greedily roll out remaining affordable cards in hand + END_TURN using fast dynamics.

        Affordability is inferred purely from the fast causal model's own predicted energy
        delta (`cur_energy + pred_d_energy >= -0.04`) — ZERO hardcoded card costs!
        """
        state = cur_phys
        avail = list(rem_toks)

        for _ in range(self.rollout_depth):
            if state[0] <= 0.015 or state[4] <= 0.015 or not avail:
                break

            # Predict deltas for all remaining cards + END_TURN in one fast batch
            cand_toks = avail + [self._eot_tok]
            deltas, _ = self._predict_deltas([state] * len(cand_toks), cand_toks)

            # Filter cards whose predicted energy delta keeps energy non-negative
            playable_ci = [
                i for i in range(len(avail))
                if float(state[2]) + float(deltas[i, 3]) >= -0.04
            ]
            if not playable_ci:
                break

            eot_ci = len(avail)
            active_cis = playable_ci + [eot_ci]

            after_states: list[np.ndarray] = []
            eot_inputs: list[np.ndarray] = []
            eot_pos: list[int] = []

            for k, ci in enumerate(active_cis):
                is_eot = (ci == eot_ci)
                nxt = apply_predicted_delta(state, deltas[ci], is_end_turn=is_eot)
                after_states.append(nxt)
                if not is_eot and nxt[0] > 0.015 and nxt[4] > 0.015:
                    eot_inputs.append(nxt)
                    eot_pos.append(k)

            eval_states = list(after_states)
            if eot_inputs:
                eot_d, _ = self._predict_deltas(eot_inputs, [self._eot_tok] * len(eot_inputs))
                for m, orig_k in enumerate(eot_pos):
                    eval_states[orig_k] = apply_predicted_delta(eot_inputs[m], eot_d[m], is_end_turn=True)

            vals = self._eval_canon_batch(eval_states)
            best_k = int(np.argmax(vals))
            if active_cis[best_k] == eot_ci:
                return after_states[best_k]

            chosen_avail_idx = active_cis[best_k]
            state = after_states[best_k]
            avail.pop(chosen_avail_idx)

        if state[0] <= 0.015 or state[4] <= 0.015:
            return state
        eot_d, _ = self._predict_deltas([state], [self._eot_tok])
        return apply_predicted_delta(state, eot_d[0], is_end_turn=True)

    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        s_phys = extract_phys_state(obs)
        # Collect all occupied hand tokens by slot
        hand_toks: dict[int, np.ndarray] = {}
        for slot in range(HAND_SIZE):
            sl = obs[GLOBAL_OBS_DIM + slot * NUM_CARD_TYPES : GLOBAL_OBS_DIM + (slot + 1) * NUM_CARD_TYPES]
            if sl.max() > 0.5:
                hand_toks[slot] = extract_action_token(obs, slot)

        tok_batch = [extract_action_token(obs, a) for a in legal_actions]
        pred_deltas, sigmas = self._predict_deltas([s_phys] * len(legal_actions), tok_batch)

        mid_states: list[np.ndarray] = []
        eot_states: list[np.ndarray] = []

        for idx, a in enumerate(legal_actions):
            is_eot = (a == END_TURN_ACTION)
            nxt = apply_predicted_delta(s_phys, pred_deltas[idx], is_end_turn=is_eot)
            mid_states.append(nxt)
            if is_eot or nxt[0] <= 0.015 or nxt[4] <= 0.015:
                eot_states.append(nxt)
            else:
                rem_toks = [t for sl_i, t in hand_toks.items() if sl_i != a]
                eot_states.append(self._imagine_rest_of_turn(nxt, rem_toks))

        v_mid = self._eval_canon_batch(mid_states)
        v_eot = self._eval_canon_batch(eot_states)

        scores = np.empty(len(legal_actions), dtype=np.float32)
        for idx, a in enumerate(legal_actions):
            if a == END_TURN_ACTION or mid_states[idx][0] <= 0.015 or mid_states[idx][4] <= 0.015:
                sc = float(v_eot[idx])
            else:
                # Primary score = full-turn post-EOT canonical value (free of mid-turn intent confounders!)
                sc = (1.0 - self.mid_turn_blend) * float(v_eot[idx]) + self.mid_turn_blend * float(v_mid[idx])

            if not deterministic:
                exp_scale = self.explore_bonus / (1.0 + 0.015 * self._fast_steps)
                sc += exp_scale * min(float(sigmas[idx]), 2.5)
            scores[idx] = sc

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        temp = 0.16 if self.training_mode else self.adapt_temp
        shifted = (scores - scores.max()) / max(temp, 1e-4)
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs / probs.sum()
        return legal_actions[int(self.rng.choice(len(legal_actions), p=probs))]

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

        # Snapshot pre-update S_t for meta-training phi_net
        s_snapshot = self.fast_S.copy() if self.training_mode else None

        # --- Provably SPD Joseph-Form Bounded RLS-Delta Rule ---
        # Eliminates covariance windup & non-PSD clipping explosions at long horizons (ep25+).
        base_d, psi_batch = self._build_sa_and_psi([s_phys], [tok])
        psi = psi_batch[0]
        pred_d = base_d[0] + (psi @ self.fast_S)
        surprise_err = deltas - pred_d

        p_psi = self.fast_P @ psi
        denom = 1.0 + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)

        self.fast_S = np.clip(self.fast_S + np.outer(gain, surprise_err), -3.0, 3.0)

        # Exact Joseph-form covariance update: P_post = (I - g psi^T) P (I - g psi^T)^T + g g^T
        # Guaranteed symmetric positive definite (SPD) for any horizon!
        I_minus = self._eye_k - np.outer(gain, psi)
        P_post = (I_minus @ self.fast_P @ I_minus.T) + np.outer(gain, gain)
        # Gentle prior pull toward (1/lambda)*I (bounded forgetting without unbounded windup)
        leak = 1.0 - self.rls_gamma
        self.fast_P = (1.0 - leak) * P_post + leak * (self._eye_k / self.rls_lambda)
        self.fast_P = 0.5 * (self.fast_P + self.fast_P.T)
        self._fast_steps += 1

        if self.training_mode:
            assert s_snapshot is not None
            sa = np.concatenate([obs[:GLOBAL_OBS_DIM], tok], axis=-1).astype(np.float32)
            static_psi = self._static_psi_part(s_phys, tok)
            self._append_physics_replay(sa, static_psi, s_snapshot, deltas.astype(np.float32))

            self._ep_canon.append(extract_canon_value_state(s_phys))
            self._ep_next_canon.append(extract_canon_value_state(nxt_phys))
            self._ep_rewards.append(float(reward))
            self._ep_dones.append(bool(done))

    def _append_physics_replay(
        self,
        sa: np.ndarray,
        static_psi: np.ndarray,
        fast_S: np.ndarray,
        delta: np.ndarray,
    ) -> None:
        if len(self._rep_sa) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_sa)))
            self._rep_sa[idx] = sa
            self._rep_static_psi[idx] = static_psi
            self._rep_fast_S[idx] = fast_S
            self._rep_delta[idx] = delta
        else:
            self._rep_sa.append(sa)
            self._rep_static_psi.append(static_psi)
            self._rep_fast_S.append(fast_S)
            self._rep_delta.append(delta)

    def _append_value_replay(
        self,
        s_c: np.ndarray,
        ns_c: np.ndarray,
        reward: float,
        done: bool,
        mc_ret: float,
    ) -> None:
        if len(self._rep_canon) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_canon)))
            self._rep_canon[idx] = s_c
            self._rep_next_canon[idx] = ns_c
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_canon.append(s_c)
            self._rep_next_canon.append(ns_c)
            self._rep_reward.append(reward)
            self._rep_done.append(done)
            self._rep_mc_ret.append(mc_ret)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt or not self.training_mode:
            return

        G = 0.0
        n = len(self._ep_rewards)
        mc_returns = [0.0] * n
        for t in reversed(range(n)):
            G = self._ep_rewards[t] + (0.0 if self._ep_dones[t] else self.gamma * G)
            mc_returns[t] = G

        for t in range(n):
            self._append_value_replay(
                self._ep_canon[t],
                self._ep_next_canon[t],
                self._ep_rewards[t],
                self._ep_dones[t],
                mc_returns[t],
            )
            if self._ep_dones[t]:
                self._append_value_replay(
                    self._ep_next_canon[t],
                    self._ep_next_canon[t],
                    self._ep_rewards[t],
                    True,
                    self._ep_rewards[t],
                )

        self._ep_canon.clear()
        self._ep_next_canon.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_canon) >= 64:
            self._train_slow_models()
            self._episodes_since_update = 0

    def _train_slow_models(self) -> None:
        batch_size = 128

        # 1. Meta-train SlowBasePhysics + phi_net through BOTH base MSE and world-adapted residual MSE
        n_sa = len(self._rep_sa)
        for _ in range(4):
            idx = self.rng.integers(0, n_sa, size=min(batch_size, n_sa))
            sa_t = torch.from_numpy(np.asarray([self._rep_sa[int(i)] for i in idx], dtype=np.float32))
            st_psi_t = torch.from_numpy(np.asarray([self._rep_static_psi[int(i)] for i in idx], dtype=np.float32))
            S_t = torch.from_numpy(np.asarray([self._rep_fast_S[int(i)] for i in idx], dtype=np.float32))
            d_t = torch.from_numpy(np.asarray([self._rep_delta[int(i)] for i in idx], dtype=np.float32))

            base_d, phi = self.base_physics(sa_t)
            full_psi = torch.cat([st_psi_t, 0.5 * phi], dim=-1)
            adapted_d = base_d + torch.einsum("bk,bkd->bd", full_psi, S_t)

            loss_p = 0.5 * F.mse_loss(base_d, d_t) + 0.5 * F.mse_loss(adapted_d, d_t) + 1e-4 * (phi ** 2).mean()
            self.phys_opt.zero_grad()
            loss_p.backward()
            nn.utils.clip_grad_norm_(self.base_physics.parameters(), 1.0)
            self.phys_opt.step()

        # 2. Train Confounder-Free CanonicalValueNet with Polyak EMA Target Network
        n_v = len(self._rep_canon)
        for _ in range(5):
            idx = self.rng.integers(0, n_v, size=min(batch_size, n_v))
            s_t = torch.from_numpy(np.asarray([self._rep_canon[int(i)] for i in idx], dtype=np.float32))
            ns_t = torch.from_numpy(np.asarray([self._rep_next_canon[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            with torch.no_grad():
                v_next = self.target_value_net(ns_t)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next
                target = 0.60 * mc_t + 0.40 * td_target

            v_pred = self.value_net(s_t)
            loss_v = F.smooth_l1_loss(v_pred, target)
            self.val_opt.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(self.value_net.parameters(), 1.0)
            self.val_opt.step()

        # Soft Polyak EMA update on target_value_net (tau = 0.10)
        with torch.no_grad():
            for tp, p in zip(self.target_value_net.parameters(), self.value_net.parameters()):
                tp.mul_(0.90).add_(p, alpha=0.10)

    def clone(self) -> CausalImaginationV2Agent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned._rep_sa.clear()
        cloned._rep_static_psi.clear()
        cloned._rep_fast_S.clear()
        cloned._rep_delta.clear()
        cloned._rep_canon.clear()
        cloned._rep_next_canon.clear()
        cloned._rep_reward.clear()
        cloned._rep_done.clear()
        cloned._rep_mc_ret.clear()
        cloned.reset_fast_state()
        return cloned
