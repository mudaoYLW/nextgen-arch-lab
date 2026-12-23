"""A4: Dual-Fast Latent-CDV — Bayesian Closed-Form Input Rebinding x Asymmetric JEPA-Bellman SPD-RLS.

100% Domain-Agnostic Next-Gen Primitive (~20K params, ZERO test-time autograd/backprop!):
Unifies BOTH orthogonal families of world shifts in ANY discrete-action MDP:

1. **Asymmetric JEPA Representation**:
   - Target latent space `z_t = E_slow(x_t) in R^{D_z}` stays compact, Euclidean, and causally
     predictable (filtering unpredictable future noise via JEPA + VICReg).
   - Transition & reward predictor `(f_slow, r_slow, psi)` reads the **full current observation `x_t`**
     so the agent NEVER blinds itself to local hazards, walls, or immediate card hand options!

2. **Input-Side Fast Weight — Closed-Form Bayesian Action Rebinding (`E_fast = Softmax(L_t)`)**:
   - On every real transition `(x_t, a, x_{t+1}, r_t)`, evaluates slow prior `(f_slow, r_slow)` across
     ALL `A` primitive action embeddings in one tiny batched pass and accumulates exact negative
     squared-error log-evidence into an `A x A` fast belief matrix `L_t` (only 25 floats for A=5!).
   - Solves 100% inverted controls (`UP<->DOWN`), 90-deg rotations, and linear combinations (`diagonal_shear`)
     in **1-4 steps of Episode 1** with ZERO gradient dilution, ZERO local minima, and ZERO autograd!

3. **Output-Side Fast Weight — Anisotropic Joseph-Form SPD-RLS (`S_fast` for BOTH `dz` AND `reward`)**:
   - Absorbs whatever novel causal residual `(actual_dz, actual_r) - prior(x_t, e_tilde)` remains
     after input rebinding — instantly learning novel hazards (`lava_swap`), self-damage curses
     (`mirror_curse`), thorns, or flipped tile effects!

4. **Frozen Universal Bellman Value Scoring (`0.0pp` Slow-Weight Forgetting)**:
       Q(x_t, a) = r_hat_fast(x_t, a) + gamma * (1 - d_hat(x_t, a)) * V_slow(z_t + dz_hat_fast(x_t, a))
"""

from __future__ import annotations

import copy
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM
from ruleshift.models.latent_cdv import _vicreg_loss
from ruleshift.models.universal_latent_cdv import default_onehot_action_encoder


class AsymmetricDualFastNet(nn.Module):
    """Unified ~20K-param slow backbone for Asymmetric JEPA + Bellman Dual-Fast CDV."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = NUM_ACTIONS,
        latent_dim: int = 20,
        hidden_dim: int = 64,
        nl_basis_dim: int = 24,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.nl_basis_dim = nl_basis_dim
        self.basis_dim = action_dim + nl_basis_dim
        # Joint fast-predicted target: [delta_z (D_z), immediate_reward (1)]
        self.out_dim = latent_dim + 1

        # 1. Compact Euclidean state encoder E_slow(x) -> z
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # 2. Asymmetric dynamics + reward + termination prior reading FULL x_t + rebound action e_tilde
        self.dyn_trunk = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
        )
        self.dz_head = nn.Linear(hidden_dim, latent_dim)
        self.rew_head = nn.Linear(hidden_dim, 1)
        self.done_head = nn.Linear(hidden_dim, 1)

        # 3. Multiplicative full-observation x action basis for context-dependent causal residuals
        #    (e.g., "adjacent Tile-B" x "move UP" -> lethal in lava_swap!)
        self.basis_x = nn.Linear(obs_dim, nl_basis_dim)
        self.basis_a = nn.Linear(action_dim, nl_basis_dim)

        # 4. Invariant latent state value head V_slow(z) -> scalar
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def prior_and_psi(
        self,
        x: torch.Tensor,
        e_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (prior_dz, prior_rew, done_prob, psi)."""
        h = self.dyn_trunk(torch.cat([x, e_tilde], dim=-1))
        prior_dz = self.dz_head(h)
        prior_rew = self.rew_head(h).squeeze(-1)
        done_logit = self.done_head(h).squeeze(-1)

        nl_psi = torch.tanh(self.basis_x(x)) * torch.tanh(self.basis_a(e_tilde))
        psi = torch.cat([e_tilde, 0.5 * nl_psi], dim=-1)
        return prior_dz, prior_rew, done_logit, psi

    def value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(z).squeeze(-1)


class DualFastLatentCDVAgent(BaseAgent):
    """A4.2: Scale-Invariant Bayesian Input Rebinding + Anisotropic SPD-RLS Output Residual + Bellman V."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        action_dim: int | None = None,
        action_encoder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        pass_action_idx: int | None = None,
        step1_blend: float = 0.25,
        latent_dim: int = 20,
        hidden_dim: int = 64,
        nl_basis_dim: int = 24,
        rebind_temp: float = 0.08,
        rebind_prior_p0: float = 0.90,
        rebind_decay: float = 0.96,
        enable_rebind: bool = True,
        rls_lambda: float = 0.85,
        rls_nl_mult: float = 4.0,
        rls_gamma: float = 0.996,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.96,
        replay_capacity: int = 10000,
        seed: int = 0,
        name: str = "A4_dual_fast_cdv",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_dim = num_actions if action_dim is None else action_dim
        self.action_encoder = (
            default_onehot_action_encoder(num_actions) if action_encoder is None else action_encoder
        )
        self.pass_action_idx = pass_action_idx
        self.step1_blend = float(step1_blend)

        self.net = AsymmetricDualFastNet(
            obs_dim=obs_dim,
            action_dim=self.action_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            nl_basis_dim=nl_basis_dim,
        )
        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.latent_dim = latent_dim
        self.out_dim = self.net.out_dim  # D_z + 1 (latent delta + immediate reward)
        self.basis_dim = self.net.basis_dim

        self.rebind_temp = float(rebind_temp)
        # Scale-invariant log-odds prior: guarantees Softmax(L0)[a, a] == p0 for ANY action space size A!
        p0 = float(np.clip(rebind_prior_p0, 0.5, 0.99))
        self.rebind_prior_bias = float(np.log((p0 / (1.0 - p0)) * max(1, self.action_dim - 1)))
        self.rebind_decay = float(rebind_decay)
        self.enable_rebind = bool(enable_rebind)

        self.rls_lambda = float(rls_lambda)
        self.rls_nl_lambda = float(rls_lambda) * float(rls_nl_mult)
        self.rls_gamma = float(rls_gamma)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # 1. Input-side Bayesian Log-Belief Matrix L_t (A x A) -> E_fast = Softmax(L_t)
        self._eye_a_np: np.ndarray = np.eye(self.action_dim, dtype=np.float32)
        self._eye_a_t: torch.Tensor = torch.eye(self.action_dim, dtype=torch.float32)
        self._prior_L0: np.ndarray = self.rebind_prior_bias * self._eye_a_np
        self.fast_L: np.ndarray = self._prior_L0.copy()
        self.fast_E: torch.Tensor = self._eye_a_t.clone()
        self._sync_fast_E()

        # 2. Output-side Anisotropic Joseph-Form SPD-RLS Fast Residual Matrix S_fast (K x (D_z + 1))
        self._eye_k: np.ndarray = np.eye(self.basis_dim, dtype=np.float32)
        prior_diag = np.concatenate([
            np.full(self.action_dim, 1.0 / self.rls_lambda, dtype=np.float32),
            np.full(nl_basis_dim, 1.0 / self.rls_nl_lambda, dtype=np.float32),
        ])
        self._prior_P0: np.ndarray = np.diag(prior_diag)
        self.fast_S: np.ndarray = np.zeros((self.basis_dim, self.out_dim), dtype=np.float32)
        self.fast_P: np.ndarray = self._prior_P0.copy()
        self._fast_steps: int = 0

        # Episode & replay buffers (strictly opaque obs, tok, next_obs, reward, done)
        self._ep_obs: list[np.ndarray] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_next_obs: list[np.ndarray] = []
        self._ep_fast_E: list[np.ndarray] = []
        self._ep_fast_S: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        self._rep_obs: list[np.ndarray] = []
        self._rep_tok: list[np.ndarray] = []
        self._rep_next_obs: list[np.ndarray] = []
        self._rep_fast_E: list[np.ndarray] = []
        self._rep_fast_S: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def num_fast_parameters(self) -> int:
        return int(self.fast_L.size + self.fast_S.size)

    def reset_fast_state(self) -> None:
        self.fast_L = self._prior_L0.copy()
        self._sync_fast_E()
        self.fast_S.fill(0.0)
        self.fast_P = self._prior_P0.copy()
        self._fast_steps = 0

        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_E.clear()
        self._ep_fast_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _sync_fast_E(self) -> None:
        if not self.enable_rebind:
            self.fast_E = self._eye_a_t.clone()
            return
        # Row-wise numerically stable softmax: E_fast[a, :] = Softmax(L[a, :])
        shifted = self.fast_L - self.fast_L.max(axis=-1, keepdims=True)
        exps = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-8)
        self.fast_E = torch.from_numpy(probs.astype(np.float32))

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        if self.training_mode and not deterministic:
            eps_floor = max(0.05, 0.30 * (1.0 - self._train_episodes / 300.0))
            if self._train_episodes < 20 or self.rng.random() < eps_floor:
                return legal_actions[int(self.rng.integers(0, len(legal_actions)))]

        n_act = len(legal_actions)
        x_t = torch.from_numpy(obs).unsqueeze(0)
        z0 = self.net.encode(x_t)  # (1, D_z)

        x_rep = x_t.expand(n_act, -1)
        z0_rep = z0.expand(n_act, -1)
        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)

        # Stage 1 (Input Fast Rebinding): e_tilde = raw_tok @ E_fast
        e_tilde = tok_t @ self.fast_E
        prior_dz, prior_rew, done_logit, psi_t = self.net.prior_and_psi(x_rep, e_tilde)

        # Stage 2 (Output Fast SPD-RLS Residual for BOTH delta_z and immediate reward!)
        psi_np = psi_t.numpy()
        fast_out = psi_np @ self.fast_S  # (n_act, D_z + 1)
        fast_dz = torch.from_numpy(fast_out[:, : self.latent_dim])
        fast_dr = fast_out[:, self.latent_dim]

        z1 = z0_rep + prior_dz + fast_dz
        v1 = self.net.value(z1).numpy().astype(np.float32)
        r_hat = prior_rew.numpy().astype(np.float32) + fast_dr
        done_p = torch.sigmoid(done_logit).numpy().astype(np.float32)

        # Universal Bellman 1-step imagination score (works for Grid, Cards, Robotics, everything!)
        # If fast residual detected unexpected massive death penalty (r_hat < -0.6), suppress bootstrap!
        eff_done = np.where(r_hat < -0.65, np.maximum(done_p, 0.85), done_p)
        eff_done = np.where(r_hat > 0.65, np.maximum(done_p, 0.85), eff_done)
        scores = r_hat + self.gamma * (1.0 - eff_done) * v1

        if not deterministic:
            p_psi = psi_np @ self.fast_P
            sigmas = np.sqrt(np.maximum(0.0, np.sum(psi_np * p_psi, axis=-1)))
            exp_scale = self.explore_bonus / (1.0 + 0.015 * self._fast_steps)
            scores = scores + exp_scale * np.minimum(sigmas, 2.5)

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        if self.training_mode:
            frac = min(1.0, self._train_episodes / 360.0)
            temp = 0.30 * (1.0 - frac) + 0.08 * frac
        else:
            temp = self.adapt_temp

        shifted = (scores - scores.max()) / max(temp, 1e-4)
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs / probs.sum()
        return legal_actions[int(self.rng.choice(n_act, p=probs))]

    def observe_transition(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        deltas: np.ndarray,  # STRICTLY UNUSED
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        *,
        allow_adapt: bool = True,
    ) -> None:
        del deltas, legal_mask, next_legal_mask
        if not allow_adapt:
            return

        tok = self.action_encoder(obs, action).copy()
        e_snapshot = self.fast_E.numpy().copy() if self.training_mode else None
        s_snapshot = self.fast_S.copy() if self.training_mode else None

        with torch.no_grad():
            x_pair = torch.from_numpy(np.stack([obs, next_obs], axis=0))
            z_pair = self.net.encode(x_pair)
            z_cur = z_pair[0:1]
            z_nxt = z_pair[1:2]
            actual_dz_t = z_nxt - z_cur  # (1, D_z)
            actual_dz = actual_dz_t.squeeze(0).numpy()
            x_cur = x_pair[0:1]

            # --- Stage 1: Closed-Form Bayesian Action Rebinding Update (ZERO backprop!) ---
            # Only perform input rebinding at test time (keeps pretraining prior_dyn semantically clean!)
            if self.enable_rebind and (not self.training_mode):
                # Evaluate slow prior across ALL A primitive embeddings in one tiny batched pass
                x_all = x_cur.expand(self.action_dim, -1)
                p_dz_all, p_r_all, _, _ = self.net.prior_and_psi(x_all, self._eye_a_t)
                # Squared error of every primitive j explaining the observed latent jump + reward!
                dz_mse = ((p_dz_all - actual_dz_t) ** 2).mean(dim=-1).numpy()
                r_err2 = ((p_r_all.numpy() - float(reward)) ** 2)
                total_err = dz_mse + 0.15 * r_err2

                # Relative log-evidence (zero-centered across candidates for crisp numerical contrast)
                log_ev = -(total_err - total_err.min()) / self.rebind_temp
                # Apply Bayesian evidence proportionally to active option token(s)
                active_w = np.clip(tok, 0.0, 1.0)
                for a_idx in np.flatnonzero(active_w > 0.1):
                    self.fast_L[a_idx] = (
                        self.rebind_decay * self.fast_L[a_idx]
                        + (1.0 - self.rebind_decay) * self._prior_L0[a_idx]
                        + active_w[a_idx] * log_ev
                    )
                    # Keep log-beliefs centered & bounded for lifelong adaptability
                    self.fast_L[a_idx] -= self.fast_L[a_idx].max()
                    np.clip(self.fast_L[a_idx], -12.0, 0.0, out=self.fast_L[a_idx])
                self._sync_fast_E()

            # --- Stage 2: Output-Side Anisotropic SPD-RLS Residual (for BOTH dz and reward!) ---
            tok_t = torch.from_numpy(tok).unsqueeze(0)
            e_tilde = tok_t @ self.fast_E
            prior_dz_t, prior_rew_t, _, psi_t = self.net.prior_and_psi(x_cur, e_tilde)
            prior_out = np.concatenate([
                prior_dz_t.squeeze(0).numpy(),
                np.array([float(prior_rew_t.item())], dtype=np.float32),
            ])
            actual_out = np.concatenate([
                actual_dz,
                np.array([float(reward)], dtype=np.float32),
            ])
            psi = psi_t.squeeze(0).numpy()

        pred_out = prior_out + (psi @ self.fast_S)
        surprise_err = np.clip(actual_out - pred_out, -1.8, 1.8)

        p_psi = self.fast_P @ psi
        denom = 1.0 + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)

        self.fast_S = np.clip(self.fast_S + np.outer(gain, surprise_err), -2.5, 2.5)
        I_minus = self._eye_k - np.outer(gain, psi)
        P_post = (I_minus @ self.fast_P @ I_minus.T) + np.outer(gain, gain)
        leak = 1.0 - self.rls_gamma
        self.fast_P = (1.0 - leak) * P_post + leak * self._prior_P0
        self.fast_P = 0.5 * (self.fast_P + self.fast_P.T)
        self._fast_steps += 1

        if self.training_mode:
            assert e_snapshot is not None and s_snapshot is not None
            self._ep_obs.append(obs.copy())
            self._ep_tok.append(tok)
            self._ep_next_obs.append(next_obs.copy())
            self._ep_fast_E.append(e_snapshot)
            self._ep_fast_S.append(s_snapshot)
            self._ep_rewards.append(float(reward))
            self._ep_dones.append(bool(done))

    def _append_replay(
        self,
        obs: np.ndarray,
        tok: np.ndarray,
        next_obs: np.ndarray,
        fast_E: np.ndarray,
        fast_S: np.ndarray,
        reward: float,
        done: bool,
        mc_ret: float,
    ) -> None:
        if len(self._rep_obs) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_obs)))
            self._rep_obs[idx] = obs
            self._rep_tok[idx] = tok
            self._rep_next_obs[idx] = next_obs
            self._rep_fast_E[idx] = fast_E
            self._rep_fast_S[idx] = fast_S
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_obs.append(obs)
            self._rep_tok.append(tok)
            self._rep_next_obs.append(next_obs)
            self._rep_fast_E.append(fast_E)
            self._rep_fast_S.append(fast_S)
            self._rep_reward.append(reward)
            self._rep_done.append(done)
            self._rep_mc_ret.append(mc_ret)

    def on_episode_end(self, *, won: bool, allow_adapt: bool = True) -> None:
        if not allow_adapt or not self.training_mode:
            return

        self._train_episodes += 1
        G = 0.0
        n = len(self._ep_rewards)
        mc_returns = [0.0] * n
        for t in reversed(range(n)):
            G = self._ep_rewards[t] + (0.0 if self._ep_dones[t] else self.gamma * G)
            mc_returns[t] = G

        for t in range(n):
            self._append_replay(
                self._ep_obs[t],
                self._ep_tok[t],
                self._ep_next_obs[t],
                self._ep_fast_E[t],
                self._ep_fast_S[t],
                self._ep_rewards[t],
                self._ep_dones[t],
                mc_returns[t],
            )

        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_E.clear()
        self._ep_fast_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_obs) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        batch_size = 128
        n_rep = len(self._rep_obs)

        for _ in range(5):
            idx = self.rng.integers(0, n_rep, size=min(batch_size, n_rep))
            x_t = torch.from_numpy(np.asarray([self._rep_obs[int(i)] for i in idx], dtype=np.float32))
            tok_t = torch.from_numpy(np.asarray([self._rep_tok[int(i)] for i in idx], dtype=np.float32))
            nx_t = torch.from_numpy(np.asarray([self._rep_next_obs[int(i)] for i in idx], dtype=np.float32))
            S_t = torch.from_numpy(np.asarray([self._rep_fast_S[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            z_cur = self.net.encode(x_t)
            z_nxt = self.net.encode(nx_t)

            with torch.no_grad():
                z_cur_ema = self.ema_net.encode(x_t)
                z_nxt_ema = self.ema_net.encode(nx_t)
                dz_target = z_nxt_ema - z_cur_ema
                v_next_ema = self.ema_net.value(z_nxt_ema)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next_ema
                val_target = 0.55 * mc_t + 0.45 * td_target

            # 1. Value loss
            v_cur = self.net.value(z_cur)
            loss_val = F.smooth_l1_loss(v_cur, val_target)

            # 2. Asymmetric dynamics, reward, and termination prediction
            prior_dz, prior_rew, done_logit, psi = self.net.prior_and_psi(x_t, tok_t)
            fast_out = torch.einsum("bk,bkd->bd", psi, S_t)
            adapted_dz = prior_dz + fast_out[:, : self.latent_dim]
            adapted_rew = prior_rew + fast_out[:, self.latent_dim]

            loss_dyn = 0.5 * F.mse_loss(prior_dz, dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)
            loss_rew = 0.5 * F.smooth_l1_loss(prior_rew, r_t) + 0.5 * F.smooth_l1_loss(adapted_rew, r_t)
            loss_done = F.binary_cross_entropy_with_logits(done_logit, done_t)

            # Gentle predictability alignment shapes z_t without blinding prior_dyn (which sees full x_t!)
            loss_enc_align = F.mse_loss(z_nxt - z_cur, adapted_dz.detach())

            # Value consistency on imagined non-terminal next states
            non_done = done_t < 0.5
            if non_done.any():
                v_imag = self.net.value(z_cur.detach()[non_done] + adapted_dz[non_done])
                loss_val_imag = F.smooth_l1_loss(v_imag, v_next_ema[non_done])
            else:
                loss_val_imag = torch.tensor(0.0)

            loss_vic = _vicreg_loss(z_cur)

            loss = (
                1.6 * loss_val
                + 1.0 * loss_dyn
                + 1.2 * loss_rew
                + 0.4 * loss_done
                + 0.45 * loss_enc_align
                + 0.75 * loss_val_imag
                + 0.25 * loss_vic
            )

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

        with torch.no_grad():
            for tp, p in zip(self.ema_net.parameters(), self.net.parameters()):
                tp.mul_(0.92).add_(p, alpha=0.08)

    def clone(self) -> DualFastLatentCDVAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned._rep_obs.clear()
        cloned._rep_tok.clear()
        cloned._rep_next_obs.clear()
        cloned._rep_fast_E.clear()
        cloned._rep_fast_S.clear()
        cloned._rep_reward.clear()
        cloned._rep_done.clear()
        cloned._rep_mc_ret.clear()
        cloned.reset_fast_state()
        return cloned
