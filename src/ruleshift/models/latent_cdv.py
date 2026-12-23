"""A3: Latent-CDV — 100% Domain-Agnostic Latent Causal Dynamics x Invariant Value.

Strips ALL three remaining domain-specific crutches from A2:
1. ZERO use of environment-provided `res.deltas` or manual `apply_predicted_delta` index mapping.
   Operates strictly on opaque raw observations `x_t -> x_{t+1}` in a learned 24-dim latent space `z = E(x)`.
2. ZERO manual feature selection / confounder slicing (`extract_canon_value_state` deleted).
   Uses JEPA latent self-prediction + VICReg full-rank whitening + value alignment so `E_slow(x)`
   automatically preserves causally controllable, value-relevant factors and discards unpredictable noise.
3. ZERO explicit tree/turn search loop (`rollout_depth=0`).
   Because latent dynamics map `z -> z + delta_z` inside the EXACT SAME latent space `R^{D_z}`,
   1-step and 2-step consequence imagination (`z^(1) -> z^(2)`) run in two parallel batched passes!

Also fixes cold-start seed collapse (`seed=777`) via a standard warm-up + annealed exploration schedule
and EMA target networks (`E_ema`, `V_ema`).
"""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.cards import NUM_CARD_TYPES
from ruleshift.env import END_TURN_ACTION, GLOBAL_OBS_DIM, NUM_ACTIONS, OBS_DIM

ACTION_TOKEN_DIM: int = NUM_CARD_TYPES + 1  # 10 option tokens + 1 pass/end-turn token = 11


def extract_option_token(obs: np.ndarray, action: int) -> np.ndarray:
    """Slice opaque option token e_a (dim 11) from (obs, action)."""
    tok = np.zeros(ACTION_TOKEN_DIM, dtype=np.float32)
    if action == END_TURN_ACTION:
        tok[NUM_CARD_TYPES] = 1.0
    else:
        start = GLOBAL_OBS_DIM + action * NUM_CARD_TYPES
        tok[:NUM_CARD_TYPES] = obs[start : start + NUM_CARD_TYPES]
    return tok


class LatentCDVNetwork(nn.Module):
    """Unified slow neural backbone for Latent-CDV (~20K params).

    Components:
      - encoder: x (56) -> z (D_z)
      - prior_dyn: (z, e_a) -> slow prior delta_z (D_z)
      - shift_basis: gated bilinear psi_nl(z, e_a) = tanh(W_z z) * W_e e_a (B_dim)
      - value_head: z (D_z) -> scalar expected return V(z)
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_TOKEN_DIM,
        latent_dim: int = 24,
        hidden_dim: int = 72,
        nl_basis_dim: int = 24,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.nl_basis_dim = nl_basis_dim
        self.basis_dim = action_dim + nl_basis_dim  # 11 + 24 = 35

        # 1. Opaque observation encoder E_slow(x) -> z in flat Euclidean space
        # (No output LayerNorm sphere constraint so additive transitions z + dz stay on-manifold!)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # 2. Slow latent transition prior f_slow(z, e_a) -> delta_z
        self.prior_dyn = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.RMSNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # 3. Domain-agnostic multiplicative state x action basis (FiLM / SwiGLU-style)
        self.basis_z = nn.Linear(latent_dim, nl_basis_dim)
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

    def dynamics_prior_and_psi(self, z: torch.Tensor, e_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, e_a], dim=-1)
        prior_dz = self.prior_dyn(za)
        # Multiplicative state x action gating lets each action modulate distinct latent axes
        nl_psi = torch.tanh(self.basis_z(z)) * torch.tanh(self.basis_a(e_a))
        psi = torch.cat([e_a, 0.5 * nl_psi], dim=-1)
        return prior_dz, psi

    def value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(z).squeeze(-1)


def _vicreg_loss(z: torch.Tensor) -> torch.Tensor:
    """Variance-Covariance anti-collapse regularizer keeping latent axes alive, bounded, & orthogonal."""
    if z.shape[0] < 4:
        return torch.tensor(0.0, device=z.device)
    # 1. Variance band: keep every latent dim alive (std >= 0.75) without exploding
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(0.75 - std).mean() + 0.1 * F.relu(std - 1.5).mean()
    # 2. Off-diagonal covariance penalty: decorrelate latent dimensions
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(z.shape[0] - 1)
    d = cov.shape[0]
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / float(d)
    # 3. Gentle mean centering keeps Euclidean latent origin anchored
    mean_loss = (z.mean(dim=0) ** 2).mean()
    return var_loss + 0.08 * cov_loss + 0.1 * mean_loss


class LatentCDVAgent(BaseAgent):
    """A3: 100% Latent-Space Causal Fast-Weight Dynamics x Invariant Value (JEPA + SPD-RLS)."""

    def __init__(
        self,
        latent_dim: int = 24,
        hidden_dim: int = 72,
        nl_basis_dim: int = 24,
        rls_lambda: float = 0.75,
        rls_gamma: float = 0.996,
        step1_blend: float = 0.25,
        explore_bonus: float = 0.12,
        adapt_temp: float = 0.08,
        lr: float = 1.5e-3,
        gamma: float = 0.99,
        replay_capacity: int = 6000,
        seed: int = 0,
        name: str = "A3_latent_cdv",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)

        self.net = LatentCDVNetwork(
            obs_dim=OBS_DIM,
            action_dim=ACTION_TOKEN_DIM,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            nl_basis_dim=nl_basis_dim,
        )
        # EMA target twin for collapse-free JEPA latent targets & stable TD bootstrapping
        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.latent_dim = latent_dim
        self.basis_dim = self.net.basis_dim
        self.rls_lambda = float(rls_lambda)
        self.rls_nl_lambda = float(rls_lambda) * 4.5
        self.rls_gamma = float(rls_gamma)
        self.step1_blend = float(step1_blend)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Fast-weight latent transition operator S_t (K, D_z) & anisotropic SPD prior precision P_0 (K, K):
        # Fast adaptation on direct option tokens (e_a), stronger shrinkage on higher-order interaction basis (nl_psi).
        self._eye_k: np.ndarray = np.eye(self.basis_dim, dtype=np.float32)
        prior_diag = np.concatenate([
            np.full(ACTION_TOKEN_DIM, 1.0 / self.rls_lambda, dtype=np.float32),
            np.full(nl_basis_dim, 1.0 / self.rls_nl_lambda, dtype=np.float32),
        ])
        self._prior_P0: np.ndarray = np.diag(prior_diag)
        self.fast_S: np.ndarray = np.zeros((self.basis_dim, latent_dim), dtype=np.float32)
        self.fast_P: np.ndarray = self._prior_P0.copy()
        self._fast_steps: int = 0

        # Precompute pass/end-turn option token
        self._pass_tok = np.zeros(ACTION_TOKEN_DIM, dtype=np.float32)
        self._pass_tok[NUM_CARD_TYPES] = 1.0

        # Current episode trajectory buffer (pretraining only)
        self._ep_obs: list[np.ndarray] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_next_obs: list[np.ndarray] = []
        self._ep_fast_S: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        # Cross-world replay buffer (strictly opaque obs, tok, next_obs, reward, done)
        self._rep_obs: list[np.ndarray] = []
        self._rep_tok: list[np.ndarray] = []
        self._rep_next_obs: list[np.ndarray] = []
        self._rep_fast_S: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def num_fast_parameters(self) -> int:
        return int(self.fast_S.size)

    def reset_fast_state(self) -> None:
        self.fast_S.fill(0.0)
        self.fast_P = self._prior_P0.copy()
        self._fast_steps = 0
        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    @torch.no_grad()
    def _latent_step_batch(
        self,
        z_t: torch.Tensor,
        tok_t: torch.Tensor,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Single batched latent transition z' = z + f_slow(z, e_a) + psi(z, e_a) @ S_t."""
        prior_dz, psi_t = self.net.dynamics_prior_and_psi(z_t, tok_t)
        psi_np = psi_t.numpy()
        fast_dz = torch.from_numpy(psi_np @ self.fast_S)
        z_next = z_t + prior_dz + fast_dz

        p_psi = psi_np @ self.fast_P
        sigma = np.sqrt(np.maximum(0.0, np.sum(psi_np * p_psi, axis=-1)))
        return z_next, sigma

    @torch.no_grad()
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        # Cold-start pretraining warm-up prevents early value collapse on unlucky seeds
        if self.training_mode and not deterministic:
            eps_floor = max(0.03, 0.25 * (1.0 - self._train_episodes / 220.0))
            if self._train_episodes < 16 or self.rng.random() < eps_floor:
                return legal_actions[int(self.rng.integers(0, len(legal_actions)))]

        x_t = torch.from_numpy(obs).unsqueeze(0)
        z0 = self.net.encode(x_t)  # (1, D_z)

        n_act = len(legal_actions)
        z0_rep = z0.expand(n_act, -1)
        toks = np.asarray([extract_option_token(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)

        # Pass 1 (batched): 1-step latent imagination for ALL legal actions
        z1, sigmas = self._latent_step_batch(z0_rep, tok_t)  # (n_act, D_z)
        v1 = self.net.value(z1).numpy()

        # Pass 2 (batched): 2-step consequence imagination through the SAME latent operator
        # (Zero search tree! Just one parallel pass applying e_pass to every imagined z1!)
        pass_tok_t = torch.from_numpy(np.repeat(self._pass_tok[None, :], n_act, axis=0))
        z2, _ = self._latent_step_batch(z1, pass_tok_t)
        v2 = self.net.value(z2).numpy()

        scores = np.empty(n_act, dtype=np.float32)
        for i, a in enumerate(legal_actions):
            if a == END_TURN_ACTION:
                sc = float(v1[i])
            else:
                sc = self.step1_blend * float(v1[i]) + (1.0 - self.step1_blend) * float(v2[i])

            if not deterministic:
                exp_scale = self.explore_bonus / (1.0 + 0.015 * self._fast_steps)
                sc += exp_scale * min(float(sigmas[i]), 2.5)
            scores[i] = sc

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        if self.training_mode:
            # Smoothly anneal temperature from 0.35 -> 0.12 over first 300 pretraining episodes
            frac = min(1.0, self._train_episodes / 300.0)
            temp = 0.35 * (1.0 - frac) + 0.12 * frac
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
        deltas: np.ndarray,  # INTENTIONALLY UNUSED — 100% opaque raw obs -> next_obs!
        legal_mask: np.ndarray,
        next_legal_mask: np.ndarray,
        *,
        allow_adapt: bool = True,
    ) -> None:
        del deltas, legal_mask, next_legal_mask
        if not allow_adapt:
            return

        tok = extract_option_token(obs, action)
        s_snapshot = self.fast_S.copy() if self.training_mode else None

        # --- Pure Latent-Space Joseph-Form SPD-RLS Update ---
        with torch.no_grad():
            x_pair = torch.from_numpy(np.stack([obs, next_obs], axis=0))
            z_pair = self.net.encode(x_pair)
            z_cur = z_pair[0:1]
            z_nxt = z_pair[1:2]
            actual_dz = (z_nxt - z_cur).squeeze(0).numpy()  # (D_z,)

            prior_dz_t, psi_t = self.net.dynamics_prior_and_psi(z_cur, torch.from_numpy(tok).unsqueeze(0))
            prior_dz = prior_dz_t.squeeze(0).numpy()
            psi = psi_t.squeeze(0).numpy()  # (K,)

        pred_dz = prior_dz + (psi @ self.fast_S)
        # Huber-clipped latent surprise residual prevents stochastic draw spikes from hijacking S_t
        surprise_err = np.clip(actual_dz - pred_dz, -1.5, 1.5)

        p_psi = self.fast_P @ psi
        denom = 1.0 + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)

        self.fast_S = np.clip(self.fast_S + np.outer(gain, surprise_err), -2.5, 2.5)

        # Provably Symmetric Positive Definite (SPD) Joseph-form covariance update
        I_minus = self._eye_k - np.outer(gain, psi)
        P_post = (I_minus @ self.fast_P @ I_minus.T) + np.outer(gain, gain)
        leak = 1.0 - self.rls_gamma
        self.fast_P = (1.0 - leak) * P_post + leak * self._prior_P0
        self.fast_P = 0.5 * (self.fast_P + self.fast_P.T)
        self._fast_steps += 1

        if self.training_mode:
            assert s_snapshot is not None
            self._ep_obs.append(obs.copy())
            self._ep_tok.append(tok)
            self._ep_next_obs.append(next_obs.copy())
            self._ep_fast_S.append(s_snapshot)
            self._ep_rewards.append(float(reward))
            self._ep_dones.append(bool(done))

    def _append_replay(
        self,
        obs: np.ndarray,
        tok: np.ndarray,
        next_obs: np.ndarray,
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
            self._rep_fast_S[idx] = fast_S
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_obs.append(obs)
            self._rep_tok.append(tok)
            self._rep_next_obs.append(next_obs)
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
                self._ep_fast_S[t],
                self._ep_rewards[t],
                self._ep_dones[t],
                mc_returns[t],
            )

        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_obs) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        """Jointly train Encoder, Latent Dynamics, Gated Basis, and Value via JEPA + VICReg + Value."""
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

            # Encode current & next observations in flat Euclidean latent space
            z_cur = self.net.encode(x_t)
            z_nxt = self.net.encode(nx_t)

            with torch.no_grad():
                z_cur_ema = self.ema_net.encode(x_t)
                z_nxt_ema = self.ema_net.encode(nx_t)
                dz_target = z_nxt_ema - z_cur_ema
                v_next_ema = self.ema_net.value(z_nxt_ema)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next_ema
                val_target = 0.60 * mc_t + 0.40 * td_target

            # 1. Value loss (both current states and terminal next states)
            v_cur = self.net.value(z_cur)
            loss_val = F.smooth_l1_loss(v_cur, val_target)
            done_mask = done_t > 0.5
            if done_mask.any():
                v_term = self.net.value(z_nxt[done_mask])
                loss_val = loss_val + 0.6 * F.smooth_l1_loss(v_term, r_t[done_mask])

            # 2. JEPA Latent Dynamics loss (trains prior_dyn + gated shift basis)
            prior_dz, psi = self.net.dynamics_prior_and_psi(z_cur.detach(), tok_t)
            adapted_dz = prior_dz + torch.einsum("bk,bkd->bd", psi, S_t)
            loss_dyn = 0.5 * F.mse_loss(prior_dz, dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)

            # Strong predictability alignment pushes E_slow to filter out unpredictable hand-draw noise
            loss_enc_align = F.mse_loss(z_nxt - z_cur, adapted_dz.detach())

            # 3. Value-consistency on imagined latent next state (aligns latent dynamics directly with V_slow)
            v_imag = self.net.value(z_cur.detach() + adapted_dz)
            with torch.no_grad():
                v_real_nxt = torch.where(done_mask, r_t, v_next_ema)
            loss_val_imag = F.smooth_l1_loss(v_imag, v_real_nxt)

            # 4. Balanced VICReg anti-collapse regularizer
            loss_vic = _vicreg_loss(z_cur)

            loss = (
                1.6 * loss_val
                + 1.0 * loss_dyn
                + 0.75 * loss_enc_align
                + 0.85 * loss_val_imag
                + 0.25 * loss_vic
            )

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

        # Soft Polyak EMA update on target twin (tau = 0.08)
        with torch.no_grad():
            for tp, p in zip(self.ema_net.parameters(), self.net.parameters()):
                tp.mul_(0.92).add_(p, alpha=0.08)

    def clone(self) -> LatentCDVAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned._rep_obs.clear()
        cloned._rep_tok.clear()
        cloned._rep_next_obs.clear()
        cloned._rep_fast_S.clear()
        cloned._rep_reward.clear()
        cloned._rep_done.clear()
        cloned._rep_mc_ret.clear()
        cloned.reset_fast_state()
        return cloned
