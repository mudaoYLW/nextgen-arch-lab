"""Universal Latent-CDV: 100% Domain-Agnostic Causal Fast-Weight Dynamics x Invariant Value.

Works on ANY discrete-action MDP / decision environment without knowing:
- What any observation dimension represents (opaque vector x_t -> x_{t+1}),
- Any environment-provided `deltas` vector (strictly ignored!),
- Any domain-specific action semantics (no cards, no hand slots, no END_TURN!).

Core 4-line architectural primitive:
  1. Euclidean JEPA encoder:          z_t = E_slow(x_t) in R^{D_z}
  2. Multiplicative shift basis:      psi(z_t, e_a) = [e_a, 0.5 * tanh(W_z z_t) * tanh(W_e e_a)]
  3. Fast-weight latent transition:   z'_a = z_t + f_slow(z_t, e_a) + psi(z_t, e_a)^T S_t
  4. Frozen invariant state value:    Q(x_t, a) = V_slow(z'_a)

At test time, slow weights remain 100% frozen (exact 0.0pp forgetting), while S_t and P_t
adapt on every transition via Anisotropic Joseph-Form SPD-RLS on the latent surprise residual
r_t = clip((E_slow(x_{t+1}) - E_slow(x_t)) - dz_pred, -1.5, 1.5).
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
from ruleshift.models.latent_cdv import LatentCDVNetwork, _vicreg_loss


def default_onehot_action_encoder(num_actions: int) -> Callable[[np.ndarray, int], np.ndarray]:
    """Generic one-hot action encoder requiring zero domain assumptions."""
    eye = np.eye(num_actions, dtype=np.float32)

    def _encode(obs: np.ndarray, action: int) -> np.ndarray:
        del obs
        return eye[action]

    return _encode


class UniversalLatentCDVAgent(BaseAgent):
    """Pure 1-step (zero-search, zero-turn-logic) Universal Latent-CDV architecture."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        action_dim: int | None = None,
        action_encoder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        latent_dim: int = 24,
        hidden_dim: int = 76,
        nl_basis_dim: int = 24,
        rls_lambda: float = 0.65,
        rls_nl_mult: float = 4.0,
        rls_gamma: float = 0.996,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.98,
        replay_capacity: int = 8000,
        seed: int = 0,
        name: str = "A3_universal_latent_cdv",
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

        self.net = LatentCDVNetwork(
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
        self.basis_dim = self.net.basis_dim
        self.rls_lambda = float(rls_lambda)
        self.rls_nl_lambda = float(rls_lambda) * float(rls_nl_mult)
        self.rls_gamma = float(rls_gamma)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Anisotropic Joseph-Form SPD-RLS fast weights
        self._eye_k: np.ndarray = np.eye(self.basis_dim, dtype=np.float32)
        prior_diag = np.concatenate([
            np.full(self.action_dim, 1.0 / self.rls_lambda, dtype=np.float32),
            np.full(nl_basis_dim, 1.0 / self.rls_nl_lambda, dtype=np.float32),
        ])
        self._prior_P0: np.ndarray = np.diag(prior_diag)
        self.fast_S: np.ndarray = np.zeros((self.basis_dim, latent_dim), dtype=np.float32)
        self.fast_P: np.ndarray = self._prior_P0.copy()
        self._fast_steps: int = 0

        # Episode & replay buffers (strictly opaque obs, tok, next_obs, reward, done)
        self._ep_obs: list[np.ndarray] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_next_obs: list[np.ndarray] = []
        self._ep_fast_S: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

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
    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal_actions = [int(a) for a in np.flatnonzero(legal_mask)]
        if len(legal_actions) == 1:
            return legal_actions[0]

        if self.training_mode and not deterministic:
            eps_floor = max(0.04, 0.28 * (1.0 - self._train_episodes / 240.0))
            if self._train_episodes < 16 or self.rng.random() < eps_floor:
                return legal_actions[int(self.rng.integers(0, len(legal_actions)))]

        x_t = torch.from_numpy(obs).unsqueeze(0)
        z0 = self.net.encode(x_t)  # (1, D_z)
        n_act = len(legal_actions)
        z0_rep = z0.expand(n_act, -1)

        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)

        # Pure 1-step batched latent imagination: z'_a = z_0 + f_slow(z_0, e_a) + psi(z_0, e_a) @ S_t
        prior_dz, psi_t = self.net.dynamics_prior_and_psi(z0_rep, tok_t)
        psi_np = psi_t.numpy()
        z1 = z0_rep + prior_dz + torch.from_numpy(psi_np @ self.fast_S)
        scores = self.net.value(z1).numpy().astype(np.float32)

        if not deterministic:
            p_psi = psi_np @ self.fast_P
            sigmas = np.sqrt(np.maximum(0.0, np.sum(psi_np * p_psi, axis=-1)))
            exp_scale = self.explore_bonus / (1.0 + 0.015 * self._fast_steps)
            scores = scores + exp_scale * np.minimum(sigmas, 2.5)

        if deterministic:
            return legal_actions[int(np.argmax(scores))]

        if self.training_mode:
            frac = min(1.0, self._train_episodes / 300.0)
            temp = 0.35 * (1.0 - frac) + 0.10 * frac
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
        s_snapshot = self.fast_S.copy() if self.training_mode else None

        with torch.no_grad():
            x_pair = torch.from_numpy(np.stack([obs, next_obs], axis=0))
            z_pair = self.net.encode(x_pair)
            z_cur = z_pair[0:1]
            z_nxt = z_pair[1:2]
            actual_dz = (z_nxt - z_cur).squeeze(0).numpy()

            prior_dz_t, psi_t = self.net.dynamics_prior_and_psi(z_cur, torch.from_numpy(tok).unsqueeze(0))
            prior_dz = prior_dz_t.squeeze(0).numpy()
            psi = psi_t.squeeze(0).numpy()

        pred_dz = prior_dz + (psi @ self.fast_S)
        surprise_err = np.clip(actual_dz - pred_dz, -1.5, 1.5)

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
                val_target = 0.60 * mc_t + 0.40 * td_target

            v_cur = self.net.value(z_cur)
            loss_val = F.smooth_l1_loss(v_cur, val_target)
            done_mask = done_t > 0.5
            if done_mask.any():
                v_term = self.net.value(z_nxt[done_mask])
                loss_val = loss_val + 0.75 * F.smooth_l1_loss(v_term, r_t[done_mask])

            prior_dz, psi = self.net.dynamics_prior_and_psi(z_cur.detach(), tok_t)
            adapted_dz = prior_dz + torch.einsum("bk,bkd->bd", psi, S_t)
            loss_dyn = 0.5 * F.mse_loss(prior_dz, dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)
            loss_enc_align = F.mse_loss(z_nxt - z_cur, adapted_dz.detach())

            v_imag = self.net.value(z_cur.detach() + adapted_dz)
            with torch.no_grad():
                v_real_nxt = torch.where(done_mask, r_t, v_next_ema)
            loss_val_imag = F.smooth_l1_loss(v_imag, v_real_nxt)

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

        with torch.no_grad():
            for tp, p in zip(self.ema_net.parameters(), self.net.parameters()):
                tp.mul_(0.92).add_(p, alpha=0.08)

    def clone(self) -> UniversalLatentCDVAgent:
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
