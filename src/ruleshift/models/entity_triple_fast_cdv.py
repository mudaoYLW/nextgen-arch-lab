"""A6: Pluggable Entity-Transformer + TripleFastCDVBlock — Entity-Level 1-Shot Rule Induction.

Upgrades A5.1's flat MLP trunk into a genuinely scalable, plug-and-play modern Transformer primitive:

1. **Frontier Entity-Transformer Encoder (`GatedEntityBlock`)**:
   - Pre-RMSNorm + **QK-Norm** (prevents softmax entropy collapse) + **G1 Output Gated Attention**
     (`sigmoid(W_g h)` after SDPA, eliminates attention sinks) + **SwiGLU** FFN.
   - Processes variable-length entity token sets `(ent_content, ent_pos, ent_mask)` alongside a global
     context token (`self / RUNCTX`), producing contextualized entities `E_ctx` and pooled `h_state`.

2. **Action-to-Entity Position-Invariant Cross-Attention**:
   - Rebound action `e_tilde = e_a @ E_fast` queries contextualized entities `E_ctx` (position-aware keys)
     to attend to the exact target entity (e.g. destination grid cell, played card, targeted enemy/relic)
     and reads out a **100% position-invariant entity identity vector** `c_a = sum_i alpha_{a,i} * v_id(u_i)`!
   - Consequence: dying ONCE moving UP onto `Tile-B` (or taking Thorns ONCE from an enemy power)
     updates fast weights on `c_a = v_id(Tile-B)` and **instantly generalizes zero-shot to ALL directions
     (`DOWN / LEFT / RIGHT`) and ALL board positions!**

3. **Pluggable `TripleFastCDVBlock` (`nn.Module`)**:
   - Self-contained PyTorch module usable at 24K scale (`ruleshift-lab`) OR 1M+ scale (`spire-rl-lab` Lv.7).
   - Houses Prequential Bayesian Model Selection (`H_id` vs `H_rebind`), Anti-Blindness Dual JEPA-`dx`,
     Entity-Aware Anisotropic SPD-RLS (`[e_tilde, c_a, psi_h]` -> `[dz, r, done]`), 1-Shot Surprise KV
     Attention keyed on `[c_a, h_dyn]`, and Domain-Agnostic 2-Step Batched Latent Imagination!
"""

from __future__ import annotations

import copy
import math
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.cards import NUM_CARD_TYPES
from ruleshift.env import GLOBAL_OBS_DIM, NUM_ACTIONS, OBS_DIM
from ruleshift.models.gated_triple_fast_cdv import _SPDLinearRLS, _SurpriseKVMemory
from ruleshift.models.latent_cdv import _vicreg_loss
from ruleshift.models.universal_latent_cdv import default_onehot_action_encoder

# Standard 8-neighbor spatial offsets matching RuleShiftGridEnv._get_obs dims [16..55]
_GRID_NEIGHBOR_POS = np.array(
    [
        [0.0, 0.0, 1.0],   # Token 0: Self / Global anchor
        [-1.0, 0.0, 0.0],  # N (UP)
        [1.0, 0.0, 0.0],   # S (DOWN)
        [0.0, -1.0, 0.0],  # W (LEFT)
        [0.0, 1.0, 0.0],   # E (RIGHT)
        [-1.0, 1.0, 0.0],  # NE
        [-1.0, -1.0, 0.0], # NW
        [1.0, 1.0, 0.0],   # SE
        [1.0, -1.0, 0.0],  # SW
    ],
    dtype=np.float32,
)


def grid_obs_to_entities(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse opaque 56-dim Grid obs into `(global_feat[16], ent_content[9, 6], ent_pos[9, 3])`.

    Zero WorldLaw leakage: purely rearranges the 8 neighborhood tile one-hots in `obs[16..55]`
    into shared-weight entity tokens so all directions share identical tile-identity weights.
    """
    global_feat = obs[:16].astype(np.float32)
    ent_content = np.zeros((9, 6), dtype=np.float32)
    ent_content[0, 5] = 1.0  # Self/Wait entity identity bit
    for i in range(8):
        ent_content[i + 1, :5] = obs[16 + i * 5 : 16 + (i + 1) * 5]
    return global_feat, ent_content, _GRID_NEIGHBOR_POS


_CARD_SLOT_POS = np.array(
    [
        [0.0, 0.0, 1.0],  # Token 0: Global / End-Turn anchor
        [-1.0, 0.0, 0.0], # Hand slot 0
        [-0.33, 0.0, 0.0],# Hand slot 1
        [0.33, 0.0, 0.0], # Hand slot 2
        [1.0, 0.0, 0.0],  # Hand slot 3
    ],
    dtype=np.float32,
)


def card_obs_to_entities(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse opaque 56-dim Card obs into `(global_feat[16], ent_content[5, 11], ent_pos[5, 3])`."""
    global_feat = obs[:GLOBAL_OBS_DIM].astype(np.float32)
    ent_content = np.zeros((5, NUM_CARD_TYPES + 1), dtype=np.float32)
    ent_content[0, NUM_CARD_TYPES] = 1.0  # End-Turn / self entity bit
    for i in range(4):
        s = GLOBAL_OBS_DIM + i * NUM_CARD_TYPES
        ent_content[i + 1, :NUM_CARD_TYPES] = obs[s : s + NUM_CARD_TYPES]
    return global_feat, ent_content, _CARD_SLOT_POS


def seq_obs_to_entities(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse opaque 56-dim RuleShift-Seq obs into `(global_feat[16], ent_content[5, 12], ent_pos[5, 3])`.

    Zero WorldLaw leakage: puts cursor indicator & relative offset in `ent_pos`, and shared
    register symbol + target symbol + match bit in position-invariant `ent_content`.
    """
    global_feat = obs[:16].astype(np.float32)
    cursor = int(np.argmax(obs[:4]))
    ent_content = np.zeros((5, 12), dtype=np.float32)
    ent_pos = np.zeros((5, 3), dtype=np.float32)

    # Token 0: Self / Global anchor
    ent_content[0, 11] = 1.0
    ent_pos[0] = (0.0, 0.0, 1.0)

    # Tokens 1..4: Tape registers 0..3 with shared symbol-identity content weights
    for i in range(4):
        ent_content[i + 1, 0:5] = obs[16 + i * 5 : 16 + (i + 1) * 5]
        ent_content[i + 1, 5:10] = obs[36 + i * 5 : 36 + (i + 1) * 5]
        ent_content[i + 1, 10] = 1.0 - obs[12 + i]  # exact match flag
        rel = ((i - cursor + 2) % 4) - 2  # signed cyclic offset relative to cursor in {-2,-1,0,+1}
        ent_pos[i + 1] = (i / 3.0, rel / 2.0, 1.0 if i == cursor else 0.0)
    return global_feat, ent_content, ent_pos


class GatedEntityBlock(nn.Module):
    """Modern Pre-RMSNorm + QK-Norm + G1 Output Gated Attention + SwiGLU Transformer Block."""

    def __init__(self, dim: int, num_heads: int = 2, ffn_mult: int = 2) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        # G1 Query-conditioned output gate (eliminates attention sinks, FlashAttention-compatible)
        self.attn_gate = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.RMSNorm(dim)
        hidden = dim * ffn_mult
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.v = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: `(B, N, D)`, pad_mask: optional `(B, N)` where True = ignore/pad."""
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, Dh)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, N, Dh)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if pad_mask is not None:
            attn_mask = ~pad_mask[:, None, None, :]  # True = keep in PyTorch SDPA

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, N, D)
        # G1 sigmoid output gate
        y = y * torch.sigmoid(self.attn_gate(h))
        x = x + self.out_proj(y)

        h2 = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.v(h2))
        return x


class TripleFastCDVBlock(nn.Module):
    """Pluggable Entity-Transformer + Position-Invariant Cross-Attention + Triple-Fast CDV Core.

    Reusable across ANY scale:
      - `ruleshift-lab` (~23.8K params, d_model=24, 1 block)
      - `spire-rl-lab` Lv.7 (~0.9M params, d_model=128, 3 blocks, variable entity/option sets)
    """

    def __init__(
        self,
        global_dim: int,
        content_in_dim: int,
        pos_dim: int,
        action_dim: int,
        obs_aux_dim: int,
        *,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 1,
        ffn_mult: int = 2,
        content_dim: int = 12,
        conj_dim: int = 12,
        latent_dim: int = 20,
        dyn_hidden: int = 44,
        nl_basis_dim: int = 12,
        lat_hidden: int = 38,
        lat_nl_dim: int = 12,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.content_in_dim = content_in_dim
        self.pos_dim = pos_dim
        self.action_dim = action_dim
        self.obs_aux_dim = obs_aux_dim
        self.d_model = d_model
        self.content_dim = content_dim
        self.conj_dim = conj_dim
        self.latent_dim = latent_dim
        self.dyn_hidden = dyn_hidden
        self.nl_basis_dim = nl_basis_dim
        self.lat_nl_dim = lat_nl_dim
        # Joint fast-predicted target: [delta_z (D_z), immediate_reward (1), done_prob (1)]
        self.out_dim = latent_dim + 2
        # Step-1 fast basis blocks: [e_tilde (A), c_a (D_c) [+ conj_ae (D_conj)], nonlinear h_dyn (D_nl)]
        self.entity_fast_dim = content_dim + conj_dim
        self.step1_basis_dim = action_dim + self.entity_fast_dim + nl_basis_dim
        # Episodic surprise KV key: normalized [c_a, (conj_ae), h_dyn]
        self.key_dim = content_dim + conj_dim + dyn_hidden

        # 1. Shared Entity Token Embeddings + Global Context Embedding
        self.global_embed = nn.Sequential(
            nn.Linear(global_dim, d_model),
            nn.RMSNorm(d_model),
            nn.SiLU(),
        )
        # Position-INVARIANT entity identity embedding (shared across ALL positions/directions/slots!)
        self.content_val = nn.Linear(content_in_dim, content_dim, bias=False)
        self.ent_in_proj = nn.Linear(content_in_dim + pos_dim, d_model)

        self.blocks = nn.ModuleList(
            [GatedEntityBlock(d_model, num_heads=num_heads, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)

        # Compact Euclidean JEPA state latent z = E_slow(entities)
        self.z_proj = nn.Linear(d_model + global_dim, latent_dim)

        # 2. Action-to-Entity QK-Norm Cross-Attention (selects target entity via position, reads invariant c_a!)
        self.cross_q = nn.Linear(d_model + action_dim, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_q_norm = nn.RMSNorm(d_model)
        self.cross_k_norm = nn.RMSNorm(d_model)
        self.cross_scale = 1.0 / math.sqrt(d_model)

        # Position-invariant conjunctive (Action x Entity) bilinear basis for non-additive symbolic rules
        # (e.g., OP0 on sym=1 -> crash vs OP4 on sym=1 -> safe; F_5 affine (2s+3)%5 vs (3s+1)%5!)
        if conj_dim > 0:
            self.conj_c = nn.Linear(content_dim, conj_dim, bias=False)
            self.conj_a = nn.Linear(action_dim, conj_dim, bias=False)
        else:
            self.conj_c = None
            self.conj_a = None

        # 3. Asymmetric Step-1 Dynamics + Reward + Termination + Anti-Blindness dx_aux
        self.dyn_trunk = nn.Sequential(
            nn.Linear(d_model + global_dim + action_dim + content_dim, dyn_hidden),
            nn.RMSNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, dyn_hidden),
            nn.RMSNorm(dyn_hidden),
            nn.SiLU(),
        )
        self.dz_head = nn.Linear(dyn_hidden, latent_dim)
        self.rew_head = nn.Linear(dyn_hidden, 1)
        self.done_head = nn.Linear(dyn_hidden, 1)
        self.dx_aux_head = nn.Linear(dyn_hidden, obs_aux_dim)
        self.basis_h = nn.Linear(dyn_hidden, nl_basis_dim)

        # 4. Domain-Agnostic Step-2 Latent Continuation Head
        self.lat_trunk = nn.Sequential(
            nn.Linear(latent_dim + action_dim, lat_hidden),
            nn.RMSNorm(lat_hidden),
            nn.SiLU(),
        )
        self.lat_dz_head = nn.Linear(lat_hidden, latent_dim)
        self.lat_rew_head = nn.Linear(lat_hidden, 1)
        self.lat_done_head = nn.Linear(lat_hidden, 1)
        self.lat_basis_h = nn.Linear(lat_hidden, lat_nl_dim)

        # 5. Invariant Latent Value Head V_slow(z) -> scalar
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, dyn_hidden),
            nn.RMSNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, dyn_hidden),
            nn.RMSNorm(dyn_hidden),
            nn.SiLU(),
            nn.Linear(dyn_hidden, 1),
        )

    def encode_entities(
        self,
        global_feat: torch.Tensor,
        ent_content: torch.Tensor,
        ent_pos: torch.Tensor,
        ent_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode variable-length entity set -> `(z, h_state, E_ctx, V_id)`."""
        g_tok = self.global_embed(global_feat)  # (B, D)
        e_in = self.ent_in_proj(torch.cat([ent_content, ent_pos], dim=-1))  # (B, N, D)
        e_in = e_in.clone()
        e_in[:, 0, :] = e_in[:, 0, :] + g_tok

        x = e_in
        for blk in self.blocks:
            x = blk(x, pad_mask=ent_pad_mask)
        E_ctx = self.final_norm(x)  # (B, N, D)

        if ent_pad_mask is not None:
            valid = (~ent_pad_mask).float().unsqueeze(-1)
            h_pool = (E_ctx * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        else:
            h_pool = E_ctx.mean(dim=1)
        h_state = 0.5 * E_ctx[:, 0, :] + 0.5 * h_pool

        z = self.z_proj(torch.cat([h_state, global_feat], dim=-1))

        # 100% POSITION-INVARIANT entity identity values (NEVER sees ent_pos!)
        V_id = F.normalize(torch.tanh(self.content_val(ent_content)), p=2, dim=-1, eps=1e-6)
        return z, h_state, E_ctx, V_id

    def step1_prior(
        self,
        global_feat: torch.Tensor,
        h_state: torch.Tensor,
        E_ctx: torch.Tensor,
        V_id: torch.Tensor,
        e_tilde: torch.Tensor,
        ent_pad_mask: torch.Tensor | None = None,
        *,
        return_dx: bool = False,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Evaluate Step-1 transition prior for batched `(state, e_tilde)` pairs."""
        q = self.cross_q_norm(self.cross_q(torch.cat([h_state, e_tilde], dim=-1)))
        k = self.cross_k_norm(self.cross_k(E_ctx))
        logits = torch.einsum("bd,bnd->bn", q, k) * (self.cross_scale * 2.5)
        if ent_pad_mask is not None:
            logits = logits.masked_fill(ent_pad_mask, -1e9)
        alpha = F.softmax(logits, dim=-1)
        c_a = torch.einsum("bn,bnc->bc", alpha, V_id)

        dyn_in = torch.cat([h_state, global_feat, e_tilde, c_a], dim=-1)
        h = self.dyn_trunk(dyn_in)
        prior_dz = self.dz_head(h)
        prior_rew = self.rew_head(h).squeeze(-1)
        done_logit = self.done_head(h).squeeze(-1)

        nl_psi = torch.tanh(self.basis_h(h))
        c_norm = F.normalize(c_a, p=2, dim=-1, eps=1e-6)
        h_norm = F.normalize(h, p=2, dim=-1, eps=1e-6)
        if self.conj_c is not None and self.conj_a is not None:
            conj_ae = torch.tanh(self.conj_c(c_a)) * torch.tanh(self.conj_a(e_tilde))
            psi = torch.cat([e_tilde, c_a, 0.85 * conj_ae, 0.55 * nl_psi], dim=-1)
            conj_norm = F.normalize(conj_ae, p=2, dim=-1, eps=1e-6)
            key_h = F.normalize(torch.cat([0.75 * c_norm, 0.55 * conj_norm, 0.30 * h_norm], dim=-1), p=2, dim=-1)
        else:
            psi = torch.cat([e_tilde, c_a, 0.55 * nl_psi], dim=-1)
            key_h = F.normalize(torch.cat([0.85 * c_norm, 0.35 * h_norm], dim=-1), p=2, dim=-1)

        out: list[torch.Tensor] = [prior_dz, prior_rew, done_logit, psi, key_h]
        if return_dx:
            out.append(self.dx_aux_head(h))
        if return_attn:
            out.append(alpha)
        return tuple(out)

    def step2_latent_prior(
        self,
        z: torch.Tensor,
        e_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.lat_trunk(torch.cat([z, e_tilde], dim=-1))
        prior_dz = self.lat_dz_head(h)
        prior_rew = self.lat_rew_head(h).squeeze(-1)
        done_logit = self.lat_done_head(h).squeeze(-1)
        nl_psi = torch.tanh(self.lat_basis_h(h))
        psi = torch.cat([e_tilde, 0.55 * nl_psi], dim=-1)
        return prior_dz, prior_rew, done_logit, psi

    def value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_head(z).squeeze(-1)


class _EntityAwareSPDLinearRLS:
    """Three-tier Anisotropic Joseph-Form SPD-RLS: [global action | entity ID (fast!) | nonlinear context]."""

    __slots__ = ("basis_dim", "out_dim", "rls_gamma", "clip_err", "clip_w", "_eye_k", "_prior_P0", "S", "P")

    def __init__(
        self,
        action_dim: int,
        entity_dim: int,
        nl_dim: int,
        out_dim: int,
        *,
        lambda_action: float = 0.85,
        lambda_entity: float = 0.45,
        lambda_nl: float = 2.0,
        rls_gamma: float = 0.996,
        clip_err: float = 1.8,
        clip_w: float = 2.5,
    ) -> None:
        self.basis_dim = action_dim + entity_dim + nl_dim
        self.out_dim = out_dim
        self.rls_gamma = float(rls_gamma)
        self.clip_err = float(clip_err)
        self.clip_w = float(clip_w)

        self._eye_k = np.eye(self.basis_dim, dtype=np.float32)
        prior_diag = np.concatenate([
            np.full(action_dim, 1.0 / float(lambda_action), dtype=np.float32),
            np.full(entity_dim, 1.0 / float(lambda_entity), dtype=np.float32),
            np.full(nl_dim, 1.0 / float(lambda_nl), dtype=np.float32),
        ])
        self._prior_P0 = np.diag(prior_diag)
        self.S = np.zeros((self.basis_dim, out_dim), dtype=np.float32)
        self.P = self._prior_P0.copy()

    def reset(self) -> None:
        self.S.fill(0.0)
        self.P = self._prior_P0.copy()

    def predict(self, psi: np.ndarray) -> np.ndarray:
        return psi @ self.S

    def uncertainty(self, psi: np.ndarray) -> np.ndarray:
        p_psi = psi @ self.P
        return np.sqrt(np.maximum(0.0, np.sum(psi * p_psi, axis=-1)))

    def update(self, psi: np.ndarray, residual: np.ndarray) -> None:
        err = np.clip(residual, -self.clip_err, self.clip_err)
        p_psi = self.P @ psi
        denom = 1.0 + float(np.dot(psi, p_psi))
        gain = p_psi / max(denom, 1e-6)

        self.S = np.clip(self.S + np.outer(gain, err), -self.clip_w, self.clip_w)
        I_minus = self._eye_k - np.outer(gain, psi)
        P_post = (I_minus @ self.P @ I_minus.T) + np.outer(gain, gain)
        leak = 1.0 - self.rls_gamma
        self.P = (1.0 - leak) * P_post + leak * self._prior_P0
        self.P = 0.5 * (self.P + self.P.T)


class EntityTripleFastCDVAgent(BaseAgent):
    """A6: Entity-Transformer + Position-Invariant Cross-Attention + Pluggable TripleFastCDVBlock."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        action_dim: int | None = None,
        action_encoder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        entity_parser: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]] = grid_obs_to_entities,
        global_dim: int = 16,
        content_in_dim: int = 6,
        pos_dim: int = 3,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 1,
        content_dim: int = 12,
        conj_dim: int = 12,
        latent_dim: int = 20,
        dyn_hidden: int = 44,
        nl_basis_dim: int = 12,
        lat_hidden: int = 38,
        lat_nl_dim: int = 12,
        # Bayesian Input Rebinding & Model-Selection Gate
        enable_rebind: bool = True,
        enable_bma_gate: bool = True,
        rebind_temp: float = 0.08,
        rebind_prior_p0: float = 0.90,
        rebind_decay: float = 0.96,
        bma_prior_logit: float = -2.0,
        bma_temp: float = 0.06,
        bma_decay: float = 0.96,
        # Entity-Aware Triple-Fast Output Memory
        lambda_action: float = 0.85,
        lambda_entity: float = 0.45,
        lambda_nl: float = 2.0,
        rls_gamma: float = 0.996,
        enable_kv_memory: bool = True,
        kv_capacity: int = 48,
        # 2-Step Latent Imagination & Expectile Optimal Value
        enable_two_step: bool = True,
        step2_blend: float = 0.50,
        expectile_tau: float = 0.65,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.96,
        replay_capacity: int = 10000,
        seed: int = 0,
        name: str = "A6_entity_triple_fast",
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
        self.entity_parser = entity_parser

        self.net = TripleFastCDVBlock(
            global_dim=global_dim,
            content_in_dim=content_in_dim,
            pos_dim=pos_dim,
            action_dim=self.action_dim,
            obs_aux_dim=obs_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            content_dim=content_dim,
            conj_dim=conj_dim,
            latent_dim=latent_dim,
            dyn_hidden=dyn_hidden,
            nl_basis_dim=nl_basis_dim,
            lat_hidden=lat_hidden,
            lat_nl_dim=lat_nl_dim,
        )
        self.ema_net = copy.deepcopy(self.net)
        for p in self.ema_net.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.latent_dim = latent_dim
        self.content_dim = content_dim
        self.out_dim = self.net.out_dim

        self.enable_rebind = bool(enable_rebind)
        self.enable_bma_gate = bool(enable_bma_gate)
        self.rebind_temp = float(rebind_temp)
        p0 = float(np.clip(rebind_prior_p0, 0.5, 0.99))
        self.rebind_prior_bias = float(np.log((p0 / (1.0 - p0)) * max(1, self.action_dim - 1)))
        self.rebind_decay = float(rebind_decay)
        self.bma_prior_logit = float(bma_prior_logit)
        self.bma_temp = float(bma_temp)
        self.bma_decay = float(bma_decay)

        self.enable_kv_memory = bool(enable_kv_memory)
        self.enable_two_step = bool(enable_two_step)
        self.step2_blend = float(step2_blend)
        self.expectile_tau = float(expectile_tau)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Fast Memory 1: Scale-Invariant Bayesian Action Rebinding
        self._eye_a_np = np.eye(self.action_dim, dtype=np.float32)
        self._eye_a_t = torch.eye(self.action_dim, dtype=torch.float32)
        self._prior_L0 = self.rebind_prior_bias * self._eye_a_np
        self.fast_L = self._prior_L0.copy()
        self.fast_E = self._eye_a_t.clone()
        self._sync_fast_E()

        # Fast Memory 2: Entity-Aware 3-Tier SPD-RLS (H_id vs H_rebind) + Step-2 Latent RLS
        self.rls_id = _EntityAwareSPDLinearRLS(
            self.action_dim, self.net.entity_fast_dim, nl_basis_dim, self.out_dim,
            lambda_action=lambda_action, lambda_entity=lambda_entity, lambda_nl=lambda_nl, rls_gamma=rls_gamma,
        )
        self.rls_rb = _EntityAwareSPDLinearRLS(
            self.action_dim, self.net.entity_fast_dim, nl_basis_dim, self.out_dim,
            lambda_action=lambda_action, lambda_entity=lambda_entity, lambda_nl=lambda_nl, rls_gamma=rls_gamma,
        )
        self.rls_lat_id = _SPDLinearRLS(
            self.action_dim, lat_nl_dim, self.out_dim,
            rls_lambda=lambda_action, rls_nl_mult=3.0, rls_gamma=rls_gamma,
        )
        self.rls_lat_rb = _SPDLinearRLS(
            self.action_dim, lat_nl_dim, self.out_dim,
            rls_lambda=lambda_action, rls_nl_mult=3.0, rls_gamma=rls_gamma,
        )

        # Fast Memory 3: Entity-Identity-Keyed 1-Shot Surprise KV Attention
        self.kv_id = _SurpriseKVMemory(
            self.net.key_dim, self.out_dim, capacity=kv_capacity, sim_thresh=0.72, beta=14.0, ridge=0.06
        )
        self.kv_rb = _SurpriseKVMemory(
            self.net.key_dim, self.out_dim, capacity=kv_capacity, sim_thresh=0.72, beta=14.0, ridge=0.06
        )

        self.bma_logit: float = self.bma_prior_logit
        self._fast_steps: int = 0

        # Episode & replay buffers
        self._ep_obs: list[np.ndarray] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_next_obs: list[np.ndarray] = []
        self._ep_fast_S: list[np.ndarray] = []
        self._ep_lat_S: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        self._rep_obs: list[np.ndarray] = []
        self._rep_tok: list[np.ndarray] = []
        self._rep_next_obs: list[np.ndarray] = []
        self._rep_fast_S: list[np.ndarray] = []
        self._rep_lat_S: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    @property
    def rebind_weight(self) -> float:
        if not self.enable_rebind or self.training_mode:
            return 0.0
        if not self.enable_bma_gate:
            return 1.0
        return float(1.0 / (1.0 + np.exp(-np.clip(self.bma_logit, -15.0, 15.0))))

    def reset_fast_state(self) -> None:
        self.fast_L = self._prior_L0.copy()
        self._sync_fast_E()
        self.rls_id.reset()
        self.rls_rb.reset()
        self.rls_lat_id.reset()
        self.rls_lat_rb.reset()
        self.kv_id.reset()
        self.kv_rb.reset()
        self.bma_logit = self.bma_prior_logit
        self._fast_steps = 0

        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_S.clear()
        self._ep_lat_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _sync_fast_E(self) -> None:
        if not self.enable_rebind:
            self.fast_E = self._eye_a_t.clone()
            return
        shifted = self.fast_L - self.fast_L.max(axis=-1, keepdims=True)
        exps = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-8)
        self.fast_E = torch.from_numpy(probs.astype(np.float32))

    def _parse_single(self, obs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g, c, p = self.entity_parser(obs)
        return (
            torch.from_numpy(g).unsqueeze(0),
            torch.from_numpy(c).unsqueeze(0),
            torch.from_numpy(p).unsqueeze(0),
        )

    def _parse_batch(self, obs_list: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gs, cs, ps = [], [], []
        for o in obs_list:
            g, c, p = self.entity_parser(o)
            gs.append(g)
            cs.append(c)
            ps.append(p)
        return (
            torch.from_numpy(np.asarray(gs, dtype=np.float32)),
            torch.from_numpy(np.asarray(cs, dtype=np.float32)),
            torch.from_numpy(np.asarray(ps, dtype=np.float32)),
        )

    def _predict_step1_branch(
        self,
        g_rep: torch.Tensor,
        h_rep: torch.Tensor,
        E_rep: torch.Tensor,
        V_rep: torch.Tensor,
        e_t: torch.Tensor,
        rls: _EntityAwareSPDLinearRLS,
        kv: _SurpriseKVMemory,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_dz, p_r, d_logit, psi_t, key_t = self.net.step1_prior(g_rep, h_rep, E_rep, V_rep, e_t)
        p_done = torch.sigmoid(d_logit).numpy().astype(np.float32)
        psi_np = psi_t.numpy()
        fast_out = rls.predict(psi_np)
        if self.enable_kv_memory and (not self.training_mode):
            fast_out = fast_out + kv.query(key_t.numpy())

        pred_dz = p_dz.numpy().astype(np.float32) + fast_out[:, : self.latent_dim]
        pred_r = p_r.numpy().astype(np.float32) + fast_out[:, self.latent_dim]
        pred_d = np.clip(p_done + fast_out[:, self.latent_dim + 1], 0.0, 1.0)
        sigmas = rls.uncertainty(psi_np)
        return pred_dz, pred_r, pred_d, sigmas

    def _predict_step2_branch(
        self,
        z1_grid: torch.Tensor,
        e2_grid: torch.Tensor,
        rls_lat: _SPDLinearRLS,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_dz, p_r, d_logit, psi_t = self.net.step2_latent_prior(z1_grid, e2_grid)
        p_done = torch.sigmoid(d_logit).numpy().astype(np.float32)
        fast_out = rls_lat.predict(psi_t.numpy())
        pred_dz = p_dz.numpy().astype(np.float32) + fast_out[:, : self.latent_dim]
        pred_r = p_r.numpy().astype(np.float32) + fast_out[:, self.latent_dim]
        pred_d = np.clip(p_done + fast_out[:, self.latent_dim + 1], 0.0, 1.0)
        return pred_dz, pred_r, pred_d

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
        g_t, c_t, p_t = self._parse_single(obs)
        z0, h_st, E_ctx, V_id = self.net.encode_entities(g_t, c_t, p_t)
        z0_np = z0.squeeze(0).numpy().astype(np.float32)

        g_rep = g_t.expand(n_act, -1)
        h_rep = h_st.expand(n_act, -1)
        E_rep = E_ctx.expand(n_act, -1, -1)
        V_rep = V_id.expand(n_act, -1, -1)

        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)
        w_rb = self.rebind_weight

        if w_rb <= 0.14:
            dz1, r1, d1, sigmas = self._predict_step1_branch(g_rep, h_rep, E_rep, V_rep, tok_t, self.rls_id, self.kv_id)
        elif w_rb >= 0.86:
            e_rb = tok_t @ self.fast_E
            dz1, r1, d1, sigmas = self._predict_step1_branch(g_rep, h_rep, E_rep, V_rep, e_rb, self.rls_rb, self.kv_rb)
        else:
            dz1_i, r1_i, d1_i, sig_i = self._predict_step1_branch(g_rep, h_rep, E_rep, V_rep, tok_t, self.rls_id, self.kv_id)
            e_rb = tok_t @ self.fast_E
            dz1_r, r1_r, d1_r, sig_r = self._predict_step1_branch(g_rep, h_rep, E_rep, V_rep, e_rb, self.rls_rb, self.kv_rb)
            dz1 = (1.0 - w_rb) * dz1_i + w_rb * dz1_r
            r1 = (1.0 - w_rb) * r1_i + w_rb * r1_r
            d1 = np.clip((1.0 - w_rb) * d1_i + w_rb * d1_r, 0.0, 1.0)
            sigmas = (1.0 - w_rb) * sig_i + w_rb * sig_r

        z1_np = z0_np[None, :] + dz1
        z1_t = torch.from_numpy(z1_np)
        v1 = self.net.value(z1_t).numpy().astype(np.float32)

        if self.enable_two_step and (not self.training_mode or self._train_episodes >= 30):
            z1_grid = z1_t.repeat_interleave(n_act, dim=0)
            tok2_grid = tok_t.repeat(n_act, 1)
            if w_rb >= 0.50:
                dz2, r2, d2 = self._predict_step2_branch(z1_grid, tok2_grid @ self.fast_E, self.rls_lat_rb)
            else:
                dz2, r2, d2 = self._predict_step2_branch(z1_grid, tok2_grid, self.rls_lat_id)
            z2_t = z1_grid + torch.from_numpy(dz2)
            v2_flat = self.net.value(z2_t).numpy().astype(np.float32)
            q2_flat = r2 + self.gamma * (1.0 - d2) * v2_flat
            q2_max = q2_flat.reshape(n_act, n_act).max(axis=1)
            v_eff = (1.0 - self.step2_blend) * v1 + self.step2_blend * q2_max
        else:
            v_eff = v1

        scores = r1 + self.gamma * (1.0 - d1) * v_eff

        if not deterministic:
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
        s_snapshot = self.rls_id.S.copy() if self.training_mode else None
        lat_s_snapshot = self.rls_lat_id.S.copy() if self.training_mode else None

        with torch.no_grad():
            g_pair, c_pair, p_pair = self._parse_batch([obs, next_obs])
            z_pair, h_pair, E_pair, V_pair = self.net.encode_entities(g_pair, c_pair, p_pair)
            z_cur, z_nxt = z_pair[0:1], z_pair[1:2]
            g_cur, h_cur, E_cur, V_cur = g_pair[0:1], h_pair[0:1], E_pair[0:1], V_pair[0:1]

            actual_dz_t = z_nxt - z_cur
            actual_dz = actual_dz_t.squeeze(0).numpy().astype(np.float32)
            actual_r = float(reward)
            actual_d = 1.0 if done else 0.0
            actual_y = np.concatenate([actual_dz, np.array([actual_r, actual_d], dtype=np.float32)])
            tok_t = torch.from_numpy(tok).unsqueeze(0)

            if self.enable_rebind and (not self.training_mode):
                # Fuse [H_id, H_rb_pre, all A primitives] into ONE batched forward pass!
                e_rb_pre = tok_t @ self.fast_E
                e_batch = torch.cat([tok_t, e_rb_pre, self._eye_a_t], dim=0)
                M = 2 + self.action_dim
                b_dz, b_r, b_dl, b_psi, b_key = self.net.step1_prior(
                    g_cur.expand(M, -1),
                    h_cur.expand(M, -1),
                    E_cur.expand(M, -1, -1),
                    V_cur.expand(M, -1, -1),
                    e_batch,
                )
                b_d = torch.sigmoid(b_dl).numpy().astype(np.float32)
                b_dz_np = b_dz.numpy().astype(np.float32)
                b_r_np = b_r.numpy().astype(np.float32)
                b_psi_np = b_psi.numpy()
                b_key_np = b_key.numpy()

                prior_y_i = np.concatenate([b_dz_np[0], np.array([b_r_np[0], b_d[0]], dtype=np.float32)])
                psi_i = b_psi_np[0]
                key_i = b_key_np[0]

                prior_y_r0 = np.concatenate([b_dz_np[1], np.array([b_r_np[1], b_d[1]], dtype=np.float32)])
                psi_r0 = b_psi_np[1]
                key_r0 = b_key_np[1]

                # Prequential Bayesian Model Selection
                pred_y_i = prior_y_i + self.rls_id.predict(psi_i)
                pred_y_r = prior_y_r0 + self.rls_rb.predict(psi_r0)
                if self.enable_kv_memory:
                    pred_y_i = pred_y_i + self.kv_id.query(key_i[None, :])[0]
                    pred_y_r = pred_y_r + self.kv_rb.query(key_r0[None, :])[0]

                def _loss_y(pred: np.ndarray) -> float:
                    dz_e = float(np.mean((pred[: self.latent_dim] - actual_dz) ** 2))
                    r_e = float((pred[self.latent_dim] - actual_r) ** 2)
                    d_e = float((pred[self.latent_dim + 1] - actual_d) ** 2)
                    return dz_e + 0.20 * r_e + 0.20 * d_e

                if self.enable_bma_gate:
                    diff_full = _loss_y(pred_y_i) - _loss_y(pred_y_r)
                    diff_prior = _loss_y(prior_y_i) - _loss_y(prior_y_r0)
                    delta_logit = np.clip((0.5 * diff_full + 0.5 * diff_prior) / self.bma_temp, -2.0, 2.0)
                    self.bma_logit = float(
                        np.clip(
                            self.bma_decay * self.bma_logit
                            + (1.0 - self.bma_decay) * self.bma_prior_logit
                            + delta_logit,
                            -6.0,
                            6.0,
                        )
                    )

                # Closed-Form Bayesian Action Rebinding (Goodness-of-Fit Gated)
                p_dz_all = b_dz[2:]
                p_r_all = b_r_np[2:]
                dz_mse = ((p_dz_all - actual_dz_t) ** 2).mean(dim=-1).numpy()
                r_err2 = (p_r_all - actual_r) ** 2
                total_err = dz_mse + 0.05 * r_err2
                min_err = float(total_err.min())
                fit_conf = float(np.exp(-min_err / 0.25))
                log_ev = -fit_conf * (total_err - min_err) / self.rebind_temp

                active_w = np.clip(tok, 0.0, 1.0)
                for a_idx in np.flatnonzero(active_w > 0.1):
                    self.fast_L[a_idx] = (
                        self.rebind_decay * self.fast_L[a_idx]
                        + (1.0 - self.rebind_decay) * self._prior_L0[a_idx]
                        + active_w[a_idx] * log_ev
                    )
                    self.fast_L[a_idx] -= self.fast_L[a_idx].max()
                    np.clip(self.fast_L[a_idx], -12.0, 0.0, out=self.fast_L[a_idx])
                self._sync_fast_E()

                # Updated Branch 1 + batched Step-2 priors
                e_rb = tok_t @ self.fast_E
                p_dz_r, p_r_r, p_dl_r, psi_r_t, key_r_t = self.net.step1_prior(g_cur, h_cur, E_cur, V_cur, e_rb)
                prior_y_r = np.concatenate([
                    p_dz_r.squeeze(0).numpy(),
                    np.array([float(p_r_r.item()), float(torch.sigmoid(p_dl_r).item())], dtype=np.float32),
                ])
                psi_r = psi_r_t.squeeze(0).numpy()
                key_r = key_r_t.squeeze(0).numpy()

                l_dz, l_r, l_dl, l_psi = self.net.step2_latent_prior(
                    z_cur.expand(2, -1), torch.cat([tok_t, e_rb], dim=0)
                )
                l_d = torch.sigmoid(l_dl).numpy().astype(np.float32)
                l_dz_np = l_dz.numpy().astype(np.float32)
                l_r_np = l_r.numpy().astype(np.float32)
                l_psi_np = l_psi.numpy()
                lprior_y_i = np.concatenate([l_dz_np[0], np.array([l_r_np[0], l_d[0]], dtype=np.float32)])
                lpsi_i = l_psi_np[0]
                lprior_y_r = np.concatenate([l_dz_np[1], np.array([l_r_np[1], l_d[1]], dtype=np.float32)])
                lpsi_r = l_psi_np[1]
            else:
                p_dz_i, p_r_i, p_dl_i, psi_i_t, key_i_t = self.net.step1_prior(g_cur, h_cur, E_cur, V_cur, tok_t)
                prior_y_i = np.concatenate([
                    p_dz_i.squeeze(0).numpy(),
                    np.array([float(p_r_i.item()), float(torch.sigmoid(p_dl_i).item())], dtype=np.float32),
                ])
                psi_i = psi_i_t.squeeze(0).numpy()
                key_i = key_i_t.squeeze(0).numpy()

                lp_dz_i, lp_r_i, lp_dl_i, lpsi_i_t = self.net.step2_latent_prior(z_cur, tok_t)
                lprior_y_i = np.concatenate([
                    lp_dz_i.squeeze(0).numpy(),
                    np.array([float(lp_r_i.item()), float(torch.sigmoid(lp_dl_i).item())], dtype=np.float32),
                ])
                lpsi_i = lpsi_i_t.squeeze(0).numpy()

        self._update_output_memories(self.rls_id, self.kv_id, self.rls_lat_id, prior_y_i, psi_i, key_i, lprior_y_i, lpsi_i, actual_y)
        if self.enable_rebind and (not self.training_mode):
            self._update_output_memories(self.rls_rb, self.kv_rb, self.rls_lat_rb, prior_y_r, psi_r, key_r, lprior_y_r, lpsi_r, actual_y)

        self._fast_steps += 1

        if self.training_mode:
            assert s_snapshot is not None and lat_s_snapshot is not None
            self._ep_obs.append(obs.copy())
            self._ep_tok.append(tok)
            self._ep_next_obs.append(next_obs.copy())
            self._ep_fast_S.append(s_snapshot)
            self._ep_lat_S.append(lat_s_snapshot)
            self._ep_rewards.append(actual_r)
            self._ep_dones.append(bool(done))

    def _update_output_memories(
        self,
        rls: _EntityAwareSPDLinearRLS,
        kv: _SurpriseKVMemory,
        rls_lat: _SPDLinearRLS,
        prior_y: np.ndarray,
        psi: np.ndarray,
        key: np.ndarray,
        lprior_y: np.ndarray,
        lpsi: np.ndarray,
        actual_y: np.ndarray,
    ) -> None:
        pred_rls = prior_y + rls.predict(psi)
        err_rls = actual_y - pred_rls
        r_shock = abs(float(err_rls[self.latent_dim]))
        d_shock = abs(float(err_rls[self.latent_dim + 1]))
        shock_mag = max(r_shock, d_shock)

        if self.enable_kv_memory and (not self.training_mode) and shock_mag >= 0.45:
            # Sparse entity-level shock (e.g. unexpected lethal Tile-B or boss Thorns):
            # damp global linear action row so credit flows cleanly into attended entity ID `c_a` + KV!
            psi_ent = psi.copy()
            psi_ent[: self.action_dim] *= 0.15
            rls.update(psi_ent, err_rls)
        else:
            rls.update(psi, err_rls)

        if self.enable_kv_memory and (not self.training_mode):
            post_rls_res = actual_y - (prior_y + rls.predict(psi))
            post_shock = max(
                abs(float(post_rls_res[self.latent_dim])),
                abs(float(post_rls_res[self.latent_dim + 1])),
                float(np.sqrt(np.mean(post_rls_res[: self.latent_dim] ** 2))),
            )
            kv.observe(key, post_rls_res, shock_mag=post_shock)

        lerr = actual_y - (lprior_y + rls_lat.predict(lpsi))
        rls_lat.update(lpsi, lerr)

    def _append_replay(
        self,
        obs: np.ndarray,
        tok: np.ndarray,
        next_obs: np.ndarray,
        fast_S: np.ndarray,
        lat_S: np.ndarray,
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
            self._rep_lat_S[idx] = lat_S
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_obs.append(obs)
            self._rep_tok.append(tok)
            self._rep_next_obs.append(next_obs)
            self._rep_fast_S.append(fast_S)
            self._rep_lat_S.append(lat_S)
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
                self._ep_lat_S[t],
                self._ep_rewards[t],
                self._ep_dones[t],
                mc_returns[t],
            )

        self._ep_obs.clear()
        self._ep_tok.clear()
        self._ep_next_obs.clear()
        self._ep_fast_S.clear()
        self._ep_lat_S.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_obs) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        batch_size = 128
        n_rep = len(self._rep_obs)
        tau = self.expectile_tau

        for _ in range(5):
            idx = self.rng.integers(0, n_rep, size=min(batch_size, n_rep))
            obs_b = [self._rep_obs[int(i)] for i in idx]
            nobs_b = [self._rep_next_obs[int(i)] for i in idx]
            x_t = torch.from_numpy(np.asarray(obs_b, dtype=np.float32))
            nx_t = torch.from_numpy(np.asarray(nobs_b, dtype=np.float32))
            tok_t = torch.from_numpy(np.asarray([self._rep_tok[int(i)] for i in idx], dtype=np.float32))
            S_t = torch.from_numpy(np.asarray([self._rep_fast_S[int(i)] for i in idx], dtype=np.float32))
            Sl_t = torch.from_numpy(np.asarray([self._rep_lat_S[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            g_cur, c_cur, p_cur = self._parse_batch(obs_b)
            g_nxt, c_nxt, p_nxt = self._parse_batch(nobs_b)

            z_cur, h_cur, E_cur, V_cur = self.net.encode_entities(g_cur, c_cur, p_cur)
            z_nxt, _, _, _ = self.net.encode_entities(g_nxt, c_nxt, p_nxt)

            with torch.no_grad():
                z_cur_ema, _, _, _ = self.ema_net.encode_entities(g_cur, c_cur, p_cur)
                z_nxt_ema, _, _, _ = self.ema_net.encode_entities(g_nxt, c_nxt, p_nxt)
                dz_target = z_nxt_ema - z_cur_ema
                v_next_ema = self.ema_net.value(z_nxt_ema)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next_ema
                val_target = 0.50 * mc_t + 0.50 * td_target

            # 1. Expectile-sharpened Optimal Value Loss
            v_cur = self.net.value(z_cur)
            diff = val_target - v_cur
            exp_w = torch.where(diff > 0.0, tau, 1.0 - tau) * 2.0
            loss_val = (exp_w * F.smooth_l1_loss(v_cur, val_target, reduction="none")).mean()

            # 2. Asymmetric Entity-Cross-Attended Step-1 dynamics, reward, done, dx_aux
            prior_dz, prior_rew, done_logit, psi, _, dx_pred = self.net.step1_prior(
                g_cur, h_cur, E_cur, V_cur, tok_t, return_dx=True
            )
            fast_out = torch.einsum("bk,bkd->bd", psi, S_t)
            adapted_dz = prior_dz + fast_out[:, : self.latent_dim]
            adapted_rew = prior_rew + fast_out[:, self.latent_dim]
            adapted_done = torch.clamp(torch.sigmoid(done_logit) + fast_out[:, self.latent_dim + 1], 0.0, 1.0)

            loss_dyn = 0.5 * F.mse_loss(prior_dz, dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)
            loss_rew = 0.5 * F.smooth_l1_loss(prior_rew, r_t) + 0.5 * F.smooth_l1_loss(adapted_rew, r_t)
            loss_done = 0.65 * F.binary_cross_entropy_with_logits(done_logit, done_t) + 0.35 * F.mse_loss(
                adapted_done, done_t
            )
            loss_dx_aux = F.smooth_l1_loss(dx_pred, nx_t - x_t)

            # 3. Domain-Agnostic Step-2 Latent Continuation Head
            lp_dz, lp_rew, lp_done_logit, lpsi = self.net.step2_latent_prior(z_cur, tok_t)
            lfast = torch.einsum("bk,bkd->bd", lpsi, Sl_t)
            lad_dz = lp_dz + lfast[:, : self.latent_dim]
            lad_rew = lp_rew + lfast[:, self.latent_dim]
            loss_lat_dyn = 0.5 * F.mse_loss(lp_dz, dz_target) + 0.5 * F.mse_loss(lad_dz, dz_target)
            loss_lat_rew = 0.5 * F.smooth_l1_loss(lp_rew, r_t) + 0.5 * F.smooth_l1_loss(lad_rew, r_t)
            loss_lat_done = F.binary_cross_entropy_with_logits(lp_done_logit, done_t)

            loss_enc_align = F.mse_loss(z_nxt - z_cur, adapted_dz.detach())

            non_done = done_t < 0.5
            if non_done.any():
                v_imag1 = self.net.value(z_cur.detach()[non_done] + adapted_dz[non_done])
                v_imag2 = self.net.value(z_cur.detach()[non_done] + lad_dz[non_done])
                loss_val_imag = 0.65 * F.smooth_l1_loss(v_imag1, v_next_ema[non_done]) + 0.35 * F.smooth_l1_loss(
                    v_imag2, v_next_ema[non_done]
                )
            else:
                loss_val_imag = torch.tensor(0.0)

            loss_vic = _vicreg_loss(z_cur)

            loss = (
                1.6 * loss_val
                + 1.0 * loss_dyn
                + 1.2 * loss_rew
                + 0.45 * loss_done
                + 1.8 * loss_dx_aux
                + 0.45 * loss_lat_dyn
                + 0.50 * loss_lat_rew
                + 0.25 * loss_lat_done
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

    def clone(self) -> EntityTripleFastCDVAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        cloned._rep_obs.clear()
        cloned._rep_tok.clear()
        cloned._rep_next_obs.clear()
        cloned._rep_fast_S.clear()
        cloned._rep_lat_S.clear()
        cloned._rep_reward.clear()
        cloned._rep_done.clear()
        cloned._rep_mc_ret.clear()
        cloned.reset_fast_state()
        return cloned
