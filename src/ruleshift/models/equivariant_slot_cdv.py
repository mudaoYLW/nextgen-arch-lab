"""A8: Unified Prequential Dual-Pathway Equivariant Latent-Slot World Model (`EquivariantSlotCDVAgent`).

Grand Unification of `A6` (Holistic Entity-Attended Latent Dynamics for partially-observable &
stochastic-entity domains like Grid & Card) and `A7` (Equivariant Per-Entity Latent-Slot Kronecker
& Peer-Copy Dynamics for compositional/algorithmic domains like Seq `mod_multiply`) into ONE
single domain-agnostic architecture with:
  - ONE shared frontier `GatedEntityBlock` Transformer Encoder (`Pre-RMSNorm + QK-Norm + G1 Gate + SwiGLU`),
  - ONE shared invariant optimal value head `V_slow(z_eval)`,
  - ONE shared Bayesian Action Rebinding engine (`H_id` vs `H_rebind`),
  - ZERO domain-specific branches, ZERO `pos_updater` hardcoding, ZERO `WorldLaw` leakage,
  - ZERO `deltas`, ZERO test-time backprop, exact `0.0` slow-weight drift,
  - Strict `< 24,606` slow parameter parity across ALL 3 domains (Card, Grid, Seq)!

Core Unifying Principle — Prequential Pathway Bayesian Model Averaging (`BMA_path`):
Every real transition `(obs_t, a_t) -> (obs_{t+1}, r_t, done_t)` emits ONE ground-truth next
structured state embedding `z_eval_true = EvalTransformer(obs_{t+1})`. Two orthogonal,
complementary fast world-model pathways compete on this exact shared target:

1. **Pathway A — Holistic Entity-Attended Latent Jump (`A6` core, optimal under partial observability)**:
   - Action-to-Entity Position-Invariant Cross-Attention reads target slot latent `c_a = sum_i alpha_i s_i`
     and conjunctive basis `conj_ae = tanh(W_c c_a) * tanh(W_a e_tilde)`.
   - Predicts `[delta_z_eval, r, done]` directly via Anisotropic SPD-RLS + joint `[delta_z_eval, r, done]`
     1-Shot Surprise KV, plus fast 2-step batched latent rollout (`step2_lat_prior`) — ZERO re-encoding
     of unobserved map tiles or random deck draws!

2. **Pathway B — Equivariant Per-Entity Latent-Slot Rollout (`A7` core, optimal for compositional physics)**:
   - Shared Mixture-of-Relations `rel_net(p_i)` + translation-equivariant `peer_edge_net(edge_ij)`
     predicts EVERY entity's next unit-sphere slot latent `s'_i` (`S_tok` symmetric R=3 Kronecker
     + `S_copy` 1-shot peer copy), entity role `p'_i` (`S_pcopy` 1-shot cursor shift), and `g'`.
   - Re-encodes imagined `(g', {s'_i, c_i, p'_i})` through the EXACT SAME frozen `GatedEntityBlock`
     -> `z_eval_B'` -> `V_slow(z_eval_B')` + invariant `trans_out(z_eval, z_eval_B')` + modified-entity
     hazard residual (`written_s_rel`), unrolling recursively to `H = 3`!

3. **Automatic Prequential Arbitration (`path_bma_logit`, zero manual thresholds!)**:
   - Both slow pretraining (frozen calibration prior) and online test-time transitions compare
     `L_A = ||z_A' - z_true'||^2 + ||out_A - out_true||^2` vs `L_B = ||z_B' - z_true'||^2 + ||out_B - out_true||^2`.
   - On partially-observable Grid & stochastic-deck Card, `L_A < L_B` -> automatically routes to Path A!
   - On compositional algorithmic Seq (`mod_multiply`, `cipher_invert`, `op_permute`, `cursed_symbol`),
     `L_B << L_A` -> automatically routes to Path B + recursive `H = 3` slot rollout!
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
from ruleshift.models.entity_triple_fast_cdv import (
    _CARD_SLOT_POS,
    _GRID_NEIGHBOR_POS,
    GatedEntityBlock,
)
from ruleshift.models.equivariant_entity_cdv import (
    _SEQ_REL_EDGES,
    _BlockSPDLinearRLS,
    seq_pos_from_global,
)
from ruleshift.models.gated_triple_fast_cdv import _SPDLinearRLS, _SurpriseKVMemory
from ruleshift.models.latent_cdv import _vicreg_loss
from ruleshift.models.universal_latent_cdv import default_onehot_action_encoder


# ---------------------------------------------------------------------------
# Pure Structural Slot Parsers & Static Relative-Geometry Edge Builders
# (ZERO WorldLaw leakage, ZERO hardcoded match/distance formulas!)
# ---------------------------------------------------------------------------

def seq_obs_to_slots(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RuleShift-Seq pure slot parser: `(g[5], x[4,5], c[4,5], p[4,4])`.

    Strictly omits precomputed `obs[4..9]` (match_frac, circ_dist) and `obs[12..15]`.
    """
    g = np.concatenate([obs[0:4], obs[10:11]]).astype(np.float32)
    x = np.zeros((4, 5), dtype=np.float32)
    c = np.zeros((4, 5), dtype=np.float32)
    for i in range(4):
        x[i] = obs[16 + i * 5 : 16 + (i + 1) * 5]
        c[i] = obs[36 + i * 5 : 36 + (i + 1) * 5]
    p = seq_pos_from_global(g)
    return g, x, c, p


def seq_slot_edges() -> np.ndarray:
    """Static `(4, 4, 4)` cyclic pairwise offset edges `(j - i) % 4` for RuleShift-Seq."""
    return _SEQ_REL_EDGES.copy()


def grid_obs_to_slots(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RuleShift-Grid pure slot parser: `(g[16], x[9,6], c[9,0], p[9,3])`."""
    g = obs[:16].astype(np.float32)
    x = np.zeros((9, 6), dtype=np.float32)
    x[0, 5] = 1.0  # Self/Wait identity bit
    for i in range(8):
        x[i + 1, :5] = obs[16 + i * 5 : 16 + (i + 1) * 5]
    c = np.zeros((9, 0), dtype=np.float32)
    return g, x, c, _GRID_NEIGHBOR_POS.copy()


def grid_slot_edges() -> np.ndarray:
    """Static `(9, 9, 5)` 2D relative offset edges for Grid's 3x3 local window."""
    pos = _GRID_NEIGHBOR_POS[:, :2]
    edges = np.zeros((9, 9, 5), dtype=np.float32)
    for i in range(9):
        for j in range(9):
            dr = pos[j, 0] - pos[i, 0]
            dc = pos[j, 1] - pos[i, 1]
            manh = abs(dr) + abs(dc)
            edges[i, j, 0] = dr / 2.0
            edges[i, j, 1] = dc / 2.0
            edges[i, j, 2] = 1.0 if (manh == 1.0) else 0.0
            edges[i, j, 3] = 1.0 if (abs(dr) == 1.0 and abs(dc) == 1.0) else 0.0
            edges[i, j, 4] = 1.0 if (i == j) else 0.0
    return edges


def card_obs_to_slots(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RuleShift-Card pure slot parser: `(g[16], x[5,11], c[5,0], p[5,3])`."""
    g = obs[:GLOBAL_OBS_DIM].astype(np.float32)
    x = np.zeros((5, NUM_CARD_TYPES + 1), dtype=np.float32)
    x[0, NUM_CARD_TYPES] = 1.0  # End-Turn / Self anchor
    for i in range(4):
        s = GLOBAL_OBS_DIM + i * NUM_CARD_TYPES
        x[i + 1, :NUM_CARD_TYPES] = obs[s : s + NUM_CARD_TYPES]
    c = np.zeros((5, 0), dtype=np.float32)
    return g, x, c, _CARD_SLOT_POS.copy()


def card_slot_edges() -> np.ndarray:
    """Static `(5, 5, 3)` 1D relative hand-slot edges for RuleShift-Card."""
    pos = _CARD_SLOT_POS[:, 0]
    edges = np.zeros((5, 5, 3), dtype=np.float32)
    for i in range(5):
        for j in range(5):
            d = pos[j] - pos[i]
            edges[i, j, 0] = d / 2.0
            edges[i, j, 1] = abs(d) / 2.0
            edges[i, j, 2] = 1.0 if (i == j) else 0.0
    return edges


# ---------------------------------------------------------------------------
# Unified Neural Backbone: EquivariantSlotWorldNet (< 24,606 params on Card, Grid, Seq!)
# ---------------------------------------------------------------------------

class EquivariantSlotWorldNet(nn.Module):
    """Unified Entity-Transformer + Dual-Pathway (Holistic Latent + Equivariant Slot) World Model."""

    def __init__(
        self,
        *,
        g_dim: int,
        x_dim: int,
        c_dim: int,
        p_dim: int,
        edge_dim: int,
        action_dim: int = NUM_ACTIONS,
        slot_dim: int = 8,
        d_model: int = 24,
        num_heads: int = 2,
        num_layers: int = 1,
        ffn_mult: int = 2,
        conj_dim: int = 8,
        num_rel_gates: int = 3,
        num_peer_heads: int = 2,
        eval_latent_dim: int = 18,
        dir_hidden: int = 30,
        dir_nl_dim: int = 8,
        lat2_hidden: int = 26,
        lat2_nl_dim: int = 8,
        tok_hidden: int = 24,
        trans_hidden: int = 24,
        trans_nl_dim: int = 8,
        val_hidden: int = 34,
    ) -> None:
        super().__init__()
        self.g_dim = g_dim
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.p_dim = p_dim
        self.edge_dim = edge_dim
        self.action_dim = action_dim
        self.slot_dim = slot_dim
        self.d_model = d_model
        self.conj_dim = conj_dim
        self.num_rel_gates = num_rel_gates
        self.num_peer_heads = num_peer_heads
        self.eval_latent_dim = eval_latent_dim
        self.dir_hidden = dir_hidden
        self.dir_nl_dim = dir_nl_dim
        self.lat2_nl_dim = lat2_nl_dim
        self.trans_nl_dim = trans_nl_dim

        # Path A (Holistic Entity-Attended Latent Jump) fast dims
        self.dir_out_dim = eval_latent_dim + 2  # [dz_eval, r, done]
        self.dir_entity_dim = slot_dim + conj_dim
        self.dir_basis_dim = action_dim + self.dir_entity_dim + dir_nl_dim
        self.dir_key_dim = slot_dim + conj_dim + dir_hidden
        self.lat2_basis_dim = action_dim + lat2_nl_dim

        # Path B (Equivariant Per-Entity Latent-Slot Rollout) fast dims
        self.local_tok_basis_dim = num_rel_gates * action_dim * slot_dim
        self.peer_copy_global_dim = action_dim * num_peer_heads
        self.peer_copy_rel_dim = num_rel_gates * action_dim * num_peer_heads
        self.peer_copy_basis_dim = self.peer_copy_global_dim + self.peer_copy_rel_dim
        self.pos_copy_basis_dim = action_dim * num_peer_heads
        self.slot_glob_basis_dim = action_dim + g_dim * action_dim
        self.slot_out_basis_dim = action_dim + num_rel_gates * slot_dim + trans_nl_dim
        self.slot_out_key_dim = num_rel_gates * slot_dim + action_dim + eval_latent_dim

        # --- SHARED BACKBONE ---
        # 1. Position- & Goal-Invariant Entity Slot Encoder -> unit hypersphere S^{D_s - 1}
        self.slot_enc = nn.Linear(x_dim, slot_dim, bias=False)
        self.slot_dec = nn.Linear(slot_dim, x_dim)

        # 2. Lossless Global Embed + 2-Layer Entity Input MLP + Frontier GatedEntityBlock Transformer
        self.glob_embed = nn.Sequential(
            nn.Linear(g_dim, d_model),
            nn.RMSNorm(d_model),
            nn.SiLU(),
        )
        self.ent_in_proj = nn.Sequential(
            nn.Linear(slot_dim + c_dim + p_dim, d_model),
            nn.RMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [GatedEntityBlock(d_model, num_heads=num_heads, ffn_mult=ffn_mult) for _ in range(num_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.z_eval_proj = nn.Linear(d_model * 2 + g_dim, eval_latent_dim)

        # 3. Shared Invariant Optimal Value Head V_slow(z_eval)
        self.value_head = nn.Sequential(
            nn.Linear(eval_latent_dim, val_hidden),
            nn.RMSNorm(val_hidden),
            nn.SiLU(),
            nn.Linear(val_hidden, val_hidden),
            nn.RMSNorm(val_hidden),
            nn.SiLU(),
            nn.Linear(val_hidden, 1),
        )

        # 4. Shared Factorized Action-to-Entity Cross-Attention (Geometric p_i + Contextual E_ctx)
        self.cross_pos_q = nn.Linear(action_dim, 12, bias=False)
        self.cross_pos_k = nn.Linear(p_dim, 12, bias=False)
        self.cross_pos_q_norm = nn.RMSNorm(12)
        self.cross_pos_k_norm = nn.RMSNorm(12)
        self.cross_pos_scale = 3.0 / math.sqrt(12)
        self.cross_q = nn.Linear(d_model + action_dim, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_q_norm = nn.RMSNorm(d_model)
        self.cross_k_norm = nn.RMSNorm(d_model)
        self.cross_scale = 2.5 / math.sqrt(d_model)
        self.cross_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.conj_c = nn.Linear(slot_dim, conj_dim, bias=False)
        self.conj_a = nn.Linear(action_dim, conj_dim, bias=False)

        # --- PATHWAY A: Holistic Entity-Attended Latent Jump (A6 core) ---
        self.dir_trunk = nn.Sequential(
            nn.Linear(d_model + g_dim + slot_dim + action_dim, dir_hidden),
            nn.RMSNorm(dir_hidden),
            nn.SiLU(),
            nn.Linear(dir_hidden, dir_hidden),
            nn.RMSNorm(dir_hidden),
            nn.SiLU(),
        )
        self.dir_dz_head = nn.Linear(dir_hidden, eval_latent_dim)
        self.dir_rew_head = nn.Linear(dir_hidden, 1)
        self.dir_done_head = nn.Linear(dir_hidden, 1)
        self.dir_nl_head = nn.Linear(dir_hidden, dir_nl_dim)
        # Pure Entity Information-Bottleneck Aux Heads (NO h_glob bypass -> prevents Token-0 attention sink!)
        self.ent_dg_bottle = nn.Sequential(
            nn.Linear(g_dim + slot_dim + action_dim, 16),
            nn.RMSNorm(16),
            nn.SiLU(),
            nn.Linear(16, g_dim),
        )
        self.ent_out_bottle = nn.Sequential(
            nn.Linear(g_dim + slot_dim, 12),
            nn.RMSNorm(12),
            nn.SiLU(),
            nn.Linear(12, 2),  # [r, done_logit] purely from (g, c_a) without h_glob or e_tilde!
        )

        # Path A fast 2-step latent rollout head (single-layer trunk matching A6)
        self.lat2_trunk = nn.Sequential(
            nn.Linear(eval_latent_dim + action_dim, lat2_hidden),
            nn.RMSNorm(lat2_hidden),
            nn.SiLU(),
        )
        self.lat2_dz_head = nn.Linear(lat2_hidden, eval_latent_dim)
        self.lat2_rew_head = nn.Linear(lat2_hidden, 1)
        self.lat2_done_head = nn.Linear(lat2_hidden, 1)
        self.lat2_nl_head = nn.Linear(lat2_hidden, lat2_nl_dim)

        # --- PATHWAY B: Equivariant Per-Entity Latent-Slot Rollout (A7 core) ---
        self.rel_net = nn.Sequential(
            nn.Linear(p_dim, 12),
            nn.SiLU(),
            nn.Linear(12, num_rel_gates),
        )
        self.peer_edge_net = nn.Linear(edge_dim, num_peer_heads, bias=False)

        self.tok_stem = nn.Sequential(
            nn.Linear(slot_dim * (1 + num_peer_heads) + action_dim, tok_hidden),
            nn.RMSNorm(tok_hidden),
            nn.SiLU(),
        )
        self.tok_experts = nn.Linear(tok_hidden, num_rel_gates * slot_dim)

        self.pos_stem = nn.Sequential(
            nn.Linear(p_dim * (1 + num_peer_heads) + action_dim, 14),
            nn.RMSNorm(14),
            nn.SiLU(),
        )
        self.pos_experts = nn.Linear(14, num_rel_gates * p_dim)

        self.slot_glob_dyn = nn.Sequential(
            nn.Linear(g_dim + action_dim, 20),
            nn.RMSNorm(20),
            nn.SiLU(),
            nn.Linear(20, g_dim),
        )

        self.trans_out_trunk = nn.Sequential(
            nn.Linear(eval_latent_dim * 3, trans_hidden),
            nn.RMSNorm(trans_hidden),
            nn.SiLU(),
            nn.Linear(trans_hidden, trans_hidden),
            nn.RMSNorm(trans_hidden),
            nn.SiLU(),
        )
        self.trans_rew_head = nn.Linear(trans_hidden, 1)
        self.trans_done_head = nn.Linear(trans_hidden, 1)
        self.trans_nl_head = nn.Linear(trans_hidden, trans_nl_dim)

        # Slow pretraining calibration of Pathway A vs Pathway B errors & aleatoric slot-MSE floor (frozen at test time!)
        self.register_buffer("ema_path_err", torch.tensor([0.25, 0.25], dtype=torch.float32))
        self.register_buffer("ema_slot_mse", torch.tensor(0.05, dtype=torch.float32))

    def encode_slots(self, x: torch.Tensor) -> torch.Tensor:
        """Encode entity identity `x [B,N,Dx]` -> unit-sphere latent slots `s [B,N,Ds]`."""
        return F.normalize(self.slot_enc(x), p=2, dim=-1, eps=1e-5)

    def evaluate_state(
        self,
        g: torch.Tensor,
        s: torch.Tensor,
        c: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run shared `GatedEntityBlock` over `(g, {s_i, c_i, p_i})` -> `(z_eval, h_glob, E_ctx)`."""
        g_tok = self.glob_embed(g).unsqueeze(1)
        ent_raw = torch.cat([s, c, p], dim=-1) if self.c_dim > 0 else torch.cat([s, p], dim=-1)
        e_in = self.ent_in_proj(ent_raw)
        h = torch.cat([g_tok, e_in], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        h_glob = h[:, 0, :]
        E_ctx = h[:, 1:, :]
        h_pool = E_ctx.mean(dim=1)
        z_eval = self.z_eval_proj(torch.cat([h_glob, h_pool, g], dim=-1))
        return z_eval, h_glob, E_ctx

    def cross_attend(
        self,
        h_glob: torch.Tensor,
        E_ctx: torch.Tensor,
        s: torch.Tensor,
        p: torch.Tensor,
        e_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Factorized Geometric (`p_i`) + Contextual (`E_ctx`) QK-Norm Cross-Attention -> `(c_a, c_pos, conj_ae, alpha, alpha_pos)`."""
        qp = self.cross_pos_q_norm(self.cross_pos_q(e_tilde))
        kp = self.cross_pos_k_norm(self.cross_pos_k(p))
        alpha_pos = F.softmax(torch.einsum("bd,bnd->bn", qp, kp) * self.cross_pos_scale, dim=-1)
        c_pos = torch.einsum("bn,bnd->bd", alpha_pos, s)

        qc = self.cross_q_norm(self.cross_q(torch.cat([h_glob, e_tilde], dim=-1)))
        kc = self.cross_k_norm(self.cross_k(E_ctx))
        alpha_ctx = F.softmax(torch.einsum("bd,bnd->bn", qc, kc) * self.cross_scale, dim=-1)
        c_ctx = torch.einsum("bn,bnd->bd", alpha_ctx, s)

        g_pos = torch.sigmoid(self.cross_mix_logit)
        alpha = g_pos * alpha_pos + (1.0 - g_pos) * alpha_ctx
        c_a = g_pos * c_pos + (1.0 - g_pos) * c_ctx
        conj_ae = torch.tanh(self.conj_c(c_a)) * torch.tanh(self.conj_a(e_tilde))
        return c_a, c_pos, conj_ae, alpha, alpha_pos

    # --- Pathway A Forward ---
    def forward_path_a(
        self,
        g: torch.Tensor,
        h_glob: torch.Tensor,
        E_ctx: torch.Tensor,
        s: torch.Tensor,
        p: torch.Tensor,
        e_tilde: torch.Tensor,
        *,
        compute_fast_bases: bool = True,
        compute_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        c_a, c_pos, conj_ae, alpha, alpha_pos = self.cross_attend(h_glob, E_ctx, s, p, e_tilde)
        hd = self.dir_trunk(torch.cat([h_glob, g, c_a, e_tilde], dim=-1))
        out: dict[str, torch.Tensor] = {
            "prior_dz": self.dir_dz_head(hd),
            "prior_rew": self.dir_rew_head(hd).squeeze(-1),
            "done_logit": self.dir_done_head(hd).squeeze(-1),
            "c_a": c_a,
            "c_pos": c_pos,
            "conj_ae": conj_ae,
            "alpha": alpha,
        }
        if compute_aux:
            # Detach s here so aux bottleneck shapes ONLY cross-attention weights (alpha, alpha_pos, mix_logit)
            # without distorting shared unit-sphere slot_enc geometry on goal-dependent domains like Seq!
            s_det = s.detach()
            c_a_aux = torch.einsum("bn,bnd->bd", alpha, s_det)
            c_pos_aux = torch.einsum("bn,bnd->bd", alpha_pos, s_det)
            out["ent_dg"] = self.ent_dg_bottle(torch.cat([g, c_a_aux, e_tilde], dim=-1))
            ent_out = self.ent_out_bottle(torch.cat([g, c_a_aux], dim=-1))
            out["ent_rew"] = ent_out[:, 0]
            out["ent_done_logit"] = ent_out[:, 1]
            out["ent_dg_pos"] = self.ent_dg_bottle(torch.cat([g, c_pos_aux, e_tilde], dim=-1))
            ent_out_p = self.ent_out_bottle(torch.cat([g, c_pos_aux], dim=-1))
            out["ent_rew_pos"] = ent_out_p[:, 0]
            out["ent_done_pos"] = ent_out_p[:, 1]
        if not compute_fast_bases:
            return out
        nl_a = torch.tanh(self.dir_nl_head(hd))
        out["psi_a"] = torch.cat([e_tilde, c_a, 0.80 * conj_ae, 0.55 * nl_a], dim=-1)
        out["key_a"] = F.normalize(
            torch.cat(
                [
                    0.75 * F.normalize(c_a, p=2, dim=-1, eps=1e-6),
                    0.50 * F.normalize(conj_ae, p=2, dim=-1, eps=1e-6),
                    0.30 * F.normalize(hd, p=2, dim=-1, eps=1e-6),
                ],
                dim=-1,
            ),
            p=2,
            dim=-1,
        )
        return out

    def forward_path_a_step2(
        self, z_eval: torch.Tensor, e_tilde: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hl = self.lat2_trunk(torch.cat([z_eval, e_tilde], dim=-1))
        dz = self.lat2_dz_head(hl)
        rew = self.lat2_rew_head(hl).squeeze(-1)
        d_logit = self.lat2_done_head(hl).squeeze(-1)
        psi = torch.cat([e_tilde, 0.55 * torch.tanh(self.lat2_nl_head(hl))], dim=-1)
        return dz, rew, d_logit, psi

    # --- Pathway B Forward ---
    def peer_and_relations(
        self, s: torch.Tensor, p: torch.Tensor, rel_edges: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N = s.shape[1]
        rel = F.softmax(self.rel_net(p), dim=-1)
        logits = self.peer_edge_net(rel_edges).permute(2, 0, 1) * 3.0
        eye = torch.eye(N, device=s.device, dtype=torch.bool).unsqueeze(0)
        logits = logits.masked_fill(eye, -1e9)
        beta = F.softmax(logits, dim=-1)
        m_s = torch.einsum("hij,bjd->bihd", beta, s)
        m_p = torch.einsum("hij,bjd->bihd", beta, p)
        return m_s, m_p, rel, beta

    def forward_path_b_dynamics(
        self,
        g: torch.Tensor,
        s: torch.Tensor,
        p: torch.Tensor,
        e_tilde: torch.Tensor,
        rel_edges: torch.Tensor,
        *,
        compute_fast_bases: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, N, Ds = s.shape
        Dp = self.p_dim
        A = self.action_dim
        Hp = self.num_peer_heads
        R = self.num_rel_gates

        m_s, m_p, rel, beta = self.peer_and_relations(s, p, rel_edges)
        e_exp = e_tilde.unsqueeze(1).expand(B, N, A)

        h_tok = self.tok_stem(torch.cat([s, m_s.reshape(B, N, Hp * Ds), e_exp], dim=-1))
        prior_ds = torch.einsum("bnr,bnrd->bnd", rel, self.tok_experts(h_tok).view(B, N, R, Ds))

        h_pos = self.pos_stem(torch.cat([p, m_p.reshape(B, N, Hp * Dp), e_exp], dim=-1))
        prior_dp = torch.einsum("bnr,bnrd->bnd", rel, self.pos_experts(h_pos).view(B, N, R, Dp))

        prior_dg = self.slot_glob_dyn(torch.cat([g, e_tilde], dim=-1))

        out: dict[str, torch.Tensor] = {
            "prior_ds": prior_ds,
            "prior_dp": prior_dp,
            "prior_dg": prior_dg,
            "rel": rel,
            "beta": beta,
        }
        if not compute_fast_bases:
            return out

        es_outer = torch.einsum("bna,bnd->bnad", e_exp, s).reshape(B, N, A * Ds)
        psi_local = torch.einsum("bnr,bnk->bnrk", rel, es_outer).reshape(B, N, R * A * Ds)

        s_diffs = m_s - s.unsqueeze(2)
        x_copy_glob = torch.einsum("ba,bnhd->bndah", e_tilde, s_diffs).reshape(B, N, Ds, A * Hp)
        ra_gate = torch.einsum("bnr,ba->bnra", rel, e_tilde)
        x_copy_rel = torch.einsum("bnra,bnhd->bndrah", ra_gate, s_diffs).reshape(B, N, Ds, R * A * Hp)
        x_copy = torch.cat([x_copy_glob, x_copy_rel], dim=-1)

        p_diffs = m_p - p.unsqueeze(2)
        x_pcopy = torch.einsum("ba,bnhd->bndah", e_tilde, p_diffs).reshape(B, N, Dp, A * Hp)

        ga_outer = torch.einsum("bg,ba->bga", g, e_tilde).reshape(B, self.g_dim * A)
        psi_glob = torch.cat([e_tilde, 0.7 * ga_outer], dim=-1)

        out["psi_local"] = psi_local
        out["x_copy"] = x_copy
        out["x_pcopy"] = x_pcopy
        out["psi_glob"] = psi_glob
        return out

    def forward_path_b_outcome(
        self,
        z_eval_cur: torch.Tensor,
        z_eval_next: torch.Tensor,
        s_cur: torch.Tensor,
        s_next: torch.Tensor,
        rel: torch.Tensor,
        e_tilde: torch.Tensor,
        *,
        compute_fast_bases: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, _, Ds = s_cur.shape
        R = self.num_rel_gates

        oh = self.trans_out_trunk(torch.cat([z_eval_cur, z_eval_next, z_eval_next - z_eval_cur], dim=-1))
        out: dict[str, torch.Tensor] = {
            "prior_rew": self.trans_rew_head(oh).squeeze(-1),
            "done_logit": self.trans_done_head(oh).squeeze(-1),
        }
        if not compute_fast_bases:
            return out

        nl_b = torch.tanh(self.trans_nl_head(oh))
        ds_mag = torch.linalg.vector_norm(s_next - s_cur, dim=-1)
        write_mask = (ds_mag * 0.7).clamp(0.0, 1.0)
        rel_norm = rel / rel.sum(dim=1, keepdim=True).clamp_min(1e-4)
        written_s_rel = torch.einsum("bnr,bn,bnd->brd", rel_norm, write_mask, s_next).reshape(B, R * Ds)

        out["psi_b_out"] = torch.cat([e_tilde, written_s_rel, 0.45 * nl_b], dim=-1)
        out["key_b_out"] = F.normalize(
            torch.cat(
                [
                    0.80 * F.normalize(written_s_rel, p=2, dim=-1, eps=1e-6),
                    0.55 * F.normalize(e_tilde, p=2, dim=-1, eps=1e-6),
                    0.25 * F.normalize(z_eval_next, p=2, dim=-1, eps=1e-6),
                ],
                dim=-1,
            ),
            p=2,
            dim=-1,
        )
        return out

    def value(self, z_eval: torch.Tensor) -> torch.Tensor:
        return self.value_head(z_eval).squeeze(-1)


# ---------------------------------------------------------------------------
# Unified Agent: EquivariantSlotCDVAgent (A8)
# ---------------------------------------------------------------------------

class EquivariantSlotCDVAgent(BaseAgent):
    """A8: Unified Prequential Dual-Pathway Equivariant Latent-Slot CDV Agent (Card / Grid / Seq)."""

    def __init__(
        self,
        *,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        action_dim: int | None = None,
        action_encoder: Callable[[np.ndarray, int], np.ndarray] | None = None,
        slot_parser: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = seq_obs_to_slots,
        rel_edges: np.ndarray | None = None,
        g_dim: int = 5,
        x_dim: int = 5,
        c_dim: int = 5,
        p_dim: int = 4,
        # Planning horizons
        rollout_depth_b: int = 3,
        beam_per_branch: int = 1,
        step2_blend_a: float = 0.45,
        step2_blend_b: float = 0.70,
        step3_blend_b: float = 0.62,
        # Bayesian Action Rebinding & BMA Gates (exact A6/A7 calibrated temperatures!)
        enable_rebind: bool = True,
        enable_bma_gate: bool = True,
        rebind_temp: float = 0.08,
        rebind_prior_p0: float = 0.90,
        rebind_decay: float = 0.96,
        bma_prior_logit: float = -2.0,
        bma_temp: float = 0.05,
        bma_decay: float = 0.96,
        # Prequential Pathway Selection (Path A Holistic vs Path B Equivariant Slot)
        path_bma_temp: float = 0.08,
        path_bma_decay: float = 0.95,
        # Fast-weight regularization (uniform across ALL 3 domains!)
        rls_gamma: float = 0.996,
        tok_ridge: float = 0.20,
        enable_kv_memory: bool = True,
        expectile_tau: float = 0.65,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.96,
        replay_capacity: int = 10000,
        seed: int = 0,
        name: str = "A8_equivariant_slot_cdv",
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
        self.slot_parser = slot_parser
        edges_np = seq_slot_edges() if rel_edges is None else np.asarray(rel_edges, dtype=np.float32)
        self._rel_edges_t = torch.from_numpy(edges_np)
        self.g_dim = g_dim
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.p_dim = p_dim

        self.net = EquivariantSlotWorldNet(
            g_dim=g_dim,
            x_dim=x_dim,
            c_dim=c_dim,
            p_dim=p_dim,
            edge_dim=edges_np.shape[-1],
            action_dim=self.action_dim,
        )
        self.ema_net = copy.deepcopy(self.net)
        for param in self.ema_net.parameters():
            param.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.rollout_depth_b = int(rollout_depth_b)
        self.beam_per_branch = int(beam_per_branch)
        self.step2_blend_a = float(step2_blend_a)
        self.step2_blend_b = float(step2_blend_b)
        self.step3_blend_b = float(step3_blend_b)
        self.enable_rebind = bool(enable_rebind)
        self.enable_bma_gate = bool(enable_bma_gate)
        self.rebind_temp = float(rebind_temp)
        p0 = float(np.clip(rebind_prior_p0, 0.5, 0.99))
        self.rebind_prior_bias = float(np.log((p0 / (1.0 - p0)) * max(1, self.action_dim - 1)))
        self.rebind_decay = float(rebind_decay)
        self.bma_prior_logit = float(bma_prior_logit)
        self.bma_temp = float(bma_temp)
        self.bma_decay = float(bma_decay)
        self.path_bma_temp = float(path_bma_temp)
        self.path_bma_decay = float(path_bma_decay)
        self.enable_kv_memory = bool(enable_kv_memory)
        self.expectile_tau = float(expectile_tau)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = replay_capacity

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Shared Fast Memory 1: Scale-Invariant Bayesian Action Rebinding
        self._eye_a_np = np.eye(self.action_dim, dtype=np.float32)
        self._eye_a_t = torch.eye(self.action_dim, dtype=torch.float32)
        self._prior_L0 = self.rebind_prior_bias * self._eye_a_np
        self.fast_L = self._prior_L0.copy()
        self.fast_E = self._eye_a_t.clone()
        self._sync_fast_E()

        A = self.action_dim
        Ds = self.net.slot_dim
        R = self.net.num_rel_gates

        # --- PATHWAY A Fast Weights (Holistic Entity-Attended [dz_eval, r, done] + Joint Surprise KV) ---
        a_blocks = (A, Ds, self.net.conj_dim, self.net.dir_nl_dim)
        a_lams = (0.85, 0.45, 0.45, 2.0)
        self.a_rls_id = _BlockSPDLinearRLS(a_blocks, a_lams, self.net.dir_out_dim, rls_gamma=rls_gamma)
        self.a_rls_rb = _BlockSPDLinearRLS(a_blocks, a_lams, self.net.dir_out_dim, rls_gamma=rls_gamma)
        self.a_lat2_id = _SPDLinearRLS(A, self.net.lat2_nl_dim, self.net.dir_out_dim, rls_lambda=0.80, rls_nl_mult=3.0, rls_gamma=rls_gamma)
        self.a_lat2_rb = _SPDLinearRLS(A, self.net.lat2_nl_dim, self.net.dir_out_dim, rls_lambda=0.80, rls_nl_mult=3.0, rls_gamma=rls_gamma)
        self.a_kv_id = _SurpriseKVMemory(self.net.dir_key_dim, self.net.dir_out_dim, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)
        self.a_kv_rb = _SurpriseKVMemory(self.net.dir_key_dim, self.net.dir_out_dim, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)

        # --- PATHWAY B Fast Weights (Equivariant Per-Entity Slots + Role Copy + Global + Hazards) ---
        tok_blocks = tuple(A * Ds for _ in range(R))
        tok_lams = tuple(float(tok_ridge) for _ in range(R))
        self.b_tok_id = _BlockSPDLinearRLS(tok_blocks, tok_lams, Ds, rls_gamma=rls_gamma)
        self.b_tok_rb = _BlockSPDLinearRLS(tok_blocks, tok_lams, Ds, rls_gamma=rls_gamma)

        copy_blocks = (self.net.peer_copy_global_dim, self.net.peer_copy_rel_dim)
        copy_lams = (0.18, 0.40)
        self.b_copy_id = _BlockSPDLinearRLS(copy_blocks, copy_lams, 1, rls_gamma=rls_gamma)
        self.b_copy_rb = _BlockSPDLinearRLS(copy_blocks, copy_lams, 1, rls_gamma=rls_gamma)

        self.b_pcopy_id = _BlockSPDLinearRLS((self.net.pos_copy_basis_dim,), (0.18,), 1, rls_gamma=rls_gamma)
        self.b_pcopy_rb = _BlockSPDLinearRLS((self.net.pos_copy_basis_dim,), (0.18,), 1, rls_gamma=rls_gamma)

        self.b_glob_id = _BlockSPDLinearRLS((A, g_dim * A), (0.35, 0.45), g_dim, rls_gamma=rls_gamma)
        self.b_glob_rb = _BlockSPDLinearRLS((A, g_dim * A), (0.35, 0.45), g_dim, rls_gamma=rls_gamma)

        b_out_blocks = (A, R * Ds, self.net.trans_nl_dim)
        b_out_lams = (0.85, 0.22, 2.0)
        self.b_out_id = _BlockSPDLinearRLS(b_out_blocks, b_out_lams, 2, rls_gamma=rls_gamma)
        self.b_out_rb = _BlockSPDLinearRLS(b_out_blocks, b_out_lams, 2, rls_gamma=rls_gamma)
        self.b_kv_id = _SurpriseKVMemory(self.net.slot_out_key_dim, 2, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)
        self.b_kv_rb = _SurpriseKVMemory(self.net.slot_out_key_dim, 2, capacity=48, sim_thresh=0.72, beta=14.0, ridge=0.06)

        self.bma_logit: float = self.bma_prior_logit
        self.path_bma_logit: float = 0.0  # >0 favors Path B (Equivariant Slots), <0 favors Path A (Holistic)
        self._fast_steps: int = 0

        # Pre-parsed replay buffers + Path A meta-learned fast-weight snapshots (matching A6!)
        self._ep_cur: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_nxt: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_fast_Sa: list[np.ndarray] = []
        self._ep_lat_Sa: list[np.ndarray] = []
        self._ep_rewards: list[float] = []
        self._ep_dones: list[bool] = []
        self._episodes_since_update: int = 0

        self._rep_g: list[np.ndarray] = []
        self._rep_x: list[np.ndarray] = []
        self._rep_c: list[np.ndarray] = []
        self._rep_p: list[np.ndarray] = []
        self._rep_tok: list[np.ndarray] = []
        self._rep_ng: list[np.ndarray] = []
        self._rep_nx: list[np.ndarray] = []
        self._rep_nc: list[np.ndarray] = []
        self._rep_np: list[np.ndarray] = []
        self._rep_fast_Sa: list[np.ndarray] = []
        self._rep_lat_Sa: list[np.ndarray] = []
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

    def _path_prior_logit(self) -> float:
        """Scale-invariant slow-prior log-odds for Path B vs Path A from frozen pretraining EMA errors."""
        e_a = float(self.net.ema_path_err[0].item())
        e_b = float(self.net.ema_path_err[1].item())
        return float(np.clip(2.0 * np.log((e_a + 0.01) / (e_b + 0.01)), -4.5, 4.5))

    @property
    def path_b_weight(self) -> float:
        if self.training_mode:
            if self._train_episodes < 30:
                return 0.0
            return float(1.0 / (1.0 + np.exp(-np.clip(self._path_prior_logit(), -15.0, 15.0))))
        return float(1.0 / (1.0 + np.exp(-np.clip(self.path_bma_logit, -15.0, 15.0))))

    def reset_fast_state(self) -> None:
        self.fast_L = self._prior_L0.copy()
        self._sync_fast_E()
        for rls in (
            self.a_rls_id, self.a_rls_rb, self.a_lat2_id, self.a_lat2_rb,
            self.b_tok_id, self.b_tok_rb, self.b_copy_id, self.b_copy_rb,
            self.b_pcopy_id, self.b_pcopy_rb, self.b_glob_id, self.b_glob_rb,
            self.b_out_id, self.b_out_rb,
        ):
            rls.reset()
        self.a_kv_id.reset()
        self.a_kv_rb.reset()
        self.b_kv_id.reset()
        self.b_kv_rb.reset()
        self.bma_logit = self.bma_prior_logit
        self.path_bma_logit = self._path_prior_logit()
        self._fast_steps = 0
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_fast_Sa.clear()
        self._ep_lat_Sa.clear()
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

    def _parse_batch(
        self, obs_list: list[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gs, xs, cs, ps = [], [], [], []
        for o in obs_list:
            g, x, c, p = self.slot_parser(o)
            gs.append(g)
            xs.append(x)
            cs.append(c)
            ps.append(p)
        return (
            torch.from_numpy(np.asarray(gs, dtype=np.float32)),
            torch.from_numpy(np.asarray(xs, dtype=np.float32)),
            torch.from_numpy(np.asarray(cs, dtype=np.float32)),
            torch.from_numpy(np.asarray(ps, dtype=np.float32)),
        )

    # --- Pathway A Batched Scoring (A6 core: 1-step Entity-Attended + 2-step Latent MLP) ---
    def _score_path_a(
        self,
        g0: torch.Tensor,
        s0: torch.Tensor,
        p0: torch.Tensor,
        z0: torch.Tensor,
        hg0: torch.Tensor,
        E0: torch.Tensor,
        tok_t: torch.Tensor,
        w_rb: float,
        *,
        need_sigma: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n_act = tok_t.shape[0]
        D_z = self.net.eval_latent_dim
        g_rep = g0.expand(n_act, -1)
        hg_rep = hg0.expand(n_act, -1)
        E_rep = E0.expand(n_act, -1, -1)
        s_rep = s0.expand(n_act, -1, -1)
        p_rep = p0.expand(n_act, -1, -1)

        def _step1(e_t, rls, kv):
            pr = self.net.forward_path_a(g_rep, hg_rep, E_rep, s_rep, p_rep, e_t, compute_fast_bases=True)
            psi_np = pr["psi_a"].numpy()
            fo = rls.predict(psi_np)
            if self.enable_kv_memory and (not self.training_mode):
                fo = fo + kv.query(pr["key_a"].numpy())
            dz = pr["prior_dz"].numpy().astype(np.float32) + fo[:, :D_z]
            r = pr["prior_rew"].numpy().astype(np.float32) + fo[:, D_z]
            d = np.clip(torch.sigmoid(pr["done_logit"]).numpy().astype(np.float32) + fo[:, D_z + 1], 0.0, 1.0)
            sig = rls.uncertainty(psi_np) if need_sigma else None
            return dz, r, d, sig

        if w_rb <= 0.14 or self.training_mode:
            dz1, r1, d1, sig = _step1(tok_t, self.a_rls_id, self.a_kv_id)
        elif w_rb >= 0.86:
            dz1, r1, d1, sig = _step1(tok_t @ self.fast_E, self.a_rls_rb, self.a_kv_rb)
        else:
            dz_i, r_i, d_i, s_i = _step1(tok_t, self.a_rls_id, self.a_kv_id)
            dz_r, r_r, d_r, s_r = _step1(tok_t @ self.fast_E, self.a_rls_rb, self.a_kv_rb)
            dz1 = (1.0 - w_rb) * dz_i + w_rb * dz_r
            r1 = (1.0 - w_rb) * r_i + w_rb * r_r
            d1 = np.clip((1.0 - w_rb) * d_i + w_rb * d_r, 0.0, 1.0)
            sig = None if s_i is None else ((1.0 - w_rb) * s_i + w_rb * s_r)

        z1 = z0.expand(n_act, -1) + torch.from_numpy(dz1)
        v1 = self.net.value(z1).numpy().astype(np.float32)

        if (not self.training_mode) or self._train_episodes >= 30:
            z1_grid = z1.repeat_interleave(n_act, dim=0)
            tok2 = tok_t.repeat(n_act, 1)
            use_rb2 = (w_rb >= 0.50) and (not self.training_mode)
            e2 = tok2 @ self.fast_E if use_rb2 else tok2
            rls2 = self.a_lat2_rb if use_rb2 else self.a_lat2_id
            p_dz2, p_r2, p_d2_l, psi2 = self.net.forward_path_a_step2(z1_grid, e2)
            fo2 = rls2.predict(psi2.numpy())
            dz2 = p_dz2.numpy().astype(np.float32) + fo2[:, :D_z]
            r2 = p_r2.numpy().astype(np.float32) + fo2[:, D_z]
            d2 = np.clip(torch.sigmoid(p_d2_l).numpy().astype(np.float32) + fo2[:, D_z + 1], 0.0, 1.0)
            v2 = self.net.value(z1_grid + torch.from_numpy(dz2)).numpy().astype(np.float32)
            q2_max = (r2 + self.gamma * (1.0 - d2) * v2).reshape(n_act, n_act).max(axis=1)
            v_eff = (1.0 - self.step2_blend_a) * v1 + self.step2_blend_a * q2_max
        else:
            v_eff = v1

        return r1 + self.gamma * (1.0 - d1) * v_eff, sig

    # --- Pathway B Batched Recursive Slot Rollout (A7 core: H=3 Equivariant Slots) ---
    def _imagine_step_b(
        self,
        g: torch.Tensor,
        s: torch.Tensor,
        c: torch.Tensor,
        p: torch.Tensor,
        z_eval: torch.Tensor,
        tok_t: torch.Tensor,
        use_rb: bool,
        *,
        need_sigma: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray | None]:
        use_fast = not self.training_mode
        e_t = tok_t @ self.fast_E if (use_rb and use_fast) else tok_t
        tok_rls = self.b_tok_rb if use_rb else self.b_tok_id
        copy_rls = self.b_copy_rb if use_rb else self.b_copy_id
        pcopy_rls = self.b_pcopy_rb if use_rb else self.b_pcopy_id
        glob_rls = self.b_glob_rb if use_rb else self.b_glob_id
        out_rls = self.b_out_rb if use_rb else self.b_out_id
        kv = self.b_kv_rb if use_rb else self.b_kv_id

        pr = self.net.forward_path_b_dynamics(g, s, p, e_t, self._rel_edges_t, compute_fast_bases=use_fast)
        next_s_np = s.numpy() + pr["prior_ds"].numpy()
        next_p_np = p.numpy() + pr["prior_dp"].numpy()
        next_g_np = g.numpy() + pr["prior_dg"].numpy()
        psi_loc_np = None

        if use_fast:
            psi_loc_np = pr["psi_local"].numpy()
            next_s_np = next_s_np + (pr["x_copy"].numpy() @ copy_rls.S).squeeze(-1) + (psi_loc_np @ tok_rls.S)
            next_p_np = next_p_np + (pr["x_pcopy"].numpy() @ pcopy_rls.S).squeeze(-1)
            next_g_np = next_g_np + (pr["psi_glob"].numpy() @ glob_rls.S)

        next_s_t = F.normalize(torch.from_numpy(next_s_np.astype(np.float32)), p=2, dim=-1, eps=1e-5)
        next_p_t = torch.from_numpy(np.clip(next_p_np, -1.5, 1.5).astype(np.float32))
        next_g_t = torch.from_numpy(np.clip(next_g_np, -2.0, 2.0).astype(np.float32))

        z_next, _, _ = self.net.evaluate_state(next_g_t, next_s_t, c, next_p_t)
        out_pr = self.net.forward_path_b_outcome(z_eval, z_next, s, next_s_t, pr["rel"], e_t, compute_fast_bases=use_fast)

        r_hat = out_pr["prior_rew"].numpy().astype(np.float32)
        d_hat = torch.sigmoid(out_pr["done_logit"]).numpy().astype(np.float32)
        sig = None

        if use_fast:
            psi_o_np = out_pr["psi_b_out"].numpy()
            fo = out_rls.predict(psi_o_np)
            if self.enable_kv_memory:
                fo = fo + kv.query(out_pr["key_b_out"].numpy())
            r_hat = r_hat + fo[:, 0]
            d_hat = np.clip(d_hat + fo[:, 1], 0.0, 1.0)
            if need_sigma and psi_loc_np is not None:
                sig_o = out_rls.uncertainty(psi_o_np)
                B_sz, N_ent, K_loc = psi_loc_np.shape
                sig_t = tok_rls.uncertainty(psi_loc_np.reshape(B_sz * N_ent, K_loc)).reshape(B_sz, N_ent).mean(axis=1)
                sig = 0.45 * sig_o + 0.55 * sig_t
        return next_g_t, next_s_t, next_p_t, z_next, r_hat, d_hat, sig

    def _score_path_b(
        self,
        g0: torch.Tensor,
        s0: torch.Tensor,
        c0: torch.Tensor,
        p0: torch.Tensor,
        z0: torch.Tensor,
        tok_t: torch.Tensor,
        use_rb: bool,
        *,
        need_sigma: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n_act = tok_t.shape[0]
        c1 = c0.expand(n_act, -1, -1)
        g1, s1, p1, z1, r1, d1, sig = self._imagine_step_b(
            g0.expand(n_act, -1), s0.expand(n_act, -1, -1), c1, p0.expand(n_act, -1, -1),
            z0.expand(n_act, -1), tok_t, use_rb=use_rb, need_sigma=need_sigma,
        )
        v1 = self.net.value(z1).numpy().astype(np.float32)

        eff_depth = 1 if self.training_mode else self.rollout_depth_b
        if eff_depth >= 2:
            g1_r = g1.repeat_interleave(n_act, dim=0)
            s1_r = s1.repeat_interleave(n_act, dim=0)
            c1_r = c1.repeat_interleave(n_act, dim=0)
            p1_r = p1.repeat_interleave(n_act, dim=0)
            z1_r = z1.repeat_interleave(n_act, dim=0)
            tok2 = tok_t.repeat(n_act, 1)

            g2, s2, p2, z2, r2, d2, _ = self._imagine_step_b(
                g1_r, s1_r, c1_r, p1_r, z1_r, tok2, use_rb=use_rb, need_sigma=False
            )
            v2_flat = self.net.value(z2).numpy().astype(np.float32)
            q2_flat = r2 + self.gamma * (1.0 - d2) * v2_flat
            q2_mat = q2_flat.reshape(n_act, n_act)

            if eff_depth >= 3:
                K = min(self.beam_per_branch, n_act)
                top_j = np.argpartition(-q2_mat, K - 1, axis=1)[:, :K]
                flat_idx = (np.arange(n_act)[:, None] * n_act + top_j).reshape(-1)
                idx_t = torch.from_numpy(flat_idx)
                B_beam = flat_idx.shape[0]

                _, _, _, z3, r3, d3, _ = self._imagine_step_b(
                    g2[idx_t].repeat_interleave(n_act, dim=0),
                    s2[idx_t].repeat_interleave(n_act, dim=0),
                    c1_r[idx_t].repeat_interleave(n_act, dim=0),
                    p2[idx_t].repeat_interleave(n_act, dim=0),
                    z2[idx_t].repeat_interleave(n_act, dim=0),
                    tok_t.repeat(B_beam, 1),
                    use_rb=use_rb,
                    need_sigma=False,
                )
                v3_flat = self.net.value(z3).numpy().astype(np.float32)
                q3_max = (r3 + self.gamma * (1.0 - d3) * v3_flat).reshape(B_beam, n_act).max(axis=1)

                v2_eff = (1.0 - self.step3_blend_b) * v2_flat[flat_idx] + self.step3_blend_b * q3_max
                q2_backed = r2[flat_idx] + self.gamma * (1.0 - d2[flat_idx]) * v2_eff
                q2_mat_upd = q2_mat.copy()
                q2_mat_upd[np.repeat(np.arange(n_act), K), top_j.reshape(-1)] = q2_backed
                q2_max = q2_mat_upd.max(axis=1)
            else:
                q2_max = q2_mat.max(axis=1)

            v_eff = (1.0 - self.step2_blend_b) * v1 + self.step2_blend_b * q2_max
        else:
            v_eff = v1

        return r1 + self.gamma * (1.0 - d1) * v_eff, sig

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
        g0, x0, c0, p0 = self._parse_batch([obs])
        s0 = self.net.encode_slots(x0)
        z0, hg0, E0 = self.net.evaluate_state(g0, s0, c0, p0)

        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks)
        w_rb = self.rebind_weight
        w_b = self.path_b_weight
        need_sig = not deterministic

        # Prequential Pathway Routing: compute ONLY the active pathway(s) (zero wasted FLOPs!)
        if self.training_mode:
            if w_b >= 0.50:
                scores, sigmas = self._score_path_b(g0, s0, c0, p0, z0, tok_t, use_rb=False, need_sigma=False)
            else:
                scores, sigmas = self._score_path_a(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
        elif w_b <= 0.25:
            scores, sigmas = self._score_path_a(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
        elif w_b >= 0.75:
            scores, sigmas = self._score_path_b(g0, s0, c0, p0, z0, tok_t, use_rb=(w_rb >= 0.50), need_sigma=need_sig)
        else:
            sc_a, sig_a = self._score_path_a(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
            sc_b, sig_b = self._score_path_b(g0, s0, c0, p0, z0, tok_t, use_rb=(w_rb >= 0.50), need_sigma=need_sig)
            scores = (1.0 - w_b) * sc_a + w_b * sc_b
            sigmas = None if (sig_a is None or sig_b is None) else ((1.0 - w_b) * sig_a + w_b * sig_b)

        if (not deterministic) and (sigmas is not None):
            exp_scale = self.explore_bonus / (1.0 + 0.014 * self._fast_steps)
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
        actual_r = float(reward)
        actual_d = 1.0 if done else 0.0
        cur_slots = self.slot_parser(obs)
        nxt_slots = self.slot_parser(next_obs)
        actual_out2 = np.array([actual_r, actual_d], dtype=np.float32)
        tok_t = torch.from_numpy(tok).unsqueeze(0)

        if self.training_mode:
            # Meta-train Path A fast weights online across each pretraining world (matching A6!)
            s_a_snap = self.a_rls_id.S.copy()
            lat_a_snap = self.a_lat2_id.S.copy()
            with torch.no_grad():
                g_pair = torch.from_numpy(np.asarray([cur_slots[0], nxt_slots[0]], dtype=np.float32))
                x_pair = torch.from_numpy(np.asarray([cur_slots[1], nxt_slots[1]], dtype=np.float32))
                c_pair = torch.from_numpy(np.asarray([cur_slots[2], nxt_slots[2]], dtype=np.float32))
                p_pair = torch.from_numpy(np.asarray([cur_slots[3], nxt_slots[3]], dtype=np.float32))
                s_pair = self.net.encode_slots(x_pair)
                ze_pair, hg_pair, E_pair = self.net.evaluate_state(g_pair, s_pair, c_pair, p_pair)
                actual_dz = (ze_pair[1] - ze_pair[0]).numpy().astype(np.float32)
                actual_y_a = np.concatenate([actual_dz, actual_out2]).astype(np.float32)
                pr_a = self.net.forward_path_a(
                    g_pair[0:1], hg_pair[0:1], E_pair[0:1], s_pair[0:1], p_pair[0:1], tok_t, compute_fast_bases=True
                )
                self._update_path_a(
                    pr_a, 0, ze_pair[0:1], tok_t, actual_y_a, self.a_rls_id, self.a_lat2_id, self.a_kv_id
                )

            self._ep_cur.append(cur_slots)
            self._ep_tok.append(tok)
            self._ep_nxt.append(nxt_slots)
            self._ep_fast_Sa.append(s_a_snap)
            self._ep_lat_Sa.append(lat_a_snap)
            self._ep_rewards.append(actual_r)
            self._ep_dones.append(bool(done))
            self._fast_steps += 1
            return

        with torch.no_grad():
            g_pair = torch.from_numpy(np.asarray([cur_slots[0], nxt_slots[0]], dtype=np.float32))
            x_pair = torch.from_numpy(np.asarray([cur_slots[1], nxt_slots[1]], dtype=np.float32))
            c_pair = torch.from_numpy(np.asarray([cur_slots[2], nxt_slots[2]], dtype=np.float32))
            p_pair = torch.from_numpy(np.asarray([cur_slots[3], nxt_slots[3]], dtype=np.float32))
            s_pair = self.net.encode_slots(x_pair)
            ze_pair, hg_pair, E_pair = self.net.evaluate_state(g_pair, s_pair, c_pair, p_pair)

            g_cur, s_cur, c_cur, p_cur = g_pair[0:1], s_pair[0:1], c_pair[0:1], p_pair[0:1]
            ze_cur, hg_cur, E_cur = ze_pair[0:1], hg_pair[0:1], E_pair[0:1]
            s_nxt, ze_nxt = s_pair[1:2], ze_pair[1:2]

            actual_dz_t = ze_pair[1] - ze_pair[0]
            actual_dg_t = g_pair[1] - g_pair[0]
            actual_ds_t = s_pair[1] - s_pair[0]
            actual_dp_t = p_pair[1] - p_pair[0]
            actual_dz = actual_dz_t.numpy().astype(np.float32)
            actual_dg = actual_dg_t.numpy().astype(np.float32)
            actual_ds = actual_ds_t.numpy().astype(np.float32)
            actual_dp = actual_dp_t.numpy().astype(np.float32)
            actual_y_a = np.concatenate([actual_dz, actual_out2]).astype(np.float32)
            D_z = self.net.eval_latent_dim

            # 1. Symmetric Prequential Pathway BMA (`Path A` Holistic vs `Path B` Equivariant Slot)
            # Compare each pathway's BEST hypothesis min(H_id, H_rb) with Huber-capped online generative slot MSE
            # (1.0 * min(s_mse, 0.18)): penalizes irreducible partial-obs/redraw entropy on Grid & Card without
            # over-penalizing transient 1-step opcode jitter on Seq (where adapted s_mse < 0.01)!
            def _eval_path_a_loss(pr_a_dict: dict[str, torch.Tensor], row: int, a_rls, a_kv) -> float:
                fo = a_rls.predict(pr_a_dict["psi_a"][row].numpy())
                if self.enable_kv_memory:
                    fo = fo + a_kv.query(pr_a_dict["key_a"][row : row + 1].numpy())[0]
                p_dz = pr_a_dict["prior_dz"][row].numpy() + fo[:D_z]
                p_r = float(pr_a_dict["prior_rew"][row].item()) + float(fo[D_z])
                p_d = float(np.clip(float(torch.sigmoid(pr_a_dict["done_logit"][row]).item()) + float(fo[D_z + 1]), 0.0, 1.0))
                return float(
                    np.mean((p_dz - actual_dz) ** 2) + 0.5 * ((p_r - actual_r) ** 2 + (p_d - actual_d) ** 2)
                )

            def _eval_path_b_loss(use_rb: bool) -> float:
                _, s_bh, _, z_bh, r_bh, d_bh, _ = self._imagine_step_b(
                    g_cur, s_cur, c_cur, p_cur, ze_cur, tok_t, use_rb=use_rb, need_sigma=False
                )
                p_dz = (z_bh[0] - ze_cur[0]).numpy()
                s_mse = float(np.mean((s_bh[0].numpy() - s_nxt[0].numpy()) ** 2))
                return float(
                    np.mean((p_dz - actual_dz) ** 2)
                    + 0.5 * ((float(r_bh[0]) - actual_r) ** 2 + (float(d_bh[0]) - actual_d) ** 2)
                    + 1.0 * min(s_mse, 0.18)
                )

            path_prior = self._path_prior_logit()

            if self.enable_rebind:
                e_rb_pre = tok_t @ self.fast_E
                e_batch = torch.cat([tok_t, e_rb_pre, self._eye_a_t], dim=0)
                M = 2 + self.action_dim

                pr_a_all = self.net.forward_path_a(
                    g_cur.expand(M, -1), hg_cur.expand(M, -1), E_cur.expand(M, -1, -1),
                    s_cur.expand(M, -1, -1), p_cur.expand(M, -1, -1), e_batch, compute_fast_bases=True,
                )
                pr_b_all = self.net.forward_path_b_dynamics(
                    g_cur.expand(M, -1), s_cur.expand(M, -1, -1), p_cur.expand(M, -1, -1),
                    e_batch, self._rel_edges_t, compute_fast_bases=True,
                )

                loss_path_a = min(
                    _eval_path_a_loss(pr_a_all, 0, self.a_rls_id, self.a_kv_id),
                    _eval_path_a_loss(pr_a_all, 1, self.a_rls_rb, self.a_kv_rb),
                )
                loss_path_b = min(_eval_path_b_loss(False), _eval_path_b_loss(True))
                delta_path = float(np.clip(np.log((loss_path_a + 0.005) / (loss_path_b + 0.005)), -1.5, 1.5))
                self.path_bma_logit = float(
                    np.clip(
                        self.path_bma_decay * self.path_bma_logit
                        + (1.0 - self.path_bma_decay) * path_prior
                        + delta_path,
                        -6.0,
                        6.0,
                    )
                )
                w_b = self.path_b_weight

                # Rebind BMA Gate (`H_id` vs `H_rebind`) evaluated cleanly on active pathway!
                if self.enable_bma_gate:
                    def _loss_ya(p_vec: np.ndarray) -> float:
                        return float(
                            np.mean((p_vec[:D_z] - actual_dz) ** 2)
                            + 0.20 * ((p_vec[D_z] - actual_r) ** 2)
                            + 0.20 * ((p_vec[D_z + 1] - actual_d) ** 2)
                        )

                    def _rebind_preq(row: int, a_rls, a_kv, b_tok, b_copy, b_pcopy, b_glob) -> tuple[float, float]:
                        # Path A exact A6 error (with joint Surprise KV + reward/done terms!)
                        pa_dz = pr_a_all["prior_dz"][row].numpy().astype(np.float32)
                        pa_r = float(pr_a_all["prior_rew"][row].item())
                        pa_d = float(torch.sigmoid(pr_a_all["done_logit"][row]).item())
                        prior_ya = np.concatenate([pa_dz, np.array([pa_r, pa_d], dtype=np.float32)])
                        pred_ya = prior_ya + a_rls.predict(pr_a_all["psi_a"][row].numpy())
                        if self.enable_kv_memory:
                            pred_ya = pred_ya + a_kv.query(pr_a_all["key_a"][row : row + 1].numpy())[0]
                        err_a_p = _loss_ya(prior_ya)
                        err_a_f = _loss_ya(pred_ya)
                        # Path B exact A7 error
                        pb_ds = pr_b_all["prior_ds"][row].numpy()
                        pb_dp = pr_b_all["prior_dp"][row].numpy()
                        pb_dg = pr_b_all["prior_dg"][row].numpy()
                        pred_ds = pb_ds + (pr_b_all["x_copy"][row].numpy() @ b_copy.S).squeeze(-1) + (pr_b_all["psi_local"][row].numpy() @ b_tok.S)
                        pred_dp = pb_dp + (pr_b_all["x_pcopy"][row].numpy() @ b_pcopy.S).squeeze(-1)
                        pred_dg = pb_dg + (pr_b_all["psi_glob"][row].numpy() @ b_glob.S)
                        err_b_p = float(np.mean((pb_ds - actual_ds) ** 2) + np.mean((pb_dp - actual_dp) ** 2) + 0.5 * np.mean((pb_dg - actual_dg) ** 2))
                        err_b_f = float(np.mean((pred_ds - actual_ds) ** 2) + np.mean((pred_dp - actual_dp) ** 2) + 0.5 * np.mean((pred_dg - actual_dg) ** 2))
                        return (1.0 - w_b) * err_a_f + w_b * err_b_f, (1.0 - w_b) * err_a_p + w_b * err_b_p

                    full_i, prior_i = _rebind_preq(0, self.a_rls_id, self.a_kv_id, self.b_tok_id, self.b_copy_id, self.b_pcopy_id, self.b_glob_id)
                    full_r, prior_r = _rebind_preq(1, self.a_rls_rb, self.a_kv_rb, self.b_tok_rb, self.b_copy_rb, self.b_pcopy_rb, self.b_glob_rb)
                    delta_rb = float(np.clip((0.5 * (full_i - full_r) + 0.5 * (prior_i - prior_r)) / self.bma_temp, -2.0, 2.0))
                    self.bma_logit = float(
                        np.clip(
                            self.bma_decay * self.bma_logit
                            + (1.0 - self.bma_decay) * self.bma_prior_logit
                            + delta_rb,
                            -6.0,
                            6.0,
                        )
                    )

                # Closed-form Pure BMA of Log-Evidences (exact A6 Path A + exact A7 Path B, GoF-Gated!)
                err_a_dz = ((pr_a_all["prior_dz"][2:] - actual_dz_t.unsqueeze(0)) ** 2).mean(dim=-1).numpy()
                err_a_r = (pr_a_all["prior_rew"][2:].numpy() - actual_r) ** 2
                err_a = err_a_dz + 0.05 * err_a_r
                min_a = float(err_a.min())
                fit_a = float(np.exp(-min_a / 0.25))
                log_ev_a = -fit_a * (err_a - min_a) / self.rebind_temp

                err_b_ds = ((pr_b_all["prior_ds"][2:] - actual_ds_t.unsqueeze(0)) ** 2).mean(dim=(1, 2)).numpy()
                err_b_dp = ((pr_b_all["prior_dp"][2:] - actual_dp_t.unsqueeze(0)) ** 2).mean(dim=(1, 2)).numpy()
                err_b_dg = ((pr_b_all["prior_dg"][2:] - actual_dg_t.unsqueeze(0)) ** 2).mean(dim=-1).numpy()
                err_b = err_b_ds + err_b_dp + 0.5 * err_b_dg
                min_b = float(err_b.min())
                fit_b = float(np.exp(-min_b / 0.12))
                log_ev_b = -fit_b * (err_b - min_b) / self.rebind_temp

                w_b_ev = (w_b * fit_b) / max((1.0 - w_b) * fit_a + w_b * fit_b, 1e-4)
                log_ev = (1.0 - w_b_ev) * log_ev_a + w_b_ev * log_ev_b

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

                # Update Pathway A (both H_id and H_rebind)
                self._update_path_a(pr_a_all, 0, ze_cur, tok_t, actual_y_a, self.a_rls_id, self.a_lat2_id, self.a_kv_id)
                e_rb = tok_t @ self.fast_E
                pr_a_rb = self.net.forward_path_a(g_cur, hg_cur, E_cur, s_cur, p_cur, e_rb, compute_fast_bases=True)
                self._update_path_a(pr_a_rb, 0, ze_cur, e_rb, actual_y_a, self.a_rls_rb, self.a_lat2_rb, self.a_kv_rb)

                # Update Pathway B (always active when competitive, during warmup, or when slow prior favors Path B)
                if w_b >= 0.08 or self._fast_steps < 24 or path_prior > -0.3:
                    out_b_id = self.net.forward_path_b_outcome(
                        ze_cur, ze_nxt, s_cur, s_nxt, pr_b_all["rel"][0:1], tok_t
                    )
                    self._update_path_b(
                        pr_b_all, 0, out_b_id, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.b_tok_id, self.b_copy_id, self.b_pcopy_id, self.b_glob_id, self.b_out_id, self.b_kv_id,
                    )
                    pr_b_rb = self.net.forward_path_b_dynamics(g_cur, s_cur, p_cur, e_rb, self._rel_edges_t, compute_fast_bases=True)
                    out_b_rb = self.net.forward_path_b_outcome(
                        ze_cur, ze_nxt, s_cur, s_nxt, pr_b_rb["rel"], e_rb
                    )
                    self._update_path_b(
                        pr_b_rb, 0, out_b_rb, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.b_tok_rb, self.b_copy_rb, self.b_pcopy_rb, self.b_glob_rb, self.b_out_rb, self.b_kv_rb,
                    )
            else:
                pr_a = self.net.forward_path_a(g_cur, hg_cur, E_cur, s_cur, p_cur, tok_t, compute_fast_bases=True)
                loss_path_a = _eval_path_a_loss(pr_a, 0, self.a_rls_id, self.a_kv_id)
                loss_path_b = _eval_path_b_loss(False)
                delta_path = float(np.clip(np.log((loss_path_a + 0.005) / (loss_path_b + 0.005)), -1.5, 1.5))
                self.path_bma_logit = float(
                    np.clip(
                        self.path_bma_decay * self.path_bma_logit
                        + (1.0 - self.path_bma_decay) * path_prior
                        + delta_path,
                        -6.0,
                        6.0,
                    )
                )
                w_b = self.path_b_weight
                self._update_path_a(pr_a, 0, ze_cur, tok_t, actual_y_a, self.a_rls_id, self.a_lat2_id, self.a_kv_id)
                if w_b >= 0.08 or self._fast_steps < 24 or path_prior > -0.3:
                    pr_b = self.net.forward_path_b_dynamics(g_cur, s_cur, p_cur, tok_t, self._rel_edges_t, compute_fast_bases=True)
                    out_b = self.net.forward_path_b_outcome(ze_cur, ze_nxt, s_cur, s_nxt, pr_b["rel"], tok_t)
                    self._update_path_b(
                        pr_b, 0, out_b, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.b_tok_id, self.b_copy_id, self.b_pcopy_id, self.b_glob_id, self.b_out_id, self.b_kv_id,
                    )

        self._fast_steps += 1

    def _update_path_a(
        self,
        pr_a: dict[str, torch.Tensor],
        row: int,
        ze_cur: torch.Tensor,
        e_t: torch.Tensor,
        actual_y: np.ndarray,
        rls: _BlockSPDLinearRLS,
        rls_lat2: _SPDLinearRLS,
        kv: _SurpriseKVMemory,
    ) -> None:
        D_z = self.net.eval_latent_dim
        prior_y = np.concatenate(
            [
                pr_a["prior_dz"][row].numpy().astype(np.float32),
                np.array(
                    [float(pr_a["prior_rew"][row].item()), float(torch.sigmoid(pr_a["done_logit"][row]).item())],
                    dtype=np.float32,
                ),
            ]
        )
        psi = pr_a["psi_a"][row].numpy()
        key = pr_a["key_a"][row].numpy()
        err = actual_y - (prior_y + rls.predict(psi))
        shock = max(abs(float(err[D_z])), abs(float(err[D_z + 1])))
        if self.enable_kv_memory and (not self.training_mode) and shock >= 0.45:
            # Protect global action intercept from single-entity lethal shocks; credit c_a + conj_ae!
            psi_loc = psi.copy()
            psi_loc[: self.action_dim] *= 0.15
            rls.update(psi_loc, err)
        else:
            rls.update(psi, err)

        if self.enable_kv_memory and (not self.training_mode):
            post_res = actual_y - (prior_y + rls.predict(psi))
            post_shock = max(
                abs(float(post_res[D_z])),
                abs(float(post_res[D_z + 1])),
                float(np.sqrt(np.mean(post_res[:D_z] ** 2))),
            )
            kv.observe(key, post_res, shock_mag=post_shock)

        # Update Path A Step-2 latent transition RLS
        p_dz2, p_r2, p_d2_l, psi2 = self.net.forward_path_a_step2(ze_cur, e_t)
        prior_y2 = np.concatenate(
            [
                p_dz2[0].numpy().astype(np.float32),
                np.array([float(p_r2[0].item()), float(torch.sigmoid(p_d2_l[0]).item())], dtype=np.float32),
            ]
        )
        psi2_np = psi2[0].numpy()
        rls_lat2.update(psi2_np, actual_y - (prior_y2 + rls_lat2.predict(psi2_np)))

    def _update_path_b(
        self,
        pr_b: dict[str, torch.Tensor],
        row: int,
        out_b: dict[str, torch.Tensor],
        actual_ds: np.ndarray,
        actual_dp: np.ndarray,
        actual_dg: np.ndarray,
        actual_out2: np.ndarray,
        tok_rls: _BlockSPDLinearRLS,
        copy_rls: _BlockSPDLinearRLS,
        pcopy_rls: _BlockSPDLinearRLS,
        glob_rls: _BlockSPDLinearRLS,
        out_rls: _BlockSPDLinearRLS,
        kv: _SurpriseKVMemory,
    ) -> None:
        pds = pr_b["prior_ds"][row].numpy()
        xc = pr_b["x_copy"][row].numpy()
        pl = pr_b["psi_local"][row].numpy()
        N, Ds = actual_ds.shape

        pred_ds_loc = pl @ tok_rls.S
        for i in range(N):
            for d in range(Ds):
                x_vec = xc[i, d]
                if float(np.dot(x_vec, x_vec)) > 1e-6:
                    pred_c = float(np.dot(x_vec, copy_rls.S[:, 0]))
                    err_c = float(actual_ds[i, d] - (pds[i, d] + pred_ds_loc[i, d] + pred_c))
                    copy_rls.update(x_vec, np.array([err_c], dtype=np.float32))

        pred_ds_copy = (xc @ copy_rls.S).squeeze(-1)
        for i in range(N):
            err_i = actual_ds[i] - (pds[i] + pred_ds_copy[i] + (pl[i] @ tok_rls.S))
            tok_rls.update(pl[i], err_i)

        pdp = pr_b["prior_dp"][row].numpy()
        xpc = pr_b["x_pcopy"][row].numpy()
        Dp = actual_dp.shape[1]
        if float(np.max(np.abs(actual_dp - pdp))) > 1e-5 or float(np.max(np.abs(pcopy_rls.S))) > 1e-5:
            for i in range(N):
                for d in range(Dp):
                    xp_vec = xpc[i, d]
                    if float(np.dot(xp_vec, xp_vec)) > 1e-6:
                        pred_pc = float(np.dot(xp_vec, pcopy_rls.S[:, 0]))
                        err_pc = float(actual_dp[i, d] - (pdp[i, d] + pred_pc))
                        pcopy_rls.update(xp_vec, np.array([err_pc], dtype=np.float32))

        pdg = pr_b["prior_dg"][row].numpy()
        pg = pr_b["psi_glob"][row].numpy()
        glob_rls.update(pg, actual_dg - (pdg + glob_rls.predict(pg)))

        po = np.array(
            [float(out_b["prior_rew"][0].item()), float(torch.sigmoid(out_b["done_logit"][0]).item())],
            dtype=np.float32,
        )
        psi_o = out_b["psi_b_out"][0].numpy()
        key_o = out_b["key_b_out"][0].numpy()
        err_o = actual_out2 - (po + out_rls.predict(psi_o))
        shock = max(abs(float(err_o[0])), abs(float(err_o[1])))
        if self.enable_kv_memory and shock >= 0.45:
            psi_loc = psi_o.copy()
            psi_loc[: self.action_dim] *= 0.10
            out_rls.update(psi_loc, err_o)
        else:
            out_rls.update(psi_o, err_o)

        if self.enable_kv_memory:
            post_res = actual_out2 - (po + out_rls.predict(psi_o))
            kv.observe(key_o, post_res, shock_mag=max(abs(float(post_res[0])), abs(float(post_res[1]))))

    def _append_replay(
        self,
        cur: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        tok: np.ndarray,
        nxt: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        fast_Sa: np.ndarray,
        lat_Sa: np.ndarray,
        reward: float,
        done: bool,
        mc_ret: float,
    ) -> None:
        g, x, c, p = cur
        ng, nx, nc, np_ = nxt
        if len(self._rep_g) >= self.replay_capacity:
            idx = int(self.rng.integers(0, len(self._rep_g)))
            self._rep_g[idx], self._rep_x[idx], self._rep_c[idx], self._rep_p[idx] = g, x, c, p
            self._rep_tok[idx] = tok
            self._rep_ng[idx], self._rep_nx[idx], self._rep_nc[idx], self._rep_np[idx] = ng, nx, nc, np_
            self._rep_fast_Sa[idx] = fast_Sa
            self._rep_lat_Sa[idx] = lat_Sa
            self._rep_reward[idx] = reward
            self._rep_done[idx] = done
            self._rep_mc_ret[idx] = mc_ret
        else:
            self._rep_g.append(g)
            self._rep_x.append(x)
            self._rep_c.append(c)
            self._rep_p.append(p)
            self._rep_tok.append(tok)
            self._rep_ng.append(ng)
            self._rep_nx.append(nx)
            self._rep_nc.append(nc)
            self._rep_np.append(np_)
            self._rep_fast_Sa.append(fast_Sa)
            self._rep_lat_Sa.append(lat_Sa)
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
                self._ep_cur[t], self._ep_tok[t], self._ep_nxt[t],
                self._ep_fast_Sa[t], self._ep_lat_Sa[t],
                self._ep_rewards[t], self._ep_dones[t], mc_returns[t],
            )
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_fast_Sa.clear()
        self._ep_lat_Sa.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_g) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        batch_size = 128
        n_rep = len(self._rep_g)
        tau = self.expectile_tau
        D_z = self.net.eval_latent_dim

        for step_idx in range(5):
            idx = self.rng.integers(0, n_rep, size=min(batch_size, n_rep))
            B = len(idx)
            g_cur = torch.from_numpy(np.asarray([self._rep_g[int(i)] for i in idx], dtype=np.float32))
            x_cur = torch.from_numpy(np.asarray([self._rep_x[int(i)] for i in idx], dtype=np.float32))
            c_cur = torch.from_numpy(np.asarray([self._rep_c[int(i)] for i in idx], dtype=np.float32))
            p_cur = torch.from_numpy(np.asarray([self._rep_p[int(i)] for i in idx], dtype=np.float32))
            g_nxt = torch.from_numpy(np.asarray([self._rep_ng[int(i)] for i in idx], dtype=np.float32))
            x_nxt = torch.from_numpy(np.asarray([self._rep_nx[int(i)] for i in idx], dtype=np.float32))
            c_nxt = torch.from_numpy(np.asarray([self._rep_nc[int(i)] for i in idx], dtype=np.float32))
            p_nxt = torch.from_numpy(np.asarray([self._rep_np[int(i)] for i in idx], dtype=np.float32))
            tok_t = torch.from_numpy(np.asarray([self._rep_tok[int(i)] for i in idx], dtype=np.float32))
            Sa_t = torch.from_numpy(np.asarray([self._rep_fast_Sa[int(i)] for i in idx], dtype=np.float32))
            Sla_t = torch.from_numpy(np.asarray([self._rep_lat_Sa[int(i)] for i in idx], dtype=np.float32))
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32)

            s_both = self.net.encode_slots(torch.cat([x_cur, x_nxt], dim=0))
            ze_both, hg_both, E_both = self.net.evaluate_state(
                torch.cat([g_cur, g_nxt], dim=0),
                s_both,
                torch.cat([c_cur, c_nxt], dim=0),
                torch.cat([p_cur, p_nxt], dim=0),
            )
            s_cur, s_nxt = s_both[:B], s_both[B:]
            ze_cur, ze_nxt = ze_both[:B], ze_both[B:]
            hg_cur, E_cur = hg_both[:B], E_both[:B]

            with torch.no_grad():
                s_both_ema = self.ema_net.encode_slots(torch.cat([x_cur, x_nxt], dim=0))
                ze_both_ema, _, _ = self.ema_net.evaluate_state(
                    torch.cat([g_cur, g_nxt], dim=0),
                    s_both_ema,
                    torch.cat([c_cur, c_nxt], dim=0),
                    torch.cat([p_cur, p_nxt], dim=0),
                )
                ze_cur_ema, ze_nxt_ema = ze_both_ema[:B], ze_both_ema[B:]
                dz_target = ze_nxt_ema - ze_cur_ema
                v_next_ema = self.ema_net.value(ze_nxt_ema)
                td_target = r_t + self.gamma * (1.0 - done_t) * v_next_ema
                val_target = 0.50 * mc_t + 0.50 * td_target

            # 1. Shared Expectile Optimal Value Loss V*(z_eval)
            v_cur = self.net.value(ze_cur)
            diff = val_target - v_cur
            exp_w = torch.where(diff > 0.0, tau, 1.0 - tau) * 2.0
            loss_val = (exp_w * F.smooth_l1_loss(v_cur, val_target, reduction="none")).mean()

            # 2. Full-Rank Orthogonal Slot Anchor
            loss_slot_rec = F.mse_loss(self.net.slot_dec(s_cur), x_cur)
            s_flat = s_cur.reshape(-1, self.net.slot_dim)
            s_cent = s_flat - s_flat.mean(dim=0, keepdim=True)
            cov_s = (s_cent.T @ s_cent) / max(1, s_flat.shape[0] - 1)
            off_diag = cov_s - torch.diag(torch.diag(cov_s))
            loss_slot_orth = (off_diag ** 2).mean()

            # 3. Pathway A (EXACT A6 Meta-Learning + Manifold Alignment + Value-Imagination Consistency + Entity Bottleneck!)
            dg_tgt = g_nxt - g_cur
            pr_a = self.net.forward_path_a(
                g_cur, hg_cur, E_cur, s_cur, p_cur, tok_t, compute_fast_bases=True, compute_aux=True
            )
            fast_a = torch.einsum("bk,bkd->bd", pr_a["psi_a"], Sa_t)
            adapted_dz = pr_a["prior_dz"] + fast_a[:, :D_z]
            adapted_rew = pr_a["prior_rew"] + fast_a[:, D_z]
            adapted_done = torch.clamp(torch.sigmoid(pr_a["done_logit"]) + fast_a[:, D_z + 1], 0.0, 1.0)

            loss_a_dz = 0.5 * F.mse_loss(pr_a["prior_dz"], dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)
            loss_a_rew = 0.5 * F.smooth_l1_loss(pr_a["prior_rew"], r_t) + 0.5 * F.smooth_l1_loss(adapted_rew, r_t)
            loss_a_done = 0.65 * F.binary_cross_entropy_with_logits(pr_a["done_logit"], done_t) + 0.35 * F.mse_loss(
                adapted_done, done_t
            )
            # Pure Entity Information-Bottleneck Grounding (both gated c_a & pure geometric c_pos -> ZERO content-saliency cheat!)
            loss_ent_dg = 0.70 * F.smooth_l1_loss(pr_a["ent_dg"], dg_tgt) + 0.30 * F.smooth_l1_loss(
                pr_a["ent_dg_pos"], dg_tgt
            )
            loss_ent_rew = 0.70 * F.smooth_l1_loss(pr_a["ent_rew"], r_t) + 0.30 * F.smooth_l1_loss(
                pr_a["ent_rew_pos"], r_t
            )
            loss_ent_done = 0.70 * F.binary_cross_entropy_with_logits(
                pr_a["ent_done_logit"], done_t
            ) + 0.30 * F.binary_cross_entropy_with_logits(pr_a["ent_done_pos"], done_t)

            lp_dz, lp_rew, lp_done_l, lpsi = self.net.forward_path_a_step2(ze_cur, tok_t)
            lfast = torch.einsum("bk,bkd->bd", lpsi, Sla_t)
            lad_dz = lp_dz + lfast[:, :D_z]
            lad_rew = lp_rew + lfast[:, D_z]
            loss_a_lat_dz = 0.5 * F.mse_loss(lp_dz, dz_target) + 0.5 * F.mse_loss(lad_dz, dz_target)
            loss_a_lat_rew = 0.5 * F.smooth_l1_loss(lp_rew, r_t) + 0.5 * F.smooth_l1_loss(lad_rew, r_t)
            loss_a_lat_done = F.binary_cross_entropy_with_logits(lp_done_l, done_t)

            loss_enc_align = F.mse_loss(ze_nxt - ze_cur, adapted_dz.detach())

            non_done = done_t < 0.5
            if non_done.any():
                v_imag1 = self.net.value(ze_cur.detach()[non_done] + adapted_dz[non_done])
                v_imag2 = self.net.value(ze_cur.detach()[non_done] + lad_dz[non_done])
                loss_val_imag = 0.65 * F.smooth_l1_loss(v_imag1, v_next_ema[non_done]) + 0.35 * F.smooth_l1_loss(
                    v_imag2, v_next_ema[non_done]
                )
            else:
                loss_val_imag = torch.tensor(0.0)

            # 4. Pathway B (Equivariant Per-Entity Slots + Role Copy + Global + Invariant Next-State Outcome)
            # Detach s_cur into Path B dynamics so random deck draws/partial tiles NEVER corrupt shared slot_enc!
            s_cur_det = s_cur.detach()
            s_nxt_det = s_nxt.detach()
            pr_b = self.net.forward_path_b_dynamics(
                g_cur, s_cur_det, p_cur, tok_t, self._rel_edges_t, compute_fast_bases=False
            )
            loss_b_ds = F.mse_loss(pr_b["prior_ds"], s_nxt_det - s_cur_det)
            loss_b_dp = F.mse_loss(pr_b["prior_dp"], p_nxt - p_cur)
            loss_b_dg = F.mse_loss(pr_b["prior_dg"], dg_tgt)

            out_b = self.net.forward_path_b_outcome(
                ze_cur, ze_nxt, s_cur_det, s_nxt_det, pr_b["rel"].detach(), tok_t, compute_fast_bases=False
            )
            loss_b_rew = F.smooth_l1_loss(out_b["prior_rew"], r_t)
            loss_b_done = F.binary_cross_entropy_with_logits(out_b["done_logit"], done_t)

            rel = pr_b["rel"]
            rel_ent = -(rel * torch.log(rel.clamp_min(1e-6))).sum(dim=-1).mean()
            rel_mean = rel.mean(dim=(0, 1))
            rel_bal = (rel_mean * torch.log(rel_mean.clamp_min(1e-6))).sum()
            loss_rel = 0.08 * rel_ent + 0.12 * rel_bal

            beta = pr_b["beta"]
            beta_ent = -(beta * torch.log(beta.clamp_min(1e-6))).sum(dim=-1).mean()
            beta_mean = beta.mean(dim=0)
            beta_bal = (beta_mean * torch.log(beta_mean.clamp_min(1e-6))).sum(dim=-1).mean()
            loss_beta = 0.08 * beta_ent + 0.15 * beta_bal

            loss_vic = _vicreg_loss(ze_cur)

            # Calibrate frozen slow-prior Pathway A vs Pathway B prequential errors on the SAME z_eval_next target!
            if step_idx == 4:
                with torch.no_grad():
                    m_cal = min(B, 48)
                    dz_cur_net = (ze_nxt[:m_cal] - ze_cur[:m_cal]).detach()
                    err_a_now = float(
                        ((pr_a["prior_dz"][:m_cal] - dz_cur_net) ** 2).mean().item()
                        + 0.5 * ((pr_a["prior_rew"][:m_cal] - r_t[:m_cal]) ** 2).mean().item()
                        + 0.5 * ((torch.sigmoid(pr_a["done_logit"][:m_cal]) - done_t[:m_cal]) ** 2).mean().item()
                    )
                    g_b_hat = (g_cur[:m_cal] + pr_b["prior_dg"][:m_cal]).clamp(-2.0, 2.0)
                    s_b_hat = F.normalize(s_cur_det[:m_cal] + pr_b["prior_ds"][:m_cal], p=2, dim=-1, eps=1e-5)
                    p_b_hat = (p_cur[:m_cal] + pr_b["prior_dp"][:m_cal]).clamp(-1.5, 1.5)
                    ze_b_hat, _, _ = self.net.evaluate_state(g_b_hat, s_b_hat, c_cur[:m_cal], p_b_hat)
                    out_b_hat = self.net.forward_path_b_outcome(
                        ze_cur[:m_cal], ze_b_hat, s_cur_det[:m_cal], s_b_hat, pr_b["rel"][:m_cal], tok_t[:m_cal],
                        compute_fast_bases=False,
                    )
                    slot_mse_b = float(((s_b_hat - s_nxt_det[:m_cal]) ** 2).mean().item())
                    err_b_now = float(
                        (((ze_b_hat - ze_cur[:m_cal]) - dz_cur_net) ** 2).mean().item()
                        + 0.5 * ((out_b_hat["prior_rew"] - r_t[:m_cal]) ** 2).mean().item()
                        + 0.5 * ((torch.sigmoid(out_b_hat["done_logit"]) - done_t[:m_cal]) ** 2).mean().item()
                    )
                    self.net.ema_path_err[0].mul_(0.78).add_(err_a_now, alpha=0.22)
                    self.net.ema_path_err[1].mul_(0.78).add_(err_b_now, alpha=0.22)
                    self.net.ema_slot_mse.mul_(0.78).add_(slot_mse_b, alpha=0.22)

            loss = (
                2.0 * loss_val
                + 1.6 * loss_slot_rec
                + 0.35 * loss_slot_orth
                + 1.1 * loss_a_dz
                + 1.6 * loss_ent_dg
                + 0.90 * loss_ent_rew
                + 0.45 * loss_ent_done
                + 1.2 * loss_a_rew
                + 0.45 * loss_a_done
                + 0.45 * loss_a_lat_dz
                + 0.50 * loss_a_lat_rew
                + 0.25 * loss_a_lat_done
                + 0.45 * loss_enc_align
                + 0.75 * loss_val_imag
                + 2.5 * loss_b_ds
                + 2.0 * loss_b_dp
                + 1.2 * loss_b_dg
                + 1.2 * loss_b_rew
                + 0.50 * loss_b_done
                + loss_rel
                + loss_beta
                + 0.25 * loss_vic
            )

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()

        with torch.no_grad():
            for tp, param in zip(self.ema_net.parameters(), self.net.parameters()):
                tp.mul_(0.92).add_(param, alpha=0.08)

    def clone(self) -> EquivariantSlotCDVAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        for lst in (
            cloned._rep_g, cloned._rep_x, cloned._rep_c, cloned._rep_p, cloned._rep_tok,
            cloned._rep_ng, cloned._rep_nx, cloned._rep_nc, cloned._rep_np,
            cloned._rep_fast_Sa, cloned._rep_lat_Sa,
            cloned._rep_reward, cloned._rep_done, cloned._rep_mc_ret,
        ):
            lst.clear()
        cloned.reset_fast_state()
        return cloned
