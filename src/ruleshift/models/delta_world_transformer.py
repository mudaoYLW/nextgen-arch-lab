r"""A9: Scalable Tri-Memory Equivariant Delta-World Transformer (`DeltaWorldTransformerAgent`).

Next-generation Bitter-Lesson refactoring of `A8.1` designed from first principles to scale
cleanly from `22K` parameters all the way to `5M+` parameters (and `A = 64+`, `N = 64+` entities)
on both CPU and GPU (NVIDIA L4/A100/H100), eliminating ALL FOUR scaling bottlenecks of `A8.1`:

1. **ZERO Kronecker $O((R \cdot A \cdot D_s)^2)$ Explosion -> Tri-Memory Architecture**:
   - **Neocortex (Slow Weights, `0.0` test-time drift)**: Stacked `GatedEntityBlock` Transformer
     (`Pre-RMSNorm + QK-Norm + G1 Output Gate + SwiGLU`) + unit-sphere `slot_enc` + Expectile `V_slow(z)`.
   - **Prefrontal Scratchpad (`KalmanDeltaMemory`, pure PyTorch Block-Woodbury, $O(H \cdot d_k^2)$)**:
     Factorized linear/additive keys (`[e_tilde, s_i]`, dim `D_a + D_s`, NEVER `R * A * D_s`!) +
     relative-edge scalar peer transport (`m_i - s_i`) provide 1-shot zero-shot compositional
     generalization across unseen `(entity, action)` pairs with exact permutation-equivariant
     Block-Woodbury updates (ZERO Python entity loops!). Also supports `fast_rule_mode="gdn_1st"`
     (1st-order Gated DeltaNet) for controlled theoretical ablations.
   - **Hippocampal Index (`EpisodicAttentionMemory`, pure PyTorch infinite-rank RBF/Softmax KV)**:
     Stores ONLY post-scratchpad entity transition residuals keyed by normalized `[rel_i, s_i, e_tilde]`
     (`dim = R + D_s + D_a`, LINEAR in width `D`, ZERO rank ceiling!). Solves arbitrary nonlinear
     Galois algebras (F_5, F_11, F_13, ...) and complex card/relic synergies in 1 shot while
     performing exact count-weighted Bayes denoising under 50% noise (`E4`).

2. **ZERO Discrete $A \times A$ Action Table -> Continuous Embedding Rebinding (`ContinuousActionRebinder`)**:
   - Single $D_a \times D_a$ Kalman-Delta matrix `W_E` initialized to `I`, updated via GoF-weighted
     posterior canonical action prototype target `e_star = sum_j p_j u_j` — works identically for
     discrete actions, semantic card embeddings, or continuous control vectors!

3. **Top-K Pruned Multi-Step Imagination (`max_branch_a`)**:
   - Caps Step-2/Step-3 expansion width at `min(n_legal, max_branch_a)` using Step-1 Q-rankings so
     planning scales cleanly as $O(A + K \cdot A)$ even for `A = 32..128` actions!

4. **100% Pure PyTorch (`device`-agnostic CPU/CUDA) + Unified Scale Presets (`tiny` ~23K -> `xl` ~5M)**:
   - Every fast-memory state (`M, P, W_E, KV`) lives natively as PyTorch tensors on `self.device`.
   - Zero `WorldLaw` leakage, zero `deltas` usage, zero test-time autograd, exact `0.0` slow drift.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.agent import BaseAgent
from ruleshift.env import NUM_ACTIONS, OBS_DIM
from ruleshift.models.entity_triple_fast_cdv import GatedEntityBlock
from ruleshift.models.equivariant_slot_cdv import (
    card_obs_to_slots,
    card_slot_edges,
    grid_obs_to_slots,
    grid_slot_edges,
    seq_obs_to_slots,
    seq_slot_edges,
)
from ruleshift.models.latent_cdv import _vicreg_loss
from ruleshift.models.universal_latent_cdv import default_onehot_action_encoder


# ---------------------------------------------------------------------------
# Scalable Architecture Config Presets (`tiny` 22K -> `xl` 5M params)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeltaWorldConfig:
    """Clean width/depth scaling configuration for `DeltaWorldNet`."""

    slot_dim: int = 8
    d_model: int = 24
    num_heads: int = 2
    num_layers: int = 1
    ffn_mult: int = 2
    conj_dim: int = 8
    num_rel_gates: int = 3
    num_peer_heads: int = 2
    eval_latent_dim: int = 18
    dir_hidden: int = 30
    dir_nl_dim: int = 8
    lat2_hidden: int = 26
    lat2_nl_dim: int = 8
    tok_hidden: int = 24
    pos_hidden: int = 14
    glob_hidden: int = 20
    trans_hidden: int = 24
    trans_nl_dim: int = 8
    val_hidden: int = 34
    cross_pos_dim: int = 12
    ent_bottle_dg_hidden: int = 16
    ent_bottle_out_hidden: int = 12
    kv_capacity_ent: int = 384
    kv_capacity_hol: int = 64

    @classmethod
    def from_scale(cls, scale: str = "tiny") -> DeltaWorldConfig:
        s = scale.lower()
        if s == "tiny":
            return cls()
        if s == "small":
            return cls(
                slot_dim=16,
                d_model=64,
                num_heads=4,
                num_layers=2,
                ffn_mult=2,
                conj_dim=16,
                num_rel_gates=4,
                num_peer_heads=3,
                eval_latent_dim=32,
                dir_hidden=64,
                dir_nl_dim=16,
                lat2_hidden=48,
                lat2_nl_dim=12,
                tok_hidden=48,
                pos_hidden=28,
                glob_hidden=40,
                trans_hidden=48,
                trans_nl_dim=12,
                val_hidden=64,
                cross_pos_dim=24,
                ent_bottle_dg_hidden=32,
                ent_bottle_out_hidden=24,
                kv_capacity_ent=512,
                kv_capacity_hol=96,
            )
        if s == "medium":
            return cls(
                slot_dim=24,
                d_model=128,
                num_heads=4,
                num_layers=3,
                ffn_mult=2,
                conj_dim=24,
                num_rel_gates=6,
                num_peer_heads=4,
                eval_latent_dim=48,
                dir_hidden=112,
                dir_nl_dim=24,
                lat2_hidden=88,
                lat2_nl_dim=16,
                tok_hidden=88,
                pos_hidden=48,
                glob_hidden=72,
                trans_hidden=88,
                trans_nl_dim=16,
                val_hidden=112,
                cross_pos_dim=32,
                ent_bottle_dg_hidden=48,
                ent_bottle_out_hidden=32,
                kv_capacity_ent=768,
                kv_capacity_hol=128,
            )
        if s == "large":
            return cls(
                slot_dim=32,
                d_model=224,
                num_heads=8,
                num_layers=4,
                ffn_mult=2,
                conj_dim=32,
                num_rel_gates=6,
                num_peer_heads=4,
                eval_latent_dim=64,
                dir_hidden=192,
                dir_nl_dim=32,
                lat2_hidden=144,
                lat2_nl_dim=24,
                tok_hidden=144,
                pos_hidden=72,
                glob_hidden=112,
                trans_hidden=144,
                trans_nl_dim=24,
                val_hidden=192,
                cross_pos_dim=48,
                ent_bottle_dg_hidden=64,
                ent_bottle_out_hidden=48,
                kv_capacity_ent=1024,
                kv_capacity_hol=160,
            )
        if s == "xl":
            return cls(
                slot_dim=48,
                d_model=384,
                num_heads=8,
                num_layers=5,
                ffn_mult=2,
                conj_dim=48,
                num_rel_gates=8,
                num_peer_heads=4,
                eval_latent_dim=96,
                dir_hidden=320,
                dir_nl_dim=48,
                lat2_hidden=240,
                lat2_nl_dim=32,
                tok_hidden=240,
                pos_hidden=112,
                glob_hidden=192,
                trans_hidden=240,
                trans_nl_dim=32,
                val_hidden=320,
                cross_pos_dim=64,
                ent_bottle_dg_hidden=96,
                ent_bottle_out_hidden=64,
                kv_capacity_ent=1536,
                kv_capacity_hol=256,
            )
        raise ValueError(f"Unknown scale preset: {scale!r}. Expected tiny/small/medium/large/xl.")


# ---------------------------------------------------------------------------
# Pure-PyTorch Scalable Fast-Memory Primitives (CPU & CUDA Native!)
# ---------------------------------------------------------------------------

class KalmanDeltaMemory:
    """Pure-PyTorch Multi-Head Exact Block-Woodbury Kalman-Delta Fast Memory (`O(H * d_k^2)`).

    Supports BOTH:
      - `mode="kalman"`: Exact permutation-equivariant second-order Block-Woodbury / Joseph-stabilized
        Kalman-Delta update across arbitrary chunk size `N` in ONE batched `torch.linalg.solve`!
      - `mode="gdn_1st"`: Pure 1st-order Gated DeltaNet (`M <- alpha M + beta (v - M k) k^T / (1 + ||k||^2)`),
        included for clean head-to-head theoretical ablations on the exact same architecture.
    """

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        val_dim: int,
        block_dims: tuple[int, ...] | None = None,
        block_lams: tuple[float, ...] | None = None,
        lam: float = 0.25,
        gamma: float = 0.996,
        mode: str = "kalman",
        gdn_beta: float = 0.45,
        device: torch.device | str = "cpu",
    ) -> None:
        self.H = int(num_heads)
        self.dk = int(key_dim)
        self.dv = int(val_dim)
        self.gamma = float(gamma)
        self.mode = str(mode)
        self.gdn_beta = float(gdn_beta)
        self.device = torch.device(device)

        diag_inv = torch.full((self.dk,), 1.0 / max(lam, 1e-4), dtype=torch.float32, device=self.device)
        if block_dims is not None and block_lams is not None:
            assert sum(block_dims) == self.dk, f"block_dims {block_dims} != key_dim {self.dk}"
            offset = 0
            for dim, b_lam in zip(block_dims, block_lams):
                diag_inv[offset : offset + dim] = 1.0 / max(float(b_lam), 1e-4)
                offset += dim
        self._p0_diag = diag_inv
        self._eye_dk = torch.eye(self.dk, dtype=torch.float32, device=self.device)
        self.M = torch.zeros(self.H, self.dv, self.dk, dtype=torch.float32, device=self.device)
        self.P = torch.diag(self._p0_diag).unsqueeze(0).expand(self.H, -1, -1).clone()

    def to(self, device: torch.device | str) -> KalmanDeltaMemory:
        self.device = torch.device(device)
        self._p0_diag = self._p0_diag.to(self.device)
        self._eye_dk = self._eye_dk.to(self.device)
        self.M = self.M.to(self.device)
        self.P = self.P.to(self.device)
        return self

    def reset(self) -> None:
        self.M.zero_()
        self.P.copy_(torch.diag(self._p0_diag).unsqueeze(0).expand(self.H, -1, -1))

    def num_floats(self) -> int:
        if self.mode == "gdn_1st":
            return int(self.M.numel())
        return int(self.M.numel() + self.P.numel())

    @torch.no_grad()
    def predict(self, K: torch.Tensor) -> torch.Tensor:
        """Read from multi-head memory: `K [..., H, dk]` -> summed `pred [..., dv]`."""
        return torch.einsum("hvk,...hk->...v", self.M, K)

    @torch.no_grad()
    def uncertainty(self, K: torch.Tensor) -> torch.Tensor:
        """Per-sample Mahalanobis uncertainty `sqrt(sum_h k_h^T P_h k_h)` for `K [..., H, dk]`."""
        if self.mode == "gdn_1st":
            return torch.linalg.vector_norm(K, dim=(-2, -1))
        pk = torch.einsum("hij,...hj->...hi", self.P, K)
        quad = (K * pk).sum(dim=(-2, -1)).clamp_min(0.0)
        return torch.sqrt(quad)

    @torch.no_grad()
    def update(self, K: torch.Tensor, target: torch.Tensor, *, obs_noise_var: float = 1.0) -> None:
        """Exact Block-Woodbury multi-head update for `K [N, H, dk]` and residual `target [N, dv]`.

        Handles both single-sample (`N=1`) and multi-entity (`N >= 1`) chunks with ZERO loops.
        `target` is the **total residual** `y_true - y_slow_prior` (this method subtracts current `M @ K`).
        """
        if K.ndim == 2:
            K = K.unsqueeze(0)
            target = target.unsqueeze(0)
        N = K.shape[0]
        pred = self.predict(K)  # [N, dv]
        err = target - pred     # [N, dv]

        if self.mode == "gdn_1st":
            # Pure 1st-order Gated DeltaNet (chunk-trace normalized for guaranteed stability across arbitrary N!)
            k_norm2 = (K * K).sum(dim=-1, keepdim=True)                  # [N, H, 1]
            chunk_energy = k_norm2.sum(dim=0, keepdim=True)              # [1, H, 1]
            k_scaled = K / (obs_noise_var + chunk_energy)
            self.M.mul_(self.gamma)
            self.M.add_(torch.einsum("nv,nhk->hvk", err, k_scaled), alpha=self.gdn_beta)
            return

        # Exact Multi-Head Block-Woodbury Kalman-Delta (100% permutation-equivariant across N!)
        # K_t: [H, N, dk]
        K_h = K.permute(1, 0, 2)  # [H, N, dk]
        if N == 1:
            # Fast rank-1 symmetric Joseph form (avoids tiny 1x1 solve overhead)
            k = K_h[:, 0, :]                                # [H, dk]
            u = torch.einsum("hij,hj->hi", self.P, k)       # [H, dk]
            denom = self.gamma * obs_noise_var + (k * u).sum(dim=-1, keepdim=True)  # [H, 1]
            g = u / denom.clamp_min(1e-6)                   # [H, dk]
            # Only update heads with active key energy
            active = ((k * k).sum(dim=-1, keepdim=True) > 1e-10).to(k.dtype)
            g = g * active
            self.M.add_(torch.einsum("v,hk->hvk", err[0], g))
            # Joseph-stabilized SPD covariance update
            gv = torch.einsum("hi,hj->hij", g, u)
            gg = torch.einsum("hi,hj->hij", g, g)
            P_upd = (self.P - gv - gv.transpose(-1, -2) + denom.unsqueeze(-1) * gg) / self.gamma
            # Keep inactive heads strictly untouched (prevents covariance blowup on idle heads!)
            act3 = active.unsqueeze(-1)
            self.P.copy_(act3 * (0.5 * (P_upd + P_upd.transpose(-1, -2))) + (1.0 - act3) * self.P)
            return

        # General N > 1 Exact Block-Woodbury solve per head (all N entities updated simultaneously!)
        U = torch.einsum("hij,hnj->hin", self.P, K_h)  # [H, dk, N]
        eye_n = torch.eye(N, dtype=K.dtype, device=K.device).unsqueeze(0)
        S = (self.gamma * obs_noise_var) * eye_n + torch.einsum("hni,him->hnm", K_h, U)  # [H, N, N]
        # Solve S @ G^T = U^T -> G: [H, dk, N]
        G = torch.linalg.solve(S, U.transpose(-1, -2)).transpose(-1, -2)
        active = ((K_h * K_h).sum(dim=(-2, -1)) > 1e-10).to(K.dtype)  # [H]
        G = G * active.view(self.H, 1, 1)
        self.M.add_(torch.einsum("nv,hkn->hvk", err, G))
        P_upd = (self.P - torch.einsum("hkn,hjn->hkj", G, U)) / self.gamma
        P_upd = 0.5 * (P_upd + P_upd.transpose(-1, -2))
        act3 = active.view(self.H, 1, 1)
        self.P.copy_(act3 * P_upd + (1.0 - act3) * self.P)


class EpisodicAttentionMemory:
    """Pure-PyTorch Infinite-Rank Non-Parametric Episodic Residual Attention (`O(M * D)`).

    Stores ONLY post-scratchpad transition residuals keyed by normalized conjunctive vectors.
    Provides exact 1-shot lookup for arbitrary nonlinear laws (Galois F_5 / F_11 / F_13,
    sparse hazards, card×relic synergies) + exact count-weighted online Bayes denoising on
    revisits (robust to 50% stochastic noise `E4`).
    """

    def __init__(
        self,
        *,
        key_dim: int,
        val_dim: int,
        capacity: int = 384,
        beta: float = 24.0,
        ridge: float = 0.05,
        sim_thresh: float = 0.76,
        sim_merge: float = 0.95,
        shock_thresh: float = 0.0,
        max_count: float = 14.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.capacity = int(capacity)
        self.beta = float(beta)
        self.ridge = float(ridge)
        self.sim_thresh = float(sim_thresh)
        self.sim_merge = float(sim_merge)
        self.shock_thresh = float(shock_thresh)
        self.max_count = float(max_count)
        self.device = torch.device(device)
        self.keys = torch.zeros(self.capacity, self.key_dim, dtype=torch.float32, device=self.device)
        self.vals = torch.zeros(self.capacity, self.val_dim, dtype=torch.float32, device=self.device)
        self.counts = torch.zeros(self.capacity, dtype=torch.float32, device=self.device)
        self.size: int = 0
        self.ptr: int = 0

    def to(self, device: torch.device | str) -> EpisodicAttentionMemory:
        self.device = torch.device(device)
        self.keys = self.keys.to(self.device)
        self.vals = self.vals.to(self.device)
        self.counts = self.counts.to(self.device)
        return self

    def reset(self) -> None:
        self.keys.zero_()
        self.vals.zero_()
        self.counts.zero_()
        self.size = 0
        self.ptr = 0

    def num_floats(self) -> int:
        return int(self.size * (self.key_dim + self.val_dim + 1))

    @torch.no_grad()
    def query_with_confidence(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(y_epi [..., Dv], alpha [..., 1])` where `alpha = W / (ridge + W) in [0, 1]`."""
        if self.size == 0:
            zeros_v = torch.zeros(*q.shape[:-1], self.val_dim, dtype=q.dtype, device=q.device)
            zeros_a = torch.zeros(*q.shape[:-1], 1, dtype=q.dtype, device=q.device)
            return zeros_v, zeros_a
        k_act = self.keys[: self.size]    # [M, Dk]
        v_act = self.vals[: self.size]    # [M, Dv]
        c_act = self.counts[: self.size]  # [M]
        sim = torch.matmul(q, k_act.T)    # [..., M]
        w = c_act * torch.exp((self.beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
        w = torch.where(sim >= self.sim_thresh, w, torch.zeros_like(w))
        w_sum = w.sum(dim=-1, keepdim=True)
        alpha = w_sum / (self.ridge + w_sum)
        y_epi = torch.matmul(w, v_act) / w_sum.clamp_min(1e-6)
        return y_epi, alpha

    @torch.no_grad()
    def query(self, q: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch batched RBF/Softmax attention query: `q [..., Dk]` -> `[..., Dv]`."""
        y_epi, alpha = self.query_with_confidence(q)
        return alpha * y_epi

    @torch.no_grad()
    def observe(self, keys: torch.Tensor, vals: torch.Tensor, shocks: torch.Tensor | None = None) -> None:
        """Insert or count-weighted-EMA merge residual entries (`keys [N, Dk]`, `vals [N, Dv]`)."""
        if keys.ndim == 1:
            keys = keys.unsqueeze(0)
            vals = vals.unsqueeze(0)
            if shocks is not None and shocks.ndim == 0:
                shocks = shocks.unsqueeze(0)
        for i in range(keys.shape[0]):
            k = keys[i]
            v = vals[i]
            if float(torch.dot(k, k)) < 1e-8:
                continue
            shock_val = float(shocks[i]) if shocks is not None else float(v.abs().max())
            if self.size > 0:
                sims = torch.matmul(self.keys[: self.size], k)
                best_idx = int(torch.argmax(sims).item())
                best_sim = float(sims[best_idx].item())
                if best_sim >= self.sim_merge:
                    cnt = min(float(self.counts[best_idx].item()) + 1.0, self.max_count)
                    lr = 1.0 / cnt
                    self.vals[best_idx].mul_(1.0 - lr).add_(v, alpha=lr)
                    self.keys[best_idx] = F.normalize(
                        (1.0 - lr) * self.keys[best_idx] + lr * k, p=2, dim=-1, eps=1e-6
                    )
                    self.counts[best_idx] = cnt
                    continue
            if self.shock_thresh > 0.0 and shock_val < self.shock_thresh:
                continue
            idx = self.size if self.size < self.capacity else self.ptr
            self.keys[idx].copy_(k)
            self.vals[idx].copy_(v)
            self.counts[idx] = 1.0
            if self.size < self.capacity:
                self.size += 1
            self.ptr = (idx + 1) % self.capacity


class ContinuousActionRebinder:
    """Scalable Log-Odds Simplex Prototype Action Rebinding (`W_L in R^{Kp x Da}`, ZERO discrete `A x A` table!).

    Maps ANY continuous/semantic action embedding `e_t in R^{Da}` into the convex hull of
    `Kp` canonical action prototypes `U in R^{Kp x Da}`:
        `logits(e_t) = e_t @ W_L^T`  (initialized at `W_L = prior_bias * U`)
        `e_tilde = Softmax(logits(e_t)) @ U in Conv(U)`
    Guarantees zero OOD norm/sign drift, snaps to sharp 1-hot in 1-2 steps on discrete
    permutations, and generalizes continuously to arbitrary semantic action vectors.
    """

    def __init__(
        self,
        prototypes: torch.Tensor,
        *,
        prior_p0: float = 0.90,
        decay: float = 0.96,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.prototypes = prototypes.detach().clone().to(dtype=torch.float32, device=self.device)  # [Kp, Da]
        self.kp, self.da = self.prototypes.shape
        p0 = max(0.5, min(0.99, float(prior_p0)))
        self.prior_bias = float(math.log((p0 / (1.0 - p0)) * max(1, self.kp - 1)))
        self.decay = float(decay)
        self.W_L = (self.prior_bias * self.prototypes).clone()

    def to(self, device: torch.device | str) -> ContinuousActionRebinder:
        self.device = torch.device(device)
        self.prototypes = self.prototypes.to(self.device)
        self.W_L = self.W_L.to(self.device)
        return self

    def reset(self) -> None:
        self.W_L.copy_(self.prior_bias * self.prototypes)

    def num_floats(self) -> int:
        return int(self.W_L.numel())

    @torch.no_grad()
    def transform(self, e_t: torch.Tensor) -> torch.Tensor:
        """Map action embeddings `e_t [..., Da]` -> canonical rebound embeddings in `Conv(U)`."""
        logits = torch.matmul(e_t, self.W_L.T)
        probs = F.softmax(logits, dim=-1)
        return torch.matmul(probs, self.prototypes)

    @torch.no_grad()
    def update(self, e_t: torch.Tensor, log_ev: torch.Tensor) -> None:
        """Exact rank-1 log-odds update along active embedding direction `e_t`."""
        e = e_t.reshape(-1)
        e_norm2 = float(torch.dot(e, e).item())
        if e_norm2 < 1e-8:
            return
        e_hat = e / e_norm2
        proj0 = self.prior_bias * torch.matmul(self.prototypes, e)  # [Kp]
        proj = torch.matmul(self.W_L, e)                            # [Kp]
        new_proj = self.decay * proj + (1.0 - self.decay) * proj0 + log_ev.reshape(-1)
        new_proj = (new_proj - new_proj.max()).clamp(-12.0, 0.0)
        self.W_L.add_(torch.outer(new_proj - proj, e_hat))


# ---------------------------------------------------------------------------
# Unified Scalable Neural Backbone (`DeltaWorldNet`)
# ---------------------------------------------------------------------------

class DeltaWorldNet(nn.Module):
    """Unified Scalable Entity-Transformer + Tri-Memory World Model Backbone (`22K` -> `5M+` params)."""

    def __init__(
        self,
        *,
        g_dim: int,
        x_dim: int,
        c_dim: int,
        p_dim: int,
        edge_dim: int,
        action_dim: int = NUM_ACTIONS,
        cfg: DeltaWorldConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = DeltaWorldConfig() if cfg is None else cfg
        self.g_dim = g_dim
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.p_dim = p_dim
        self.edge_dim = edge_dim
        self.action_dim = action_dim

        c = self.cfg
        self.slot_dim = c.slot_dim
        self.d_model = c.d_model
        self.conj_dim = c.conj_dim
        self.num_rel_gates = c.num_rel_gates
        self.num_peer_heads = c.num_peer_heads
        self.eval_latent_dim = c.eval_latent_dim

        # Fast-memory dimensions (ALL O(D), ZERO Kronecker R * A * D_s!)
        self.hol_out_dim = c.eval_latent_dim + 2
        self.hol_basis_dim = action_dim + c.slot_dim + c.conj_dim + c.dir_nl_dim
        self.hol_key_dim = c.slot_dim + c.conj_dim + c.dir_hidden
        self.lat2_basis_dim = action_dim + c.lat2_nl_dim

        # Equivariant per-entity scratchpad & episodic dimensions (ZERO Kronecker!)
        self.tok_lin_key_dim = action_dim + c.slot_dim  # linear/additive per relation head (NOT A * D_s!)
        self.tok_epi_key_dim = c.num_rel_gates + c.slot_dim + action_dim  # infinite-rank conjunctive KV!
        self.peer_copy_global_dim = action_dim * c.num_peer_heads
        self.peer_copy_rel_dim = c.num_rel_gates * action_dim * c.num_peer_heads
        self.peer_copy_basis_dim = self.peer_copy_global_dim + self.peer_copy_rel_dim
        self.pos_copy_basis_dim = action_dim * c.num_peer_heads
        self.slot_glob_basis_dim = action_dim + g_dim  # linear [e_tilde, g] (NOT g_dim * action_dim!)
        self.slot_out_basis_dim = action_dim + c.num_rel_gates * c.slot_dim + c.trans_nl_dim
        self.slot_out_key_dim = c.num_rel_gates * c.slot_dim + action_dim + c.eval_latent_dim

        # --- 1. SHARED NEOCORTEX BACKBONE ---
        self.slot_enc = nn.Linear(x_dim, c.slot_dim, bias=False)
        self.slot_dec = nn.Linear(c.slot_dim, x_dim)

        self.glob_embed = nn.Sequential(
            nn.Linear(g_dim, c.d_model),
            nn.RMSNorm(c.d_model),
            nn.SiLU(),
        )
        self.ent_in_proj = nn.Sequential(
            nn.Linear(c.slot_dim + c_dim + p_dim, c.d_model),
            nn.RMSNorm(c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.blocks = nn.ModuleList(
            [GatedEntityBlock(c.d_model, num_heads=c.num_heads, ffn_mult=c.ffn_mult) for _ in range(c.num_layers)]
        )
        self.final_norm = nn.RMSNorm(c.d_model)
        self.z_eval_proj = nn.Linear(c.d_model * 2 + g_dim, c.eval_latent_dim)

        self.value_head = nn.Sequential(
            nn.Linear(c.eval_latent_dim, c.val_hidden),
            nn.RMSNorm(c.val_hidden),
            nn.SiLU(),
            nn.Linear(c.val_hidden, c.val_hidden),
            nn.RMSNorm(c.val_hidden),
            nn.SiLU(),
            nn.Linear(c.val_hidden, 1),
        )

        # --- 2. FACTORIZED GEOMETRIC + CONTEXTUAL ACTION-TO-ENTITY CROSS-ATTENTION ---
        self.cross_pos_q = nn.Linear(action_dim, c.cross_pos_dim, bias=False)
        self.cross_pos_k = nn.Linear(p_dim, c.cross_pos_dim, bias=False)
        self.cross_pos_q_norm = nn.RMSNorm(c.cross_pos_dim)
        self.cross_pos_k_norm = nn.RMSNorm(c.cross_pos_dim)
        self.cross_pos_scale = 3.0 / math.sqrt(c.cross_pos_dim)

        self.cross_q = nn.Linear(c.d_model + action_dim, c.d_model, bias=False)
        self.cross_k = nn.Linear(c.d_model, c.d_model, bias=False)
        self.cross_q_norm = nn.RMSNorm(c.d_model)
        self.cross_k_norm = nn.RMSNorm(c.d_model)
        self.cross_scale = 2.5 / math.sqrt(c.d_model)
        self.cross_mix_logit = nn.Parameter(torch.tensor(0.0))

        self.conj_c = nn.Linear(c.slot_dim, c.conj_dim, bias=False)
        self.conj_a = nn.Linear(action_dim, c.conj_dim, bias=False)

        # --- 3. HOLISTIC LATENT JUMP HEADS (Partial Observability & Stochastic Draws) ---
        self.dir_trunk = nn.Sequential(
            nn.Linear(c.d_model + g_dim + c.slot_dim + action_dim, c.dir_hidden),
            nn.RMSNorm(c.dir_hidden),
            nn.SiLU(),
            nn.Linear(c.dir_hidden, c.dir_hidden),
            nn.RMSNorm(c.dir_hidden),
            nn.SiLU(),
        )
        self.dir_dz_head = nn.Linear(c.dir_hidden, c.eval_latent_dim)
        self.dir_rew_head = nn.Linear(c.dir_hidden, 1)
        self.dir_done_head = nn.Linear(c.dir_hidden, 1)
        self.dir_nl_head = nn.Linear(c.dir_hidden, c.dir_nl_dim)

        self.ent_dg_bottle = nn.Sequential(
            nn.Linear(g_dim + c.slot_dim + action_dim, c.ent_bottle_dg_hidden),
            nn.RMSNorm(c.ent_bottle_dg_hidden),
            nn.SiLU(),
            nn.Linear(c.ent_bottle_dg_hidden, g_dim),
        )
        self.ent_out_bottle = nn.Sequential(
            nn.Linear(g_dim + c.slot_dim, c.ent_bottle_out_hidden),
            nn.RMSNorm(c.ent_bottle_out_hidden),
            nn.SiLU(),
            nn.Linear(c.ent_bottle_out_hidden, 2),
        )

        self.lat2_trunk = nn.Sequential(
            nn.Linear(c.eval_latent_dim + action_dim, c.lat2_hidden),
            nn.RMSNorm(c.lat2_hidden),
            nn.SiLU(),
        )
        self.lat2_dz_head = nn.Linear(c.lat2_hidden, c.eval_latent_dim)
        self.lat2_rew_head = nn.Linear(c.lat2_hidden, 1)
        self.lat2_done_head = nn.Linear(c.lat2_hidden, 1)
        self.lat2_nl_head = nn.Linear(c.lat2_hidden, c.lat2_nl_dim)

        # --- 4. EQUIVARIANT PER-ENTITY PHYSICS HEADS (Compositional & Algorithmic Worlds) ---
        self.rel_net = nn.Sequential(
            nn.Linear(p_dim, max(12, c.num_rel_gates * 4)),
            nn.SiLU(),
            nn.Linear(max(12, c.num_rel_gates * 4), c.num_rel_gates),
        )
        self.peer_edge_net = nn.Linear(edge_dim, c.num_peer_heads, bias=False)

        self.tok_stem = nn.Sequential(
            nn.Linear(c.slot_dim * (1 + c.num_peer_heads) + action_dim, c.tok_hidden),
            nn.RMSNorm(c.tok_hidden),
            nn.SiLU(),
        )
        self.tok_experts = nn.Linear(c.tok_hidden, c.num_rel_gates * c.slot_dim)

        self.pos_stem = nn.Sequential(
            nn.Linear(p_dim * (1 + c.num_peer_heads) + action_dim, c.pos_hidden),
            nn.RMSNorm(c.pos_hidden),
            nn.SiLU(),
        )
        self.pos_experts = nn.Linear(c.pos_hidden, c.num_rel_gates * p_dim)

        self.slot_glob_dyn = nn.Sequential(
            nn.Linear(g_dim + action_dim, c.glob_hidden),
            nn.RMSNorm(c.glob_hidden),
            nn.SiLU(),
            nn.Linear(c.glob_hidden, g_dim),
        )

        self.trans_out_trunk = nn.Sequential(
            nn.Linear(c.eval_latent_dim * 3, c.trans_hidden),
            nn.RMSNorm(c.trans_hidden),
            nn.SiLU(),
            nn.Linear(c.trans_hidden, c.trans_hidden),
            nn.RMSNorm(c.trans_hidden),
            nn.SiLU(),
        )
        self.trans_rew_head = nn.Linear(c.trans_hidden, 1)
        self.trans_done_head = nn.Linear(c.trans_hidden, 1)
        self.trans_nl_head = nn.Linear(c.trans_hidden, c.trans_nl_dim)

        # Frozen pretraining symmetric pathway error calibration
        self.register_buffer("ema_path_err", torch.tensor([0.25, 0.25], dtype=torch.float32))

    def encode_slots(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.slot_enc(x), p=2, dim=-1, eps=1e-5)

    def evaluate_state(
        self, g: torch.Tensor, s: torch.Tensor, c: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        self, h_glob: torch.Tensor, E_ctx: torch.Tensor, s: torch.Tensor, p: torch.Tensor, e_tilde: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward_holistic(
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
            "conj_ae": conj_ae,
            "alpha": alpha,
        }
        if compute_aux:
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
        out["psi_hol"] = torch.cat([e_tilde, c_a, 0.80 * conj_ae, 0.55 * nl_a], dim=-1)
        out["key_hol"] = F.normalize(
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

    def forward_holistic_step2(
        self, z_eval: torch.Tensor, e_tilde: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hl = self.lat2_trunk(torch.cat([z_eval, e_tilde], dim=-1))
        dz = self.lat2_dz_head(hl)
        rew = self.lat2_rew_head(hl).squeeze(-1)
        d_logit = self.lat2_done_head(hl).squeeze(-1)
        psi = torch.cat([e_tilde, 0.55 * torch.tanh(self.lat2_nl_head(hl))], dim=-1)
        return dz, rew, d_logit, psi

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

    def forward_equivariant_dynamics(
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

        # 1. Zero-Kronecker Factorized Linear Scratchpad Keys: [B, N, R, A + Ds]
        lin_feat = torch.cat([e_exp, s], dim=-1)  # [B, N, A + Ds]
        k_tok_lin = torch.einsum("bnr,bnk->bnrk", rel, lin_feat)  # [B, N, R, A + Ds]

        # 2. Infinite-Rank Conjunctive Episodic Entity Keys: [B, N, R + Ds + A] (unit norm!)
        k_tok_epi = F.normalize(
            torch.cat(
                [
                    F.normalize(rel, p=2, dim=-1, eps=1e-6),
                    F.normalize(s, p=2, dim=-1, eps=1e-6),
                    F.normalize(e_exp, p=2, dim=-1, eps=1e-6),
                ],
                dim=-1,
            ),
            p=2,
            dim=-1,
        )

        # 3. Relative-Edge Scalar Peer Transport Keys (O(H_p * A))
        s_diffs = m_s - s.unsqueeze(2)
        x_copy_glob = torch.einsum("ba,bnhd->bndah", e_tilde, s_diffs).reshape(B, N, Ds, A * Hp)
        ra_gate = torch.einsum("bnr,ba->bnra", rel, e_tilde)
        x_copy_rel = torch.einsum("bnra,bnhd->bndrah", ra_gate, s_diffs).reshape(B, N, Ds, R * A * Hp)
        x_copy = torch.cat([x_copy_glob, x_copy_rel], dim=-1)

        p_diffs = m_p - p.unsqueeze(2)
        x_pcopy = torch.einsum("ba,bnhd->bndah", e_tilde, p_diffs).reshape(B, N, Dp, A * Hp)

        # 4. Zero-Kronecker Global Scratchpad Keys: [B, A + g_dim]
        k_glob = torch.cat([e_tilde, 0.7 * g], dim=-1)

        out["k_tok_lin"] = k_tok_lin
        out["k_tok_epi"] = k_tok_epi
        out["x_copy"] = x_copy
        out["x_pcopy"] = x_pcopy
        out["k_glob"] = k_glob
        return out

    def forward_equivariant_outcome(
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
# Unified Scalable Agent: DeltaWorldTransformerAgent (`A9`)
# ---------------------------------------------------------------------------

class DeltaWorldTransformerAgent(BaseAgent):
    """A9: Pure-PyTorch Scalable Tri-Memory Equivariant Delta-World Transformer Agent."""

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
        scale: str = "tiny",
        cfg: DeltaWorldConfig | None = None,
        # Theoretical ablation & scalability switches
        fast_rule_mode: str = "kalman",  # "kalman" (Block-Woodbury) | "gdn_1st" (1st-order Gated DeltaNet)
        enable_scratchpad: bool = True,
        enable_episodic_kv: bool = True,
        enable_rebind: bool = True,
        enable_bma_gate: bool = True,
        # Planning horizons (with Top-K branch cap for large action spaces!)
        rollout_depth_comp: int = 3,
        max_branch_a: int = 6,
        beam_per_branch: int = 1,
        step2_blend_hol: float = 0.45,
        step2_blend_comp: float = 0.70,
        step3_blend_comp: float = 0.62,
        # Bayesian calibration
        rebind_temp: float = 0.08,
        rebind_prior_strength: float = 0.65,
        rebind_decay: float = 0.96,
        bma_prior_logit: float = -2.0,
        bma_temp: float = 0.05,
        bma_decay: float = 0.96,
        path_bma_decay: float = 0.95,
        rls_gamma: float = 0.996,
        expectile_tau: float = 0.65,
        explore_bonus: float = 0.14,
        adapt_temp: float = 0.07,
        lr: float = 1.5e-3,
        gamma: float = 0.96,
        replay_capacity: int = 12000,
        batch_size: int = 128,
        device: str | torch.device = "cpu",
        seed: int = 0,
        name: str = "A9_delta_world_transformer",
    ) -> None:
        torch.manual_seed(seed)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)

        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_dim = num_actions if action_dim is None else action_dim
        self.action_encoder = (
            default_onehot_action_encoder(num_actions) if action_encoder is None else action_encoder
        )
        self.slot_parser = slot_parser
        edges_np = seq_slot_edges() if rel_edges is None else np.asarray(rel_edges, dtype=np.float32)
        self._rel_edges_t = torch.from_numpy(edges_np).to(self.device)
        self.g_dim = g_dim
        self.x_dim = x_dim
        self.c_dim = c_dim
        self.p_dim = p_dim

        self.cfg = DeltaWorldConfig.from_scale(scale) if cfg is None else cfg
        self.net = DeltaWorldNet(
            g_dim=g_dim,
            x_dim=x_dim,
            c_dim=c_dim,
            p_dim=p_dim,
            edge_dim=edges_np.shape[-1],
            action_dim=self.action_dim,
            cfg=self.cfg,
        ).to(self.device)
        self.ema_net = copy.deepcopy(self.net)
        for param in self.ema_net.parameters():
            param.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)

        self.fast_rule_mode = str(fast_rule_mode)
        self.enable_scratchpad = bool(enable_scratchpad)
        self.enable_episodic_kv = bool(enable_episodic_kv)
        self.enable_rebind = bool(enable_rebind)
        self.enable_bma_gate = bool(enable_bma_gate)

        self.rollout_depth_comp = int(rollout_depth_comp)
        self.max_branch_a = int(max_branch_a)
        self.beam_per_branch = int(beam_per_branch)
        self.step2_blend_hol = float(step2_blend_hol)
        self.step2_blend_comp = float(step2_blend_comp)
        self.step3_blend_comp = float(step3_blend_comp)

        self.rebind_temp = float(rebind_temp)
        self.bma_prior_logit = float(bma_prior_logit)
        self.bma_temp = float(bma_temp)
        self.bma_decay = float(bma_decay)
        self.path_bma_decay = float(path_bma_decay)
        self.expectile_tau = float(expectile_tau)
        self.explore_bonus = float(explore_bonus)
        self.adapt_temp = float(adapt_temp)
        self.gamma = float(gamma)
        self.replay_capacity = int(replay_capacity)
        self.batch_size = int(batch_size)

        self.training_mode: bool = False
        self._train_episodes: int = 0

        # Canonical action prototype bank (identity basis by default; works for arbitrary action_dim!)
        self._proto_actions_t = torch.eye(self.action_dim, dtype=torch.float32, device=self.device)

        # 1. Scalable Log-Odds Simplex Action Rebinder (W_L in R^{Kp x Da}, ZERO discrete A x A table!)
        self.rebinder = ContinuousActionRebinder(
            self._proto_actions_t,
            prior_p0=0.90,
            decay=rebind_decay,
            device=self.device,
        )

        A = self.action_dim
        Ds = self.net.slot_dim
        R = self.net.num_rel_gates

        # 2. Holistic Fast Memory (Pure PyTorch Kalman-Delta + Episodic Residual KV)
        hol_blocks = (A, Ds, self.net.conj_dim, self.cfg.dir_nl_dim)
        hol_lams = (0.85, 0.45, 0.45, 2.0)
        self.hol_mem_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.hol_basis_dim, val_dim=self.net.hol_out_dim,
            block_dims=hol_blocks, block_lams=hol_lams, gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.hol_mem_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.hol_basis_dim, val_dim=self.net.hol_out_dim,
            block_dims=hol_blocks, block_lams=hol_lams, gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.hol_lat2_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.lat2_basis_dim, val_dim=self.net.hol_out_dim,
            block_dims=(A, self.cfg.lat2_nl_dim), block_lams=(0.80, 2.40), gamma=rls_gamma,
            mode=self.fast_rule_mode, device=self.device,
        )
        self.hol_lat2_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.lat2_basis_dim, val_dim=self.net.hol_out_dim,
            block_dims=(A, self.cfg.lat2_nl_dim), block_lams=(0.80, 2.40), gamma=rls_gamma,
            mode=self.fast_rule_mode, device=self.device,
        )
        self.hol_kv_id = EpisodicAttentionMemory(
            key_dim=self.net.hol_key_dim, val_dim=self.net.hol_out_dim, capacity=self.cfg.kv_capacity_hol,
            beta=14.0, ridge=0.06, sim_thresh=0.72, sim_merge=0.92, shock_thresh=0.22, device=self.device,
        )
        self.hol_kv_rb = EpisodicAttentionMemory(
            key_dim=self.net.hol_key_dim, val_dim=self.net.hol_out_dim, capacity=self.cfg.kv_capacity_hol,
            beta=14.0, ridge=0.06, sim_thresh=0.72, sim_merge=0.92, shock_thresh=0.22, device=self.device,
        )

        # 3. Equivariant Per-Entity Tri-Memory (ZERO Kronecker R * A * Ds!)
        # 3a. Compact O(D^2) Factorized Linear Scratchpad (R heads, key_dim = A + Ds)
        self.ent_lin_id = KalmanDeltaMemory(
            num_heads=R, key_dim=self.net.tok_lin_key_dim, val_dim=Ds,
            block_dims=(A, Ds), block_lams=(0.35, 0.35), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_lin_rb = KalmanDeltaMemory(
            num_heads=R, key_dim=self.net.tok_lin_key_dim, val_dim=Ds,
            block_dims=(A, Ds), block_lams=(0.35, 0.35), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        # 3b. Infinite-Rank Conjunctive Episodic Residual Attention (dim = R + Ds + A, ZERO rank ceiling!)
        self.ent_epi_id = EpisodicAttentionMemory(
            key_dim=self.net.tok_epi_key_dim, val_dim=Ds, capacity=self.cfg.kv_capacity_ent,
            beta=28.0, ridge=0.04, sim_thresh=0.78, sim_merge=0.96, shock_thresh=0.0, device=self.device,
        )
        self.ent_epi_rb = EpisodicAttentionMemory(
            key_dim=self.net.tok_epi_key_dim, val_dim=Ds, capacity=self.cfg.kv_capacity_ent,
            beta=28.0, ridge=0.04, sim_thresh=0.78, sim_merge=0.96, shock_thresh=0.0, device=self.device,
        )
        # 3c. Relative-Edge Scalar Peer Transport (1-shot cyclic rotate / advection)
        copy_blocks = (self.net.peer_copy_global_dim, self.net.peer_copy_rel_dim)
        self.ent_copy_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.peer_copy_basis_dim, val_dim=1,
            block_dims=copy_blocks, block_lams=(0.18, 0.40), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_copy_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.peer_copy_basis_dim, val_dim=1,
            block_dims=copy_blocks, block_lams=(0.18, 0.40), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_pcopy_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.pos_copy_basis_dim, val_dim=1,
            lam=0.18, gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_pcopy_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.pos_copy_basis_dim, val_dim=1,
            lam=0.18, gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        # 3d. Zero-Kronecker Global Scratchpad (dim = A + g_dim)
        self.ent_glob_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.slot_glob_basis_dim, val_dim=g_dim,
            block_dims=(A, g_dim), block_lams=(0.35, 0.45), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_glob_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.slot_glob_basis_dim, val_dim=g_dim,
            block_dims=(A, g_dim), block_lams=(0.35, 0.45), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        # 3e. Equivariant Modified-Entity Outcome Hazard Memory
        b_out_blocks = (A, R * Ds, self.cfg.trans_nl_dim)
        self.ent_out_id = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.slot_out_basis_dim, val_dim=2,
            block_dims=b_out_blocks, block_lams=(0.85, 0.22, 2.0), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_out_rb = KalmanDeltaMemory(
            num_heads=1, key_dim=self.net.slot_out_basis_dim, val_dim=2,
            block_dims=b_out_blocks, block_lams=(0.85, 0.22, 2.0), gamma=rls_gamma, mode=self.fast_rule_mode, device=self.device,
        )
        self.ent_out_kv_id = EpisodicAttentionMemory(
            key_dim=self.net.slot_out_key_dim, val_dim=2, capacity=self.cfg.kv_capacity_hol,
            beta=14.0, ridge=0.06, sim_thresh=0.72, sim_merge=0.92, shock_thresh=0.22, device=self.device,
        )
        self.ent_out_kv_rb = EpisodicAttentionMemory(
            key_dim=self.net.slot_out_key_dim, val_dim=2, capacity=self.cfg.kv_capacity_hol,
            beta=14.0, ridge=0.06, sim_thresh=0.72, sim_merge=0.92, shock_thresh=0.22, device=self.device,
        )

        self.bma_logit: float = self.bma_prior_logit
        self.path_bma_logit: float = 0.0
        self._fast_steps: int = 0

        # Replay buffers (CPU numpy arrays, batched to self.device inside _train_step)
        self._ep_cur: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_tok: list[np.ndarray] = []
        self._ep_nxt: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._ep_fast_hol: list[np.ndarray] = []
        self._ep_lat_hol: list[np.ndarray] = []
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
        self._rep_fast_hol: list[np.ndarray] = []
        self._rep_lat_hol: list[np.ndarray] = []
        self._rep_reward: list[float] = []
        self._rep_done: list[bool] = []
        self._rep_mc_ret: list[float] = []

    def set_training_mode(self, mode: bool) -> None:
        self.training_mode = mode

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def fast_memory_floats(self) -> int:
        """Exact active float footprint of ALL test-time fast memory (for Scaling Law profiling)."""
        total = self.rebinder.num_floats()
        for mem in (
            self.hol_mem_id, self.hol_mem_rb, self.hol_lat2_id, self.hol_lat2_rb,
            self.hol_kv_id, self.hol_kv_rb,
            self.ent_lin_id, self.ent_lin_rb, self.ent_epi_id, self.ent_epi_rb,
            self.ent_copy_id, self.ent_copy_rb, self.ent_pcopy_id, self.ent_pcopy_rb,
            self.ent_glob_id, self.ent_glob_rb, self.ent_out_id, self.ent_out_rb,
            self.ent_out_kv_id, self.ent_out_kv_rb,
        ):
            total += mem.num_floats()
        return total

    @property
    def rebind_weight(self) -> float:
        if not self.enable_rebind or self.training_mode:
            return 0.0
        if not self.enable_bma_gate:
            return 1.0
        return float(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, self.bma_logit)))))

    def _path_prior_logit(self) -> float:
        e_a = float(self.net.ema_path_err[0].item())
        e_b = float(self.net.ema_path_err[1].item())
        return float(max(-4.5, min(4.5, 2.0 * math.log((e_a + 0.01) / (e_b + 0.01)))))

    @property
    def path_b_weight(self) -> float:
        if self.training_mode:
            if self._train_episodes < 30:
                return 0.0
            p = self._path_prior_logit()
            return float(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, p)))))
        return float(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, self.path_bma_logit)))))

    def reset_fast_state(self) -> None:
        self.rebinder.reset()
        for mem in (
            self.hol_mem_id, self.hol_mem_rb, self.hol_lat2_id, self.hol_lat2_rb,
            self.hol_kv_id, self.hol_kv_rb,
            self.ent_lin_id, self.ent_lin_rb, self.ent_epi_id, self.ent_epi_rb,
            self.ent_copy_id, self.ent_copy_rb, self.ent_pcopy_id, self.ent_pcopy_rb,
            self.ent_glob_id, self.ent_glob_rb, self.ent_out_id, self.ent_out_rb,
            self.ent_out_kv_id, self.ent_out_kv_rb,
        ):
            mem.reset()
        self.bma_logit = self.bma_prior_logit
        self.path_bma_logit = self._path_prior_logit()
        self._fast_steps = 0
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_fast_hol.clear()
        self._ep_lat_hol.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

    def _slots_to_tensors(
        self, slots_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.from_numpy(np.asarray([s[0] for s in slots_list], dtype=np.float32)).to(self.device)
        x = torch.from_numpy(np.asarray([s[1] for s in slots_list], dtype=np.float32)).to(self.device)
        c = torch.from_numpy(np.asarray([s[2] for s in slots_list], dtype=np.float32)).to(self.device)
        p = torch.from_numpy(np.asarray([s[3] for s in slots_list], dtype=np.float32)).to(self.device)
        return g, x, c, p

    # --- Holistic Pure-PyTorch Batched Scoring (with Top-K branch pruning for large A!) ---
    def _score_holistic(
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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_act = tok_t.shape[0]
        D_z = self.net.eval_latent_dim
        g_rep = g0.expand(n_act, -1)
        hg_rep = hg0.expand(n_act, -1)
        E_rep = E0.expand(n_act, -1, -1)
        s_rep = s0.expand(n_act, -1, -1)
        p_rep = p0.expand(n_act, -1, -1)

        def _step1(e_t: torch.Tensor, mem: KalmanDeltaMemory, kv: EpisodicAttentionMemory):
            pr = self.net.forward_holistic(g_rep, hg_rep, E_rep, s_rep, p_rep, e_t, compute_fast_bases=True)
            k_hol = pr["psi_hol"].unsqueeze(1)  # [n_act, 1, K]
            fo = mem.predict(k_hol) if self.enable_scratchpad else torch.zeros(n_act, self.net.hol_out_dim, device=self.device)
            if self.enable_episodic_kv and (not self.training_mode):
                fo = fo + kv.query(pr["key_hol"])
            dz = pr["prior_dz"] + fo[:, :D_z]
            r = pr["prior_rew"] + fo[:, D_z]
            d = (torch.sigmoid(pr["done_logit"]) + fo[:, D_z + 1]).clamp(0.0, 1.0)
            sig = mem.uncertainty(k_hol) if (need_sigma and self.enable_scratchpad) else None
            return dz, r, d, sig

        if w_rb <= 0.14 or self.training_mode:
            dz1, r1, d1, sig = _step1(tok_t, self.hol_mem_id, self.hol_kv_id)
        elif w_rb >= 0.86:
            dz1, r1, d1, sig = _step1(self.rebinder.transform(tok_t), self.hol_mem_rb, self.hol_kv_rb)
        else:
            dz_i, r_i, d_i, s_i = _step1(tok_t, self.hol_mem_id, self.hol_kv_id)
            dz_r, r_r, d_r, s_r = _step1(self.rebinder.transform(tok_t), self.hol_mem_rb, self.hol_kv_rb)
            dz1 = (1.0 - w_rb) * dz_i + w_rb * dz_r
            r1 = (1.0 - w_rb) * r_i + w_rb * r_r
            d1 = ((1.0 - w_rb) * d_i + w_rb * d_r).clamp(0.0, 1.0)
            sig = None if s_i is None else ((1.0 - w_rb) * s_i + w_rb * s_r)

        z1 = z0.expand(n_act, -1) + dz1
        v1 = self.net.value(z1)

        if (not self.training_mode) or self._train_episodes >= 30:
            # Top-K branch pruning for large action spaces (`A > max_branch_a`)
            q1 = r1 + self.gamma * (1.0 - d1) * v1
            if n_act > self.max_branch_a:
                top_a = torch.topk(q1, k=self.max_branch_a).indices
                tok_sub = tok_t[top_a]
                k_br = self.max_branch_a
            else:
                tok_sub = tok_t
                k_br = n_act
            z1_grid = z1.repeat_interleave(k_br, dim=0)
            tok2 = tok_sub.repeat(n_act, 1)
            use_rb2 = (w_rb >= 0.50) and (not self.training_mode)
            e2 = self.rebinder.transform(tok2) if use_rb2 else tok2
            mem2 = self.hol_lat2_rb if use_rb2 else self.hol_lat2_id
            p_dz2, p_r2, p_d2_l, psi2 = self.net.forward_holistic_step2(z1_grid, e2)
            fo2 = mem2.predict(psi2.unsqueeze(1)) if self.enable_scratchpad else torch.zeros(
                z1_grid.shape[0], self.net.hol_out_dim, device=self.device
            )
            dz2 = p_dz2 + fo2[:, :D_z]
            r2 = p_r2 + fo2[:, D_z]
            d2 = (torch.sigmoid(p_d2_l) + fo2[:, D_z + 1]).clamp(0.0, 1.0)
            v2 = self.net.value(z1_grid + dz2)
            q2_max = (r2 + self.gamma * (1.0 - d2) * v2).view(n_act, k_br).max(dim=1).values
            v_eff = (1.0 - self.step2_blend_hol) * v1 + self.step2_blend_hol * q2_max
        else:
            v_eff = v1

        return r1 + self.gamma * (1.0 - d1) * v_eff, sig

    def _predict_local_dag(
        self,
        k_lin: torch.Tensor,
        k_epi: torch.Tensor,
        lin_mem: KalmanDeltaMemory,
        epi_kv: EpisodicAttentionMemory,
    ) -> torch.Tensor:
        """Cycle-Free Bayesian DAG blend: exact episodic lookup where visited, linear scratchpad where novel!"""
        if self.enable_scratchpad and self.enable_episodic_kv:
            y_epi, alpha = epi_kv.query_with_confidence(k_epi)
            y_lin = lin_mem.predict(k_lin)
            return alpha * y_epi + (1.0 - alpha) * y_lin
        if self.enable_episodic_kv:
            return epi_kv.query(k_epi)
        if self.enable_scratchpad:
            return lin_mem.predict(k_lin)
        return torch.zeros(*k_epi.shape[:-1], self.net.slot_dim, dtype=k_epi.dtype, device=k_epi.device)

    # --- Equivariant Tri-Memory Batched Recursive Rollout (Pure PyTorch!) ---
    def _imagine_step_equivariant(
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        use_fast = not self.training_mode
        e_t = self.rebinder.transform(tok_t) if (use_rb and use_fast) else tok_t

        lin_mem = self.ent_lin_rb if use_rb else self.ent_lin_id
        epi_kv = self.ent_epi_rb if use_rb else self.ent_epi_id
        copy_mem = self.ent_copy_rb if use_rb else self.ent_copy_id
        pcopy_mem = self.ent_pcopy_rb if use_rb else self.ent_pcopy_id
        glob_mem = self.ent_glob_rb if use_rb else self.ent_glob_id
        out_mem = self.ent_out_rb if use_rb else self.ent_out_id
        out_kv = self.ent_out_kv_rb if use_rb else self.ent_out_kv_id

        pr = self.net.forward_equivariant_dynamics(g, s, p, e_t, self._rel_edges_t, compute_fast_bases=use_fast)
        next_s = s + pr["prior_ds"]
        next_p = p + pr["prior_dp"]
        next_g = g + pr["prior_dg"]

        if use_fast:
            if self.enable_scratchpad:
                # 1. Peer Transport (1-shot cyclic rotate / advection)
                ds_copy = torch.einsum("bndm,m->bnd", pr["x_copy"], copy_mem.M[0, 0])
                dp_copy = torch.einsum("bndm,m->bnd", pr["x_pcopy"], pcopy_mem.M[0, 0])
                dg_lin = glob_mem.predict(pr["k_glob"].unsqueeze(1))
                next_s = next_s + ds_copy
                next_p = next_p + dp_copy
                next_g = next_g + dg_lin
            # 2. Cycle-Free Bayesian DAG Local Dynamics (Exact Episodic Lookup + Linear Zero-Shot Fallback!)
            next_s = next_s + self._predict_local_dag(pr["k_tok_lin"], pr["k_tok_epi"], lin_mem, epi_kv)

        next_s = F.normalize(next_s, p=2, dim=-1, eps=1e-5)
        next_p = next_p.clamp(-1.5, 1.5)
        next_g = next_g.clamp(-2.0, 2.0)

        z_next, _, _ = self.net.evaluate_state(next_g, next_s, c, next_p)
        out_pr = self.net.forward_equivariant_outcome(
            z_eval, z_next, s, next_s, pr["rel"], e_t, compute_fast_bases=use_fast
        )

        r_hat = out_pr["prior_rew"]
        d_hat = torch.sigmoid(out_pr["done_logit"])
        sig = None

        if use_fast:
            psi_o = out_pr["psi_b_out"].unsqueeze(1)  # [B, 1, K]
            fo = out_mem.predict(psi_o) if self.enable_scratchpad else torch.zeros(g.shape[0], 2, device=self.device)
            if self.enable_episodic_kv:
                fo = fo + out_kv.query(out_pr["key_b_out"])
            r_hat = r_hat + fo[:, 0]
            d_hat = (d_hat + fo[:, 1]).clamp(0.0, 1.0)
            if need_sigma:
                sig_o = out_mem.uncertainty(psi_o) if self.enable_scratchpad else torch.zeros(g.shape[0], device=self.device)
                if self.enable_scratchpad:
                    sig_t = lin_mem.uncertainty(pr["k_tok_lin"]).mean(dim=1)
                else:
                    sig_t = torch.zeros(g.shape[0], device=self.device)
                # Also reward visiting novel conjunctive (rel, s, a) triples not yet in episodic KV!
                if self.enable_episodic_kv and epi_kv.size > 0:
                    sims = torch.matmul(pr["k_tok_epi"], epi_kv.keys[: epi_kv.size].T).max(dim=-1).values
                    nov = (1.0 - sims.clamp(0.0, 1.0)).mean(dim=1)
                elif self.enable_episodic_kv:
                    nov = torch.ones(g.shape[0], device=self.device)
                else:
                    nov = torch.zeros(g.shape[0], device=self.device)
                sig = 0.40 * sig_o + 0.35 * sig_t + 0.45 * nov
        return next_g, next_s, next_p, z_next, r_hat, d_hat, sig

    def _score_equivariant(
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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n_act = tok_t.shape[0]
        c1 = c0.expand(n_act, -1, -1)
        g1, s1, p1, z1, r1, d1, sig = self._imagine_step_equivariant(
            g0.expand(n_act, -1), s0.expand(n_act, -1, -1), c1, p0.expand(n_act, -1, -1),
            z0.expand(n_act, -1), tok_t, use_rb=use_rb, need_sigma=need_sigma,
        )
        v1 = self.net.value(z1)
        q1 = r1 + self.gamma * (1.0 - d1) * v1

        eff_depth = 1 if self.training_mode else self.rollout_depth_comp
        if eff_depth >= 2:
            # Top-K branch pruning keeps rollout O(K * A) even when A = 16..64!
            if n_act > self.max_branch_a:
                top_a = torch.topk(q1, k=self.max_branch_a).indices
                tok_br = tok_t[top_a]
                k_br = self.max_branch_a
            else:
                tok_br = tok_t
                k_br = n_act

            g1_r = g1.repeat_interleave(k_br, dim=0)
            s1_r = s1.repeat_interleave(k_br, dim=0)
            c1_r = c1.repeat_interleave(k_br, dim=0)
            p1_r = p1.repeat_interleave(k_br, dim=0)
            z1_r = z1.repeat_interleave(k_br, dim=0)
            tok2 = tok_br.repeat(n_act, 1)

            g2, s2, p2, z2, r2, d2, _ = self._imagine_step_equivariant(
                g1_r, s1_r, c1_r, p1_r, z1_r, tok2, use_rb=use_rb, need_sigma=False
            )
            v2_flat = self.net.value(z2)
            q2_flat = r2 + self.gamma * (1.0 - d2) * v2_flat
            q2_mat = q2_flat.view(n_act, k_br)

            if eff_depth >= 3:
                K = min(self.beam_per_branch, k_br)
                top_j = torch.topk(q2_mat, k=K, dim=1).indices  # [n_act, K]
                flat_idx = (torch.arange(n_act, device=self.device).unsqueeze(1) * k_br + top_j).reshape(-1)
                B_beam = flat_idx.shape[0]

                _, _, _, z3, r3, d3, _ = self._imagine_step_equivariant(
                    g2[flat_idx].repeat_interleave(k_br, dim=0),
                    s2[flat_idx].repeat_interleave(k_br, dim=0),
                    c1_r[flat_idx].repeat_interleave(k_br, dim=0),
                    p2[flat_idx].repeat_interleave(k_br, dim=0),
                    z2[flat_idx].repeat_interleave(k_br, dim=0),
                    tok_br.repeat(B_beam, 1),
                    use_rb=use_rb,
                    need_sigma=False,
                )
                v3_flat = self.net.value(z3)
                q3_max = (r3 + self.gamma * (1.0 - d3) * v3_flat).view(B_beam, k_br).max(dim=1).values
                v2_eff = (1.0 - self.step3_blend_comp) * v2_flat[flat_idx] + self.step3_blend_comp * q3_max
                q2_backed = r2[flat_idx] + self.gamma * (1.0 - d2[flat_idx]) * v2_eff
                q2_mat_upd = q2_mat.clone()
                rows = torch.arange(n_act, device=self.device).repeat_interleave(K)
                q2_mat_upd[rows, top_j.reshape(-1)] = q2_backed
                q2_max = q2_mat_upd.max(dim=1).values
            else:
                q2_max = q2_mat.max(dim=1).values

            v_eff = (1.0 - self.step2_blend_comp) * v1 + self.step2_blend_comp * q2_max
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
        g0, x0, c0, p0 = self._slots_to_tensors([self.slot_parser(obs)])
        s0 = self.net.encode_slots(x0)
        z0, hg0, E0 = self.net.evaluate_state(g0, s0, c0, p0)

        toks = np.asarray([self.action_encoder(obs, a) for a in legal_actions], dtype=np.float32)
        tok_t = torch.from_numpy(toks).to(self.device)
        w_rb = self.rebind_weight
        w_b = self.path_b_weight
        need_sig = not deterministic

        if self.training_mode:
            if w_b <= 0.25:
                scores_t, sig_t = self._score_holistic(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
            elif w_b >= 0.65:
                scores_t, sig_t = self._score_equivariant(g0, s0, c0, p0, z0, tok_t, use_rb=False, need_sigma=False)
            else:
                sc_a, sig_a = self._score_holistic(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
                sc_b, _ = self._score_equivariant(g0, s0, c0, p0, z0, tok_t, use_rb=False, need_sigma=False)
                scores_t = (1.0 - w_b) * sc_a + w_b * sc_b
                sig_t = sig_a
        elif w_b <= 0.25:
            scores_t, sig_t = self._score_holistic(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
        elif w_b >= 0.75:
            scores_t, sig_t = self._score_equivariant(g0, s0, c0, p0, z0, tok_t, use_rb=(w_rb >= 0.50), need_sigma=need_sig)
        else:
            sc_a, sig_a = self._score_holistic(g0, s0, p0, z0, hg0, E0, tok_t, w_rb, need_sigma=need_sig)
            sc_b, sig_b = self._score_equivariant(g0, s0, c0, p0, z0, tok_t, use_rb=(w_rb >= 0.50), need_sigma=need_sig)
            scores_t = (1.0 - w_b) * sc_a + w_b * sc_b
            sig_t = None if (sig_a is None or sig_b is None) else ((1.0 - w_b) * sig_a + w_b * sig_b)

        if (not deterministic) and (sig_t is not None):
            exp_scale = self.explore_bonus / (1.0 + 0.014 * self._fast_steps)
            scores_t = scores_t + exp_scale * sig_t.clamp(max=2.5)

        scores = scores_t.detach().cpu().numpy()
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

    @torch.no_grad()
    def act_batch(self, obs_list: list[np.ndarray], *, deterministic: bool = True) -> list[int]:
        """Vectorized GPU-batched action selection for `B` parallel environments (all `A` actions legal)."""
        B = len(obs_list)
        if B == 0:
            return []
        if (not deterministic) or self.training_mode:
            mask = np.ones(self.num_actions, dtype=bool)
            return [self.act(o, mask, deterministic=deterministic) for o in obs_list]

        A = self.action_dim
        D_z = self.net.eval_latent_dim
        g0, x0, c0, p0 = self._slots_to_tensors([self.slot_parser(o) for o in obs_list])
        s0 = self.net.encode_slots(x0)
        z0, hg0, E0 = self.net.evaluate_state(g0, s0, c0, p0)

        tok_all = self._proto_actions_t  # [A, A]
        w_rb = self.rebind_weight
        w_b = self.path_b_weight

        def _batch_hol() -> torch.Tensor:
            g_r = g0.repeat_interleave(A, dim=0)
            hg_r = hg0.repeat_interleave(A, dim=0)
            E_r = E0.repeat_interleave(A, dim=0)
            s_r = s0.repeat_interleave(A, dim=0)
            p_r = p0.repeat_interleave(A, dim=0)
            tok_r = tok_all.repeat(B, 1)

            def _st1(e_t, mem, kv):
                pr = self.net.forward_holistic(g_r, hg_r, E_r, s_r, p_r, e_t, compute_fast_bases=True)
                fo = (
                    mem.predict(pr["psi_hol"].unsqueeze(1))
                    if self.enable_scratchpad
                    else torch.zeros(B * A, self.net.hol_out_dim, device=self.device)
                )
                if self.enable_episodic_kv:
                    fo = fo + kv.query(pr["key_hol"])
                dz = pr["prior_dz"] + fo[:, :D_z]
                r = pr["prior_rew"] + fo[:, D_z]
                d = (torch.sigmoid(pr["done_logit"]) + fo[:, D_z + 1]).clamp(0.0, 1.0)
                return dz, r, d

            if w_rb <= 0.14:
                dz1, r1, d1 = _st1(tok_r, self.hol_mem_id, self.hol_kv_id)
            elif w_rb >= 0.86:
                dz1, r1, d1 = _st1(self.rebinder.transform(tok_r), self.hol_mem_rb, self.hol_kv_rb)
            else:
                dz_i, r_i, d_i = _st1(tok_r, self.hol_mem_id, self.hol_kv_id)
                dz_r, r_r, d_r = _st1(self.rebinder.transform(tok_r), self.hol_mem_rb, self.hol_kv_rb)
                dz1 = (1.0 - w_rb) * dz_i + w_rb * dz_r
                r1 = (1.0 - w_rb) * r_i + w_rb * r_r
                d1 = ((1.0 - w_rb) * d_i + w_rb * d_r).clamp(0.0, 1.0)

            z1 = z0.repeat_interleave(A, dim=0) + dz1
            v1 = self.net.value(z1)
            k_br = min(A, self.max_branch_a)
            q1_mat = (r1 + self.gamma * (1.0 - d1) * v1).view(B, A)
            top_a = (
                torch.topk(q1_mat, k=k_br, dim=1).indices
                if A > k_br
                else torch.arange(A, device=self.device).unsqueeze(0).expand(B, -1)
            )
            tok_sub = tok_all[top_a]  # [B, k_br, A]
            z1_grid = z1.repeat_interleave(k_br, dim=0)
            tok2 = tok_sub.repeat_interleave(A, dim=0).reshape(B * A * k_br, A)
            use_rb2 = w_rb >= 0.50
            e2 = self.rebinder.transform(tok2) if use_rb2 else tok2
            mem2 = self.hol_lat2_rb if use_rb2 else self.hol_lat2_id
            p_dz2, p_r2, p_d2_l, psi2 = self.net.forward_holistic_step2(z1_grid, e2)
            fo2 = (
                mem2.predict(psi2.unsqueeze(1))
                if self.enable_scratchpad
                else torch.zeros(B * A * k_br, self.net.hol_out_dim, device=self.device)
            )
            v2 = self.net.value(z1_grid + p_dz2 + fo2[:, :D_z])
            r2 = p_r2 + fo2[:, D_z]
            d2 = (torch.sigmoid(p_d2_l) + fo2[:, D_z + 1]).clamp(0.0, 1.0)
            q2_max = (r2 + self.gamma * (1.0 - d2) * v2).view(B * A, k_br).max(dim=1).values
            v_eff = (1.0 - self.step2_blend_hol) * v1 + self.step2_blend_hol * q2_max
            return (r1 + self.gamma * (1.0 - d1) * v_eff).view(B, A)

        def _batch_comp() -> torch.Tensor:
            use_rb = w_rb >= 0.50
            g1, s1, p1, z1, r1, d1, _ = self._imagine_step_equivariant(
                g0.repeat_interleave(A, dim=0),
                s0.repeat_interleave(A, dim=0),
                c0.repeat_interleave(A, dim=0),
                p0.repeat_interleave(A, dim=0),
                z0.repeat_interleave(A, dim=0),
                tok_all.repeat(B, 1),
                use_rb=use_rb,
                need_sigma=False,
            )
            v1 = self.net.value(z1)
            q1_mat = (r1 + self.gamma * (1.0 - d1) * v1).view(B, A)
            if self.rollout_depth_comp < 2:
                return q1_mat

            k_br = min(A, self.max_branch_a)
            top_a = (
                torch.topk(q1_mat, k=k_br, dim=1).indices
                if A > k_br
                else torch.arange(A, device=self.device).unsqueeze(0).expand(B, -1)
            )
            tok_sub = tok_all[top_a]  # [B, k_br, A]
            tok2 = tok_sub.unsqueeze(1).expand(B, A, k_br, A).reshape(B * A * k_br, A)
            c1_r = c0.repeat_interleave(A * k_br, dim=0)

            g2, s2, p2, z2, r2, d2, _ = self._imagine_step_equivariant(
                g1.repeat_interleave(k_br, dim=0),
                s1.repeat_interleave(k_br, dim=0),
                c1_r,
                p1.repeat_interleave(k_br, dim=0),
                z1.repeat_interleave(k_br, dim=0),
                tok2,
                use_rb=use_rb,
                need_sigma=False,
            )
            v2_flat = self.net.value(z2)
            q2_flat = r2 + self.gamma * (1.0 - d2) * v2_flat
            q2_mat = q2_flat.view(B * A, k_br)

            if self.rollout_depth_comp >= 3:
                K = min(self.beam_per_branch, k_br)
                top_j = torch.topk(q2_mat, k=K, dim=1).indices  # [B * A, K]
                flat_idx = (torch.arange(B * A, device=self.device).unsqueeze(1) * k_br + top_j).reshape(-1)
                B_beam = flat_idx.shape[0]  # B * A * K
                tok3 = tok_sub.unsqueeze(1).unsqueeze(2).expand(B, A, K, k_br, A).reshape(B_beam * k_br, A)
                _, _, _, z3, r3, d3, _ = self._imagine_step_equivariant(
                    g2[flat_idx].repeat_interleave(k_br, dim=0),
                    s2[flat_idx].repeat_interleave(k_br, dim=0),
                    c0.repeat_interleave(A * K * k_br, dim=0),
                    p2[flat_idx].repeat_interleave(k_br, dim=0),
                    z2[flat_idx].repeat_interleave(k_br, dim=0),
                    tok3,
                    use_rb=use_rb,
                    need_sigma=False,
                )
                v3_flat = self.net.value(z3)
                q3_max = (r3 + self.gamma * (1.0 - d3) * v3_flat).view(B_beam, k_br).max(dim=1).values
                v2_eff = (1.0 - self.step3_blend_comp) * v2_flat[flat_idx] + self.step3_blend_comp * q3_max
                q2_backed = r2[flat_idx] + self.gamma * (1.0 - d2[flat_idx]) * v2_eff
                q2_mat_upd = q2_mat.clone()
                rows = torch.arange(B * A, device=self.device).repeat_interleave(K)
                q2_mat_upd[rows, top_j.reshape(-1)] = q2_backed
                q2_max = q2_mat_upd.max(dim=1).values
            else:
                q2_max = q2_mat.max(dim=1).values

            v_eff = (1.0 - self.step2_blend_comp) * v1 + self.step2_blend_comp * q2_max
            return (r1 + self.gamma * (1.0 - d1) * v_eff).view(B, A)

        if w_b <= 0.25:
            scores = _batch_hol()
        elif w_b >= 0.75:
            scores = _batch_comp()
        else:
            scores = (1.0 - w_b) * _batch_hol() + w_b * _batch_comp()
        return scores.argmax(dim=-1).detach().cpu().tolist()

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
        tok_t = torch.from_numpy(tok).unsqueeze(0).to(self.device)
        actual_out2 = torch.tensor([actual_r, actual_d], dtype=torch.float32, device=self.device)

        if self.training_mode:
            s_a_snap = self.hol_mem_id.M[0].T.detach().cpu().numpy().copy()  # [K, D_out]
            lat_a_snap = self.hol_lat2_id.M[0].T.detach().cpu().numpy().copy()
            with torch.no_grad():
                g_pair, x_pair, c_pair, p_pair = self._slots_to_tensors([cur_slots, nxt_slots])
                s_pair = self.net.encode_slots(x_pair)
                ze_pair, hg_pair, E_pair = self.net.evaluate_state(g_pair, s_pair, c_pair, p_pair)
                actual_dz = ze_pair[1] - ze_pair[0]
                actual_y_hol = torch.cat([actual_dz, actual_out2], dim=0)
                pr_a = self.net.forward_holistic(
                    g_pair[0:1], hg_pair[0:1], E_pair[0:1], s_pair[0:1], p_pair[0:1], tok_t, compute_fast_bases=True
                )
                self._update_holistic(
                    pr_a, 0, ze_pair[0:1], tok_t, actual_y_hol, self.hol_mem_id, self.hol_lat2_id, self.hol_kv_id
                )

            self._ep_cur.append(cur_slots)
            self._ep_tok.append(tok)
            self._ep_nxt.append(nxt_slots)
            self._ep_fast_hol.append(s_a_snap)
            self._ep_lat_hol.append(lat_a_snap)
            self._ep_rewards.append(actual_r)
            self._ep_dones.append(bool(done))
            self._fast_steps += 1
            return

        with torch.no_grad():
            g_pair, x_pair, c_pair, p_pair = self._slots_to_tensors([cur_slots, nxt_slots])
            s_pair = self.net.encode_slots(x_pair)
            ze_pair, hg_pair, E_pair = self.net.evaluate_state(g_pair, s_pair, c_pair, p_pair)

            g_cur, s_cur, c_cur, p_cur = g_pair[0:1], s_pair[0:1], c_pair[0:1], p_pair[0:1]
            ze_cur, hg_cur, E_cur = ze_pair[0:1], hg_pair[0:1], E_pair[0:1]
            s_nxt, ze_nxt = s_pair[1:2], ze_pair[1:2]

            actual_dz = ze_pair[1] - ze_pair[0]
            actual_dg = g_pair[1] - g_pair[0]
            actual_ds = s_pair[1] - s_pair[0]
            actual_dp = p_pair[1] - p_pair[0]
            actual_y_hol = torch.cat([actual_dz, actual_out2], dim=0)
            D_z = self.net.eval_latent_dim

            def _eval_hol_loss(pr_a_dict: dict[str, torch.Tensor], row: int, mem: KalmanDeltaMemory, kv: EpisodicAttentionMemory) -> float:
                fo = mem.predict(pr_a_dict["psi_hol"][row : row + 1].unsqueeze(1))[0] if self.enable_scratchpad else torch.zeros(self.net.hol_out_dim, device=self.device)
                if self.enable_episodic_kv:
                    fo = fo + kv.query(pr_a_dict["key_hol"][row : row + 1])[0]
                p_dz = pr_a_dict["prior_dz"][row] + fo[:D_z]
                p_r = float(pr_a_dict["prior_rew"][row].item()) + float(fo[D_z].item())
                p_d = max(0.0, min(1.0, float(torch.sigmoid(pr_a_dict["done_logit"][row]).item()) + float(fo[D_z + 1].item())))
                return float(((p_dz - actual_dz) ** 2).mean().item() + 0.5 * ((p_r - actual_r) ** 2 + (p_d - actual_d) ** 2))

            def _eval_comp_loss(use_rb: bool) -> float:
                _, s_bh, _, z_bh, r_bh, d_bh, _ = self._imagine_step_equivariant(
                    g_cur, s_cur, c_cur, p_cur, ze_cur, tok_t, use_rb=use_rb, need_sigma=False
                )
                p_dz = z_bh[0] - ze_cur[0]
                s_mse = float(((s_bh[0] - s_nxt[0]) ** 2).mean().item())
                return float(
                    ((p_dz - actual_dz) ** 2).mean().item()
                    + 0.5 * ((float(r_bh[0].item()) - actual_r) ** 2 + (float(d_bh[0].item()) - actual_d) ** 2)
                    + 1.0 * min(s_mse, 0.18)
                )

            path_prior = self._path_prior_logit()

            if self.enable_rebind:
                e_rb_pre = self.rebinder.transform(tok_t)
                e_batch = torch.cat([tok_t, e_rb_pre, self._proto_actions_t], dim=0)
                M_b = e_batch.shape[0]

                pr_a_all = self.net.forward_holistic(
                    g_cur.expand(M_b, -1), hg_cur.expand(M_b, -1), E_cur.expand(M_b, -1, -1),
                    s_cur.expand(M_b, -1, -1), p_cur.expand(M_b, -1, -1), e_batch, compute_fast_bases=True,
                )
                pr_b_all = self.net.forward_equivariant_dynamics(
                    g_cur.expand(M_b, -1), s_cur.expand(M_b, -1, -1), p_cur.expand(M_b, -1, -1),
                    e_batch, self._rel_edges_t, compute_fast_bases=True,
                )

                loss_hol = min(
                    _eval_hol_loss(pr_a_all, 0, self.hol_mem_id, self.hol_kv_id),
                    _eval_hol_loss(pr_a_all, 1, self.hol_mem_rb, self.hol_kv_rb),
                )
                loss_comp = min(_eval_comp_loss(False), _eval_comp_loss(True))
                delta_path = max(-1.5, min(1.5, math.log((loss_hol + 0.005) / (loss_comp + 0.005))))
                self.path_bma_logit = max(
                    -6.0,
                    min(6.0, self.path_bma_decay * self.path_bma_logit + (1.0 - self.path_bma_decay) * path_prior + delta_path),
                )
                w_b = self.path_b_weight

                if self.enable_bma_gate:
                    def _loss_ya(p_vec: torch.Tensor) -> float:
                        return float(
                            ((p_vec[:D_z] - actual_dz) ** 2).mean().item()
                            + 0.20 * ((float(p_vec[D_z].item()) - actual_r) ** 2)
                            + 0.20 * ((float(p_vec[D_z + 1].item()) - actual_d) ** 2)
                        )

                    def _rebind_preq(row: int, h_mem, h_kv, b_lin, b_epi, b_copy, b_pcopy, b_glob) -> tuple[float, float]:
                        prior_ya = torch.cat(
                            [
                                pr_a_all["prior_dz"][row],
                                torch.tensor([float(pr_a_all["prior_rew"][row].item()), float(torch.sigmoid(pr_a_all["done_logit"][row]).item())], device=self.device),
                            ]
                        )
                        pred_ya = prior_ya.clone()
                        if self.enable_scratchpad:
                            pred_ya = pred_ya + h_mem.predict(pr_a_all["psi_hol"][row : row + 1].unsqueeze(1))[0]
                        if self.enable_episodic_kv:
                            pred_ya = pred_ya + h_kv.query(pr_a_all["key_hol"][row : row + 1])[0]
                        err_a_p = _loss_ya(prior_ya)
                        err_a_f = _loss_ya(pred_ya)

                        pb_ds = pr_b_all["prior_ds"][row]
                        pb_dp = pr_b_all["prior_dp"][row]
                        pb_dg = pr_b_all["prior_dg"][row]
                        pred_ds = pb_ds.clone()
                        pred_dp = pb_dp.clone()
                        pred_dg = pb_dg.clone()
                        if self.enable_scratchpad:
                            pred_ds = pred_ds + torch.einsum("ndm,m->nd", pr_b_all["x_copy"][row], b_copy.M[0, 0])
                            pred_dp = pred_dp + torch.einsum("ndm,m->nd", pr_b_all["x_pcopy"][row], b_pcopy.M[0, 0])
                            pred_dg = pred_dg + b_glob.predict(pr_b_all["k_glob"][row : row + 1].unsqueeze(1))[0]
                        pred_ds = pred_ds + self._predict_local_dag(pr_b_all["k_tok_lin"][row], pr_b_all["k_tok_epi"][row], b_lin, b_epi)
                        err_b_p = float(((pb_ds - actual_ds) ** 2).mean().item() + ((pb_dp - actual_dp) ** 2).mean().item() + 0.5 * ((pb_dg - actual_dg) ** 2).mean().item())
                        err_b_f = float(((pred_ds - actual_ds) ** 2).mean().item() + ((pred_dp - actual_dp) ** 2).mean().item() + 0.5 * ((pred_dg - actual_dg) ** 2).mean().item())
                        return (1.0 - w_b) * err_a_f + w_b * err_b_f, (1.0 - w_b) * err_a_p + w_b * err_b_p

                    full_i, prior_i = _rebind_preq(0, self.hol_mem_id, self.hol_kv_id, self.ent_lin_id, self.ent_epi_id, self.ent_copy_id, self.ent_pcopy_id, self.ent_glob_id)
                    full_r, prior_r = _rebind_preq(1, self.hol_mem_rb, self.hol_kv_rb, self.ent_lin_rb, self.ent_epi_rb, self.ent_copy_rb, self.ent_pcopy_rb, self.ent_glob_rb)
                    delta_rb = max(-2.0, min(2.0, (0.5 * (full_i - full_r) + 0.5 * (prior_i - prior_r)) / self.bma_temp))
                    self.bma_logit = max(
                        -6.0,
                        min(6.0, self.bma_decay * self.bma_logit + (1.0 - self.bma_decay) * self.bma_prior_logit + delta_rb),
                    )

                # Log-Odds Simplex Action-Embedding Rebinding Update (Exact Bayes-Posterior GoF Weighting!)
                err_a = ((pr_a_all["prior_dz"][2:] - actual_dz.unsqueeze(0)) ** 2).mean(dim=-1) + 0.05 * ((pr_a_all["prior_rew"][2:] - actual_r) ** 2)
                min_a = float(err_a.min().item())
                fit_a = math.exp(-min_a / 0.25)
                log_ev_a = -fit_a * (err_a - min_a) / self.rebind_temp

                err_b = (
                    ((pr_b_all["prior_ds"][2:] - actual_ds.unsqueeze(0)) ** 2).mean(dim=(1, 2))
                    + ((pr_b_all["prior_dp"][2:] - actual_dp.unsqueeze(0)) ** 2).mean(dim=(1, 2))
                    + 0.5 * ((pr_b_all["prior_dg"][2:] - actual_dg.unsqueeze(0)) ** 2).mean(dim=-1)
                )
                min_b = float(err_b.min().item())
                fit_b = math.exp(-min_b / 0.12)
                log_ev_b = -fit_b * (err_b - min_b) / self.rebind_temp

                w_b_ev = (w_b * fit_b) / max((1.0 - w_b) * fit_a + w_b * fit_b, 1e-4)
                log_ev = (1.0 - w_b_ev) * log_ev_a + w_b_ev * log_ev_b
                self.rebinder.update(tok_t[0], log_ev)

                # Update Holistic fast memory (both H_id and H_rebind)
                self._update_holistic(pr_a_all, 0, ze_cur, tok_t, actual_y_hol, self.hol_mem_id, self.hol_lat2_id, self.hol_kv_id)
                e_rb = self.rebinder.transform(tok_t)
                pr_a_rb = self.net.forward_holistic(g_cur, hg_cur, E_cur, s_cur, p_cur, e_rb, compute_fast_bases=True)
                self._update_holistic(pr_a_rb, 0, ze_cur, e_rb, actual_y_hol, self.hol_mem_rb, self.hol_lat2_rb, self.hol_kv_rb)

                # Update Equivariant Tri-Memory (active when competitive, during warmup, or when prior favors it)
                if w_b >= 0.08 or self._fast_steps < 24 or path_prior > -0.7:
                    out_b_id = self.net.forward_equivariant_outcome(ze_cur, ze_nxt, s_cur, s_nxt, pr_b_all["rel"][0:1], tok_t)
                    self._update_equivariant(
                        pr_b_all, 0, out_b_id, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.ent_lin_id, self.ent_epi_id, self.ent_copy_id, self.ent_pcopy_id,
                        self.ent_glob_id, self.ent_out_id, self.ent_out_kv_id,
                    )
                    pr_b_rb = self.net.forward_equivariant_dynamics(g_cur, s_cur, p_cur, e_rb, self._rel_edges_t, compute_fast_bases=True)
                    out_b_rb = self.net.forward_equivariant_outcome(ze_cur, ze_nxt, s_cur, s_nxt, pr_b_rb["rel"], e_rb)
                    self._update_equivariant(
                        pr_b_rb, 0, out_b_rb, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.ent_lin_rb, self.ent_epi_rb, self.ent_copy_rb, self.ent_pcopy_rb,
                        self.ent_glob_rb, self.ent_out_rb, self.ent_out_kv_rb,
                    )
            else:
                pr_a = self.net.forward_holistic(g_cur, hg_cur, E_cur, s_cur, p_cur, tok_t, compute_fast_bases=True)
                loss_hol = _eval_hol_loss(pr_a, 0, self.hol_mem_id, self.hol_kv_id)
                loss_comp = _eval_comp_loss(False)
                delta_path = max(-1.5, min(1.5, math.log((loss_hol + 0.005) / (loss_comp + 0.005))))
                self.path_bma_logit = max(
                    -6.0,
                    min(6.0, self.path_bma_decay * self.path_bma_logit + (1.0 - self.path_bma_decay) * path_prior + delta_path),
                )
                w_b = self.path_b_weight
                self._update_holistic(pr_a, 0, ze_cur, tok_t, actual_y_hol, self.hol_mem_id, self.hol_lat2_id, self.hol_kv_id)
                if w_b >= 0.08 or self._fast_steps < 24 or path_prior > -0.7:
                    pr_b = self.net.forward_equivariant_dynamics(g_cur, s_cur, p_cur, tok_t, self._rel_edges_t, compute_fast_bases=True)
                    out_b = self.net.forward_equivariant_outcome(ze_cur, ze_nxt, s_cur, s_nxt, pr_b["rel"], tok_t)
                    self._update_equivariant(
                        pr_b, 0, out_b, actual_ds, actual_dp, actual_dg, actual_out2,
                        self.ent_lin_id, self.ent_epi_id, self.ent_copy_id, self.ent_pcopy_id,
                        self.ent_glob_id, self.ent_out_id, self.ent_out_kv_id,
                    )

        self._fast_steps += 1

    def _update_holistic(
        self,
        pr_a: dict[str, torch.Tensor],
        row: int,
        ze_cur: torch.Tensor,
        e_t: torch.Tensor,
        actual_y: torch.Tensor,
        mem: KalmanDeltaMemory,
        mem_lat2: KalmanDeltaMemory,
        kv: EpisodicAttentionMemory,
    ) -> None:
        D_z = self.net.eval_latent_dim
        prior_y = torch.cat(
            [
                pr_a["prior_dz"][row],
                torch.tensor([float(pr_a["prior_rew"][row].item()), float(torch.sigmoid(pr_a["done_logit"][row]).item())], device=self.device),
            ]
        )
        psi = pr_a["psi_hol"][row]
        key = pr_a["key_hol"][row]
        res_target = actual_y - prior_y

        if self.enable_scratchpad:
            pred_fast = mem.predict(psi.view(1, 1, -1))[0]
            err = res_target - pred_fast
            shock = max(abs(float(err[D_z].item())), abs(float(err[D_z + 1].item())))
            if self.enable_episodic_kv and (not self.training_mode) and shock >= 0.45:
                psi_loc = psi.clone()
                psi_loc[: self.action_dim].mul_(0.15)
                mem.update(psi_loc.view(1, 1, -1), res_target.unsqueeze(0))
            else:
                mem.update(psi.view(1, 1, -1), res_target.unsqueeze(0))

        if self.enable_episodic_kv and (not self.training_mode):
            post_fast = mem.predict(psi.view(1, 1, -1))[0] if self.enable_scratchpad else torch.zeros_like(res_target)
            post_res = res_target - post_fast
            post_shock = max(
                abs(float(post_res[D_z].item())),
                abs(float(post_res[D_z + 1].item())),
                float(torch.sqrt((post_res[:D_z] ** 2).mean()).item()),
            )
            kv.observe(key, post_res, shocks=torch.tensor(post_shock, device=self.device))

        if self.enable_scratchpad:
            p_dz2, p_r2, p_d2_l, psi2 = self.net.forward_holistic_step2(ze_cur, e_t)
            prior_y2 = torch.cat(
                [
                    p_dz2[0],
                    torch.tensor([float(p_r2[0].item()), float(torch.sigmoid(p_d2_l[0]).item())], device=self.device),
                ]
            )
            mem_lat2.update(psi2[0].view(1, 1, -1), (actual_y - prior_y2).unsqueeze(0))

    def _update_equivariant(
        self,
        pr_b: dict[str, torch.Tensor],
        row: int,
        out_b: dict[str, torch.Tensor],
        actual_ds: torch.Tensor,
        actual_dp: torch.Tensor,
        actual_dg: torch.Tensor,
        actual_out2: torch.Tensor,
        lin_mem: KalmanDeltaMemory,
        epi_kv: EpisodicAttentionMemory,
        copy_mem: KalmanDeltaMemory,
        pcopy_mem: KalmanDeltaMemory,
        glob_mem: KalmanDeltaMemory,
        out_mem: KalmanDeltaMemory,
        out_kv: EpisodicAttentionMemory,
    ) -> None:
        pds = pr_b["prior_ds"][row]        # [N, Ds]
        xc = pr_b["x_copy"][row]           # [N, Ds, K_copy]
        k_lin = pr_b["k_tok_lin"][row]     # [N, R, A + Ds]
        k_epi = pr_b["k_tok_epi"][row]     # [N, R + Ds + A]
        N, Ds = actual_ds.shape

        # Strict Cycle-Free DAG: Slow -> Peer Transport -> [Linear Scratchpad || Episodic Exact]
        pred_loc_pre = self._predict_local_dag(k_lin, k_epi, lin_mem, epi_kv)
        if self.enable_scratchpad:
            # 1. Peer Transport Scratchpad (exact Block-Woodbury over active non-zero diff slots!)
            xc_flat = xc.reshape(N * Ds, -1)
            mask_c = (xc_flat * xc_flat).sum(dim=-1) > 1e-6
            if bool(mask_c.any()):
                target_c = (actual_ds - pds - pred_loc_pre).reshape(N * Ds, 1)[mask_c]
                copy_mem.update(xc_flat[mask_c].unsqueeze(1), target_c)

            pred_copy_post = torch.einsum("ndm,m->nd", xc, copy_mem.M[0, 0])
            res_loc = actual_ds - pds - pred_copy_post

            # 2. Factorized Linear Scratchpad (independent stationary target -> ZERO feedback cycle!)
            lin_mem.update(k_lin, res_loc)

            # 3. Role Peer Transport (exact Block-Woodbury)
            pdp = pr_b["prior_dp"][row]
            xpc = pr_b["x_pcopy"][row]
            if float((actual_dp - pdp).abs().max().item()) > 1e-5 or float(pcopy_mem.M.abs().max().item()) > 1e-5:
                xpc_flat = xpc.reshape(-1, xpc.shape[-1])
                mask_p = (xpc_flat * xpc_flat).sum(dim=-1) > 1e-6
                if bool(mask_p.any()):
                    pcopy_mem.update(xpc_flat[mask_p].unsqueeze(1), (actual_dp - pdp).reshape(-1, 1)[mask_p])

            # 4. Zero-Kronecker Global Scratchpad
            glob_mem.update(pr_b["k_glob"][row].view(1, 1, -1), (actual_dg - pr_b["prior_dg"][row]).unsqueeze(0))
        else:
            res_loc = actual_ds - pds

        # 5. Infinite-Rank Conjunctive Episodic Residual Attention (independent stationary `res_loc`!)
        if self.enable_episodic_kv:
            epi_kv.observe(k_epi, res_loc)

        # 6. Equivariant Modified-Entity Outcome Memory
        po = torch.tensor(
            [float(out_b["prior_rew"][0].item()), float(torch.sigmoid(out_b["done_logit"][0]).item())],
            dtype=torch.float32,
            device=self.device,
        )
        psi_o = out_b["psi_b_out"][0]
        key_o = out_b["key_b_out"][0]
        res_o = actual_out2 - po
        if self.enable_scratchpad:
            err_o = res_o - out_mem.predict(psi_o.view(1, 1, -1))[0]
            shock = max(abs(float(err_o[0].item())), abs(float(err_o[1].item())))
            if self.enable_episodic_kv and shock >= 0.45:
                psi_loc = psi_o.clone()
                psi_loc[: self.action_dim].mul_(0.10)
                out_mem.update(psi_loc.view(1, 1, -1), res_o.unsqueeze(0))
            else:
                out_mem.update(psi_o.view(1, 1, -1), res_o.unsqueeze(0))

        if self.enable_episodic_kv:
            post_o = out_mem.predict(psi_o.view(1, 1, -1))[0] if self.enable_scratchpad else torch.zeros_like(res_o)
            post_res = res_o - post_o
            out_kv.observe(key_o, post_res, shocks=torch.tensor(float(post_res.abs().max().item()), device=self.device))

    def _append_replay(
        self,
        cur: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        tok: np.ndarray,
        nxt: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        fast_hol: np.ndarray,
        lat_hol: np.ndarray,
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
            self._rep_fast_hol[idx] = fast_hol
            self._rep_lat_hol[idx] = lat_hol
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
            self._rep_fast_hol.append(fast_hol)
            self._rep_lat_hol.append(lat_hol)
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
                self._ep_fast_hol[t], self._ep_lat_hol[t],
                self._ep_rewards[t], self._ep_dones[t], mc_returns[t],
            )
        self._ep_cur.clear()
        self._ep_tok.clear()
        self._ep_nxt.clear()
        self._ep_fast_hol.clear()
        self._ep_lat_hol.clear()
        self._ep_rewards.clear()
        self._ep_dones.clear()

        self._episodes_since_update += 1
        if self._episodes_since_update >= 4 and len(self._rep_g) >= 64:
            self._train_step()
            self._episodes_since_update = 0

    def _train_step(self) -> None:
        n_rep = len(self._rep_g)
        tau = self.expectile_tau
        D_z = self.net.eval_latent_dim
        dev = self.device

        for step_idx in range(5):
            idx = self.rng.integers(0, n_rep, size=min(self.batch_size, n_rep))
            B = len(idx)
            g_cur = torch.from_numpy(np.asarray([self._rep_g[int(i)] for i in idx], dtype=np.float32)).to(dev)
            x_cur = torch.from_numpy(np.asarray([self._rep_x[int(i)] for i in idx], dtype=np.float32)).to(dev)
            c_cur = torch.from_numpy(np.asarray([self._rep_c[int(i)] for i in idx], dtype=np.float32)).to(dev)
            p_cur = torch.from_numpy(np.asarray([self._rep_p[int(i)] for i in idx], dtype=np.float32)).to(dev)
            g_nxt = torch.from_numpy(np.asarray([self._rep_ng[int(i)] for i in idx], dtype=np.float32)).to(dev)
            x_nxt = torch.from_numpy(np.asarray([self._rep_nx[int(i)] for i in idx], dtype=np.float32)).to(dev)
            c_nxt = torch.from_numpy(np.asarray([self._rep_nc[int(i)] for i in idx], dtype=np.float32)).to(dev)
            p_nxt = torch.from_numpy(np.asarray([self._rep_np[int(i)] for i in idx], dtype=np.float32)).to(dev)
            tok_t = torch.from_numpy(np.asarray([self._rep_tok[int(i)] for i in idx], dtype=np.float32)).to(dev)
            Sa_t = torch.from_numpy(np.asarray([self._rep_fast_hol[int(i)] for i in idx], dtype=np.float32)).to(dev)
            Sla_t = torch.from_numpy(np.asarray([self._rep_lat_hol[int(i)] for i in idx], dtype=np.float32)).to(dev)
            r_t = torch.tensor([self._rep_reward[int(i)] for i in idx], dtype=torch.float32, device=dev)
            done_t = torch.tensor([float(self._rep_done[int(i)]) for i in idx], dtype=torch.float32, device=dev)
            mc_t = torch.tensor([self._rep_mc_ret[int(i)] for i in idx], dtype=torch.float32, device=dev)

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

            # 1. Shared Expectile Value Loss V*(z_eval)
            v_cur = self.net.value(ze_cur)
            diff = val_target - v_cur
            exp_w = torch.where(diff > 0.0, tau, 1.0 - tau) * 2.0
            loss_val = (exp_w * F.smooth_l1_loss(v_cur, val_target, reduction="none")).mean()

            # 2. Unit-Sphere Orthogonal Slot Anchor
            loss_slot_rec = F.mse_loss(self.net.slot_dec(s_cur), x_cur)
            s_flat = s_cur.reshape(-1, self.net.slot_dim)
            s_cent = s_flat - s_flat.mean(dim=0, keepdim=True)
            cov_s = (s_cent.T @ s_cent) / max(1, s_flat.shape[0] - 1)
            off_diag = cov_s - torch.diag(torch.diag(cov_s))
            loss_slot_orth = (off_diag ** 2).mean()

            # 3. Holistic Meta-Learning + Factorized Entity Information-Bottleneck
            dg_tgt = g_nxt - g_cur
            pr_a = self.net.forward_holistic(
                g_cur, hg_cur, E_cur, s_cur, p_cur, tok_t, compute_fast_bases=True, compute_aux=True
            )
            fast_a = torch.einsum("bk,bkd->bd", pr_a["psi_hol"], Sa_t)
            adapted_dz = pr_a["prior_dz"] + fast_a[:, :D_z]
            adapted_rew = pr_a["prior_rew"] + fast_a[:, D_z]
            adapted_done = (torch.sigmoid(pr_a["done_logit"]) + fast_a[:, D_z + 1]).clamp(0.0, 1.0)

            loss_a_dz = 0.5 * F.mse_loss(pr_a["prior_dz"], dz_target) + 0.5 * F.mse_loss(adapted_dz, dz_target)
            loss_a_rew = 0.5 * F.smooth_l1_loss(pr_a["prior_rew"], r_t) + 0.5 * F.smooth_l1_loss(adapted_rew, r_t)
            loss_a_done = 0.65 * F.binary_cross_entropy_with_logits(pr_a["done_logit"], done_t) + 0.35 * F.mse_loss(adapted_done, done_t)

            loss_ent_dg = 0.70 * F.smooth_l1_loss(pr_a["ent_dg"], dg_tgt) + 0.30 * F.smooth_l1_loss(pr_a["ent_dg_pos"], dg_tgt)
            loss_ent_rew = 0.70 * F.smooth_l1_loss(pr_a["ent_rew"], r_t) + 0.30 * F.smooth_l1_loss(pr_a["ent_rew_pos"], r_t)
            loss_ent_done = (
                0.70 * F.binary_cross_entropy_with_logits(pr_a["ent_done_logit"], done_t)
                + 0.30 * F.binary_cross_entropy_with_logits(pr_a["ent_done_pos"], done_t)
            )

            lp_dz, lp_rew, lp_done_l, lpsi = self.net.forward_holistic_step2(ze_cur, tok_t)
            lfast = torch.einsum("bk,bkd->bd", lpsi, Sla_t)
            lad_dz = lp_dz + lfast[:, :D_z]
            lad_rew = lp_rew + lfast[:, D_z]
            loss_a_lat_dz = 0.5 * F.mse_loss(lp_dz, dz_target) + 0.5 * F.mse_loss(lad_dz, dz_target)
            loss_a_lat_rew = 0.5 * F.smooth_l1_loss(lp_rew, r_t) + 0.5 * F.smooth_l1_loss(lad_rew, r_t)
            loss_a_lat_done = F.binary_cross_entropy_with_logits(lp_done_l, done_t)

            loss_enc_align = F.mse_loss(ze_nxt - ze_cur, adapted_dz.detach())

            non_done = done_t < 0.5
            if bool(non_done.any()):
                v_imag1 = self.net.value(ze_cur.detach()[non_done] + adapted_dz[non_done])
                v_imag2 = self.net.value(ze_cur.detach()[non_done] + lad_dz[non_done])
                loss_val_imag = 0.65 * F.smooth_l1_loss(v_imag1, v_next_ema[non_done]) + 0.35 * F.smooth_l1_loss(v_imag2, v_next_ema[non_done])
            else:
                loss_val_imag = torch.tensor(0.0, device=dev)

            # 4. Equivariant Per-Entity Physics + Invariant Outcome
            s_cur_det = s_cur.detach()
            s_nxt_det = s_nxt.detach()
            pr_b = self.net.forward_equivariant_dynamics(
                g_cur, s_cur_det, p_cur, tok_t, self._rel_edges_t, compute_fast_bases=False
            )
            loss_b_ds = F.mse_loss(pr_b["prior_ds"], s_nxt_det - s_cur_det)
            loss_b_dp = F.mse_loss(pr_b["prior_dp"], p_nxt - p_cur)
            loss_b_dg = F.mse_loss(pr_b["prior_dg"], dg_tgt)

            out_b = self.net.forward_equivariant_outcome(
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
                    out_b_hat = self.net.forward_equivariant_outcome(
                        ze_cur[:m_cal], ze_b_hat, s_cur_det[:m_cal], s_b_hat, pr_b["rel"][:m_cal], tok_t[:m_cal],
                        compute_fast_bases=False,
                    )
                    err_b_now = float(
                        (((ze_b_hat - ze_cur[:m_cal]) - dz_cur_net) ** 2).mean().item()
                        + 0.5 * ((out_b_hat["prior_rew"] - r_t[:m_cal]) ** 2).mean().item()
                        + 0.5 * ((torch.sigmoid(out_b_hat["done_logit"]) - done_t[:m_cal]) ** 2).mean().item()
                    )
                    self.net.ema_path_err[0].mul_(0.78).add_(err_a_now, alpha=0.22)
                    self.net.ema_path_err[1].mul_(0.78).add_(err_b_now, alpha=0.22)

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

    def clone(self) -> DeltaWorldTransformerAgent:
        cloned = copy.deepcopy(self)
        cloned.set_training_mode(False)
        for lst in (
            cloned._rep_g, cloned._rep_x, cloned._rep_c, cloned._rep_p, cloned._rep_tok,
            cloned._rep_ng, cloned._rep_nx, cloned._rep_nc, cloned._rep_np,
            cloned._rep_fast_hol, cloned._rep_lat_hol,
            cloned._rep_reward, cloned._rep_done, cloned._rep_mc_ret,
        ):
            lst.clear()
        cloned.reset_fast_state()
        return cloned


__all__ = [
    "ContinuousActionRebinder",
    "DeltaWorldConfig",
    "DeltaWorldNet",
    "DeltaWorldTransformerAgent",
    "EpisodicAttentionMemory",
    "KalmanDeltaMemory",
    "card_obs_to_slots",
    "card_slot_edges",
    "grid_obs_to_slots",
    "grid_slot_edges",
    "seq_obs_to_slots",
    "seq_slot_edges",
]
