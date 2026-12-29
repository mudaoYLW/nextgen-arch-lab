"""Track B v4 (`B2-Identifiable` / Flagship #4) Grid-Size-Agnostic Models & Open-Loop Verifiers.

Pure, clean, readable PyTorch implementations adhering strictly to:
  - `docs/28_phase8_pure_math_blueprint.md` (Flagship #4, Locks L5 & L6),
  - `docs/phase8_math_research/dir3_verifiable_ttc.md` (MS-PDHG v2, T-GMRES(m=8, mu=2e-3) + R=1 Proj,
    strictly open-loop PD-ALCE v2 & SC-BPC v2),
  - `docs/phase8_math_research/dir3_identifiable_benchmark_design.md` (§4–5: zero-shot `15×15 -> 21×21`
    grid-size-agnostic execution, `~220K` non-emb param parity, `mu = 0.0` length-blowup cure).

Design invariants:
  1. STRICTLY GRID-SIZE-AGNOSTIC: Every solver & verifier executes zero-shot on ANY `(H, W)` grid
     (e.g., trained on `15×15`, evaluated zero-shot on `21×21` `ood_deep_21` or rectangular grids) with
     ZERO hardcoded maze rules, ZERO absolute row/col embeddings, and ZERO fixed-grid persistent buffers.
  2. `MSPDHGv2MazeModel` (Flagship #4 Protagonist, `217,746` non-emb params, `N * 96` exact Iso-State,
     strict `0` auxiliary loss):
       - Batched FP32 Householder-Orthogonal Group Bank (`HOGBMatrix`) guaranteeing `||W||_2 <= 0.98`
         for all `theta in R^P` (safely absorbing BF16 Tensor-Core rounding).
       - Pre-loop local 3×3 row-shifted Schur coupling `K_theta(x0)` with exact sparse adjoint `K_theta^T`
         (`||K_theta||_2 < 0.98 < 1`, `||K^T - K_adj|| < 1e-6`, `O(N * D)` complexity).
       - Closed-form compact-domain Moreau proxes `P_u, P_v` with `C^2` flat-interior box `sigma_B` (`B=64`)
         and cancellation-free FP32 sharp smooth box-prox `sigma_16` (`autocast(enabled=False)`).
       - Lock L5 Backward Engine: pure FP32 VJP-only `T-GMRES(m=8, mu=2e-3)` with MANDATORY post-T-GMRES
         hook registration (`z_rm1.register_hook(...)` strictly AFTER `T-GMRES`, removed in `finally:`),
         strict `O(1)` training VRAM independent of `R`, exact 2-step BPTT parity on unconverged samples
         (`m=0`), and salvaged norm-matched conflict-free `R=1 Proj` (`cos >= 0.970`, live `W_u0/W_v0` grads).
  3. Grid-Size-Agnostic Controls:
       - `AgnosticDualSemiringRecallLoop` (`221,181` non-emb, bit-identical params to `models_v3.py`),
       - `AgnosticSoftmaxRecallLoop` (`221,181` non-emb, exact `0` param diff vs dual-semiring),
       - `AgnosticStaticIsoParam` (2L Local 3×3, `221,929` non-emb),
       - `AgnosticStaticIsoFlops` (8L Local 3×3, `887,137` non-emb, Theorem 1 `r=8` Gate G0 baseline),
       - `AgnosticStaticIsoFlopsGlobal` (8L Global 2D-RoPE Attn, `~887K`, Corollary 1.3 diagnostic).
  4. Strictly Open-Loop Verifiers (ZERO closed-loop solver feedback, strictly disjoint parameter grads,
     exact DPI invariance `z -> 10*z` diff `=== 0.0`, overflow-free `E_max`, strict `mu = 0.0`):
       - `PDALCEv2Verifier` (2-layer bilinear local 3×3 relational verifier + Lock L6 modal `i_ref`
         4-type 2-hop iso-entropy negative pool),
       - `SCBPCv2Verifier` (non-recurrent 3-layer `F.unfold` `3×3 -> 5×5` tile verifier working cleanly
         on `15×15` [`G=25`], `21×21` [`G=49`], or any `(H, W)`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

from ruleshift.phase8.track_b.benchmarks import MAZE_VOCAB_SIZE
from ruleshift.phase8.track_b.models import (
    LOCAL_NEIGHBORHOOD_SIZE,
    SELECTION_MODES,
    compute_consecutive_draft_kl,
    select_intrinsic_step,
)
from ruleshift.phase8.track_b.models_v3 import V3ForwardOutput, VerifierOutput
from ruleshift.stream.models import SwiGLU

V4ForwardOutput = V3ForwardOutput

TRACK_B_V4_ISO_PARAM_SOLVERS: tuple[str, ...] = (
    "ms_pdhg_v2",
    "dual_semiring_recall_loop",
    "softmax_recall_loop",
    "static_iso_param",
)

TRACK_B_V4_SOLVERS: tuple[str, ...] = (
    "ms_pdhg_v2",
    "dual_semiring_recall_loop",
    "softmax_recall_loop",
    "static_iso_param",
    "static_iso_flops",
    "static_iso_flops_global",
)

TRACK_B_V4_VERIFIERS: tuple[str, ...] = (
    "pd_alce_v2",
    "sc_bpc_v2",
)

MSPD_BACKWARD_MODES: tuple[str, ...] = (
    "tgmres",
    "ckpt_bptt",
    "bptt",
    "neumann",
)

# 3×3 neighborhood offset table: index m in [0..8] corresponds to (dr, dc) = (sr - 1, sc - 1).
# Notice reflection symmetry: offset (8 - m) corresponds to (-dr, -dc) = (1 - dr, 1 - dc) in padded coords.
_OFFSETS_3X3: tuple[tuple[int, int], ...] = tuple(
    (sr, sc) for sr in (0, 1, 2) for sc in (0, 1, 2)
)

_DIRS_4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _autocast_device_type(device: torch.device) -> str:
    return "cuda" if device.type == "cuda" else "cpu"


def _build_valid_3x3_rect_grid(grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """Build boolean mask `[1, 1, H, W, 9]` marking valid in-grid 3×3 offsets for any `(H, W)`."""
    h = int(grid_h)
    w = int(grid_w)
    rows = torch.arange(h, device=device)
    cols = torch.arange(w, device=device)
    rr, cc = torch.meshgrid(rows, cols, indexing="ij")
    masks: list[torch.Tensor] = []
    for sr, sc in _OFFSETS_3X3:
        nr = rr + (sr - 1)
        nc = cc + (sc - 1)
        masks.append((nr >= 0) & (nr < h) & (nc >= 0) & (nc < w))
    return torch.stack(masks, dim=-1).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, 9]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackBV4Config:
    """Unified configuration for Track B v4 (`TwinGateDetourMaze`, Flagship #4 & grid-agnostic controls)."""

    vocab_size: int = MAZE_VOCAB_SIZE
    default_grid_size: int = 15  # Only for default FLOP/state accounting; NEVER restricts forward shapes!

    # 1) MS-PDHG v2 (Flagship #4): 217,746 non-emb params (-1.55% vs recall loops), N * 96 exact Iso-State
    mspd_d_model: int = 96       # D = 2 * d (u: d=48, v: d=48 -> exact N * D state)
    mspd_n_heads: int = 4        # d_h = 12 per head
    mspd_g_prox: int = 9         # d_ff = g_prox * d = 432
    mspd_p_hh: int = 12          # Householder reflections per group
    mspd_sigma_max: float = 0.98
    mspd_rho_max: float = 0.90
    mspd_b_box: float = 64.0
    mspd_gamma_sharp: float = 16.0
    mspd_train_r_min: int = 32
    mspd_train_r_max: int = 44
    mspd_backward_mode: str = "tgmres"
    mspd_tgmres_m: int = 8
    mspd_tgmres_mu: float = 2e-3
    mspd_conv_tol: float = 0.05
    mspd_use_r1_proj: bool = True
    mspd_r1_alpha: float = 0.25

    # 2) Grid-size-agnostic Recall Loops (`221,181` non-emb params — bit-identical to models_v3.py)
    recall_d_model: int = 112
    recall_n_heads: int = 4
    recall_d_ff: int = 320
    recall_train_min: int = 16
    recall_train_max: int = 28
    recall_grad_checkpoint: bool = False

    # 3) Grid-size-agnostic Static Controls (2L ~222K iso-param; 8L ~887K iso-flops / Theorem 1 Gate G0)
    static_d_model: int = 96
    static_n_heads: int = 4
    static_d_ff: int = 256
    static_iso_param_layers: int = 2
    static_iso_flops_layers: int = 8
    static_rope_theta: float = 10000.0

    # 4) Strictly Open-Loop Verifiers (`mu = 0.0` identically!)
    pdalce_d_model: int = 24
    pdalce_d_ff: int = 64
    pdalce_k_out: int = 8
    pdalce_eps_v: float = 1e-2
    pdalce_tau: float = 0.1
    pdalce_margin: float = 1.0

    scbpc_d_model: int = 32
    scbpc_d_ff: int = 32
    scbpc_n_layers: int = 3
    scbpc_tau: float = 0.25
    scbpc_logit_clamp: float = 10.0
    scbpc_crops_per_maze: int = 16
    scbpc_collar_corrupt_rate: float = 0.15


# ---------------------------------------------------------------------------
# Pure Mathematical Primitives (HOGB, sigma_16, sigma_box, Local Schur, T-GMRES, E_max)
# ---------------------------------------------------------------------------


def materialize_hogb(
    u: torch.Tensor,
    gamma: torch.Tensor | None,
    eta: torch.Tensor,
    sigma_max: float = 0.98,
) -> torch.Tensor:
    """Batched FP32/FP64 Householder-Orthogonal Group Bank enforcing `||W||_2 <= sigma_max` identically.

    Args:
        u: `[g, p, d]` unconstrained reflection vectors (no_decay).
        gamma: `[g, d]` group allocation logits (no_decay), or None when `g == 1`.
        eta: `[d]` singular-value gate logits (no_decay).
        sigma_max: spectral norm ceiling (locked `0.98` to absorb BF16 Tensor-Core rounding).

    Returns:
        `W: [g * d, d]` in FP32 (or FP64 if inputs are FP64) with guaranteed `||W||_2 <= sigma_max`.
    """
    dev_type = _autocast_device_type(u.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        calc_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        u_f = u.to(dtype=calc_dtype)
        eta_f = eta.to(dtype=calc_dtype)
        g, p, d = u_f.shape

        u_hat = u_f * torch.rsqrt(u_f.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        q_mat = torch.eye(d, device=u_f.device, dtype=calc_dtype).unsqueeze(0).expand(g, d, d).clone()
        for m in range(p):
            um = u_hat[:, m, :]  # [g, d]
            qu = torch.bmm(q_mat, um.unsqueeze(-1))  # [g, d, 1]
            q_mat = q_mat - 2.0 * torch.bmm(qu, um.unsqueeze(1))

        if g == 1 or gamma is None:
            sigma = float(sigma_max) * torch.sigmoid(eta_f).unsqueeze(0)  # [1, d]
        else:
            gamma_f = gamma.to(dtype=calc_dtype)
            # Overflow-free & bounded-gradient exact `sqrt(softmax(gamma, dim=0))`
            sqrt_p = torch.exp(0.5 * F.log_softmax(gamma_f, dim=0))
            sigma = float(sigma_max) * torch.sigmoid(eta_f).unsqueeze(0) * sqrt_p  # [g, d]

        return (q_mat * sigma.unsqueeze(1)).reshape(g * d, d)


class HOGBMatrix(nn.Module):
    """Parameter module for a batched Householder-Orthogonal Group Bank (`||W||_2 <= sigma_max`)."""

    def __init__(
        self,
        d_in: int,
        groups: int,
        *,
        n_reflections: int = 12,
        sigma_max: float = 0.98,
        eta_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.groups = int(groups)
        self.n_reflections = int(n_reflections)
        self.sigma_max = float(sigma_max)
        self.eta_init = float(eta_init)

        self.hogb_u = nn.Parameter(torch.empty(self.groups, self.n_reflections, self.d_in))
        if self.groups > 1:
            self.hogb_gamma: nn.Parameter | None = nn.Parameter(torch.zeros(self.groups, self.d_in))
        else:
            self.register_parameter("hogb_gamma", None)
        self.hogb_eta = nn.Parameter(torch.full((self.d_in,), self.eta_init))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.hogb_u, mean=0.0, std=1.0 / math.sqrt(float(self.d_in)))
        if self.hogb_gamma is not None:
            nn.init.zeros_(self.hogb_gamma)
        nn.init.constant_(self.hogb_eta, self.eta_init)

    def materialize(self) -> torch.Tensor:
        return materialize_hogb(self.hogb_u, self.hogb_gamma, self.hogb_eta, sigma_max=self.sigma_max)


def sigma_sharp_fp32(z: torch.Tensor, gamma: float = 16.0) -> torch.Tensor:
    """Cancellation-free FP32/FP64 sharp smooth box-prox `sigma_gamma(z) in (0, 1)` (Lock L5).

    Runs strictly with `autocast(enabled=False)` to prevent naive BF16 ULP breakdown `[0.75, 1.12]`
    for `z > 20`:
      - `z < 0` : `(softplus(gamma*(z + 0.5)) - softplus(gamma*(z - 0.5))) / gamma`
      - `z >= 0`: `1 + (softplus(-gamma*(z + 0.5)) - softplus(-gamma*(z - 0.5))) / gamma`
    """
    dev_type = _autocast_device_type(z.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        zf = z if z.dtype == torch.float64 else z.float()
        g = float(gamma)
        zeros = torch.zeros_like(zf)
        # Guard inactive branch inputs with torch.where (not clamp, whose PyTorch grad is 0.0 at z == 0.0!)
        z_neg = torch.where(zf < 0.0, zf, zeros)
        z_pos = torch.where(zf >= 0.0, zf, zeros)
        val_neg = (F.softplus(g * (z_neg + 0.5)) - F.softplus(g * (z_neg - 0.5))) / g
        val_pos = 1.0 + (F.softplus(-g * (z_pos + 0.5)) - F.softplus(-g * (z_pos - 0.5))) / g
        return torch.where(zf < 0.0, val_neg, val_pos)


def sigma_sharp_deriv(z: torch.Tensor, gamma: float = 16.0) -> torch.Tensor:
    """Exact analytical derivative `sigma_gamma'(z) = sigmoid(gamma*(z+0.5)) - sigmoid(gamma*(z-0.5))`."""
    dev_type = _autocast_device_type(z.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        zf = z if z.dtype == torch.float64 else z.float()
        g = float(gamma)
        return torch.sigmoid(g * (zf + 0.5)) - torch.sigmoid(g * (zf - 0.5))


def sigma_box(z: torch.Tensor, b_box: float = 64.0) -> torch.Tensor:
    """`C^2` flat-interior smooth box in `(-B, B)` with exact identity & unit derivative on `[-B/2, B/2]`."""
    dev_type = _autocast_device_type(z.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        zf = z if z.dtype == torch.float64 else z.float()
        half = 0.5 * float(b_box)
        az = zf.abs()
        excess = (az - half).clamp(min=0.0)
        # On |z| <= half, returns `zf` directly so derivative is identically 1.0 even at z == 0.0!
        tail = torch.sign(zf) * (half + half * torch.tanh(excess / half))
        return torch.where(az <= half, zf, tail)


def local_3x3_schur_normalize(
    scores: torch.Tensor,
    valid_grid: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-shifted Schur normalization on a local 3×3 2D graph (`||A_tilde||_2 < 1` identically).

    Args:
        scores: `[B, H, gh, gw, 9]` local 3×3 edge logits for offsets `m in 0..8`.
        valid_grid: `[1, 1, gh, gw, 9]` boolean mask marking valid in-grid neighbors.

    Returns:
        `(A_tilde, A_tilde_T)` each of shape `[B, H, gh, gw, 9]` in FP32 (or FP64 if `scores` is FP64),
        where `_apply_local_3x3_weights(A_tilde_T, v)` is the exact matrix transpose `(A_tilde)^T v`.
    """
    dev_type = _autocast_device_type(scores.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        calc_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        s = scores.to(dtype=calc_dtype)
        bsz, n_heads, gh, gw, _ = s.shape

        # 1) Row-shifted exp strictly over valid neighbors (zero overflow, zero ghost leakage, r_i >= 1)
        s_masked = s.masked_fill(~valid_grid, float("-inf"))
        row_max = s_masked.max(dim=-1, keepdim=True).values
        w_unnorm = torch.where(valid_grid, torch.exp(s - row_max), torch.zeros_like(s))  # [B, H, gh, gw, 9]

        # 2) Exact row sum r_i = sum_j W_{ij} + eps
        r_sum = w_unnorm.sum(dim=-1) + float(eps)  # [B, H, gh, gw]

        # 3) Exact column sum c_j = sum_i W_{ij} + eps on the 3×3 graph
        # Cell i = (r_j - dr, c_j - dc) connects to j = (r_j, c_j) via offset m = (dr, dc) = (sr-1, sc-1).
        # In 1-padded coords, original (r_j - dr, c_j - dc) sits at (r_j + (2 - sr), c_j + (2 - sc)).
        w_pad = F.pad(w_unnorm, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
        c_sum = torch.full((bsz, n_heads, gh, gw), float(eps), device=s.device, dtype=calc_dtype)
        for m, (sr, sc) in enumerate(_OFFSETS_3X3):
            inv_sr = 2 - sr
            inv_sc = 2 - sc
            c_sum = c_sum + w_pad[:, :, inv_sr : inv_sr + gh, inv_sc : inv_sc + gw, m]

        # 4) Schur-normalized A_tilde_{i, m} = W_{i, m} / sqrt(r_i * c_{i + m})
        # Pad c_sum with 1.0 outside grid so sqrt(r * c) never hits 0 on invalid masked offsets
        c_pad = F.pad(c_sum, (1, 1, 1, 1), mode="constant", value=1.0)
        a_list: list[torch.Tensor] = []
        for m, (sr, sc) in enumerate(_OFFSETS_3X3):
            c_nbr = c_pad[:, :, sr : sr + gh, sc : sc + gw]
            denom = torch.sqrt(r_sum * c_nbr)
            a_list.append(w_unnorm[..., m] / denom)
        a_tilde = torch.stack(a_list, dim=-1)  # [B, H, gh, gw, 9]

        # 5) Exact sparse transpose A_tilde_T: offset m' = 8 - m gathers from i = j - (dr_m, dc_m)
        a_pad = F.pad(a_tilde, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
        at_list: list[torch.Tensor] = [torch.empty(0)] * LOCAL_NEIGHBORHOOD_SIZE
        for m, (sr, sc) in enumerate(_OFFSETS_3X3):
            inv_sr = 2 - sr
            inv_sc = 2 - sc
            at_list[8 - m] = a_pad[:, :, inv_sr : inv_sr + gh, inv_sc : inv_sc + gw, m]
        a_tilde_t = torch.stack(at_list, dim=-1)  # [B, H, gh, gw, 9]
        return a_tilde, a_tilde_t


def _apply_local_3x3_weights(weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply sparse local 3×3 weights `[B, H, gh, gw, 9]` to `x: [B, H, gh, gw, dh]`."""
    gh, gw = x.shape[2], x.shape[3]
    x_pad = F.pad(x, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
    out = torch.zeros_like(x)
    for m, (sr, sc) in enumerate(_OFFSETS_3X3):
        out = out + weights[..., m : m + 1] * x_pad[:, :, sr : sr + gh, sc : sc + gw, :]
    return out


def t_gmres_solve(
    matvec_a: Callable[[torch.Tensor], torch.Tensor],
    g_star: torch.Tensor,
    *,
    m: int = 8,
    mu: float = 2e-3,
) -> torch.Tensor:
    """Pure FP32/FP64 Tikhonov-regularized GMRES with MGS2 reorthogonalization solving `A a = g_star`.

    Minimizes `||H_bar y - ||g_star|| e_1||_2^2 + mu ||y||_2^2` over the m-step Krylov subspace.
    Runs strictly with `autocast(enabled=False)`. Zero RHS samples yield exact `0.0` without NaN.
    """
    dev_type = _autocast_device_type(g_star.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        calc_dtype = torch.float64 if g_star.dtype == torch.float64 else torch.float32
        g_in = g_star.detach().to(dtype=calc_dtype)
        if m <= 0:
            return torch.zeros_like(g_in)

        bsz = g_in.shape[0]
        shape = g_in.shape
        g_flat = g_in.reshape(bsz, -1)
        beta = g_flat.norm(dim=-1)  # [B]
        active = beta > 1e-12

        q0 = torch.where(
            active.unsqueeze(-1),
            g_flat / beta.unsqueeze(-1).clamp(min=1e-12),
            torch.zeros_like(g_flat),
        )
        q_basis: list[torch.Tensor] = [q0]
        h_mat = torch.zeros((bsz, m + 1, m), dtype=calc_dtype, device=g_in.device)

        for j in range(m):
            q_j = q_basis[j].reshape(shape).detach()
            w = matvec_a(q_j).detach().to(dtype=calc_dtype).reshape(bsz, -1)
            # Zero out inactive/unconverged rows defensively
            w = torch.where(active.unsqueeze(-1), w, torch.zeros_like(w))
            # Double-reorthogonalized Modified Gram-Schmidt (MGS2)
            for _ in range(2):
                for i in range(j + 1):
                    h_ij = (q_basis[i] * w).sum(dim=-1)
                    h_mat[:, i, j] = h_mat[:, i, j] + h_ij
                    w = w - h_ij.unsqueeze(-1) * q_basis[i]
            h_next = w.norm(dim=-1)
            h_mat[:, j + 1, j] = h_next
            q_next = torch.where(
                (h_next > 1e-12).unsqueeze(-1),
                w / h_next.unsqueeze(-1).clamp(min=1e-12),
                torch.zeros_like(w),
            )
            q_basis.append(q_next)

        rhs_e1 = torch.zeros((bsz, m + 1, 1), dtype=calc_dtype, device=g_in.device)
        rhs_e1[:, 0, 0] = beta
        eye_m = torch.eye(m, dtype=calc_dtype, device=g_in.device).unsqueeze(0)
        hth = torch.bmm(h_mat.transpose(1, 2), h_mat) + float(mu) * eye_m
        htr = torch.bmm(h_mat.transpose(1, 2), rhs_e1)
        y = torch.linalg.solve(hth, htr).squeeze(-1)  # [B, m]
        q_stack = torch.stack(q_basis[:m], dim=-1)    # [B, dim, m]
        a_flat = torch.bmm(q_stack, y.unsqueeze(-1)).squeeze(-1)
        a_flat = torch.where(active.unsqueeze(-1), a_flat, torch.zeros_like(a_flat))
        return a_flat.reshape(shape)


def project_conflict_free_r1_grads(
    g_main: list[torch.Tensor | None],
    g_r1: list[torch.Tensor | None],
    *,
    alpha_1: float = 0.25,
    eps: float = 1e-12,
) -> list[torch.Tensor | None]:
    """Norm-matched conflict-free `R=1` gradient projection (salvaged from HIT-DEQ, Lock L5).

    Guarantees `cos(g_total, g_main) >= (1 + alpha_1^2)^{-1/2} = 0.97014` for all obtuse conflicts
    while keeping `W_u0`/`W_v0` gradients live (where `g_main` is `None`/0).
    """
    if len(g_main) != len(g_r1):
        raise ValueError(f"Gradient list length mismatch: {len(g_main)} vs {len(g_r1)}")

    # Determine compute dtype (preserve float64 if any input grad is float64, else float32)
    calc_dtype = torch.float32
    for g in (*g_main, *g_r1):
        if g is not None and g.dtype == torch.float64:
            calc_dtype = torch.float64
            break

    # Compute exact global inner product & norms in FP64 scalars for numerical exactness
    dot = 0.0
    main_sq = 0.0
    for gm, g1 in zip(g_main, g_r1):
        if gm is not None:
            gm_f = gm.detach().to(dtype=calc_dtype)
            main_sq += float(gm_f.pow(2).sum().item())
            if g1 is not None:
                dot += float((gm_f * g1.detach().to(dtype=calc_dtype)).sum().item())

    main_norm = math.sqrt(main_sq)
    proj_coeff = (min(0.0, dot) / (main_sq + float(eps))) if main_sq > 0.0 else 0.0

    # Compute g_1_perp and its global norm
    g1_perp: list[torch.Tensor | None] = []
    perp_sq = 0.0
    for gm, g1 in zip(g_main, g_r1):
        if g1 is None:
            g1_perp.append(None)
        elif gm is None or proj_coeff == 0.0:
            gp = g1.detach().to(dtype=calc_dtype)
            g1_perp.append(gp)
            perp_sq += float(gp.pow(2).sum().item())
        else:
            gp = g1.detach().to(dtype=calc_dtype) - proj_coeff * gm.detach().to(dtype=calc_dtype)
            g1_perp.append(gp)
            perp_sq += float(gp.pow(2).sum().item())

    perp_norm = math.sqrt(perp_sq)
    if main_norm > 0.0:
        scale = min(float(alpha_1), float(alpha_1) * main_norm / (perp_norm + float(eps)))
    else:
        scale = float(alpha_1)

    g_total: list[torch.Tensor | None] = []
    for gm, gp in zip(g_main, g1_perp):
        if gm is None and gp is None:
            g_total.append(None)
        elif gm is None:
            assert gp is not None
            g_total.append(scale * gp)
        elif gp is None:
            g_total.append(gm.detach().to(dtype=calc_dtype))
        else:
            g_total.append(gm.detach().to(dtype=calc_dtype) + scale * gp)
    return g_total


def overflow_free_emax(v: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Exact overflow-free Zero-Floor Smooth-Max `E_max(v; tau)` with detached `m`.

    Properties for all `N` and all `v >= 0`:
      - `E_max(0) === 0.0` exactly,
      - `E_max(M e_i) == M` for all `M > 0` (zero `1/N` dilution, zero FP32 overflow),
      - Exact analytical gradient passing FP64 `gradcheck`.
    """
    dev_type = _autocast_device_type(v.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        calc_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        vf = v.to(dtype=calc_dtype).clamp(min=0.0)
        t = float(tau)
        a = vf / t
        m = a.max(dim=-1, keepdim=True).values.detach()
        m_sq = m.squeeze(-1)
        inner = torch.exp(-m_sq) + (torch.exp(a - m) * (-torch.expm1(-a))).sum(dim=-1)
        return t * m_sq + t * torch.log(inner)


def binarize_draft_onehot(
    draft: torch.Tensor,
    *,
    from_logits: bool = True,
    num_classes: int = 2,
) -> torch.Tensor:
    """Strictly DPI-invariant crisp discretization to detached one-hot `[B, H, W, C]` (`H === 0`).

    Supports BOTH:
      - Scalar binary logits / masks `[B, H, W]`: `from_logits=True` thresholds at `> 0.0`
        (invariant to any positive scaling `z -> c * z`!), `from_logits=False` thresholds at `> 0.5`.
      - Multi-class logits / one-hot `[B, H, W, C]`: takes `argmax(dim=-1)` (invariant to `z -> c * z`!).
    """
    d_det = draft.detach()
    if d_det.ndim == 3:
        idx = (d_det > 0.0).long() if from_logits else (d_det > 0.5).long()
        return F.one_hot(idx, num_classes=int(num_classes)).to(dtype=torch.float32)
    if d_det.ndim == 4:
        c_cls = int(d_det.shape[-1])
        idx = d_det.argmax(dim=-1)
        return F.one_hot(idx, num_classes=c_cls).to(dtype=torch.float32)
    raise ValueError(f"Expected 3D [B, H, W] or 4D [B, H, W, C] draft, got shape {tuple(draft.shape)}")


# ---------------------------------------------------------------------------
# Weight-Decay Parameter Splitter (WD=0 for HOGB, scalars, biases, norms, embeddings)
# ---------------------------------------------------------------------------


def split_v4_weight_decay_params(model: nn.Module, *, weight_decay: float) -> list[dict[str, Any]]:
    """Split trainable parameters into AdamW decay / no-decay groups for Track B v4 models & verifiers.

    Excludes from weight decay (`weight_decay = 0.0`):
      - Embeddings (`tok_emb`, `emb.weight`),
      - All 1D/scalar parameters (`sum(s > 1 for s in p.shape) < 2`),
      - All biases (including 2D `rel_pos_bias`), norms, `theta_h`, `kappa_tilde`,
      - All HOGB manifold parameters (`hogb_u`, `hogb_gamma`, `hogb_eta`).
    """
    no_decay_tokens = (
        "tok_emb",
        "emb.weight",
        "lm_head",
        "norm",
        "bias",
        "hogb_",
        "theta_h",
        "kappa_tilde",
    )
    decay_p: list[nn.Parameter] = []
    nodecay_p: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = sum(s > 1 for s in p.shape) >= 2
        is_excluded = any(tok in name for tok in no_decay_tokens)
        if is_matrix and not is_excluded:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    return [
        {"params": decay_p, "weight_decay": float(weight_decay)},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]


# ---------------------------------------------------------------------------
# Base Grid-Size-Agnostic Solver Contract
# ---------------------------------------------------------------------------


class BaseV4MazeSolver(nn.Module):
    """Shared base class for all Track B v4 grid-size-agnostic solvers."""

    model_name: str = "base_v4"
    is_recurrent: bool = True

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__()
        self.cfg = cfg

    def count_params(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight)}  # type: ignore[attr-defined]
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_summary(self) -> dict[str, int]:
        total = self.count_params(exclude_embeddings=False)
        non_emb = self.count_params(exclude_embeddings=True)
        return {
            "total": total,
            "non_emb": non_emb,
            "embeddings": total - non_emb,
        }

    def aux_loss(self) -> torch.Tensor:
        """All Track B v4 solvers enforce strictly ZERO auxiliary losses."""
        device = next(self.parameters()).device
        return torch.zeros((), device=device, dtype=torch.float32)

    def state_floats(self, grid_h: int | None = None, grid_w: int | None = None, *, batch_size: int = 1) -> int:
        raise NotImplementedError

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        batch_size: int = 1,
    ) -> int:
        raise NotImplementedError

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 32,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        raise NotImplementedError

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Flagship #4: MS-PDHG v2 + T-GMRES(m=8, mu=2e-3) + R=1 Proj (Lock L5)
# ---------------------------------------------------------------------------


class _TGMRESStepLossFunction(torch.autograd.Function):
    """Strict O(1)-VRAM custom autograd loss executing Lock L5 Post-Hook T-GMRES + R=1 Proj."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        r_fwd: int,
        backward_mode: str,
        model: "MSPDHGv2MazeModel",
        metrics_out: dict[str, float],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        bsz, h_sz, w_sz = grid.shape
        dev_type = _autocast_device_type(grid.device)
        r_eff = max(1, int(r_fwd))

        with torch.no_grad():
            cache_ng = model.precompute(grid)
            z = model.init_state(grid, cache_ng)
            r1_bce = 0.0
            z_rm2 = z

            if r_eff == 1:
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    z_r = model.pdhg_step(z, cache_ng, use_autocast_gemm=False)
                z_rm1 = z
                z_rm2 = z
            else:
                # Warmup steps 0 .. r_eff - 3 (may use BF16 GEMMs inside pdhg_step while z stays FP32!)
                for step_i in range(r_eff - 2):
                    z = model.pdhg_step(z, cache_ng, use_autocast_gemm=True)
                    if step_i == 0:
                        with torch.amp.autocast(device_type=dev_type, enabled=False):
                            l1 = model._decode_logits(z, h_sz, w_sz)
                            r1_bce = float(
                                F.binary_cross_entropy_with_logits(l1, target_mask.to(dtype=l1.dtype)).item()
                            )
                z_rm2 = z.detach()
                # Final 2 steps in pure FP32 so forward loss matches backward recomputation bit-for-bit
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    z_rm1 = model.pdhg_step(z_rm2, cache_ng, use_autocast_gemm=False)
                    if r_eff == 2:
                        l1 = model._decode_logits(z_rm1, h_sz, w_sz)
                        r1_bce = float(
                            F.binary_cross_entropy_with_logits(l1, target_mask.to(dtype=l1.dtype)).item()
                        )
                    z_r = model.pdhg_step(z_rm1, cache_ng, use_autocast_gemm=False)

            with torch.amp.autocast(device_type=dev_type, enabled=False):
                logits_r = model._decode_logits(z_r, h_sz, w_sz)
                loss_main = F.binary_cross_entropy_with_logits(logits_r, target_mask.to(dtype=logits_r.dtype))
                rho_res = (z_r - z_rm1).flatten(1).norm(dim=-1) / (z_r.flatten(1).norm(dim=-1) + 1e-6)
                m_mask = (rho_res <= model.conv_tol).float()
                u_max = float(z_r[..., : model.d_half].abs().max().item())

        metrics_out["task_bce"] = float(loss_main.item())
        metrics_out["r1_bce"] = float(r1_bce if r_eff >= 2 else loss_main.item())
        metrics_out["total_steps"] = float(r_eff)
        metrics_out["mean_rho_res"] = float(rho_res.mean().item())
        metrics_out["unconverged_frac"] = float((1.0 - m_mask).mean().item())
        metrics_out["max_abs_u"] = u_max

        # Save ONLY O(1) tensors (grid, target_mask, single state z_rm2) — independent of R_fwd!
        ctx.save_for_backward(grid, target_mask, z_rm2)
        ctx.r_fwd = r_eff
        ctx.backward_mode = backward_mode
        ctx.model = model
        ctx.params = params
        return loss_main

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # type: ignore[override]
        grid, target_mask, z_rm2 = ctx.saved_tensors
        model: MSPDHGv2MazeModel = ctx.model
        params: tuple[torch.Tensor, ...] = ctx.params
        r_eff: int = ctx.r_fwd
        backward_mode: str = ctx.backward_mode

        g_total = model._compute_equilibrium_param_grads(
            grid=grid,
            target_mask=target_mask,
            z_rm2=z_rm2,
            r_fwd=r_eff,
            backward_mode=backward_mode,
            params=params,
        )
        grad_scale = grad_output.detach()
        out_grads: list[torch.Tensor | None] = [None, None, None, None, None, None]
        for g, p in zip(g_total, params):
            if g is None:
                out_grads.append(None)
            else:
                out_grads.append((grad_scale.to(dtype=g.dtype) * g).to(dtype=p.dtype))
        return tuple(out_grads)


class MSPDHGv2MazeModel(BaseV4MazeSolver):
    """Flagship #4 Protagonist: Moreau-Schur Primal-Dual Hyperbolic Operator (`MS-PDHG v2`) + Lock L5 `T-GMRES`.

    Strictly grid-size-agnostic, `O(N * D)` per step, `N * D` (`N * 96`) exact Iso-State, `217,746` non-emb
    params (`-1.55%` vs `dual_semiring_recall_loop`), `0` auxiliary losses, globally Fejér monotone out to
    `R -> infinity` under unconstrained AdamW + BF16 autocast.
    """

    model_name: str = "ms_pdhg_v2"
    is_recurrent: bool = True

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg)
        if cfg.mspd_d_model % 2 != 0:
            raise ValueError(f"mspd_d_model={cfg.mspd_d_model} must be even (u/v split)")
        self.d_model = int(cfg.mspd_d_model)
        self.d_half = self.d_model // 2
        self.n_heads = int(cfg.mspd_n_heads)
        if self.d_half % self.n_heads != 0:
            raise ValueError(f"d_half={self.d_half} must be divisible by n_heads={self.n_heads}")
        self.head_dim = self.d_half // self.n_heads
        self.g_prox = int(cfg.mspd_g_prox)
        self.d_ff = self.g_prox * self.d_half
        self.p_hh = int(cfg.mspd_p_hh)
        self.sigma_max = float(cfg.mspd_sigma_max)
        self.rho_max = float(cfg.mspd_rho_max)
        self.b_box = float(cfg.mspd_b_box)
        self.gamma_sharp = float(cfg.mspd_gamma_sharp)
        self.backward_mode = str(cfg.mspd_backward_mode)
        if self.backward_mode not in MSPD_BACKWARD_MODES:
            raise ValueError(f"Unsupported mspd_backward_mode={self.backward_mode!r}; choose from {MSPD_BACKWARD_MODES}")
        self.tgmres_m = int(cfg.mspd_tgmres_m)
        self.tgmres_mu = float(cfg.mspd_tgmres_mu)
        self.conv_tol = float(cfg.mspd_conv_tol)
        self.use_r1_proj = bool(cfg.mspd_use_r1_proj)
        self.r1_alpha = float(cfg.mspd_r1_alpha)
        self.qk_scale = 1.0 / math.sqrt(float(self.head_dim))

        # Input token embedding (ZERO absolute row/col embeddings!)
        self.tok_emb = nn.Embedding(cfg.vocab_size, self.d_model)
        self.x0_norm = nn.RMSNorm(self.d_model)

        # Initial primal/dual state projections (kept live by salvaged R=1 Proj!)
        self.W_u0 = nn.Linear(self.d_model, self.d_half, bias=True)
        self.W_v0 = nn.Linear(self.d_model, self.d_half, bias=True)

        # Pre-loop local 3×3 Schur coupling K_theta(x0)
        self.W_Q = nn.Linear(self.d_model, self.d_half, bias=False)
        self.W_K = nn.Linear(self.d_model, self.d_half, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.n_heads, LOCAL_NEIGHBORHOOD_SIZE))
        self.v_both = HOGBMatrix(
            self.d_half,
            groups=2,
            n_reflections=self.p_hh,
            sigma_max=self.sigma_max,
            eta_init=0.0,
        )
        self.theta_h = nn.Parameter(torch.full((self.n_heads,), -math.pi / 4.0))
        self.kappa_tilde = nn.Parameter(torch.zeros(()))

        # Primal & dual Moreau proximal operator parameters (HOGB ||W||_2 <= 0.98)
        self.w_u = HOGBMatrix(
            self.d_half,
            groups=self.g_prox,
            n_reflections=self.p_hh,
            sigma_max=self.sigma_max,
            eta_init=0.0,
        )
        self.w_v = HOGBMatrix(
            self.d_half,
            groups=self.g_prox,
            n_reflections=self.p_hh,
            sigma_max=self.sigma_max,
            eta_init=0.0,
        )

        # Input-conditioned per-node Moreau prox gates & shifts (computed once pre-loop)
        self.W_lam_u = nn.Linear(self.d_model, self.d_half, bias=True)
        self.W_lam_v = nn.Linear(self.d_model, self.d_half, bias=True)
        self.W_s_u = nn.Linear(self.d_model, self.d_ff, bias=True)
        self.W_s_v = nn.Linear(self.d_model, self.d_ff, bias=True)
        self.W_b_u = nn.Linear(self.d_model, self.d_ff, bias=True)
        self.W_b_v = nn.Linear(self.d_model, self.d_ff, bias=True)
        self.W_c_u = nn.Linear(self.d_model, self.d_half, bias=True)
        self.W_c_v = nn.Linear(self.d_model, self.d_half, bias=True)

        # Readout from concat(u^(r), v^(r))
        self.final_norm = nn.RMSNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1, bias=True)

        # Dynamic non-persistent valid 3×3 neighborhood cache keyed by (H, W, device)
        self._valid_grid_cache: dict[tuple[int, int, str], torch.Tensor] = {}

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for norm in (self.x0_norm, self.q_norm, self.k_norm, self.final_norm):
            nn.init.ones_(norm.weight)

        for lin in (self.W_u0, self.W_v0, self.W_Q, self.W_K, self.W_b_u, self.W_b_v, self.W_c_u, self.W_c_v, self.out_head):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        # Exact Step-0 spectral radius guarantee rho(J_T) <= 0.560: lam = 0.5, s = 0.5, eta = 0.0
        for gate_lin in (self.W_lam_u, self.W_lam_v, self.W_s_u, self.W_s_v):
            nn.init.zeros_(gate_lin.weight)
            nn.init.zeros_(gate_lin.bias)

        nn.init.zeros_(self.rel_pos_bias)
        nn.init.constant_(self.theta_h, -math.pi / 4.0)
        nn.init.zeros_(self.kappa_tilde)
        self.v_both.reset_parameters()
        self.w_u.reset_parameters()
        self.w_v.reset_parameters()

    def _get_valid_grid(self, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        key = (int(grid_h), int(grid_w), str(device))
        cached = self._valid_grid_cache.get(key)
        if cached is None or cached.device != device:
            cached = _build_valid_3x3_rect_grid(grid_h, grid_w, device)
            self._valid_grid_cache[key] = cached
        return cached

    def state_floats(self, grid_h: int | None = None, grid_w: int | None = None, *, batch_size: int = 1) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        return int(batch_size) * gh * gw * self.d_model

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        batch_size: int = 1,
    ) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        n = gh * gw
        r = max(1, int(num_steps))
        d = self.d_half
        d_full = self.d_model
        dff = self.d_ff
        k = LOCAL_NEIGHBORHOOD_SIZE

        # Pre-loop HOGB + Q/K + 3x3 scores + gate projections (computed ONCE!)
        hogb_flops = 4 * self.p_hh * (2 * d + 2 * dff) * d
        pre_proj = 2 * n * d_full * (2 * d + 2 * d + 4 * d + 4 * dff)
        pre_scores = 2 * n * k * d
        pre_total = hogb_flops + pre_proj + pre_scores

        # Per PDHG step: apply_KT + apply_K + prox_u + prox_v
        apply_k_flops = 2 * n * (2 * d * d + k * d)
        prox_flops = 4 * n * d * dff
        step_total = 2 * apply_k_flops + 2 * prox_flops

        readout = 2 * n * d_full * 1
        return int(batch_size) * (pre_total + r * step_total + readout)

    def precompute(self, grid: torch.Tensor) -> dict[str, Any]:
        """Compute static pre-loop Schur coupling `K_theta(x0)` & Moreau prox gates in FP32 (or FP64)."""
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        bsz, gh, gw = grid.shape
        dev_type = _autocast_device_type(grid.device)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            calc_dtype = torch.float64 if self.tok_emb.weight.dtype == torch.float64 else torch.float32
            x0_raw = self.tok_emb(grid.long()).to(dtype=calc_dtype)  # [B, H, W, D]
            x0 = self.x0_norm(x0_raw)

            # Local 3×3 QK attention logits -> exact Schur-normalized A_tilde & exact adjoint A_tilde_T
            q = self.W_Q(x0).view(bsz, gh, gw, self.n_heads, self.head_dim)
            k = self.W_K(x0).view(bsz, gh, gw, self.n_heads, self.head_dim)
            q = self.q_norm(q).permute(0, 3, 1, 2, 4).contiguous()  # [B, H, gh, gw, dh]
            k = self.k_norm(k).permute(0, 3, 1, 2, 4).contiguous()

            k_pad = F.pad(k, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
            score_list: list[torch.Tensor] = []
            for sr, sc in _OFFSETS_3X3:
                k_slice = k_pad[:, :, sr : sr + gh, sc : sc + gw, :]
                score_list.append((q * k_slice).sum(dim=-1))
            scores = torch.stack(score_list, dim=-1) * self.qk_scale  # [B, H, gh, gw, 9]
            scores = scores + self.rel_pos_bias.to(dtype=calc_dtype).view(1, self.n_heads, 1, 1, LOCAL_NEIGHBORHOOD_SIZE)

            valid_grid = self._get_valid_grid(gh, gw, grid.device)
            a_tilde, a_tilde_t = local_3x3_schur_normalize(scores, valid_grid)

            # Batched FP32 HOGB spectral weights ||W||_2 <= 0.98
            v_both_w = self.v_both.materialize()  # [2d, d]
            v_msg = v_both_w[: self.d_half]
            v_self = v_both_w[self.d_half :]
            w_u = self.w_u.materialize()          # [d_ff, d]
            w_v = self.w_v.materialize()          # [d_ff, d]

            # Input-conditioned Moreau prox parameters (cancellation-free 1 - lam = sigmoid(-raw))
            lam_u_raw = self.W_lam_u(x0)
            lam_v_raw = self.W_lam_v(x0)
            lam_u = torch.sigmoid(lam_u_raw)
            lam_v = torch.sigmoid(lam_v_raw)
            r_lam_u = torch.sqrt(torch.sigmoid(-lam_u_raw).clamp(min=1e-12))
            r_lam_v = torch.sqrt(torch.sigmoid(-lam_v_raw).clamp(min=1e-12))

            s_u = torch.sigmoid(self.W_s_u(x0))
            s_v = torch.sigmoid(self.W_s_v(x0))
            b_u = self.W_b_u(x0)
            b_v = self.W_b_v(x0)
            c_u = self.W_c_u(x0)
            c_v = self.W_c_v(x0)

            alpha_h = torch.cos(self.theta_h.to(dtype=calc_dtype)).view(1, self.n_heads, 1, 1, 1)
            beta_h = torch.sin(self.theta_h.to(dtype=calc_dtype)).view(1, self.n_heads, 1, 1, 1)

            kap = 1.5 * torch.tanh(self.kappa_tilde.to(dtype=calc_dtype))
            tau = self.rho_max * torch.exp(kap)
            sig = self.rho_max * torch.exp(-kap)

        return {
            "x0": x0,
            "gh": gh,
            "gw": gw,
            "A_tilde": a_tilde,
            "A_tilde_T": a_tilde_t,
            "V_msg": v_msg,
            "V_self": v_self,
            "Wu": w_u,
            "Wv": w_v,
            "lam_u": lam_u,
            "lam_v": lam_v,
            "r_lam_u": r_lam_u,
            "r_lam_v": r_lam_v,
            "s_u": s_u,
            "s_v": s_v,
            "b_u": b_u,
            "b_v": b_v,
            "c_u": c_u,
            "c_v": c_v,
            "alpha_h": alpha_h,
            "beta_h": beta_h,
            "tau": tau,
            "sig": sig,
        }

    def init_state(self, grid: torch.Tensor, cache: dict[str, Any] | None = None) -> torch.Tensor:
        """Compute initial primal-dual state `z^(0) = [W_u0 x0, W_v0 x0]` of shape `[B, H, W, 2d]`."""
        c = self.precompute(grid) if cache is None else cache
        dev_type = _autocast_device_type(grid.device)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x0 = c["x0"]
            u0 = self.W_u0(x0)
            v0 = self.W_v0(x0)
            return torch.cat([u0, v0], dim=-1)

    def apply_K(self, u: torch.Tensor, cache: dict[str, Any], *, use_autocast_gemm: bool = False) -> torch.Tensor:
        """Apply pre-loop Schur coupling `K_theta(x0) u` (`[B, H, W, d] -> [B, H, W, d]`)."""
        bsz, gh, gw, d = u.shape
        calc_dtype = u.dtype
        if use_autocast_gemm and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype(_autocast_device_type(u.device))
            um_lin = F.linear(u.to(ac_dtype), cache["V_msg"].to(ac_dtype)).to(calc_dtype)
            us_lin = F.linear(u.to(ac_dtype), cache["V_self"].to(ac_dtype)).to(calc_dtype)
        else:
            um_lin = F.linear(u, cache["V_msg"])
            us_lin = F.linear(u, cache["V_self"])
        um = um_lin.view(bsz, gh, gw, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4).contiguous()
        us = us_lin.view(bsz, gh, gw, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4).contiguous()
        agg = _apply_local_3x3_weights(cache["A_tilde"], um)
        out = cache["alpha_h"] * agg + cache["beta_h"] * us
        return out.permute(0, 2, 3, 1, 4).reshape(bsz, gh, gw, d)

    def apply_KT(self, v: torch.Tensor, cache: dict[str, Any], *, use_autocast_gemm: bool = False) -> torch.Tensor:
        """Apply exact transpose `K_theta(x0)^T v` (`[B, H, W, d] -> [B, H, W, d]`)."""
        bsz, gh, gw, d = v.shape
        calc_dtype = v.dtype
        vh = v.view(bsz, gh, gw, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4).contiguous()
        vm = (cache["alpha_h"] * _apply_local_3x3_weights(cache["A_tilde_T"], vh)).permute(0, 2, 3, 1, 4).reshape(bsz, gh, gw, d)
        vs = (cache["beta_h"] * vh).permute(0, 2, 3, 1, 4).reshape(bsz, gh, gw, d)
        if use_autocast_gemm and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype(_autocast_device_type(v.device))
            return (
                torch.matmul(vm.to(ac_dtype), cache["V_msg"].to(ac_dtype))
                + torch.matmul(vs.to(ac_dtype), cache["V_self"].to(ac_dtype))
            ).to(calc_dtype)
        return torch.matmul(vm, cache["V_msg"]) + torch.matmul(vs, cache["V_self"])

    def _prox(
        self,
        y: torch.Tensor,
        lam: torch.Tensor,
        r_lam: torch.Tensor,
        s: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        w_mat: torch.Tensor,
        *,
        use_autocast_gemm: bool = False,
    ) -> torch.Tensor:
        """Closed-form compact-domain Moreau proximal map with cancellation-free FP32 `sigma_16`."""
        calc_dtype = y.dtype
        term1 = lam * sigma_box(y + c, self.b_box)
        ry = r_lam * y
        if use_autocast_gemm and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype(_autocast_device_type(y.device))
            w_ac = w_mat.to(ac_dtype)
            inner = F.linear(ry.to(ac_dtype), w_ac).to(calc_dtype) + b
            act = s * sigma_sharp_fp32(inner, self.gamma_sharp)
            proj_back = torch.matmul(act.to(ac_dtype), w_ac).to(calc_dtype)
        else:
            inner = F.linear(ry, w_mat) + b
            act = s * sigma_sharp_fp32(inner, self.gamma_sharp)
            proj_back = torch.matmul(act, w_mat)
        return term1 + r_lam * proj_back

    def pdhg_step(
        self,
        z: torch.Tensor,
        cache: dict[str, Any],
        *,
        use_autocast_gemm: bool = False,
    ) -> torch.Tensor:
        """One pure Markov primal-dual Chambolle-Pock / He-Yuan step `z^(r+1) = T_PDHG(z^(r); x0)`."""
        d = self.d_half
        u, v = z[..., :d], z[..., d:]
        u_next = self._prox(
            u - cache["tau"] * self.apply_KT(v, cache, use_autocast_gemm=use_autocast_gemm),
            cache["lam_u"],
            cache["r_lam_u"],
            cache["s_u"],
            cache["b_u"],
            cache["c_u"],
            cache["Wu"],
            use_autocast_gemm=use_autocast_gemm,
        )
        u_bar = 2.0 * u_next - u
        v_next = self._prox(
            v + cache["sig"] * self.apply_K(u_bar, cache, use_autocast_gemm=use_autocast_gemm),
            cache["lam_v"],
            cache["r_lam_v"],
            cache["s_v"],
            cache["b_v"],
            cache["c_v"],
            cache["Wv"],
            use_autocast_gemm=use_autocast_gemm,
        )
        return torch.cat([u_next, v_next], dim=-1)

    def compute_metric_norm_sq(self, dz: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor:
        """Compute exact He-Yuan SPD metric norm squared `||dz||_{M_-}^2` per batch element (`[B]`)."""
        d = self.d_half
        du, dv = dz[..., :d], dz[..., d:]
        k_du = self.apply_K(du, cache, use_autocast_gemm=False)
        quad_u = du.pow(2).sum(dim=(1, 2, 3)) / cache["tau"]
        quad_v = dv.pow(2).sum(dim=(1, 2, 3)) / cache["sig"]
        cross = 2.0 * (dv * k_du).sum(dim=(1, 2, 3))
        return quad_u + quad_v - cross

    def _decode_logits(self, z: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        dev_type = _autocast_device_type(z.device)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            zf = z if z.dtype == torch.float64 else z.float()
            h_normed = self.final_norm(zf)
            return self.out_head(h_normed).squeeze(-1).view(z.shape[0], grid_h, grid_w)

    def _sample_train_horizon(self, rng: torch.Generator | None) -> int:
        return int(
            torch.randint(
                self.cfg.mspd_train_r_min,
                self.cfg.mspd_train_r_max + 1,
                (1,),
                generator=rng,
            ).item()
        )

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 32,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        bsz, gh, gw = grid.shape
        need_trace = return_trace or (selection_mode in ("min_delta", "min_kl"))
        cache = self.precompute(grid)
        z = self.init_state(grid, cache)

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            z_next = self.pdhg_step(z, cache, use_autocast_gemm=True)
            if need_trace:
                delta_rms = (z_next - z).pow(2).mean(dim=(1, 2, 3)).add(1e-8).sqrt()
                logits_r = self._decode_logits(z_next, gh, gw)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(z_next.pow(2).mean(dim=(1, 2, 3)).add(1e-8).sqrt())
                if prev_logits is None:
                    kls_list.append(torch.zeros((bsz,), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r
            z = z_next

        if not need_trace:
            return self._decode_logits(z, gh, gw)

        all_logits = torch.stack(all_logits_list, dim=1)
        step_deltas = torch.stack(deltas_list, dim=1)
        draft_kls = torch.stack(kls_list, dim=1)
        h_norms = torch.stack(h_norms_list, dim=1)
        selected_logits, selected_steps = select_intrinsic_step(
            all_logits,
            selection_mode=selection_mode,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
        )
        if not return_trace:
            return selected_logits
        return V3ForwardOutput(
            logits=selected_logits,
            final_logits=all_logits[:, -1],
            all_logits=all_logits,
            selected_steps=selected_steps,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
            h_norms=h_norms,
            potential_energies=None,
        )

    def _compute_equilibrium_param_grads(
        self,
        *,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        z_rm2: torch.Tensor,
        r_fwd: int,
        backward_mode: str,
        params: tuple[torch.Tensor, ...],
    ) -> list[torch.Tensor | None]:
        """Pure FP32 Lock L5 T-GMRES(m=8, mu=2e-3) + Post-Hook + R=1 Proj gradient engine."""
        bsz, gh, gw = grid.shape
        dev_type = _autocast_device_type(grid.device)
        head_param_ids = {id(p) for p in self.final_norm.parameters()} | {id(p) for p in self.out_head.parameters()}
        head_indices = [idx for idx, p in enumerate(params) if id(p) in head_param_ids]
        core_indices = [idx for idx, p in enumerate(params) if id(p) not in head_param_ids]
        head_params = tuple(params[i] for i in head_indices)
        core_params = tuple(params[i] for i in core_indices)

        with torch.enable_grad(), torch.amp.autocast(device_type=dev_type, enabled=False):
            target_f = target_mask.to(dtype=torch.float64 if self.tok_emb.weight.dtype == torch.float64 else torch.float32)
            cache = self.precompute(grid)

            # Edge case: r_fwd == 1 reduces directly to exact 1-step BPTT (already includes W_u0/W_v0!)
            if r_fwd <= 1:
                z_0 = self.init_state(grid, cache)
                z_1 = self.pdhg_step(z_0, cache, use_autocast_gemm=False)
                logits_1 = self._decode_logits(z_1, gh, gw)
                loss_1 = F.binary_cross_entropy_with_logits(logits_1, target_f)
                grads = torch.autograd.grad(loss_1, params, allow_unused=True)
                return [g.detach() if g is not None else None for g in grads]

            # 1) Final 2 live equilibrium steps in pure FP32: z_{R-2}.detach() -> z_{R-1} -> z_R
            z_rm2_det = z_rm2.detach()
            z_rm1 = self.pdhg_step(z_rm2_det, cache, use_autocast_gemm=False)
            z_r = self.pdhg_step(z_rm1, cache, use_autocast_gemm=False)

            with torch.no_grad():
                rho_res = (z_r - z_rm1).flatten(1).norm(dim=-1) / (z_r.flatten(1).norm(dim=-1) + 1e-6)
                m_mask = (rho_res <= self.conv_tol).to(dtype=z_r.dtype).view(bsz, 1, 1, 1)

            # 2) Readout loss on detached leaf z_r_head -> exact g_star AND exact head gradients
            z_r_head = z_r.detach().requires_grad_(True)
            logits_r = self._decode_logits(z_r_head, gh, gw)
            loss_main = F.binary_cross_entropy_with_logits(logits_r, target_f)
            head_and_z = torch.autograd.grad(loss_main, (z_r_head, *head_params), allow_unused=True)
            g_star = head_and_z[0].detach()
            g_head_list = [g.detach() if g is not None else None for g in head_and_z[1:]]

            # 3) Solve (I - J_T^T) a = m * g_star strictly BEFORE registering any hook on z_rm1 (LOCK L5!)
            rhs = m_mask * g_star
            if backward_mode == "tgmres":
                def matvec_a(q: torch.Tensor) -> torch.Tensor:
                    (jt_q,) = torch.autograd.grad(z_r, z_rm1, grad_outputs=q, retain_graph=True)
                    return q - jt_q

                a_conv = t_gmres_solve(matvec_a, rhs, m=self.tgmres_m, mu=self.tgmres_mu)
            elif backward_mode == "neumann":
                a_conv = torch.zeros_like(rhs)
                cur = rhs.clone()
                for k_step in range(self.tgmres_m):
                    a_conv = a_conv + cur
                    if k_step + 1 < self.tgmres_m:
                        (cur,) = torch.autograd.grad(z_r, z_rm1, grad_outputs=cur, retain_graph=True)
                        cur = cur.detach()
            else:
                raise ValueError(f"Unexpected equilibrium backward_mode={backward_mode!r}")

            # 4) CRITICAL LOCK L5: Register z_rm1 hook STRICTLY AFTER T-GMRES / Neumann, remove in finally!
            #    - Converged (m=1): hook zeros z_rm1 grad -> zero double-counting into step R-1!
            #    - Unconverged (m=0): hook passes 1.0 * grad -> exact 2-step BPTT parity!
            v_adj = m_mask * a_conv + (1.0 - m_mask) * g_star
            handle = z_rm1.register_hook(lambda g: (1.0 - m_mask) * g)
            try:
                g_core_raw = torch.autograd.grad(
                    z_r,
                    core_params,
                    grad_outputs=v_adj,
                    retain_graph=False,
                    allow_unused=True,
                )
            finally:
                handle.remove()

            # Assemble full g_main aligned with `params`
            g_main: list[torch.Tensor | None] = [None] * len(params)
            for idx, g in zip(head_indices, g_head_list):
                g_main[idx] = g
            for idx, g in zip(core_indices, g_core_raw):
                g_main[idx] = g.detach() if g is not None else None

            # Release 2-step graph before running R=1 Proj to keep peak memory strictly O(1)
            del z_rm1, z_r, cache, v_adj, a_conv, g_core_raw

            if not self.use_r1_proj:
                return g_main

            # 5) Salvaged Norm-Matched Conflict-Free R=1 Proj (keeps W_u0/W_v0 live & cuts One-Loop Tax!)
            cache_r1 = self.precompute(grid)
            z_0 = self.init_state(grid, cache_r1)
            z_1 = self.pdhg_step(z_0, cache_r1, use_autocast_gemm=False)
            logits_1 = self._decode_logits(z_1, gh, gw)
            loss_r1 = F.binary_cross_entropy_with_logits(logits_1, target_f)
            g_r1_raw = torch.autograd.grad(loss_r1, params, allow_unused=True)
            g_r1 = [g.detach() if g is not None else None for g in g_r1_raw]
            return project_conflict_free_r1_grads(g_main, g_r1, alpha_1=self.r1_alpha)

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        num_steps: int | None = None,
        backward_mode: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute strictly 0-aux-loss task BCE using `tgmres` (default Lock L5), `ckpt_bptt`, `bptt`, or `neumann`."""
        mode = self.backward_mode if backward_mode is None else str(backward_mode)
        if mode not in MSPD_BACKWARD_MODES:
            raise ValueError(f"Unsupported backward_mode={mode!r}; choose from {MSPD_BACKWARD_MODES}")

        r_total = self._sample_train_horizon(rng) if num_steps is None else max(1, int(num_steps))
        _, gh, gw = grid.shape

        if mode in ("tgmres", "neumann"):
            params = tuple(p for p in self.parameters() if p.requires_grad)
            metrics: dict[str, float] = {}
            loss = _TGMRESStepLossFunction.apply(
                grid,
                target_mask,
                r_total,
                mode,
                self,
                metrics,
                *params,
            )
            assert isinstance(loss, torch.Tensor)
            return loss, metrics

        # Standard / 1-step checkpointed full BPTT modes (for Gate G3 ablation & exact reference checks)
        cache = self.precompute(grid)
        z = self.init_state(grid, cache)
        r1_bce = 0.0
        if mode == "ckpt_bptt":
            cache_keys = (
                "A_tilde", "A_tilde_T", "V_msg", "V_self", "Wu", "Wv",
                "lam_u", "lam_v", "r_lam_u", "r_lam_v", "s_u", "s_v",
                "b_u", "b_v", "c_u", "c_v", "alpha_h", "beta_h", "tau", "sig",
            )
            cache_tensors = tuple(cache[k] for k in cache_keys)

            def _ckpt_step(z_in: torch.Tensor, *c_vals: torch.Tensor) -> torch.Tensor:
                local_c = dict(zip(cache_keys, c_vals))
                local_c["gh"] = gh
                local_c["gw"] = gw
                return self.pdhg_step(z_in, local_c, use_autocast_gemm=True)

            for step_i in range(r_total):
                z_prev = z
                z = grad_checkpoint_fn(_ckpt_step, z, *cache_tensors, use_reentrant=False)
                if step_i == 0:
                    with torch.no_grad():
                        l1 = self._decode_logits(z, gh, gw)
                        r1_bce = float(F.binary_cross_entropy_with_logits(l1, target_mask.to(dtype=l1.dtype)).item())
        else:
            z_prev = z
            for step_i in range(r_total):
                z_prev = z
                z = self.pdhg_step(z, cache, use_autocast_gemm=True)
                if step_i == 0:
                    with torch.no_grad():
                        l1 = self._decode_logits(z, gh, gw)
                        r1_bce = float(F.binary_cross_entropy_with_logits(l1, target_mask.to(dtype=l1.dtype)).item())

        logits = self._decode_logits(z, gh, gw)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        with torch.no_grad():
            rho_res = (z - z_prev).flatten(1).norm(dim=-1) / (z.flatten(1).norm(dim=-1) + 1e-6)
            u_max = float(z[..., : self.d_half].abs().max().item())
        return loss, {
            "task_bce": float(loss.detach().item()),
            "r1_bce": r1_bce,
            "total_steps": float(r_total),
            "mean_rho_res": float(rho_res.mean().item()),
            "unconverged_frac": float((rho_res > self.conv_tol).float().mean().item()),
            "max_abs_u": u_max,
        }


# ---------------------------------------------------------------------------
# Grid-Size-Agnostic Controls: Recall Loops & Static Baselines
# ---------------------------------------------------------------------------


class AgnosticLocal3x3SemiringAttention(nn.Module):
    """Grid-size-agnostic 1-hop translation-equivariant local 3×3 attention (`softmax` or `dual_semiring`).

    Dynamically builds & caches `valid_grid` per `(H, W, device)` (non-persistent) while keeping
    BIT-IDENTICAL parameters to `models_v3.Local3x3SemiringAttention`.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        semiring_mode: str = "softmax",
    ) -> None:
        super().__init__()
        if semiring_mode not in ("softmax", "dual_semiring"):
            raise ValueError(f"Unsupported semiring_mode={semiring_mode!r}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if semiring_mode == "dual_semiring" and n_heads % 2 != 0:
            raise ValueError(f"n_heads={n_heads} must be even for dual_semiring 2+2 split")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.semiring_mode = semiring_mode
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.n_heads, LOCAL_NEIGHBORHOOD_SIZE))
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self._valid_grid_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _get_valid_grid(self, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        key = (int(grid_h), int(grid_w), str(device))
        cached = self._valid_grid_cache.get(key)
        if cached is None or cached.device != device:
            cached = _build_valid_3x3_rect_grid(grid_h, grid_w, device)
            self._valid_grid_cache[key] = cached
        return cached

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        h_sz = int(grid_h)
        w_sz = int(grid_w)
        if n_tok != h_sz * w_sz:
            raise ValueError(f"Expected n_tok={h_sz * w_sz} for ({h_sz}, {w_sz}), got {n_tok}")

        qkv = self.qkv_proj(x).view(bsz, h_sz, w_sz, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        q = self.q_norm(q).permute(0, 3, 1, 2, 4).contiguous()  # [B, H, gh, gw, dh]
        k = self.k_norm(k).permute(0, 3, 1, 2, 4).contiguous()
        v = v.permute(0, 3, 1, 2, 4).contiguous()

        k_pad = F.pad(k, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
        v_pad = F.pad(v, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)

        score_list: list[torch.Tensor] = []
        for sr, sc in _OFFSETS_3X3:
            k_slice = k_pad[:, :, sr : sr + h_sz, sc : sc + w_sz, :]
            score_list.append((q * k_slice).sum(dim=-1))
        scores = torch.stack(score_list, dim=-1) * self.scale  # [B, H, gh, gw, 9]
        scores = scores + self.rel_pos_bias.view(1, self.n_heads, 1, 1, LOCAL_NEIGHBORHOOD_SIZE)

        valid_grid = self._get_valid_grid(h_sz, w_sz, x.device)  # [1, 1, gh, gw, 9]

        if self.semiring_mode == "softmax":
            scores_masked = scores.masked_fill(~valid_grid, float("-inf"))
            weights = F.softmax(scores_masked.float(), dim=-1).to(dtype=q.dtype)
            out = torch.zeros_like(q)
            for m, (sr, sc) in enumerate(_OFFSETS_3X3):
                out = out + weights[..., m : m + 1] * v_pad[:, :, sr : sr + h_sz, sc : sc + w_sz, :]
        else:
            h_split = self.n_heads // 2
            dev_type = _autocast_device_type(x.device)
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                s_trop = scores[:, :h_split].float()
                v_trop_pad = v_pad[:, :h_split].float()
                trop_out: torch.Tensor | None = None
                for m, (sr, sc) in enumerate(_OFFSETS_3X3):
                    v_slice = v_trop_pad[:, :, sr : sr + h_sz, sc : sc + w_sz, :]
                    cand = v_slice + s_trop[..., m : m + 1]
                    cand = cand.masked_fill(~valid_grid[..., m : m + 1], -1e9)
                    trop_out = cand if trop_out is None else torch.maximum(trop_out, cand)
                assert trop_out is not None

            w_sig = torch.sigmoid(scores[:, h_split:]) * valid_grid.to(dtype=scores.dtype)
            sig_out = torch.zeros_like(q[:, h_split:])
            v_sig_pad = v_pad[:, h_split:]
            for m, (sr, sc) in enumerate(_OFFSETS_3X3):
                sig_out = sig_out + w_sig[..., m : m + 1] * v_sig_pad[:, :, sr : sr + h_sz, sc : sc + w_sz, :]

            out = torch.cat([trop_out.to(dtype=q.dtype), sig_out], dim=1)

        out = out.permute(0, 2, 3, 1, 4).reshape(bsz, n_tok, dim)
        return self.o_proj(out)


class AgnosticLocal3x3Block(nn.Module):
    """Single grid-size-agnostic Pre-RMSNorm local 3×3 block with SwiGLU FFN."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        d_ff: int,
        semiring_mode: str = "softmax",
    ) -> None:
        super().__init__()
        self.norm_attn = nn.RMSNorm(d_model)
        self.attn = AgnosticLocal3x3SemiringAttention(
            d_model=d_model,
            n_heads=n_heads,
            semiring_mode=semiring_mode,
        )
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x), grid_h, grid_w)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class _AgnosticRecallLoopBase(BaseV4MazeSolver):
    """Grid-size-agnostic 1-layer Constant-SNR Input Recall + `tanh` Absorbing-State Loop (`221,181` non-emb)."""

    is_recurrent: bool = True

    def __init__(self, cfg: TrackBV4Config, *, semiring_mode: str) -> None:
        super().__init__(cfg)
        self.semiring_mode = semiring_mode
        d = int(cfg.recall_d_model)
        self.d_model = d

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.x0_norm = nn.RMSNorm(d)
        self.in_proj = nn.Linear(2 * d, d, bias=False)
        self.block = AgnosticLocal3x3Block(
            d_model=d,
            n_heads=cfg.recall_n_heads,
            d_ff=cfg.recall_d_ff,
            semiring_mode=semiring_mode,
        )
        self.gate_proj = nn.Linear(3 * d, d, bias=True)
        self.final_norm = nn.RMSNorm(d)
        self.out_head = nn.Linear(d, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        res_scale = 1.0 / math.sqrt(2.0)
        nn.init.zeros_(self.block.attn.rel_pos_bias)
        nn.init.normal_(self.block.attn.o_proj.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.normal_(self.block.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.zeros_(self.gate_proj.bias)

    def state_floats(self, grid_h: int | None = None, grid_w: int | None = None, *, batch_size: int = 1) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        return int(batch_size) * gh * gw * self.d_model

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        batch_size: int = 1,
    ) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        n = gh * gw
        r = max(1, int(num_steps))
        d = self.cfg.recall_d_model
        f = self.cfg.recall_d_ff
        k = LOCAL_NEIGHBORHOOD_SIZE
        in_proj = 2 * n * (2 * d) * d
        qkv = 2 * n * d * (3 * d)
        local_attn = 4 * n * k * d
        o_proj = 2 * n * d * d
        swiglu = 2 * n * (d * (2 * f) + f * d)
        gate = 2 * n * (3 * d) * d
        per_step = in_proj + qkv + local_attn + o_proj + swiglu + gate
        readout = 2 * n * d * 1
        return int(batch_size) * (r * per_step + readout)

    def _encode_x0(self, grid: torch.Tensor) -> torch.Tensor:
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        bsz, gh, gw = grid.shape
        return self.x0_norm(self.tok_emb(grid.reshape(bsz, gh * gw).long()))

    def _step(self, h: torch.Tensor, x0_norm: torch.Tensor, grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.in_proj(torch.cat([h, x0_norm], dim=-1))
        h_cand = torch.tanh(self.block(u, grid_h, grid_w))
        g = torch.sigmoid(self.gate_proj(torch.cat([h, h_cand - h, x0_norm], dim=-1)))
        h_next = (1.0 - g) * h + g * h_cand
        delta_rms = (h_next - h).pow(2).mean(dim=(1, 2)).add(1e-8).sqrt()
        return h_next, delta_rms

    def _decode_logits(self, h: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        return self.out_head(self.final_norm(h)).view(h.shape[0], grid_h, grid_w)

    def _sample_train_horizon(self, rng: torch.Generator | None) -> int:
        return int(
            torch.randint(
                self.cfg.recall_train_min,
                self.cfg.recall_train_max + 1,
                (1,),
                generator=rng,
            ).item()
        )

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 32,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        bsz, gh, gw = grid.shape
        need_trace = return_trace or (selection_mode in ("min_delta", "min_kl"))
        x0_norm = self._encode_x0(grid)
        h = torch.zeros_like(x0_norm)

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            h, delta_rms = self._step(h, x0_norm, gh, gw)
            if need_trace:
                logits_r = self._decode_logits(h, gh, gw)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt())
                if prev_logits is None:
                    kls_list.append(torch.zeros((bsz,), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r

        if not need_trace:
            return self._decode_logits(h, gh, gw)

        all_logits = torch.stack(all_logits_list, dim=1)
        step_deltas = torch.stack(deltas_list, dim=1)
        draft_kls = torch.stack(kls_list, dim=1)
        h_norms = torch.stack(h_norms_list, dim=1)
        selected_logits, selected_steps = select_intrinsic_step(
            all_logits,
            selection_mode=selection_mode,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
        )
        if not return_trace:
            return selected_logits
        return V3ForwardOutput(
            logits=selected_logits,
            final_logits=all_logits[:, -1],
            all_logits=all_logits,
            selected_steps=selected_steps,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
            h_norms=h_norms,
            potential_energies=None,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        r_total = self._sample_train_horizon(rng) if num_steps is None else max(1, int(num_steps))
        _, gh, gw = grid.shape
        x0_norm = self._encode_x0(grid)
        h = torch.zeros_like(x0_norm)

        if self.cfg.recall_grad_checkpoint and self.training:
            def _step_only(h_in: torch.Tensor, x0_in: torch.Tensor) -> torch.Tensor:
                h_out, _ = self._step(h_in, x0_in, gh, gw)
                return h_out

            for _ in range(r_total):
                h = grad_checkpoint_fn(_step_only, h, x0_norm, use_reentrant=False)
        else:
            for _ in range(r_total):
                h, _ = self._step(h, x0_norm, gh, gw)

        logits = self._decode_logits(h, gh, gw)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {
            "task_bce": float(loss.detach().item()),
            "total_steps": float(r_total),
        }


class AgnosticDualSemiringRecallLoop(_AgnosticRecallLoopBase):
    """Grid-size-agnostic `dual_semiring_recall_loop` (`221,181` non-emb, bit-identical to `models_v3.py`)."""

    model_name: str = "dual_semiring_recall_loop"

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg, semiring_mode="dual_semiring")


class AgnosticSoftmaxRecallLoop(_AgnosticRecallLoopBase):
    """Grid-size-agnostic `softmax_recall_loop` (`221,181` non-emb, exact 0 param diff vs dual-semiring)."""

    model_name: str = "softmax_recall_loop"

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg, semiring_mode="softmax")


class _AgnosticStaticLocalBase(BaseV4MazeSolver):
    """Grid-size-agnostic fixed-depth Local 3×3 Transformer (`static_iso_param` 2L or `static_iso_flops` 8L)."""

    is_recurrent: bool = False

    def __init__(self, cfg: TrackBV4Config, *, n_blocks: int, model_name: str) -> None:
        super().__init__(cfg)
        self.model_name = model_name
        self.n_blocks = int(n_blocks)
        self.d_model = int(cfg.static_d_model)

        self.tok_emb = nn.Embedding(cfg.vocab_size, self.d_model)
        self.blocks = nn.ModuleList(
            [
                AgnosticLocal3x3Block(
                    d_model=self.d_model,
                    n_heads=cfg.static_n_heads,
                    d_ff=cfg.static_d_ff,
                    semiring_mode="softmax",
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.final_norm = nn.RMSNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        res_scale = 1.0 / math.sqrt(2.0 * float(self.n_blocks))
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.rel_pos_bias)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def state_floats(self, grid_h: int | None = None, grid_w: int | None = None, *, batch_size: int = 1) -> int:
        return 0  # Non-recurrent static baseline

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        batch_size: int = 1,
    ) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        n = gh * gw
        d = self.cfg.static_d_model
        f = self.cfg.static_d_ff
        k = LOCAL_NEIGHBORHOOD_SIZE
        per_block = 2 * n * d * (3 * d) + 4 * n * k * d + 2 * n * d * d + 2 * n * (d * (2 * f) + f * d)
        readout = 2 * n * d * 1
        return int(batch_size) * (self.n_blocks * per_block + readout)

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 1,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        bsz, gh, gw = grid.shape
        h = self.tok_emb(grid.reshape(bsz, gh * gw).long())
        for blk in self.blocks:
            h = blk(h, gh, gw)
        logits = self.out_head(self.final_norm(h)).view(bsz, gh, gw)
        if not return_trace:
            return logits
        return V3ForwardOutput(
            logits=logits,
            final_logits=logits,
            all_logits=logits.unsqueeze(1),
            selected_steps=torch.ones((bsz,), device=grid.device, dtype=torch.long),
            step_deltas=torch.zeros((bsz, 1), device=grid.device, dtype=logits.dtype),
            draft_kls=torch.zeros((bsz, 1), device=grid.device, dtype=logits.dtype),
            h_norms=h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt().unsqueeze(1),
            potential_energies=None,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = self.forward(grid, return_trace=False)
        assert isinstance(logits, torch.Tensor)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {"task_bce": float(loss.detach().item()), "total_steps": 1.0}


class AgnosticStaticIsoParam(_AgnosticStaticLocalBase):
    """Grid-size-agnostic 2L Local 3×3 Transformer (`221,929` non-emb params, exact iso-param control)."""

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg, n_blocks=cfg.static_iso_param_layers, model_name="static_iso_param")


class AgnosticStaticIsoFlops(_AgnosticStaticLocalBase):
    """Grid-size-agnostic 8L Local 3×3 Transformer (`887,137` non-emb, Theorem 1 `r=8` Gate G0 control)."""

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg, n_blocks=cfg.static_iso_flops_layers, model_name="static_iso_flops")


def _apply_2d_rope(x: torch.Tensor, grid_h: int, grid_w: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply dynamic 2D rotary embeddings (half head-dim row, half col) with ZERO fixed-size buffers."""
    # x: [B, H, N, dh] with dh divisible by 4
    bsz, n_heads, n_tok, dh = x.shape
    if dh % 4 != 0:
        raise ValueError(f"2D-RoPE requires head_dim divisible by 4, got {dh}")
    half = dh // 2
    quarter = dh // 4
    dev_type = _autocast_device_type(x.device)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, 2, device=x.device, dtype=torch.float32) / float(half)))
        rows = torch.arange(grid_h, device=x.device, dtype=torch.float32)
        cols = torch.arange(grid_w, device=x.device, dtype=torch.float32)
        rr, cc = torch.meshgrid(rows, cols, indexing="ij")
        r_ang = rr.reshape(-1, 1) * inv_freq.unsqueeze(0)  # [N, quarter]
        c_ang = cc.reshape(-1, 1) * inv_freq.unsqueeze(0)  # [N, quarter]
        cos_r, sin_r = torch.cos(r_ang).view(1, 1, n_tok, quarter), torch.sin(r_ang).view(1, 1, n_tok, quarter)
        cos_c, sin_c = torch.cos(c_ang).view(1, 1, n_tok, quarter), torch.sin(c_ang).view(1, 1, n_tok, quarter)

        xf = x.float()
        xr1, xr2 = xf[..., 0:half:2], xf[..., 1:half:2]
        xc1, xc2 = xf[..., half::2], xf[..., half + 1 :: 2]
        out_r1 = xr1 * cos_r - xr2 * sin_r
        out_r2 = xr1 * sin_r + xr2 * cos_r
        out_c1 = xc1 * cos_c - xc2 * sin_c
        out_c2 = xc1 * sin_c + xc2 * cos_c
        out_r = torch.stack([out_r1, out_r2], dim=-1).flatten(-2)
        out_c = torch.stack([out_c1, out_c2], dim=-1).flatten(-2)
        return torch.cat([out_r, out_c], dim=-1).to(dtype=x.dtype)


class _Global2DRoPEBlock(nn.Module):
    """Pre-RMSNorm Global 2D-RoPE Attention + SwiGLU block (zero absolute PE, dynamic `(H, W)`)."""

    def __init__(self, *, d_model: int, n_heads: int, d_ff: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.rope_theta = float(rope_theta)

        self.norm_attn = nn.RMSNorm(self.d_model)
        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm_ffn = nn.RMSNorm(self.d_model)
        self.ffn = SwiGLU(self.d_model, d_ff)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        xn = self.norm_attn(x)
        qkv = self.qkv_proj(xn).view(bsz, n_tok, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_2d_rope(self.q_norm(q).transpose(1, 2), grid_h, grid_w, self.rope_theta)
        k = _apply_2d_rope(self.k_norm(k).transpose(1, 2), grid_h, grid_w, self.rope_theta)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, n_tok, dim)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class AgnosticStaticIsoFlopsGlobal(BaseV4MazeSolver):
    """Grid-size-agnostic 8L Global 2D-RoPE Attention Transformer (`~887K` non-emb, Corollary 1.3 diagnostic)."""

    model_name: str = "static_iso_flops_global"
    is_recurrent: bool = False

    def __init__(self, cfg: TrackBV4Config) -> None:
        super().__init__(cfg)
        self.n_blocks = int(cfg.static_iso_flops_layers)
        self.d_model = int(cfg.static_d_model)
        self.tok_emb = nn.Embedding(cfg.vocab_size, self.d_model)
        self.blocks = nn.ModuleList(
            [
                _Global2DRoPEBlock(
                    d_model=self.d_model,
                    n_heads=cfg.static_n_heads,
                    d_ff=cfg.static_d_ff,
                    rope_theta=cfg.static_rope_theta,
                )
                for _ in range(self.n_blocks)
            ]
        )
        self.final_norm = nn.RMSNorm(self.d_model)
        self.out_head = nn.Linear(self.d_model, 1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        res_scale = 1.0 / math.sqrt(2.0 * float(self.n_blocks))
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def state_floats(self, grid_h: int | None = None, grid_w: int | None = None, *, batch_size: int = 1) -> int:
        return 0

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        batch_size: int = 1,
    ) -> int:
        gh = self.cfg.default_grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        n = gh * gw
        d = self.cfg.static_d_model
        f = self.cfg.static_d_ff
        per_block = 2 * n * d * (3 * d) + 4 * n * n * d + 2 * n * d * d + 2 * n * (d * (2 * f) + f * d)
        readout = 2 * n * d * 1
        return int(batch_size) * (self.n_blocks * per_block + readout)

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 1,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        bsz, gh, gw = grid.shape
        h = self.tok_emb(grid.reshape(bsz, gh * gw).long())
        for blk in self.blocks:
            h = blk(h, gh, gw)
        logits = self.out_head(self.final_norm(h)).view(bsz, gh, gw)
        if not return_trace:
            return logits
        return V3ForwardOutput(
            logits=logits,
            final_logits=logits,
            all_logits=logits.unsqueeze(1),
            selected_steps=torch.ones((bsz,), device=grid.device, dtype=torch.long),
            step_deltas=torch.zeros((bsz, 1), device=grid.device, dtype=logits.dtype),
            draft_kls=torch.zeros((bsz, 1), device=grid.device, dtype=logits.dtype),
            h_norms=h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt().unsqueeze(1),
            potential_energies=None,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = self.forward(grid, return_trace=False)
        assert isinstance(logits, torch.Tensor)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {"task_bce": float(loss.detach().item()), "total_steps": 1.0}


# ---------------------------------------------------------------------------
# Strictly Open-Loop Verifiers: PD-ALCE v2 (Lock L6) & SC-BPC v2
# ---------------------------------------------------------------------------


class Local3x3BilinearBlock(nn.Module):
    """Translation-equivariant 3×3 local bilinear relational block (exact radius 1 per layer, grid-agnostic)."""

    def __init__(self, d_model: int, d_ff: int | None = None) -> None:
        super().__init__()
        d = int(d_model)
        ff = d if d_ff is None else int(d_ff)
        self.conv = nn.Conv2d(d, d, kernel_size=3, padding=1, bias=False)
        self.bil = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(d, ff),
            nn.SiLU(),
            nn.Linear(ff, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, d]
        xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        a = self.conv(xn.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        an = a * torch.rsqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        u = x + a + self.bil(xn * an)
        return u + self.ff(u)


def _sample_int(lo: int, hi: int, rng: torch.Generator | None) -> int:
    if hi <= lo:
        return lo
    return int(torch.randint(lo, hi, (1,), generator=rng).item())


def _sample_modal_ref_token(
    x_grid: torch.Tensor,
    supp_coords: list[tuple[int, int]],
    rng: torch.Generator | None,
) -> tuple[tuple[int, int], int]:
    """Lock L6: sample `i_ref` strictly from modal token types (`multiplicity >= 2`) in `supp(y*)`.

    Uses ZERO hardcoded maze vocab IDs: counts token multiplicities inside `supp(y*)` and excludes
    unique singleton tokens (such as Start/Goal) whenever at least one repeated token type exists.
    """
    counts: dict[int, int] = {}
    tok_vals: list[int] = []
    for r, c in supp_coords:
        tv = int(x_grid[r, c].item())
        tok_vals.append(tv)
        counts[tv] = counts.get(tv, 0) + 1

    modal_indices = [idx for idx, tv in enumerate(tok_vals) if counts[tv] >= 2]
    pool = modal_indices if modal_indices else list(range(len(supp_coords)))
    pick = pool[_sample_int(0, len(pool), rng)]
    return supp_coords[pick], tok_vals[pick]


def generate_pdalce_negatives(
    grid: torch.Tensor,
    y_star: torch.Tensor,
    *,
    online_drafts: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> dict[str, Any]:
    """Lock L6 Hardened 4-Type 2-Hop Iso-Entropy Crisp Negative Pool (ZERO hardcoded maze rules!).

    Types per batch instance:
      1. Connected-Spur / Branch (Lock L6 modal `i_ref` with `multiplicity >= 2` -> 1-2 hop walk in `B_same`),
      2. Count-Preserving Cut / 1-Cell Shift (50% deactivate 1-2 adjacent modal cells; 50% swap modal cell with `B_same` nbr),
      3. Contiguous Slice Erasure (BFS-ordered contiguous 25-50% slice of `supp(y*)` deactivated),
      4. On-Policy Rounded Solver Draft / Cross-Instance Fallback (`y_star[(b+1)%B]` or crisp 1-bit flip).
    """
    bsz, gh, gw = grid.shape
    device = grid.device
    grid_cpu = grid.detach().cpu().long()
    y_bin_cpu = (y_star.detach().cpu() > 0.5).long()

    online_bin_cpu: torch.Tensor | None = None
    if online_drafts is not None:
        od = online_drafts.detach().cpu()
        if od.ndim == 4:
            online_bin_cpu = od.argmax(dim=-1).long()
        elif od.ndim == 3:
            # Accept either logits (can be negative) or binary masks in {0, 1}
            is_binary = bool(((od == 0) | (od == 1)).all().item())
            online_bin_cpu = (od > 0.5).long() if is_binary else (od > 0.0).long()

    neg1 = y_bin_cpu.clone()
    neg2 = y_bin_cpu.clone()
    neg3 = y_bin_cpu.clone()
    neg4 = y_bin_cpu.clone()
    sampled_ref_tokens: list[int] = []

    for b in range(bsz):
        xb = grid_cpu[b]
        yb = y_bin_cpu[b]
        nz = torch.nonzero(yb == 1, as_tuple=False)
        supp = [(int(p[0].item()), int(p[1].item())) for p in nz]
        supp_set = set(supp)

        if not supp:
            r0 = _sample_int(0, gh, rng)
            c0 = _sample_int(0, gw, rng)
            neg1[b, r0, c0] = 1
            neg2[b, r0, c0] = 1
            neg3[b, r0, c0] = 1
            neg4[b, r0, c0] = 1
            sampled_ref_tokens.append(-1)
            continue

        # Lock L6: sample i_ref strictly from modal token types (multiplicity >= 2) in supp(y*)
        _, ref_tok = _sample_modal_ref_token(xb, supp, rng)
        sampled_ref_tokens.append(ref_tok)

        # 4-neighbor boundary ∂_1(S) and same-token subset B_same
        boundary_all: set[tuple[int, int]] = set()
        b_same: list[tuple[int, int]] = []
        for r, c in supp:
            for dr, dc in _DIRS_4:
                nr, nc = r + dr, c + dc
                if 0 <= nr < gh and 0 <= nc < gw and (nr, nc) not in supp_set:
                    if (nr, nc) not in boundary_all:
                        boundary_all.add((nr, nc))
                        if int(xb[nr, nc].item()) == ref_tok:
                            b_same.append((nr, nc))

        # --- Type 1: Connected-Spur / Branch (1-2 hop walk in B_same) ---
        if b_same:
            j1 = b_same[_sample_int(0, len(b_same), rng)]
            neg1[b, j1[0], j1[1]] = 1
            if _sample_int(0, 2, rng) == 1:
                hop2_cands: list[tuple[int, int]] = []
                for dr, dc in _DIRS_4:
                    nr, nc = j1[0] + dr, j1[1] + dc
                    if (
                        0 <= nr < gh
                        and 0 <= nc < gw
                        and (nr, nc) not in supp_set
                        and (nr, nc) != j1
                        and int(xb[nr, nc].item()) == ref_tok
                    ):
                        hop2_cands.append((nr, nc))
                if hop2_cands:
                    j2 = hop2_cands[_sample_int(0, len(hop2_cands), rng)]
                    neg1[b, j2[0], j2[1]] = 1
        elif boundary_all:
            b_list = sorted(boundary_all)
            j1 = b_list[_sample_int(0, len(b_list), rng)]
            neg1[b, j1[0], j1[1]] = 1
        else:
            p0 = supp[_sample_int(0, len(supp), rng)]
            neg1[b, p0[0], p0[1]] = 0

        # --- Type 2: 50% Cut (1-2 adjacent active cells) / 50% Count-Preserving 1-Cell Shift ---
        modal_supp = [(r, c) for (r, c) in supp if int(xb[r, c].item()) == ref_tok]
        act_pool = modal_supp if modal_supp else supp
        do_shift = _sample_int(0, 2, rng) == 1
        shifted = False
        if do_shift:
            shift_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
            for r, c in act_pool:
                for dr, dc in _DIRS_4:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < gh and 0 <= nc < gw and (nr, nc) not in supp_set and int(xb[nr, nc].item()) == ref_tok:
                        shift_pairs.append(((r, c), (nr, nc)))
            if shift_pairs:
                src, dst = shift_pairs[_sample_int(0, len(shift_pairs), rng)]
                neg2[b, src[0], src[1]] = 0
                neg2[b, dst[0], dst[1]] = 1
                shifted = True
        if not shifted:
            c1 = act_pool[_sample_int(0, len(act_pool), rng)]
            neg2[b, c1[0], c1[1]] = 0
            if _sample_int(0, 2, rng) == 1 and len(supp) >= 2:
                adj_act = [
                    (c1[0] + dr, c1[1] + dc)
                    for dr, dc in _DIRS_4
                    if (c1[0] + dr, c1[1] + dc) in supp_set
                ]
                if adj_act:
                    c2 = adj_act[_sample_int(0, len(adj_act), rng)]
                    neg2[b, c2[0], c2[1]] = 0

        # --- Type 3: Contiguous Slice Erasure (25-50% BFS-connected block of supp(y*)) ---
        k_lo = max(1, int(round(0.25 * len(supp))))
        k_hi = max(k_lo, int(round(0.50 * len(supp))))
        k_erase = k_lo if k_hi == k_lo else _sample_int(k_lo, k_hi + 1, rng)
        start_cell = supp[_sample_int(0, len(supp), rng)]
        visited_s = {start_cell}
        queue_s = [start_cell]
        qi = 0
        while qi < len(queue_s) and len(queue_s) < k_erase:
            cr, cc = queue_s[qi]
            qi += 1
            for dr, dc in _DIRS_4:
                nxt = (cr + dr, cc + dc)
                if nxt in supp_set and nxt not in visited_s:
                    visited_s.add(nxt)
                    queue_s.append(nxt)
                    if len(queue_s) >= k_erase:
                        break
        # If supp is disconnected and BFS ran short, fill deterministically from remaining supp
        if len(queue_s) < k_erase:
            for cell in supp:
                if cell not in visited_s:
                    visited_s.add(cell)
                    queue_s.append(cell)
                    if len(queue_s) >= k_erase:
                        break
        for er, ec in queue_s[:k_erase]:
            neg3[b, er, ec] = 0

        # --- Type 4: On-Policy Rounded Solver Draft / Cross-Instance Fallback ---
        used_online = False
        if online_bin_cpu is not None and not torch.equal(online_bin_cpu[b], yb):
            neg4[b] = online_bin_cpu[b]
            used_online = True
        if not used_online:
            other = y_bin_cpu[(b + 1) % bsz]
            if bsz > 1 and not torch.equal(other, yb):
                neg4[b] = other
            else:
                # Single-sample fallback: crisp all-zeros mask (guaranteed != y_star since supp non-empty)
                neg4[b].zero_()

    negs = [t.to(device=device, dtype=torch.float32) for t in (neg1, neg2, neg3, neg4)]
    return {
        "negatives": negs,
        "sampled_ref_tokens": sampled_ref_tokens,
    }


class PDALCEv2Verifier(nn.Module):
    """Strictly Open-Loop `PD-ALCE v2` Relational Energy Verifier (Lock L6, `mu = 0.0`, exact DPI invariance).

    Invariants:
      - ZERO closed-loop feedback into solver, ZERO recurrent state, strictly disjoint parameters `phi`.
      - Exact DPI invariance: binarizes logits via `> 0.0` / `argmax` (`z -> 10*z` diff === `0.0`).
      - Strictly `mu = 0.0` (`E_phi = mean(v) + overflow_free_emax(v; tau=0.1)`), curing linear length blowup.
      - Grid-size-agnostic 2-layer `Local3x3BilinearBlock` (`15×15 -> 21×21` zero-shot).
    """

    verifier_name: str = "pd_alce_v2"
    mu: float = 0.0  # Strictly zero parsimony penalty (cures pos_E length blowup!)

    def __init__(self, cfg: TrackBV4Config | None = None) -> None:
        super().__init__()
        self.cfg = TrackBV4Config() if cfg is None else cfg
        self.vocab_size = int(self.cfg.vocab_size)
        self.num_classes = 2
        self.d_model = int(self.cfg.pdalce_d_model)
        self.d_ff = int(self.cfg.pdalce_d_ff)
        self.k_out = int(self.cfg.pdalce_k_out)
        self.eps_v = float(self.cfg.pdalce_eps_v)
        self.tau = float(self.cfg.pdalce_tau)
        self.margin = float(self.cfg.pdalce_margin)

        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.wp = nn.Linear(self.num_classes, self.d_model, bias=False)
        self.b1 = Local3x3BilinearBlock(self.d_model, self.d_ff)
        self.b2 = Local3x3BilinearBlock(self.d_model, self.d_ff)
        self.wc = nn.Linear(self.d_model, self.k_out, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear, nn.Conv2d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        # Step-0 anti-saddle initialization on output residual head (`dir3_verifiable_ttc.md` §3.1)
        nn.init.normal_(self.wc.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.zeros_(self.wc.bias)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        grid: torch.Tensor,
        logits_or_draft: torch.Tensor,
        *,
        from_logits: bool = True,
    ) -> VerifierOutput:
        """Score crisp discrete candidate on any `[B, H, W]` grid. Strictly detached from solver graph."""
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        p_bar = binarize_draft_onehot(logits_or_draft, from_logits=from_logits, num_classes=self.num_classes)
        p_bar = p_bar.to(device=grid.device, dtype=self.wp.weight.dtype)

        u = self.emb(grid.long()) + self.wp(p_bar)  # [B, H, W, dv]
        u = u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        u = self.b2(self.b1(u))
        r = self.wc(u)  # [B, H, W, K]

        dev_type = _autocast_device_type(grid.device)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            rf = r if r.dtype == torch.float64 else r.float()
            v = torch.sqrt(rf.pow(2).mean(dim=-1) + self.eps_v * self.eps_v) - self.eps_v  # [B, H, W] >= 0
            v = v.clamp(min=0.0)
            v_flat = v.flatten(1)
            energy = v_flat.mean(dim=-1) + overflow_free_emax(v_flat, tau=self.tau)
        return VerifierOutput(energy=energy, phi=v)

    def score(self, grid: torch.Tensor, logits_or_draft: torch.Tensor, *, from_logits: bool = True) -> torch.Tensor:
        return self.forward(grid, logits_or_draft, from_logits=from_logits).energy

    def compute_verifier_loss(
        self,
        grid: torch.Tensor,
        y_true: torch.Tensor,
        *,
        online_drafts: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Linear zero-anchor + Lock L6 4-type 2-hop iso-entropy margin hinge (`mu = 0.0`, disjoint `phi`)."""
        y_clean = (y_true.detach() > 0.5).float()
        pos_out = self.forward(grid, y_clean, from_logits=False)
        pos_loss = pos_out.energy.mean()

        gen = generate_pdalce_negatives(grid, y_clean, online_drafts=online_drafts, rng=rng)
        neg_list: list[torch.Tensor] = gen["negatives"]

        neg_hinges: list[torch.Tensor] = []
        neg_energies_mean: list[float] = []
        for y_neg in neg_list:
            neg_out = self.forward(grid, y_neg, from_logits=False)
            diff_mask = ((y_neg - y_clean).abs().sum(dim=(1, 2)) > 0.5).to(dtype=pos_out.energy.dtype)
            hinge = F.relu(self.margin - neg_out.energy) * diff_mask
            neg_hinges.append(hinge.mean())
            neg_energies_mean.append(float(neg_out.energy.detach().mean().item()))

        neg_loss = torch.stack(neg_hinges).mean()
        total_loss = pos_loss + neg_loss
        return total_loss, {
            "pdalce_total": float(total_loss.detach().item()),
            "pdalce_pos_energy": float(pos_loss.detach().item()),
            "pdalce_neg_hinge": float(neg_loss.detach().item()),
            "pdalce_neg_energy_mean": float(sum(neg_energies_mean) / max(1, len(neg_energies_mean))),
        }


class SCBPCv2Verifier(nn.Module):
    """Strictly Open-Loop `SC-BPC v2` `F.unfold` `3×3 -> 5×5` Tile Verifier (`mu = 0.0`, exact DPI invariance).

    Invariants:
      - ZERO closed-loop feedback, ZERO recurrent state, strictly disjoint parameters `psi`.
      - Grid-size-agnostic `F.unfold(kernel_size=5, stride=3)` tiling:
          * `9×9 -> G = 9` tiles,
          * `15×15 -> G = 25` tiles,
          * `21×21 -> G = 49` tiles,
          * any `(H, W)` (auto-pads remainder with learned `<PAD>` token `V` when not divisible by 3).
      - Non-recurrent 3-layer `Local3x3BilinearBlock` giving exact 3-layer Chebyshev light-cone covering
        all 25 cells of every `5×5` crop (`225/225` in-crop sensitivity, `0.0` out-of-crop leakage) and
        exact `0.0` translation equivariance.
    """

    verifier_name: str = "sc_bpc_v2"
    mu: float = 0.0

    def __init__(self, cfg: TrackBV4Config | None = None) -> None:
        super().__init__()
        self.cfg = TrackBV4Config() if cfg is None else cfg
        self.vocab_size = int(self.cfg.vocab_size)
        self.num_classes = 2
        self.d_model = int(self.cfg.scbpc_d_model)
        self.d_ff = int(self.cfg.scbpc_d_ff)
        self.n_layers = int(self.cfg.scbpc_n_layers)
        self.tau = float(self.cfg.scbpc_tau)
        self.logit_clamp = float(self.cfg.scbpc_logit_clamp)
        self.crops_per_maze = int(self.cfg.scbpc_crops_per_maze)
        self.collar_corrupt_rate = float(self.cfg.scbpc_collar_corrupt_rate)

        # Vocabulary size + 1 for learned outer-border `<PAD>` token at index `vocab_size`
        self.emb = nn.Embedding(self.vocab_size + 1, self.d_model)
        self.wcand = nn.Linear(self.num_classes + 1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [Local3x3BilinearBlock(self.d_model, self.d_ff) for _ in range(self.n_layers)]
        )
        self.head = nn.Linear(self.d_model, self.num_classes, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear, nn.Conv2d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_crops(
        self,
        grid: torch.Tensor,
        p_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
        """Extract all non-overlapping `3×3 -> 5×5` tile crops via vectorized `F.unfold(5, stride=3)`.

        Returns:
            `(x_crops [B*G, 5, 5], p_crops [B*G, 5, 5, C], gh_tiles, gw_tiles, orig_h, orig_w)`
        """
        bsz, orig_h, orig_w, c_cls = p_bar.shape
        pad_h = (3 - (orig_h % 3)) % 3
        pad_w = (3 - (orig_w % 3)) % 3

        x_eff = grid.long()
        p_eff = p_bar
        if pad_h > 0 or pad_w > 0:
            x_eff = F.pad(x_eff, (0, pad_w, 0, pad_h), mode="constant", value=self.vocab_size)
            p_eff = F.pad(p_eff.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="constant", value=0.0).permute(0, 2, 3, 1)

        h_eff = orig_h + pad_h
        w_eff = orig_w + pad_w
        gh_tiles = h_eff // 3
        gw_tiles = w_eff // 3
        n_tiles = gh_tiles * gw_tiles

        # 1-cell border collar padding (learned <PAD> token V for x, 0 for p)
        x_pad = F.pad(x_eff, (1, 1, 1, 1), mode="constant", value=self.vocab_size).float().unsqueeze(1)
        p_pad = F.pad(p_eff.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)

        x_unf = (
            F.unfold(x_pad, kernel_size=5, stride=3)
            .transpose(1, 2)
            .reshape(bsz * n_tiles, 5, 5)
            .long()
        )
        p_unf = (
            F.unfold(p_pad, kernel_size=5, stride=3)
            .transpose(1, 2)
            .reshape(bsz * n_tiles, c_cls, 5, 5)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        return x_unf, p_unf, gh_tiles, gw_tiles, orig_h, orig_w

    def forward_crops(self, x_crop: torch.Tensor, p_crop: torch.Tensor) -> torch.Tensor:
        """Score masked `5×5` crops (interior `3×3` zeroed + indicator channel) -> clamped logits `[BG, 5, 5, C]`."""
        bg = x_crop.shape[0]
        w_dtype = self.wcand.weight.dtype
        p_in = p_crop.to(dtype=w_dtype)

        mask = torch.zeros((1, 5, 5, 1), device=p_crop.device, dtype=w_dtype)
        mask[:, 1:4, 1:4, :] = 1.0
        masked_p = (1.0 - mask) * p_in
        cand_feat = torch.cat([masked_p, mask.expand(bg, -1, -1, -1)], dim=-1)

        u0 = self.emb(x_crop.long()) + self.wcand(cand_feat)
        u = u0 * torch.rsqrt(u0.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        for blk in self.layers:
            u = blk(u)

        dev_type = _autocast_device_type(x_crop.device)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            logits = self.head(u.to(dtype=self.head.weight.dtype)).float()
            return logits.clamp(-self.logit_clamp, self.logit_clamp)

    def forward(
        self,
        grid: torch.Tensor,
        logits_or_draft: torch.Tensor,
        *,
        from_logits: bool = True,
    ) -> VerifierOutput:
        """Compute strictly open-loop tile NLL certificate `R_SC = mean(v) + E_max(v; tau=0.25)`."""
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        bsz = grid.shape[0]
        p_bar = binarize_draft_onehot(logits_or_draft, from_logits=from_logits, num_classes=self.num_classes)
        p_bar = p_bar.to(device=grid.device)

        x_crop, p_crop, gh_tiles, gw_tiles, orig_h, orig_w = self.extract_crops(grid, p_bar)
        q_logits = self.forward_crops(x_crop, p_crop)

        dev_type = _autocast_device_type(grid.device)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            log_q = F.log_softmax(q_logits.float(), dim=-1)
            nll_int = -(p_crop[:, 1:4, 1:4, :].float() * log_q[:, 1:4, 1:4, :]).sum(dim=-1)  # [B*G, 3, 3]
            nll_grid = (
                nll_int.view(bsz, gh_tiles, gw_tiles, 3, 3)
                .permute(0, 1, 3, 2, 4)
                .reshape(bsz, gh_tiles * 3, gw_tiles * 3)[:, :orig_h, :orig_w]
                .contiguous()
            )
            v_flat = nll_grid.reshape(bsz, orig_h * orig_w)
            energy = v_flat.mean(dim=-1) + overflow_free_emax(v_flat, tau=self.tau)
        return VerifierOutput(energy=energy, phi=nll_grid)

    def certificate(self, grid: torch.Tensor, logits_or_draft: torch.Tensor, *, from_logits: bool = True) -> torch.Tensor:
        return self.forward(grid, logits_or_draft, from_logits=from_logits).energy

    def compute_verifier_loss(
        self,
        grid: torch.Tensor,
        y_true: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Port-stratified random-offset `3×3 -> 5×5` pure CE training (50% clean interior + 50% collar-denoising)."""
        bsz, gh, gw = grid.shape
        device = grid.device
        y_idx = (y_true.detach() > 0.5).long()
        y_oh = F.one_hot(y_idx, num_classes=self.num_classes).to(dtype=torch.float32)

        # Extract ALL sliding 5×5 crops across all (gh-2)*(gw-2) interior 3×3 tile positions
        x_pad = F.pad(grid.long(), (1, 1, 1, 1), mode="constant", value=self.vocab_size).float().unsqueeze(1)
        p_pad = F.pad(y_oh.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)
        y_pad = F.pad(y_idx.float().unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)

        x_all = F.unfold(x_pad, kernel_size=5, stride=1)  # [B, 25, L_pos]
        p_all = F.unfold(p_pad, kernel_size=5, stride=1)  # [B, 2*25, L_pos]
        y_all = F.unfold(y_pad, kernel_size=5, stride=1)  # [B, 25, L_pos]
        l_pos = x_all.shape[-1]

        x_all = x_all.transpose(1, 2).reshape(bsz, l_pos, 5, 5).long()
        p_all = p_all.transpose(1, 2).reshape(bsz, l_pos, self.num_classes, 5, 5).permute(0, 1, 3, 4, 2).contiguous()
        y_all = y_all.transpose(1, 2).reshape(bsz, l_pos, 5, 5).long()

        # Collar mask (16 border cells of 5×5 crop) for port-stratified multi-crossing sampling (d_partial >= 3)
        collar_mask = torch.ones((5, 5), device=device, dtype=torch.bool)
        collar_mask[1:4, 1:4] = False
        d_collar = (y_all * collar_mask.view(1, 1, 5, 5)).sum(dim=(2, 3))  # [B, L_pos]

        k_crops = min(self.crops_per_maze, l_pos)
        k_half = k_crops // 2
        sel_indices: list[torch.Tensor] = []
        for b in range(bsz):
            # 50% uniform across all positions
            u_idx = torch.randint(0, l_pos, (k_crops - k_half,), generator=rng, device="cpu").to(device=device)
            # 50% stratified on high-activity collar positions (d_collar >= 3 -> fallback >= 1 -> uniform)
            hi_pos = torch.nonzero(d_collar[b] >= 3, as_tuple=False).squeeze(-1)
            if hi_pos.numel() == 0:
                hi_pos = torch.nonzero(d_collar[b] >= 1, as_tuple=False).squeeze(-1)
            if hi_pos.numel() > 0 and k_half > 0:
                pick = torch.randint(0, int(hi_pos.numel()), (k_half,), generator=rng, device="cpu").to(device=device)
                s_idx = hi_pos[pick]
            else:
                s_idx = torch.randint(0, l_pos, (k_half,), generator=rng, device="cpu").to(device=device)
            sel_indices.append(torch.cat([u_idx, s_idx], dim=0))

        sel_idx = torch.stack(sel_indices, dim=0)  # [B, k_crops]
        batch_arange = torch.arange(bsz, device=device).unsqueeze(1).expand_as(sel_idx)
        x_sel = x_all[batch_arange, sel_idx].reshape(bsz * k_crops, 5, 5)
        p_sel = p_all[batch_arange, sel_idx].reshape(bsz * k_crops, 5, 5, self.num_classes)
        y_sel = y_all[batch_arange, sel_idx].reshape(bsz * k_crops, 5, 5)

        total_crops = bsz * k_crops
        n_clean = max(1, total_crops // 2)

        # Clean-collar half: strictly interior 3×3 CE
        q_clean = self.forward_crops(x_sel[:n_clean], p_sel[:n_clean])
        loss_clean = F.cross_entropy(
            q_clean[:, 1:4, 1:4, :].reshape(-1, self.num_classes),
            y_sel[:n_clean, 1:4, 1:4].reshape(-1),
        )

        # Sparse-collar-denoising half: flip border collar bits at `collar_corrupt_rate`, supervise full 5×5 in-cone CE
        if total_crops > n_clean:
            p_noisy = p_sel[n_clean:].clone()
            n_den = p_noisy.shape[0]
            rand_u = torch.rand((n_den, 5, 5), generator=rng, device="cpu").to(device=device)
            flip_mask = (rand_u < self.collar_corrupt_rate) & collar_mask.unsqueeze(0)
            p_noisy = torch.where(flip_mask.unsqueeze(-1), 1.0 - p_noisy, p_noisy)
            q_den = self.forward_crops(x_sel[n_clean:], p_noisy)
            loss_denoise = F.cross_entropy(
                q_den.reshape(-1, self.num_classes),
                y_sel[n_clean:].reshape(-1),
            )
            total_loss = 0.5 * (loss_clean + loss_denoise)
        else:
            loss_denoise = torch.zeros((), device=device, dtype=loss_clean.dtype)
            total_loss = loss_clean

        return total_loss, {
            "scbpc_total": float(total_loss.detach().item()),
            "scbpc_clean_ce": float(loss_clean.detach().item()),
            "scbpc_denoise_ce": float(loss_denoise.detach().item()),
        }


# ---------------------------------------------------------------------------
# Factories & Parity Auditor
# ---------------------------------------------------------------------------


def build_v4_solver(
    model_name: str,
    cfg: TrackBV4Config | None = None,
    **overrides: Any,
) -> BaseV4MazeSolver:
    """Factory constructing any Track B v4 grid-size-agnostic solver."""
    if cfg is None:
        cfg = TrackBV4Config(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = TrackBV4Config(**base)

    if model_name == "ms_pdhg_v2":
        return MSPDHGv2MazeModel(cfg)
    if model_name == "dual_semiring_recall_loop":
        return AgnosticDualSemiringRecallLoop(cfg)
    if model_name == "softmax_recall_loop":
        return AgnosticSoftmaxRecallLoop(cfg)
    if model_name == "static_iso_param":
        return AgnosticStaticIsoParam(cfg)
    if model_name == "static_iso_flops":
        return AgnosticStaticIsoFlops(cfg)
    if model_name == "static_iso_flops_global":
        return AgnosticStaticIsoFlopsGlobal(cfg)
    raise ValueError(f"Unknown Track B v4 solver {model_name!r}; choose from {TRACK_B_V4_SOLVERS}")


def build_v4_verifier(
    verifier_name: str,
    cfg: TrackBV4Config | None = None,
    **overrides: Any,
) -> PDALCEv2Verifier | SCBPCv2Verifier:
    """Factory constructing either strictly open-loop Track B v4 verifier."""
    if cfg is None:
        cfg = TrackBV4Config(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = TrackBV4Config(**base)

    if verifier_name == "pd_alce_v2":
        return PDALCEv2Verifier(cfg)
    if verifier_name == "sc_bpc_v2":
        return SCBPCv2Verifier(cfg)
    raise ValueError(f"Unknown Track B v4 verifier {verifier_name!r}; choose from {TRACK_B_V4_VERIFIERS}")


def audit_v4_parity(
    cfg: TrackBV4Config | None = None,
    *,
    eval_grid_sizes: tuple[int, ...] = (15, 21),
    eval_depths: tuple[int, ...] = (16, 32, 48, 64),
) -> dict[str, Any]:
    """Audit parameter parity (`< 5%` across iso-param solvers), Iso-State, and FLOPs across grid sizes."""
    cfg = TrackBV4Config() if cfg is None else cfg
    solvers = {name: build_v4_solver(name, cfg) for name in TRACK_B_V4_SOLVERS}
    ref_non_emb = solvers["dual_semiring_recall_loop"].count_params(exclude_embeddings=True)
    ref_total = solvers["dual_semiring_recall_loop"].count_params(exclude_embeddings=False)

    summary: dict[str, Any] = {}
    for name, m in solvers.items():
        p = m.param_summary()
        summary[name] = {
            "is_recurrent": m.is_recurrent,
            "is_iso_param_arm": name in TRACK_B_V4_ISO_PARAM_SOLVERS,
            "params": p,
            "total_param_ratio_vs_recall": round(p["total"] / float(ref_total), 4),
            "non_emb_param_ratio_vs_recall": round(p["non_emb"] / float(ref_non_emb), 4),
            "state_floats_by_grid": {str(g): m.state_floats(g, g) for g in eval_grid_sizes},
            "flops_by_grid_and_depth": {
                str(g): {str(r): m.estimate_forward_flops(r, grid_h=g, grid_w=g) for r in eval_depths}
                for g in eval_grid_sizes
            },
        }

    for vname in TRACK_B_V4_VERIFIERS:
        v = build_v4_verifier(vname, cfg)
        summary[vname] = {
            "params": {"total": v.count_params()},
            "mu": v.mu,
            "state_floats": 0,
        }
    return summary


__all__ = [
    "V4ForwardOutput",
    "V3ForwardOutput",
    "VerifierOutput",
    "TRACK_B_V4_ISO_PARAM_SOLVERS",
    "TRACK_B_V4_SOLVERS",
    "TRACK_B_V4_VERIFIERS",
    "MSPD_BACKWARD_MODES",
    "TrackBV4Config",
    "materialize_hogb",
    "HOGBMatrix",
    "sigma_sharp_fp32",
    "sigma_sharp_deriv",
    "sigma_box",
    "local_3x3_schur_normalize",
    "t_gmres_solve",
    "project_conflict_free_r1_grads",
    "overflow_free_emax",
    "binarize_draft_onehot",
    "split_v4_weight_decay_params",
    "BaseV4MazeSolver",
    "MSPDHGv2MazeModel",
    "AgnosticLocal3x3SemiringAttention",
    "AgnosticLocal3x3Block",
    "AgnosticDualSemiringRecallLoop",
    "AgnosticSoftmaxRecallLoop",
    "AgnosticStaticIsoParam",
    "AgnosticStaticIsoFlops",
    "AgnosticStaticIsoFlopsGlobal",
    "Local3x3BilinearBlock",
    "generate_pdalce_negatives",
    "PDALCEv2Verifier",
    "SCBPCv2Verifier",
    "build_v4_solver",
    "build_v4_verifier",
    "audit_v4_parity",
]
