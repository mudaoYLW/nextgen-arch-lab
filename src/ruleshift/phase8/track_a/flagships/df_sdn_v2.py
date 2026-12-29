"""Phase 8 Flagship #1: `DF-SDN v2+` (+ Optional Modular `OAB-MetaMem v2` Toggle).

Pure, readable, vectorized PyTorch implementation strictly locking all Phase 8
mathematical invariants from `docs/28_phase8_pure_math_blueprint.md`,
`docs/phase8_math_research/dir2_continual_memory.md`, and
`scripts/phase8/math_verify/verify_dir2_math.py`:

  1. **Dormant-Frozen Multi-World Switching Gated DeltaNet (`DF-SDN v2+`)**:
     - Partitions `n_heads` fast matrices into `G` groups x `R` regimes (`G * R = n_heads`;
       Track A `n_heads=4 => G=1, R=4`) with 1-to-1 grouped readout (zero `O(H^2)` blowup).
     - Information-Time Sticky HMM (`M_t = I_R` bit-exact distractor invariance; Token-0
       unseen-context switch `Lambda_0 > 2 * tau_pi = 1.50`; `entmax-1.5` bit-exact zero
       write weight & `0.0` dormant drift on inactive regimes; parallel `ceil(log2 C)`
       max-shifted log-semiring prefix scan).
     - Training-only `1e-2` leaky-STE deadzoned salience gate (bit-identical forward in
       train/eval/streaming; exact `0.0` on distractors at eval).
  2. **Lock L2 — Even-Parity Nonlinear Delta-Probe `C_{t,g,m}` (NO literal SiLU)**:
     - Frozen semi-orthogonal `P_tag` buffer with strictly even-parity cosine hash:
         `u_tilde = F.normalize(torch.cos(3.0 * math.sqrt(d) * P_tag(k.detach())), p=2, dim=-1, eps=1e-6)`
       guaranteeing `E[u_tilde(k) k^T] === 0` (`>= +2.8 sigma` separation at `d=16, N_m=8, d_p=4`),
       unconditional Frobenius bound `||C_{t,g,m}||_F <= (1 - a_max^2)^{-1/2} = 10.0125`,
       and unconstrained value norms (obsolete unit-norm on `v_t` dropped).
  3. **Lock L3 — Exact Lindley `.clamp(min=0.0)` CUSUM + `CE-1b` `k_conf` Guard**:
     - Vectorized Page's CUSUM with mandatory `.clamp(min=0.0)` (`F_t = max(0, F_{t-1} + delta_F_t)`).
     - Detached active-regime conflicting-key trace `k_conf` (`G * d = 16` floats at Track A)
       supplying distinct-key confirmation `d_dist` so repeating conflicts on 1 cursed key
       cannot flush intact keys.
     - Edge-triggered flush envelope `dE = E_env[t] - E_env[t-1]` anchored at `E_prev` for
       bit-exact `0.0` dormant drift, zero post-flush self-amnesia, and chunk-end `F` reset.
  4. **Lock L4 — Optional Modular `OAB-MetaMem v2` Plug-In (`use_oab_metamem=True`)**:
     - Canonical endomorphism space (`q_t = v_t = z_t`, `k_t = z_{t-1}`) + transition-boundary
       gate `(1 - sg(s_t))(1 - sg(s_{t-1})) g_tr` suppressing `ctx` hub pollution.
     - Exact `O(d)`-equivariant degree-<=2 WY-Krylov basis evaluated ONCE per chunk via `tril(0)`
       and shifted by 1 token via `Phi_last` (`6 * G * d = 96` floats, `2x` FLOP cut).
     - Detached-`Phi_bar_pre` oblivious-expert (`w_base`-only) Huber-weighted pooled RLS,
       trace-capped cross-world prior `(H_meta, b_meta)` (never flushed), unrolled 25-op FP32
       `5x5` Cholesky solve, and chunk-batched exp-concave BMA (`kappa_eb <= 1 / (2*C*(B+1)^2)`).
  5. **Zero Auxiliary Loss**: `aux_probe_loss()` returns a zero scalar tensor with `requires_grad=False`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Pure Mathematical Primitives (Locks L2, L3, L4 — FP32 Safe, Zero Loops)
# ---------------------------------------------------------------------------

def _inv_sigmoid(y: float) -> float:
    yc = min(1.0 - 1e-6, max(1e-6, float(y)))
    return math.log(yc / (1.0 - yc))


def entmax15(logits: torch.Tensor, tau_pi: float = 0.75, dim: int = -1) -> torch.Tensor:
    """Exact closed-form `entmax-1.5(logits / tau_pi)` with NaN-free autograd.

    Guarantees exact `0.0` whenever `max_j logits_j - logits_m >= 2 * tau_pi`
    (i.e. `>= 1.50` nats at `tau_pi = 0.75`). Max-shifted and lower-clamped
    at `-1e3` before squaring to prevent FP32 variance cancellation.
    """
    shifted = (logits - logits.amax(dim=dim, keepdim=True)).clamp(min=-1e3)
    z = shifted / (2.0 * float(tau_pi))
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    R = z.shape[dim]
    ks = torch.arange(1, R + 1, dtype=z.dtype, device=z.device)
    view_shape = [1] * z.ndim
    view_shape[dim] = R
    ks_v = ks.view(*view_shape)

    cs1 = torch.cumsum(z_sorted, dim=dim)
    cs2 = torch.cumsum(z_sorted * z_sorted, dim=dim)
    m1 = cs1 / ks_v
    m2 = cs2 / ks_v
    var = (m2 - m1 * m1).clamp(min=0.0)
    disc_raw = (1.0 / ks_v) - var
    disc = disc_raw.clamp(min=0.0)
    # NaN-safe sqrt backward: zero derivative where disc <= 0 (never 0 * inf!).
    sqrt_disc = torch.where(disc > 1e-12, torch.sqrt(disc.clamp(min=1e-12)), torch.zeros_like(disc))
    tau_k = m1 - sqrt_disc

    valid = (z_sorted > tau_k) & (disc_raw >= -1e-12)
    support_size = valid.to(torch.long).sum(dim=dim, keepdim=True).clamp(min=1) - 1
    tau_star = torch.gather(tau_k, dim, support_size)
    return F.relu(z - tau_star).pow(2)


def even_parity_probe_tag(k_sg: torch.Tensor, P_tag: torch.Tensor) -> torch.Tensor:
    """Lock L2 strictly even-parity nonlinear probe tag `u_tilde(-k) === +u_tilde(k)`.

    Args:
        k_sg: Detached unit keys `[B, G, C, d]` (or `[..., d]`).
        P_tag: Frozen semi-orthogonal projection `[G, d_p, d]` (or `[d_p, d]`).
    Returns:
        Unit-norm even-parity tag `u_tilde` of shape `[B, G, C, d_p]` (or `[..., d_p]`).
    """
    d = k_sg.shape[-1]
    scale = 3.0 * math.sqrt(float(d))
    if P_tag.ndim == 3:
        proj = torch.einsum("bgcd,gpd->bgcp", k_sg.detach(), P_tag.to(dtype=k_sg.dtype, device=k_sg.device))
    else:
        proj = torch.matmul(k_sg.detach(), P_tag.to(dtype=k_sg.dtype, device=k_sg.device).transpose(-1, -2))
    return F.normalize(torch.cos(scale * proj), p=2, dim=-1, eps=1e-6)


def lindley_cusum_chunk(delta_F: torch.Tensor, F_prev: torch.Tensor) -> torch.Tensor:
    """Lock L3 exact vectorized Lindley Page's CUSUM with mandatory `.clamp(min=0.0)`.

    Exact algebraic equivalence to sequential `F_t = max(0, F_{t-1} + delta_F_t)`
    in 2 vectorized prefix ops (zero Python loops).

    Args:
        delta_F: `[B, C, R]` per-token increments.
        F_prev: `[B, R]` chunk-start CUSUM state (`>= 0`).
    Returns:
        F_seq: `[B, C, R]` exact per-token CUSUM trajectory (`>= 0`).
    """
    P = torch.cumsum(delta_F, dim=1)
    P_prev = torch.cat([torch.zeros_like(P[:, :1, :]), P[:, :-1, :]], dim=1)
    cmin = torch.cummin(P_prev, dim=1).values
    return torch.maximum(F_prev.unsqueeze(1) + P, P - cmin).clamp(min=0.0)


def linear_affine_scan(a: torch.Tensor, c: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
    """Exact `O(log C)` parallel associative scan for `b_t = a_t * b_{t-1} + c_t` along `dim=1`.

    Supports both 2D `[B, C]` and 3D `[B, C, R]` inputs with 100% out-of-place ops
    (zero autograd version-counter mutation, zero per-token Python loops).
    """
    C = a.shape[1]
    aa = a
    cc = c
    step = 1
    while step < C:
        aa_next = aa[:, step:] * aa[:, :-step]
        cc_next = aa[:, step:] * cc[:, :-step] + cc[:, step:]
        aa = torch.cat([aa[:, :step], aa_next], dim=1)
        cc = torch.cat([cc[:, :step], cc_next], dim=1)
        step *= 2
    return aa * b0.unsqueeze(1) + cc


def cusum_3tuple_monoid_scan(
    delta: torch.Tensor, s0: torch.Tensor, s_max: float = 6.0
) -> torch.Tensor:
    """Exact `O(log C)` 3-tuple monoid scan for `S_t = clip_{[0, s_max]}(S_{t-1} + delta_t)` along `dim=1`.

    Supports both 2D `[B, C]` and 3D `[B, C, R]` inputs with strictly out-of-place ops.
    """
    C = delta.shape[1]
    d = delta
    lo = torch.zeros_like(d)
    hi = torch.full_like(d, float(s_max))
    step = 1
    while step < C:
        d_next = d[:, :-step] + d[:, step:]
        lo_next = (lo[:, :-step] + d[:, step:]).clamp(lo[:, step:], hi[:, step:])
        hi_next = (hi[:, :-step] + d[:, step:]).clamp(lo[:, step:], hi[:, step:])
        d = torch.cat([d[:, :step], d_next], dim=1)
        lo = torch.cat([lo[:, :step], lo_next], dim=1)
        hi = torch.cat([hi[:, :step], hi_next], dim=1)
        step *= 2
    return (s0.unsqueeze(1) + d).clamp(lo, hi)


def rb_cusum_chunk(
    delta_raw: torch.Tensor,              # [B, C] or [B, C, R]
    salience: torch.Tensor,               # [B, C] or [B, C, 1/R] in [0, 1]
    s_prev: torch.Tensor,                 # [B] or [B, R]
    b_pos_prev: torch.Tensor,             # [B] or [B, R] in [0, 1]
    b_neg_prev: torch.Tensor,             # [B] or [B, R] in [0, 1]
    *,
    active_mask: torch.Tensor | None = None,  # optional [B, C, R] in {0, 1} freezing dormant regimes
    delta_plus: float = 1.00,
    tau_plus: float = 0.50,
    delta_minus: float = 0.35,
    tau_minus: float = 0.50,
    gamma_inh: float = 4.0,
    w_swa: float = 72.0,
    s_max: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Theorem 2 exact `O(log C)` chunk-parallel Asymmetric Refractory-Budget CUSUM (`RB-CUSUM`).

    Decouples the per-burst positive ceiling (`delta_plus=1.00 < h_rb=1.25`, invariant to
    demo length `m in [1, inf)` and chunking `C >= 1`) from saturation rate (`tau_plus=0.50`),
    with conflict-inhibited negative cap (`delta_minus=0.35, gamma_inh=4.0`) eliminating
    1D-ARC multi-chunk Exam 4 false flushes and Exam 1 background-pixel amnesia.

    Returns:
        `(s_seq, b_pos_seq, b_neg_seq)` matching `delta_raw.shape`.
    """
    dtype = delta_raw.dtype
    sal = salience
    if delta_raw.ndim == 3 and sal.ndim == 2:
        sal = sal.unsqueeze(-1)

    d_pos = delta_raw.clamp(min=0.0)
    d_neg = (-delta_raw).clamp(min=0.0)

    r_base = 1.0 - math.exp(-1.0 / (8.0 * float(w_swa)))
    r_ref = (sal + (1.0 - sal) * (d_pos.detach() <= 1e-8).to(dtype) * r_base).clamp(0.0, 1.0)
    if active_mask is not None:
        r_ref = r_ref * active_mask

    decay_p = torch.exp((-d_pos / float(tau_plus)).clamp(min=-30.0, max=0.0))
    a_p = (1.0 - r_ref) * decay_p
    c_p = r_ref * decay_p
    bp_post = linear_affine_scan(a_p, c_p, b_pos_prev)
    bp_prev = torch.cat([b_pos_prev.unsqueeze(1), bp_post[:, :-1]], dim=1)
    bp_pre = (1.0 - r_ref) * bp_prev + r_ref

    inh = torch.exp((-float(gamma_inh) * d_pos).clamp(min=-30.0, max=0.0))
    decay_m = inh * torch.exp((-d_neg / float(tau_minus)).clamp(min=-30.0, max=0.0))
    a_m = (1.0 - r_ref) * decay_m
    c_m = r_ref * decay_m
    bm_post = linear_affine_scan(a_m, c_m, b_neg_prev)
    bm_prev = torch.cat([b_neg_prev.unsqueeze(1), bm_post[:, :-1]], dim=1)
    bm_pre = (1.0 - r_ref) * bm_prev + r_ref
    bm_inh = bm_pre * inh

    inc_pos = bp_pre * float(delta_plus) * (-torch.expm1((-d_pos / float(tau_plus)).clamp(min=-30.0, max=0.0)))
    inc_neg = bm_inh * float(delta_minus) * (-torch.expm1((-d_neg / float(tau_minus)).clamp(min=-30.0, max=0.0)))
    s_seq = cusum_3tuple_monoid_scan(inc_pos - inc_neg, s_prev, s_max=s_max)
    return s_seq, bp_post, bm_post


def log_semiring_prefix_scan(log_M: torch.Tensor, ell_prev: torch.Tensor) -> torch.Tensor:
    """Exact `ceil(log2 C)` max-shifted parallel log-semiring prefix scan over `[B, C, R, R]`.

    Computes `ell_t = normalize(log_M_t (x) ... (x) log_M_0 (x) ell_prev)` for all `t in 0..C-1`
    with zero per-token Python loops and bit-exact identity preservation on `M_t = I_R`.

    Args:
        log_M: `[B, C, R_dst, R_src]` log transition-emission matrices.
        ell_prev: `[B, R]` chunk-start normalized log-posterior.
    Returns:
        ell_seq: `[B, C, R]` normalized log-posteriors (`logsumexp(ell_seq, dim=-1) == 0`).
    """
    C = log_M.shape[1]
    P = log_M
    stride = 1
    while stride < C:
        P_prev = P[:, :-stride]
        P_curr = P[:, stride:]
        # (P_curr (x) P_prev)[..., i, j] = logsumexp_r (P_curr[..., i, r] + P_prev[..., r, j])
        P_comb = torch.logsumexp(P_curr.unsqueeze(-1) + P_prev.unsqueeze(-3), dim=-2)
        # Max-shift each [R, R] block to keep log entries well-conditioned across arbitrary C
        P_comb = P_comb - P_comb.amax(dim=(-2, -1), keepdim=True).clamp(min=-1e8)
        P = torch.cat([P[:, :stride], P_comb], dim=1)
        stride *= 2

    ell_raw = torch.logsumexp(P + ell_prev[:, None, None, :], dim=-1)  # [B, C, R]
    return ell_raw - torch.logsumexp(ell_raw, dim=-1, keepdim=True)


def wy_chunk_augmented(
    S_aug_prev: torch.Tensor,  # [..., d_out, d]
    K_c: torch.Tensor,         # [..., C, d] (broadcastable across leading dims)
    V_aug_c: torch.Tensor,     # [..., C, d_out] (broadcastable across leading dims)
    log_alpha: torch.Tensor,   # [..., C] (<= 0)
    beta: torch.Tensor,        # [..., C] (in [0, 1])
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact augmented rectangular WY chunk recurrence on `[S; C_probe]` in FP32.

    Solves the exact recurrence:
        S_t = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    simultaneously for both the `d x d` fast matrix `S` and `d_p x d` probe `C_probe`
    in a single unit lower-triangular solve.
    """
    C = K_c.shape[-2]
    dtype, device = S_aug_prev.dtype, S_aug_prev.device
    L = torch.cumsum(log_alpha, dim=-1)  # [..., C]
    idx = torch.arange(C, device=device)
    tril0 = (idx[:, None] >= idx[None, :]).to(dtype)
    tril_s = (idx[:, None] > idx[None, :]).to(dtype)
    eye = torch.eye(C, dtype=dtype, device=device)

    L_diff = (L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
    Gamma = torch.exp(L_diff) * tril0
    KK = torch.matmul(K_c, K_c.transpose(-1, -2))
    A = (beta.unsqueeze(-1) * (KK * Gamma)) * tril_s

    exp_L = torch.exp(L.clamp(min=-30.0, max=0.0))
    rhs = beta.unsqueeze(-1) * (
        V_aug_c - exp_L.unsqueeze(-1) * torch.matmul(K_c, S_aug_prev.transpose(-1, -2))
    )
    Delta = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)

    e_end = torch.exp((L[..., -1:] - L).clamp(min=-30.0, max=0.0))
    e_tot = torch.exp(L[..., -1].clamp(min=-30.0, max=0.0))
    K_exp = K_c.expand(*Delta.shape[:-1], K_c.shape[-1])
    S_aug_next = e_tot[..., None, None] * S_aug_prev + torch.matmul(
        (e_end.unsqueeze(-1) * Delta).transpose(-1, -2), K_exp
    )
    return S_aug_next, Delta, L, Gamma


def krylov_from_wy(
    M_prev: torch.Tensor,   # [..., d, d]
    K_c: torch.Tensor,      # [..., C, d] (broadcastable)
    Delta_c: torch.Tensor,  # [..., C, d]
    Q_c: torch.Tensor,      # [..., C, d] (broadcastable)
    L: torch.Tensor,        # [..., C]
    Gamma: torch.Tensor,    # [..., C, C]
    *,
    strict_prior: bool = False,
) -> torch.Tensor:
    """Degree-<=2 `O(d)`-equivariant Weyl/Procesi *-algebra WY-Krylov basis `u_{1..6}`.

    Returns `u` of shape `[..., C, d, 6]` corresponding to
    `{M q, M^T q, M^2 q, (M^T)^2 q, M M^T q, M^T M q}`.
    In `OAB-MetaMem v2` (Lock L4), called ONCE per chunk with `strict_prior=False` (`tril(0)`)
    and shifted right by 1 token via `Phi_last` for a `2x` FLOP cut.
    """
    C = K_c.shape[-2]
    dtype, device = M_prev.dtype, M_prev.device
    if not strict_prior:
        e_g = torch.exp(L.clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        G_mask = Gamma
    else:
        L_prev = torch.cat([torch.zeros_like(L[..., :1]), L[..., :-1]], dim=-1)
        e_g = torch.exp(L_prev.clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        idx = torch.arange(C, device=device)
        tril_s = (idx[:, None] > idx[None, :]).to(dtype)
        G_mask = torch.exp((L_prev.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-30.0, max=0.0)) * tril_s

    K_exp = K_c.expand(*Delta_c.shape)
    Q_exp = Q_c.expand(*Delta_c.shape)
    M_prev_T = M_prev.transpose(-1, -2)
    K_T = K_exp.transpose(-1, -2)
    D_T = Delta_c.transpose(-1, -2)

    def _f_fwd(X: torch.Tensor) -> torch.Tensor:
        return e_g * torch.matmul(X, M_prev_T) + torch.matmul(torch.matmul(X, K_T) * G_mask, Delta_c)

    def _f_adj(X: torch.Tensor) -> torch.Tensor:
        return e_g * torch.matmul(X, M_prev) + torch.matmul(torch.matmul(X, D_T) * G_mask, K_exp)

    u1 = _f_fwd(Q_exp)
    u2 = _f_adj(Q_exp)
    u3 = _f_fwd(u1)
    u4 = _f_adj(u2)
    u5 = _f_fwd(u2)
    u6 = _f_adj(u1)
    return torch.stack([u1, u2, u3, u4, u5, u6], dim=-1)


def _radial_and_residual(
    u: torch.Tensor, *, tau: float = 2.0, lam_dir: float = 0.25
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Radial soft-clip (`tau=2.0`) and direct-hit residualization for `OAB-MetaMem v2`."""
    norms2 = (u * u).sum(dim=-2, keepdim=True)  # [..., 1, 6]
    phi = u / torch.sqrt(1.0 + norms2 / (float(tau) * float(tau)))
    u1_n2 = (u[..., 0] * u[..., 0]).sum(dim=-1)
    alpha_dir = u1_n2 / (u1_n2 + float(lam_dir))
    phi1 = phi[..., 0]
    Phi_bar = (1.0 - alpha_dir).unsqueeze(-1).unsqueeze(-1) * phi[..., 1:]
    return phi1, Phi_bar, alpha_dir


def _clip_pred(
    phi1: torch.Tensor, Phi_bar: torch.Tensor, w: torch.Tensor, B_clip: float = 1.5
) -> torch.Tensor:
    """Clipped prediction `clip_B(phi1 + Phi_bar @ w)` with NaN-free norm backward at 0."""
    v = phi1 + torch.sum(Phi_bar * w.unsqueeze(-2), dim=-1)
    nrm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
    denom = torch.maximum(torch.ones_like(nrm), nrm / float(B_clip))
    return v / denom


def unrolled_cholesky_solve_5x5(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact unrolled 25-op FP32/FP64 `5x5` SPD Cholesky + forward/back substitution.

    Zero Python loops, zero cuSOLVER/torch.linalg calls, fully `torch.compile` and
    autograd compatible. Expects `A: [..., 5, 5]` SPD and `b: [..., 5]`.
    """
    a00 = A[..., 0, 0]
    a10, a11 = A[..., 1, 0], A[..., 1, 1]
    a20, a21, a22 = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    a30, a31, a32, a33 = A[..., 3, 0], A[..., 3, 1], A[..., 3, 2], A[..., 3, 3]
    a40, a41, a42, a43, a44 = A[..., 4, 0], A[..., 4, 1], A[..., 4, 2], A[..., 4, 3], A[..., 4, 4]

    l00 = torch.sqrt(a00.clamp(min=1e-6))
    l10 = a10 / l00
    l20 = a20 / l00
    l30 = a30 / l00
    l40 = a40 / l00

    l11 = torch.sqrt((a11 - l10 * l10).clamp(min=1e-6))
    l21 = (a21 - l20 * l10) / l11
    l31 = (a31 - l30 * l10) / l11
    l41 = (a41 - l40 * l10) / l11

    l22 = torch.sqrt((a22 - l20 * l20 - l21 * l21).clamp(min=1e-6))
    l32 = (a32 - l30 * l20 - l31 * l21) / l22
    l42 = (a42 - l40 * l20 - l41 * l21) / l22

    l33 = torch.sqrt((a33 - l30 * l30 - l31 * l31 - l32 * l32).clamp(min=1e-6))
    l43 = (a43 - l40 * l30 - l41 * l31 - l42 * l32) / l33

    l44 = torch.sqrt((a44 - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43).clamp(min=1e-6))

    # Forward substitution L y = b
    y0 = b[..., 0] / l00
    y1 = (b[..., 1] - l10 * y0) / l11
    y2 = (b[..., 2] - l20 * y0 - l21 * y1) / l22
    y3 = (b[..., 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    y4 = (b[..., 4] - l40 * y0 - l41 * y1 - l42 * y2 - l43 * y3) / l44

    # Back substitution L^T x = y
    x4 = y4 / l44
    x3 = (y3 - l43 * x4) / l33
    x2 = (y2 - l32 * x3 - l42 * x4) / l22
    x1 = (y1 - l21 * x2 - l31 * x3 - l41 * x4) / l11
    x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4) / l00
    return torch.stack([x0, x1, x2, x3, x4], dim=-1)


# ---------------------------------------------------------------------------
# Streaming State Dataclass, Deep Cloner & Exact Live Float Counter
# ---------------------------------------------------------------------------

@dataclass
class DFSDNv2State:
    """Exact O(1) FP32 streaming state for `DFSDNv2Layer` (+ optional `OAB-MetaMem v2`).

    Track A (`d_model=64, n_heads=4 => G=1, R=4, d=16, d_p=4, d_ctx=16`) exact float count:
      - Base `DF-SDN v2+`: `1024 (S) + 256 (C_probe) + 80 (HMM) + 16 (k_conf) = 1,376` floats.
      - With `OAB-MetaMem v2`: `1,376 + 62 (RLS/BMA) + 17 (z_last/s_last) + 4 (pi_read_prev) + 96 (Phi_last) = 1,555` floats.
    """

    # Core DF-SDN v2+ state (all FP32)
    S: torch.Tensor            # [B, G, R, d, d]
    C_probe: torch.Tensor      # [B, G, R, d_p, d]
    ell: torch.Tensor          # [B, R]
    mu_bar: torch.Tensor       # [B, R, d_ctx]
    occ: torch.Tensor          # [B, R]
    age: torch.Tensor          # [B, R]
    F_cusum: torch.Tensor      # [B, R]
    k_conf: torch.Tensor       # [B, G, d]

    # Optional OAB-MetaMem v2 plug-in state (all None when use_oab_metamem=False)
    H_meta: torch.Tensor | None = None        # [B, G, 5, 5]
    b_meta: torch.Tensor | None = None        # [B, G, 5]
    H_loc: torch.Tensor | None = None         # [B, G, 5, 5]
    b_loc: torch.Tensor | None = None         # [B, G, 5]
    L_base: torch.Tensor | None = None        # [B, G]
    L_meta: torch.Tensor | None = None        # [B, G]
    z_last: torch.Tensor | None = None        # [B, G, d]
    s_last: torch.Tensor | None = None        # [B, 1]
    pi_read_prev: torch.Tensor | None = None  # [B, R]
    Phi_last: torch.Tensor | None = None      # [B, G, d, 6]

    # Optional Theorem 2 RB-CUSUM refractory budgets (None when use_rb_cusum=False; +2*R floats when True)
    rb_b_pos: torch.Tensor | None = None      # [B, R]
    rb_b_neg: torch.Tensor | None = None      # [B, R]
    step_count: int = 0


def clone_df_sdn_state(state: Any) -> Any:
    """Deep-clone a `DFSDNv2State` (or container thereof) without mutating the original."""
    if state is None or isinstance(state, (int, float, bool, str)):
        return state
    if isinstance(state, torch.Tensor):
        return state.clone()
    if isinstance(state, DFSDNv2State):
        return DFSDNv2State(
            S=state.S.clone(),
            C_probe=state.C_probe.clone(),
            ell=state.ell.clone(),
            mu_bar=state.mu_bar.clone(),
            occ=state.occ.clone(),
            age=state.age.clone(),
            F_cusum=state.F_cusum.clone(),
            k_conf=state.k_conf.clone(),
            H_meta=None if state.H_meta is None else state.H_meta.clone(),
            b_meta=None if state.b_meta is None else state.b_meta.clone(),
            H_loc=None if state.H_loc is None else state.H_loc.clone(),
            b_loc=None if state.b_loc is None else state.b_loc.clone(),
            L_base=None if state.L_base is None else state.L_base.clone(),
            L_meta=None if state.L_meta is None else state.L_meta.clone(),
            z_last=None if state.z_last is None else state.z_last.clone(),
            s_last=None if state.s_last is None else state.s_last.clone(),
            pi_read_prev=None if state.pi_read_prev is None else state.pi_read_prev.clone(),
            Phi_last=None if state.Phi_last is None else state.Phi_last.clone(),
            rb_b_pos=None if state.rb_b_pos is None else state.rb_b_pos.clone(),
            rb_b_neg=None if state.rb_b_neg is None else state.rb_b_neg.clone(),
            step_count=int(state.step_count),
        )
    if isinstance(state, tuple):
        return tuple(clone_df_sdn_state(x) for x in state)
    if isinstance(state, list):
        return [clone_df_sdn_state(x) for x in state]
    if isinstance(state, dict):
        return {k: clone_df_sdn_state(v) for k, v in state.items()}
    raise TypeError(f"Unsupported state object for clone_df_sdn_state: {type(state)!r}")


def count_df_sdn_live_state_floats(state: Any) -> int:
    """Count exact total floating-point elements currently stored in a live `DFSDNv2State`."""
    if state is None or isinstance(state, (int, float, bool, str)):
        return 0
    if isinstance(state, torch.Tensor):
        return int(state.numel()) if state.is_floating_point() else 0
    if isinstance(state, DFSDNv2State):
        tensors = (
            state.S,
            state.C_probe,
            state.ell,
            state.mu_bar,
            state.occ,
            state.age,
            state.F_cusum,
            state.k_conf,
            state.H_meta,
            state.b_meta,
            state.H_loc,
            state.b_loc,
            state.L_base,
            state.L_meta,
            state.z_last,
            state.s_last,
            state.pi_read_prev,
            state.Phi_last,
            state.rb_b_pos,
            state.rb_b_neg,
        )
        return sum(int(t.numel()) for t in tensors if t is not None and t.is_floating_point())
    if isinstance(state, (tuple, list)):
        return sum(count_df_sdn_live_state_floats(x) for x in state)
    if isinstance(state, dict):
        return sum(count_df_sdn_live_state_floats(v) for v in state.values())
    raise TypeError(f"Unsupported state object for count_df_sdn_live_state_floats: {type(state)!r}")


# ---------------------------------------------------------------------------
# Flagship #1: DFSDNv2Layer (`DF-SDN v2+` + Modular `OAB-MetaMem v2` Toggle)
# ---------------------------------------------------------------------------

class DFSDNv2Layer(nn.Module):
    """Drop-in Track A Mixer implementing Flagship #1 (`DF-SDN v2+` + optional `OAB-MetaMem v2`).

    Matches Track A mixer API (`forward`, `init_state`, `forward_streaming_chunk`,
    `state_floats`, `aux_probe_loss`, `set_capacity_scale`) with zero auxiliary losses,
    exact chunked-vs-streaming parity (`< 1e-4` FP32), BF16-autocast-safe FP32 critical
    state updates, iso-state compliance (`<= 1,600` at `d=64`, `<= 5,248` at `d=128`), and
    matched parameter counts (`~17K` at `d=64`, `~68K` at `d=128`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 32,
        iso_state: bool = False,
        use_oab_metamem: bool = False,
        use_rb_cusum: bool = False,
        window_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.iso_state = bool(iso_state)
        self.use_oab_metamem = bool(use_oab_metamem)
        self.use_rb_cusum = bool(use_rb_cusum)
        self._capacity_scale: float = 1.0

        # Partition H fast matrices into G groups x R regimes (Track A H=4 -> G=1, R=4).
        req_regimes = kwargs.get("n_regimes", None)
        if req_regimes is not None:
            R = int(req_regimes)
            if self.n_heads % R != 0:
                raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_regimes ({R})")
        elif self.n_heads >= 4 and self.n_heads % 4 == 0:
            R = 4
        elif self.n_heads >= 2 and self.n_heads % 2 == 0:
            R = 2
        else:
            R = self.n_heads
        self.n_regimes = R
        self.n_groups = self.n_heads // self.n_regimes
        self.d_grp = self.n_groups * self.head_dim

        # Dimensional scaling locks (dir3_identifiable_benchmark_design.md §8 Table 8.1):
        #   d_h<=16 (Stage A1): d_p=4, d_ctx=16 -> 1,376 base / 1,384 +RB / 1,555 +OAB (<= 1,600)
        #   d_h=32  (Stage A2): d_p=6, d_ctx=24 -> 5,008 base / 5,016 +RB (0.956x GDN <= 5,248;
        #                       OAB+iso_state falls back to d_p=4 => 5,043 / 5,051 <= 5,248)
        #   d_h>=64 (130M+):    d_p=8, d_ctx=32 -> 55,640 +RB at H=12 (0.992x GDN <= 56,064)
        if self.head_dim <= 16:
            self.d_p = 4
            self.d_ctx = min(16, self.head_dim)
            default_w_swa = 12.0
        elif self.head_dim < 64:
            self.d_p = 4 if (self.use_oab_metamem and self.iso_state) else 6
            self.d_ctx = 24
            default_w_swa = 72.0
        else:
            self.d_p = 8
            self.d_ctx = 32
            default_w_swa = 128.0
        self.rb_w_swa: float = float(default_w_swa if window_size is None else window_size)

        # Locked mathematical constants (DIR2 §§1-4 & Theorem 2 RB-CUSUM)
        self.tau_s: float = 0.25
        self.n0: float = 0.25
        self.eta_n: float = 2.0
        self.tau_age: float = 4.0
        self.eps_pred: float = 0.20
        self.kappa_0: float = 2.08
        self.sigma_z: float = 0.35
        self.eps_c: float = 0.01
        self.tau_nov: float = 0.45
        self.h_wake_max: float = 0.96
        self.tau_w: float = 0.12
        self.gamma_w: float = 6.0
        self.kappa_c: float = 10.0
        self.h_max_ctx: float = 0.25
        self.tau_b: float = 0.35
        self.gamma_b: float = 6.0
        self.h_max_pred: float = 0.05
        self.gamma_s: float = 3.0
        self.tau_pi: float = 0.75
        self.tau_fam: float = 0.50
        self.gamma_alpha: float = 6.0
        self.lam_fam0: float = 0.25
        self.a_max: float = 0.995
        self.gamma_fl: float = 6.0
        self.F_max: float = 6.0
        self.rb_delta_plus: float = 1.00
        self.rb_tau_plus: float = 0.50
        self.rb_delta_minus: float = 0.35
        self.rb_tau_minus: float = 0.50
        self.rb_gamma_inh: float = 4.0
        self.oab_tau: float = 2.0
        self.oab_lam_dir: float = 0.25
        self.oab_H_max: float = 10.0
        self.oab_B_clip: float = 1.5
        self.oab_c_H: float = 1.0

        # Lock L2: Frozen semi-orthogonal P_tag buffer [G, d_p, d] (P_tag @ P_tag^T = I_{d_p})
        p_blocks: list[torch.Tensor] = []
        for g in range(self.n_groups):
            gen = torch.Generator()
            gen.manual_seed(1337 + 97 * g + self.head_dim)
            mat = torch.randn(self.head_dim, self.head_dim, generator=gen, dtype=torch.float32)
            Q_orth = torch.linalg.qr(mat).Q
            p_blocks.append(Q_orth[: self.d_p].contiguous())
        self.register_buffer("P_tag", torch.stack(p_blocks, dim=0), persistent=True)

        # Entity projections (separate Q/K/V in base DF-SDN v2+; canonical endomorphism W_z in OAB)
        if self.use_oab_metamem:
            self.z_proj: nn.Linear | None = nn.Linear(self.d_model, self.d_grp, bias=False)
            self.q_proj: nn.Linear | None = None
            self.k_proj: nn.Linear | None = None
            self.v_proj: nn.Linear | None = None
            self.tr_proj: nn.Linear | None = nn.Linear(self.d_model, self.n_groups, bias=True)
            nn.init.zeros_(self.tr_proj.bias)
        else:
            self.z_proj = None
            self.q_proj = nn.Linear(self.d_model, self.d_grp, bias=False)
            self.k_proj = nn.Linear(self.d_model, self.d_grp, bias=False)
            self.v_proj = nn.Linear(self.d_model, self.d_grp, bias=False)
            self.tr_proj = None

        # Context direction & scalar/per-group gates (all 1D/vector weights -> wd == 0.0 at G=1)
        self.ctx_proj = nn.Linear(self.d_model, self.d_ctx, bias=False)
        self.salience_proj = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.salience_proj.bias)  # b_s^init = 0.0 (DIR2 §1.1)
        self.obs_proj = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.obs_proj.bias)
        self.alpha_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 3.0)  # sigmoid(3.0) * 0.995 ~= 0.948
        self.beta_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        nn.init.constant_(self.beta_proj.bias, 0.5)   # sigmoid(0.5) ~= 0.622

        # Bounded 1D HMM / CUSUM / Huber-IRLS parameters (ALL shape=(1,) -> wd == 0.0!)
        #   kappa_pen in [6.0, 16.0], init 10.0
        #   h_flip    in [1.8,  3.6], init  2.60 (standard) OR [1.15, 1.80], init 1.25 (RB-CUSUM)
        #   eta_fl    in [2.0, 10.0], init  6.0
        #   c_huber   in [0.4,  1.6], init  0.8
        self.kappa_pen_logit = nn.Parameter(torch.tensor([_inv_sigmoid((10.0 - 6.0) / 10.0)]))
        if self.use_rb_cusum:
            self.h_flip_logit = nn.Parameter(torch.tensor([_inv_sigmoid((1.25 - 1.15) / 0.65)]))
        else:
            self.h_flip_logit = nn.Parameter(torch.tensor([_inv_sigmoid((2.60 - 1.8) / 1.8)]))
        self.eta_fl_logit = nn.Parameter(torch.tensor([_inv_sigmoid((6.0 - 2.0) / 8.0)]))
        self.c_huber_logit = nn.Parameter(torch.tensor([_inv_sigmoid((0.8 - 0.4) / 1.2)]))

        # Optional Lock L4 OAB-MetaMem v2 1D hyperparameters (ALL 1D -> wd == 0.0!)
        if self.use_oab_metamem:
            # lam0 in [0.25, 4.0] (init 1.0), rho_prior in [0.25, 1.0] (init 0.5),
            # gamma_meta in [0.95, 0.999] (init 0.98), kappa_eb <= 1 / (2 * C * (B + 1)^2),
            # b_eb = softplus(oab_b_eb_raw) >= 0 (breaks i.i.d. meta-collapse trap!).
            self.oab_lam0_logit: nn.Parameter | None = nn.Parameter(
                torch.tensor([_inv_sigmoid((1.0 - 0.25) / 3.75)])
            )
            self.oab_rho_prior_logit: nn.Parameter | None = nn.Parameter(
                torch.tensor([_inv_sigmoid((0.5 - 0.25) / 0.75)])
            )
            self.oab_gamma_meta_logit: nn.Parameter | None = nn.Parameter(
                torch.tensor([_inv_sigmoid((0.98 - 0.95) / 0.049)])
            )
            self.oab_omega0: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.05, 0.02, 0.02, 0.01, 0.01], dtype=torch.float32)
            )
            self.oab_kappa_logit: nn.Parameter | None = nn.Parameter(torch.tensor([0.0]))
            self.oab_b_eb_raw: nn.Parameter | None = nn.Parameter(torch.tensor([-0.5]))
        else:
            self.oab_lam0_logit = None
            self.oab_rho_prior_logit = None
            self.oab_gamma_meta_logit = None
            self.oab_omega0 = None
            self.oab_kappa_logit = None
            self.oab_b_eb_raw = None

        # Single-hop grouped readout lift + SiLU gate + o_proj matching <5% Track A param parity:
        #   Base (`d_mid = 11*D//8`): ~17.0K params at D=64, ~66.6K at D=128
        #   OAB  (`d_mid = 13*D//8`): ~17.4K params at D=64, ~67.8K at D=128
        self.d_mid = max(
            self.d_model,
            (self.d_model * 13) // 8 if self.use_oab_metamem else (self.d_model * 11) // 8,
        )
        self.y_norm = nn.RMSNorm(self.head_dim)
        self.up_proj = nn.Linear(self.d_grp, self.d_mid, bias=False)
        self.g_proj = nn.Linear(self.d_model, self.d_mid, bias=False)
        self.o_proj = nn.Linear(self.d_mid, self.d_model, bias=False)

        # Non-persistent diagnostics (zero live state overhead)
        self._last_pi_read: torch.Tensor | None = None
        self._last_pi_write: torch.Tensor | None = None
        self._last_F_cusum: torch.Tensor | None = None
        self._last_dE: torch.Tensor | None = None
        self._last_tau_eb: torch.Tensor | None = None

    # -----------------------------------------------------------------------
    # Public Track A Mixer API
    # -----------------------------------------------------------------------

    def set_capacity_scale(self, scale: float) -> None:
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def aux_probe_loss(self) -> torch.Tensor:
        """Strictly zero auxiliary loss scalar tensor with `requires_grad=False`."""
        return torch.zeros((), dtype=torch.float32, device=self.o_proj.weight.device)

    def get_last_diagnostics(self) -> dict[str, torch.Tensor | None]:
        return {
            "pi_read": self._last_pi_read,
            "pi_write": self._last_pi_write,
            "F_cusum": self._last_F_cusum,
            "dE": self._last_dE,
            "tau_eb": self._last_tau_eb,
        }

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        G, R, d, d_p, d_ctx = self.n_groups, self.n_regimes, self.head_dim, self.d_p, self.d_ctx
        total = (
            G * R * d * d        # S
            + G * R * d_p * d    # C_probe
            + R * (d_ctx + 4)    # ell, mu_bar, occ, age, F_cusum
            + G * d              # k_conf (CE-1b active-regime guard)
        )
        if self.use_rb_cusum:
            total += 2 * R       # rb_b_pos, rb_b_neg (+2 floats/regime)
        if self.use_oab_metamem:
            total += (
                G * 62           # H_meta (25), b_meta (5), H_loc (25), b_loc (5), L_base (1), L_meta (1)
                + G * d + 1      # z_last, s_last
                + R              # pi_read_prev
                + G * d * 6      # Phi_last (Lock L4 2x FLOP cut)
            )
        return B * total

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> DFSDNv2State:
        del dtype  # Critical recurrent state is ALWAYS FP32.
        B = int(batch_size)
        G, R, d, d_p, d_ctx = self.n_groups, self.n_regimes, self.head_dim, self.d_p, self.d_ctx

        # Symmetry-broken initial log-posterior on Regime 0:
        # gap = 10.0 >> 2*tau_pi = 1.50 => bit-exact pi_write = [1, 0, ..., 0] while
        # softmax(ell) stays above FP32 underflow (exp(-10) = 4.54e-5).
        ell_init = torch.full((B, R), -10.0, dtype=torch.float32, device=device)
        ell_init[:, 0] = 0.0
        ell_init = ell_init - torch.logsumexp(ell_init, dim=-1, keepdim=True)

        rb_b_pos = torch.ones((B, R), dtype=torch.float32, device=device) if self.use_rb_cusum else None
        rb_b_neg = torch.ones((B, R), dtype=torch.float32, device=device) if self.use_rb_cusum else None

        if self.use_oab_metamem:
            pi_prev = torch.zeros((B, R), dtype=torch.float32, device=device)
            pi_prev[:, 0] = 1.0
            return DFSDNv2State(
                S=torch.zeros((B, G, R, d, d), dtype=torch.float32, device=device),
                C_probe=torch.zeros((B, G, R, d_p, d), dtype=torch.float32, device=device),
                ell=ell_init,
                mu_bar=torch.zeros((B, R, d_ctx), dtype=torch.float32, device=device),
                occ=torch.zeros((B, R), dtype=torch.float32, device=device),
                age=torch.zeros((B, R), dtype=torch.float32, device=device),
                F_cusum=torch.zeros((B, R), dtype=torch.float32, device=device),
                k_conf=torch.zeros((B, G, d), dtype=torch.float32, device=device),
                H_meta=torch.zeros((B, G, 5, 5), dtype=torch.float32, device=device),
                b_meta=torch.zeros((B, G, 5), dtype=torch.float32, device=device),
                H_loc=torch.zeros((B, G, 5, 5), dtype=torch.float32, device=device),
                b_loc=torch.zeros((B, G, 5), dtype=torch.float32, device=device),
                L_base=torch.zeros((B, G), dtype=torch.float32, device=device),
                L_meta=torch.zeros((B, G), dtype=torch.float32, device=device),
                z_last=torch.zeros((B, G, d), dtype=torch.float32, device=device),
                s_last=torch.zeros((B, 1), dtype=torch.float32, device=device),
                pi_read_prev=pi_prev,
                Phi_last=torch.zeros((B, G, d, 6), dtype=torch.float32, device=device),
                rb_b_pos=rb_b_pos,
                rb_b_neg=rb_b_neg,
                step_count=0,
            )

        return DFSDNv2State(
            S=torch.zeros((B, G, R, d, d), dtype=torch.float32, device=device),
            C_probe=torch.zeros((B, G, R, d_p, d), dtype=torch.float32, device=device),
            ell=ell_init,
            mu_bar=torch.zeros((B, R, d_ctx), dtype=torch.float32, device=device),
            occ=torch.zeros((B, R), dtype=torch.float32, device=device),
            age=torch.zeros((B, R), dtype=torch.float32, device=device),
            F_cusum=torch.zeros((B, R), dtype=torch.float32, device=device),
            k_conf=torch.zeros((B, G, d), dtype=torch.float32, device=device),
            rb_b_pos=rb_b_pos,
            rb_b_neg=rb_b_neg,
            step_count=0,
        )

    # -----------------------------------------------------------------------
    # Internal Hyperparameter Unpacking & Tokenwise Projections
    # -----------------------------------------------------------------------

    def _core_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kappa_pen = 6.0 + 10.0 * torch.sigmoid(self.kappa_pen_logit.float())
        if self.use_rb_cusum:
            h_flip = 1.15 + 0.65 * torch.sigmoid(self.h_flip_logit.float())
        else:
            h_flip = 1.8 + 1.8 * torch.sigmoid(self.h_flip_logit.float())
        eta_fl = 2.0 + 8.0 * torch.sigmoid(self.eta_fl_logit.float())
        c_huber = 0.4 + 1.2 * torch.sigmoid(self.c_huber_logit.float())
        return kappa_pen, h_flip, eta_fl, c_huber

    def _oab_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.oab_lam0_logit is not None
        assert self.oab_rho_prior_logit is not None
        assert self.oab_gamma_meta_logit is not None
        assert self.oab_omega0 is not None
        assert self.oab_kappa_logit is not None
        assert self.oab_b_eb_raw is not None
        lam0 = 0.25 + 3.75 * torch.sigmoid(self.oab_lam0_logit.float())
        rho_prior = 0.25 + 0.75 * torch.sigmoid(self.oab_rho_prior_logit.float())
        gamma_meta = 0.95 + 0.049 * torch.sigmoid(self.oab_gamma_meta_logit.float())
        omega0 = self.oab_omega0.float()
        # Exact chunk-batched block-Hessian exp-concave ceiling: 1 / (2 * C * (B + 1)^2)
        kappa_max = 1.0 / (2.0 * float(self.chunk_size) * ((self.oab_B_clip + 1.0) ** 2))
        kappa_eb = kappa_max * torch.sigmoid(self.oab_kappa_logit.float())
        b_eb = F.softplus(self.oab_b_eb_raw.float())
        return lam0, rho_prior, gamma_meta, omega0, kappa_eb, b_eb

    def _project_all(
        self, u: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Compute tokenwise projections once over `[B, L, D]` (BF16 autocast-friendly)."""
        B, L, _ = u.shape
        G, d = self.n_groups, self.head_dim

        if self.use_oab_metamem:
            assert self.z_proj is not None and self.tr_proj is not None
            z_raw = self.z_proj(u).view(B, L, G, d).transpose(1, 2).float()
            q_or_z = F.normalize(z_raw, p=2, dim=-1, eps=1e-5)
            k_all: torch.Tensor | None = None
            v_all: torch.Tensor | None = None
            g_tr_all: torch.Tensor | None = torch.sigmoid(self.tr_proj(u).transpose(1, 2).float())
        else:
            assert self.q_proj is not None and self.k_proj is not None and self.v_proj is not None
            q_raw = self.q_proj(u).view(B, L, G, d).transpose(1, 2).float()
            k_raw = self.k_proj(u).view(B, L, G, d).transpose(1, 2).float()
            v_raw = self.v_proj(u).view(B, L, G, d).transpose(1, 2).float()
            q_or_z = F.normalize(q_raw, p=2, dim=-1, eps=1e-5)
            k_all = F.normalize(k_raw, p=2, dim=-1, eps=1e-5)
            v_all = v_raw  # Lock L2: obsolete unit-norm restriction on v_t dropped!
            g_tr_all = None

        c_all = F.normalize(self.ctx_proj(u).float(), p=2, dim=-1, eps=1e-6)  # [B, L, d_ctx]

        # Repair S3: deadzoned salience gate with training-only 1e-2 leaky STE
        p_s = torch.sigmoid(self.salience_proj(u).squeeze(-1).float())  # [B, L]
        s_hard = F.relu(p_s - self.tau_s) / (1.0 - self.tau_s)
        s_all = s_hard + 1e-2 * (p_s - p_s.detach()) if self.training else s_hard

        g_obs_all = torch.sigmoid(self.obs_proj(u).squeeze(-1).float())  # [B, L]
        a_tilde_all = self.a_max * torch.sigmoid(self.alpha_proj(u).transpose(1, 2).float())  # [B, G, L]
        b_tilde_all = torch.sigmoid(self.beta_proj(u).transpose(1, 2).float())                # [B, G, L]
        g_out_all = F.silu(self.g_proj(u))                                                    # [B, L, d_mid]
        return q_or_z, k_all, v_all, c_all, s_all, g_obs_all, a_tilde_all, b_tilde_all, g_tr_all, g_out_all

    # -----------------------------------------------------------------------
    # Core FP32 Vectorized Chunk Step (Identical in forward & streaming!)
    # -----------------------------------------------------------------------

    def _step_chunk_fp32(
        self,
        q_or_z_c: torch.Tensor,         # [B, G, C, d] fp32
        k_c_in: torch.Tensor | None,    # [B, G, C, d] fp32 (None in OAB)
        v_c_in: torch.Tensor | None,    # [B, G, C, d] fp32 (None in OAB)
        c_c: torch.Tensor,              # [B, C, d_ctx] fp32
        s_c: torch.Tensor,              # [B, C] fp32
        g_obs_c: torch.Tensor,          # [B, C] fp32
        a_tilde_c: torch.Tensor,        # [B, G, C] fp32
        b_tilde_c: torch.Tensor,        # [B, G, C] fp32
        g_tr_c: torch.Tensor | None,    # [B, G, C] fp32 (OAB only)
        state: DFSDNv2State,
    ) -> tuple[torch.Tensor, DFSDNv2State, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, G, C_act, d = q_or_z_c.shape
        R = self.n_regimes
        device = q_or_z_c.device

        kappa_pen, h_flip, eta_fl, c_huber = self._core_hyperparams()

        # 1. Assemble Q/K/V (endomorphic 1-lag K_t = z_{t-1} + transition gate in OAB mode)
        if self.use_oab_metamem:
            assert state.z_last is not None and state.s_last is not None and g_tr_c is not None
            z_c = q_or_z_c
            q_c = z_c
            v_c = z_c
            k_c = torch.cat([state.z_last.unsqueeze(2), z_c[:, :, :-1, :]], dim=2)  # [B, G, C, d]
            s_det = s_c.detach()
            s_prev_seq = torch.cat([state.s_last.detach(), s_det[:, :-1]], dim=1)  # [B, C]
            b_tilde_eff = ((1.0 - s_det) * (1.0 - s_prev_seq)).unsqueeze(1) * g_tr_c * b_tilde_c
        else:
            assert k_c_in is not None and v_c_in is not None
            q_c = q_or_z_c
            k_c = k_c_in
            v_c = v_c_in
            b_tilde_eff = b_tilde_c

        # 2. Lock L2 Even-Parity Probe Tag & Chunk-Start Familiarity / Scale-Invariant Residual
        u_tilde = even_parity_probe_tag(k_c.detach(), self.P_tag)  # [B, G, C, d_p]
        S_prev_sg = state.S.detach()                               # [B, G, R, d, d]
        C_prev_sg = state.C_probe.detach()                         # [B, G, R, d_p, d]

        Ck = torch.einsum("bgrpd,bgcd->bgrcp", C_prev_sg, k_c.detach())        # [B, G, R, C, d_p]
        s_fam = (u_tilde.unsqueeze(2) * Ck).sum(dim=-1).mean(dim=1).transpose(1, 2)  # [B, C, R]
        c_frob2 = (C_prev_sg * C_prev_sg).sum(dim=(-2, -1)).mean(dim=1)        # [B, R]
        alpha_fam = (
            (c_frob2 / (c_frob2 + self.lam_fam0)).unsqueeze(1)
            * torch.sigmoid(self.gamma_alpha * (s_fam - self.tau_fam))
            * g_obs_c.unsqueeze(-1)
        )  # [B, C, R]

        with torch.no_grad():
            v_hat = torch.matmul(k_c.detach().unsqueeze(2), S_prev_sg.transpose(-1, -2))  # [B, G, R, C, d]
            diff = v_c.detach().unsqueeze(2) - v_hat
            diff_n2 = (diff * diff).sum(dim=-1)                                           # [B, G, R, C]
            v_n2 = (v_c.detach() * v_c.detach()).sum(dim=-1).unsqueeze(2)                 # [B, G, 1, C]
            vh_n2 = (v_hat * v_hat).sum(dim=-1)                                           # [B, G, R, C]
            z_tm = torch.sqrt(diff_n2 / (0.5 * (v_n2 + vh_n2) + 1e-4) + 1e-8)
            z_tm = z_tm.mean(dim=1).transpose(1, 2).clamp(max=2.0)                        # [B, C, R]

        # 3. Information-Time Sticky HMM Emissions & Parallel Log-Semiring Prefix Scan
        pred_exp = torch.exp((self.kappa_0 - (z_tm * z_tm) / (2.0 * (self.sigma_z ** 2))).clamp(min=-30.0, max=10.0))
        llr_tm = torch.log((1.0 - self.eps_pred) * pred_exp + self.eps_pred)  # [B, C, R]
        l_pred = alpha_fam * llr_tm                                           # [B, C, R]

        omega = state.occ / (state.occ + self.n0)                              # [B, R]
        mu = state.mu_bar / (state.mu_bar.norm(dim=-1, keepdim=True) + 1e-6)   # [B, R, d_ctx]

        # Stick-breaking vacant + information-time LRU birth prior b [B, R]
        v_vac = (1.0 - 1e-3) * torch.exp((-self.eta_n * state.occ).clamp(min=-30.0, max=0.0))
        one_minus_v = 1.0 - v_vac
        if R > 1:
            prefix = torch.cat([torch.ones_like(one_minus_v[:, :1]), torch.cumprod(one_minus_v[:, :-1], dim=-1)], dim=-1)
        else:
            prefix = torch.ones_like(one_minus_v)
        rem = torch.prod(one_minus_v, dim=-1, keepdim=True)
        b_prior = v_vac * prefix + rem * F.softmax(-self.tau_age * state.age, dim=-1)  # [B, R]

        cos_cm = torch.einsum("bcd,brd->bcr", c_c, mu)  # [B, C, R]
        om_c = omega.unsqueeze(1) * (1.0 - self.eps_c)
        pen_exp = torch.exp((-kappa_pen * F.relu(1.0 - cos_cm - self.tau_nov)).clamp(min=-30.0, max=0.0))
        l_ctx_pen = s_c.unsqueeze(-1) * torch.log((1.0 - om_c + om_c * pen_exp).clamp(min=1e-7))
        l_emit = l_pred + l_ctx_pen  # [B, C, R]

        if R > 1:
            off_diag = ~torch.eye(R, dtype=torch.bool, device=device)  # [R, R]
            off_f = off_diag.to(torch.float32)

            d_ctx_k = s_c.unsqueeze(-1) * omega.unsqueeze(1) * (1.0 - cos_cm)  # [B, C, R]
            om_pos_cos = omega.unsqueeze(1) * F.relu(cos_cm)                    # [B, C, R]
            m_star = (
                om_pos_cos.unsqueeze(2)
                .masked_fill(~off_diag.view(1, 1, R, R), 0.0)
                .max(dim=-1)
                .values
            )  # [B, C, R]

            h_wake = self.h_wake_max * torch.tanh(self.gamma_w * F.relu(d_ctx_k * m_star - self.tau_w))
            h_ctx_b = self.h_max_ctx * torch.tanh(self.gamma_b * F.relu(d_ctx_k - self.tau_b))
            h_pred_r = self.h_max_pred * (1.0 - torch.exp((-self.gamma_s * alpha_fam).clamp(min=-30.0, max=0.0)))

            arch_w = omega.unsqueeze(1) * off_f.unsqueeze(0)  # [B, R_src, R_dst]
            arch_sum = arch_w.sum(dim=-1, keepdim=True)
            has_arch = (arch_sum > 1e-9).to(torch.float32)
            q_arch = (arch_w / arch_sum.clamp(min=1e-9)).unsqueeze(1)          # [B, 1, R, R]
            h_pred_r = h_pred_r * has_arch.squeeze(-1).unsqueeze(1)            # NEVER spawn vacant!

            birth_w = b_prior.unsqueeze(1) * off_f.unsqueeze(0)
            q_birth = (birth_w / (birth_w.sum(dim=-1, keepdim=True) + 1e-12)).unsqueeze(1)  # [B, 1, R, R]

            logits_w = torch.log(omega.unsqueeze(1) + 1e-6) + self.kappa_c * cos_cm  # [B, C, R]
            logits_w_2d = logits_w.unsqueeze(2).expand(B, C_act, R, R).masked_fill(
                ~off_diag.view(1, 1, R, R), -1e9
            )
            q_wake = F.softmax(logits_w_2d, dim=-1)  # [B, C, R, R]

            h_off_nonwake = (h_ctx_b + h_pred_r).clamp(max=1.0)
            h_tot = h_wake + (1.0 - h_wake) * h_off_nonwake  # [B, C, R]
            A_off = (
                h_wake.unsqueeze(-1) * q_wake
                + (1.0 - h_wake).unsqueeze(-1)
                * (h_ctx_b.unsqueeze(-1) * q_birth + h_pred_r.unsqueeze(-1) * q_arch)
            ) * off_f.view(1, 1, R, R)
            A = torch.diag_embed(1.0 - h_tot) + A_off  # [B, C, R_src, R_dst]

            A_T = A.transpose(-1, -2)  # [B, C, R_dst, R_src]
            log_A_T = torch.where(A_T > 0.0, torch.log(A_T.clamp(min=1e-30)), torch.full_like(A_T, -1e9))
            log_M = l_emit.unsqueeze(-1) + log_A_T  # [B, C, R_dst, R_src]
            ell_seq = log_semiring_prefix_scan(log_M, state.ell)  # [B, C, R]
        else:
            ell_seq = torch.zeros((B, C_act, 1), dtype=torch.float32, device=device)

        pi_read = F.softmax(ell_seq, dim=-1)                       # [B, C, R]
        pi_write = entmax15(ell_seq, tau_pi=self.tau_pi, dim=-1)   # [B, C, R]

        # 4. Lock L3: CE-1b Distinct-Key Guard (k_conf) + Clamped Lindley CUSUM + Edge Flush dE
        with torch.no_grad():
            k_det = k_c.detach()  # [B, G, C, d]
            KK_det = torch.matmul(k_det, k_det.transpose(-1, -2))  # [B, G, C, C]
            idx_c = torch.arange(C_act, device=device)
            tril_s_bool = idx_c[:, None] > idx_c[None, :]
            if C_act > 1:
                sim_prev = KK_det.masked_fill(~tril_s_bool.view(1, 1, C_act, C_act), -2.0).max(dim=-1).values.clamp(min=0.0)
            else:
                sim_prev = torch.zeros((B, G, 1), dtype=torch.float32, device=device)
            sim_conf = (k_det * state.k_conf.detach().unsqueeze(-2)).sum(dim=-1)  # [B, G, C]
            d_intra = (1.0 - F.relu((sim_prev - 0.80) / 0.20)).clamp(min=0.0, max=1.0)
            d_cross = (1.0 - F.relu((sim_conf - 0.25) / 0.25)).clamp(min=0.0, max=1.0)
            d_dist = (d_intra * d_cross).mean(dim=1)  # [B, C]

        # Distinct-key guard gates positive conflict evidence (-l_pred > 0); clean confirmations
        # (-l_pred <= 0) always drive F back down cleanly to 0.
        neg_l_pred = -l_pred  # [B, C, R]
        eff_d_dist = torch.where(neg_l_pred > 0.0, d_dist.unsqueeze(-1), torch.ones_like(neg_l_pred))
        delta_F = pi_write * eff_d_dist * neg_l_pred  # [B, C, R]
        active_mask = (pi_write.detach() > 0.0).to(torch.float32)

        if self.use_rb_cusum:
            assert state.rb_b_pos is not None and state.rb_b_neg is not None
            # Smooth unseen-key tail suppression (alpha_fam^2 * (-llr): 0.047^2 -> 0.0022 on unseen
            # keys vs 0.92^2 * 1.60 = 1.36 on written conflicts) + calibrated RB flush sharpness
            # (gamma_fl_rb = 24.0 preserves gamma*(h_rb - Delta_+) = 6.0 -> E <= 0.0025 on 1 burst,
            # E >= 0.999 on 2-shot shift F >= 1.54!).
            delta_F_rb = delta_F * alpha_fam.detach()
            F_seq, rb_bp_seq, rb_bm_seq = rb_cusum_chunk(
                delta_F_rb,
                s_c,
                state.F_cusum,
                state.rb_b_pos,
                state.rb_b_neg,
                active_mask=active_mask,
                delta_plus=self.rb_delta_plus,
                tau_plus=self.rb_tau_plus,
                delta_minus=self.rb_delta_minus,
                tau_minus=self.rb_tau_minus,
                gamma_inh=self.rb_gamma_inh,
                w_swa=self.rb_w_swa,
                s_max=self.F_max,
            )
            rb_b_pos_next: torch.Tensor | None = rb_bp_seq[:, -1, :]
            rb_b_neg_next: torch.Tensor | None = rb_bm_seq[:, -1, :]
            gamma_fl_eff = 24.0
        else:
            F_seq = lindley_cusum_chunk(delta_F, state.F_cusum)  # [B, C, R] (>= 0 exact!)
            rb_b_pos_next = None
            rb_b_neg_next = None
            gamma_fl_eff = self.gamma_fl

        # Edge-triggered flush envelope anchored at E_prev => bit-exact 0.0 dormant drift!
        E_prev = torch.sigmoid(gamma_fl_eff * (state.F_cusum - h_flip)).unsqueeze(1)   # [B, 1, R]
        E_raw = torch.sigmoid(gamma_fl_eff * (F_seq - h_flip))                         # [B, C, R]
        E_cat = torch.cat([E_prev, E_raw], dim=1)                                      # [B, C+1, R]
        E_env_cat = torch.cummax(E_cat, dim=1).values                                  # [B, C+1, R]
        E_env = E_env_cat[:, 1:, :]                                                    # [B, C, R]
        dE = (E_env - E_env_cat[:, :-1, :]) * active_mask                              # [B, C, R]
        E_env_end = E_env[:, -1, :]                                                    # [B, R]

        active_any = pi_write.detach().sum(dim=1) > 0.0  # [B, R]
        F_next = torch.where(
            active_any,
            (1.0 - E_env_end) * F_seq[:, -1, :].clamp(max=self.F_max),
            state.F_cusum,
        )

        # 5. Dormant-Frozen Augmented Rectangular WY Update on [S; C_probe]
        pi_w_grc = pi_write.transpose(1, 2).unsqueeze(1)         # [B, 1, R, C]
        dE_grc = dE.transpose(1, 2).unsqueeze(1)                 # [B, 1, R, C]
        E_env_grc = E_env.transpose(1, 2).unsqueeze(1)           # [B, 1, R, C]
        alpha_grc = alpha_fam.transpose(1, 2).unsqueeze(1)       # [B, 1, R, C]
        z_grc = z_tm.transpose(1, 2).unsqueeze(1)                # [B, 1, R, C]

        log_a_base = torch.log(a_tilde_c.clamp(min=1e-6)).unsqueeze(2)  # [B, G, 1, C]
        log_alpha = pi_w_grc * log_a_base - eta_fl * dE_grc             # [B, G, R, C]

        # Proposition 2.3 Huber-IRLS damping before flush; full-speed post-flush re-learning!
        w_irls = c_huber / torch.sqrt(c_huber * c_huber + z_grc * z_grc)
        alpha_post_flush = alpha_grc * (1.0 - E_env_grc.detach())
        beta = pi_w_grc * ((1.0 - alpha_post_flush) + alpha_post_flush * w_irls) * b_tilde_eff.unsqueeze(2)
        beta = beta.clamp(min=0.0, max=1.0)  # Guarantees Theorem 2A.1(1) ||C||_F <= 10.0125

        S_aug_prev = torch.cat([state.S, state.C_probe], dim=-2)        # [B, G, R, d + d_p, d]
        V_aug_c = torch.cat([v_c, u_tilde], dim=-1).unsqueeze(2)        # [B, G, 1, C, d + d_p]
        S_aug_next, Delta_aug, L_wy, Gamma_wy = wy_chunk_augmented(
            S_aug_prev, k_c.unsqueeze(2), V_aug_c, log_alpha, beta
        )
        S_next = S_aug_next[..., :d, :]
        C_next = S_aug_next[..., d:, :]
        Delta_S = Delta_aug[..., :d]  # [B, G, R, C, d]

        # 6. Readout: Standard Grouped WY (Base) OR Lock L4 OAB-MetaMem v2 Krylov-RLS + BMA
        tau_eb_diag: torch.Tensor | None = None
        if not self.use_oab_metamem:
            Q_exp = q_c.unsqueeze(2)  # [B, G, 1, C, d]
            QK_causal = torch.matmul(Q_exp, k_c.unsqueeze(2).transpose(-1, -2)) * Gamma_wy
            y_wy = (
                torch.exp(L_wy.clamp(min=-30.0, max=0.0)).unsqueeze(-1)
                * torch.matmul(Q_exp, state.S.transpose(-1, -2))
                + torch.matmul(QK_causal, Delta_S)
            )  # [B, G, R, C, d]
            H_meta_next = b_meta_next = H_loc_next = b_loc_next = None
            L_base_next = L_meta_next = z_last_next = s_last_next = pi_read_prev_next = Phi_last_next = None
        else:
            assert (
                state.H_meta is not None
                and state.b_meta is not None
                and state.H_loc is not None
                and state.b_loc is not None
                and state.L_base is not None
                and state.L_meta is not None
                and state.pi_read_prev is not None
                and state.Phi_last is not None
            )
            lam0, rho_prior, gamma_meta, omega0, kappa_eb, b_eb = self._oab_hyperparams()

            # Strictly causal chunk-entry switch reset (uses ONLY token 0 <= t for all t in chunk!)
            pi_0 = pi_read[:, 0, :].detach()  # [B, R]
            cos_sw0 = (state.pi_read_prev * pi_0).sum(dim=-1, keepdim=True) / (
                state.pi_read_prev.norm(dim=-1, keepdim=True) * pi_0.norm(dim=-1, keepdim=True) + 1e-8
            )
            gamma_sw0 = cos_sw0.clamp(0.0, 1.0)  # [B, 1]
            H_loc_eff = gamma_sw0[:, :, None, None] * state.H_loc
            b_loc_eff = gamma_sw0[:, :, None] * state.b_loc
            L_base_eff = gamma_sw0 * state.L_base
            L_meta_eff = gamma_sw0 * state.L_meta

            # Stacked [2*B, G, 5, 5] SPD solve via unrolled 25-op FP32 Cholesky (zero cuSOLVER!)
            I5 = torch.eye(5, dtype=torch.float32, device=device).view(1, 1, 5, 5)
            om0_v = omega0.view(1, 1, 5)
            A_base = H_loc_eff + lam0 * I5
            b_base = b_loc_eff + lam0 * om0_v
            A_meta = H_loc_eff + rho_prior * state.H_meta + lam0 * I5
            b_meta = b_loc_eff + rho_prior * state.b_meta + lam0 * om0_v
            A_both = torch.cat([A_base, A_meta], dim=0)
            b_both = torch.cat([b_base, b_meta], dim=0)
            w_both = unrolled_cholesky_solve_5x5(A_both, b_both)
            w_base, w_meta = w_both.chunk(2, dim=0)  # each [B, G, 5]

            # Chunk-batched block-Hessian exp-concave BMA weight tau_eb in (0, 1)
            bma_logit = (kappa_eb * (L_base_eff - L_meta_eff).detach() + b_eb).clamp(min=-15.0, max=15.0)
            tau_eb = torch.sigmoid(bma_logit)  # [B, G]
            tau_eb_diag = tau_eb

            # Lock L4 2x FLOP cut: ONE tril(0) Krylov pass on Q_c = Z_c, shifted by Phi_last!
            u_rd = krylov_from_wy(
                state.S, k_c.unsqueeze(2), Delta_S, q_c.unsqueeze(2), L_wy, Gamma_wy, strict_prior=False
            )  # [B, G, R, C, d, 6]
            phi1_rd, Phi_bar_rd, _ = _radial_and_residual(u_rd, tau=self.oab_tau, lam_dir=self.oab_lam_dir)

            # Strict prediction-space BMA readout
            v_rd_b = _clip_pred(phi1_rd, Phi_bar_rd, w_base[:, :, None, None, :], self.oab_B_clip)
            v_rd_m = _clip_pred(phi1_rd, Phi_bar_rd, w_meta[:, :, None, None, :], self.oab_B_clip)
            tau_v = tau_eb[:, :, None, None, None]
            y_wy = tau_v * v_rd_m + (1.0 - tau_v) * v_rd_b  # [B, G, R, C, d]

            # Shifted strictly-prior scoring basis via Phi_last (detached inside H, b per DIR2 §4.1)
            Phi_rd_full = torch.cat([phi1_rd.detach().unsqueeze(-1), Phi_bar_rd.detach()], dim=-1)  # [B,G,R,C,d,6]
            Phi_rd_agg = (pi_w_grc.detach()[..., None, None] * Phi_rd_full).sum(dim=2)               # [B,G,C,d,6]
            Phi_pre_agg = torch.cat([state.Phi_last.detach().unsqueeze(2), Phi_rd_agg[:, :, :-1, :, :]], dim=2)
            phi1_pre = Phi_pre_agg[..., 0]    # [B, G, C, d]
            Phi_bar_pre = Phi_pre_agg[..., 1:]  # [B, G, C, d, 5]
            Phi_last_next = Phi_rd_agg[:, :, -1, :, :]  # [B, G, d, 6]

            # Oblivious-expert (w_base-only) Huber-weighted pooled RLS & BMA loss updates
            with torch.no_grad():
                v_det = v_c.detach()
                v_pre_b = _clip_pred(phi1_pre, Phi_bar_pre, w_base.detach()[:, :, None, :], self.oab_B_clip)
                v_pre_m = _clip_pred(phi1_pre, Phi_bar_pre, w_meta.detach()[:, :, None, :], self.oab_B_clip)
                err_b = torch.sqrt(((v_det - v_pre_b) ** 2).sum(dim=-1) + 1e-12)
                w_rob = self.oab_c_H / torch.maximum(torch.full_like(err_b, self.oab_c_H), err_b)
                Phi_n2 = (Phi_bar_pre * Phi_bar_pre).sum(dim=(-2, -1))
                mu_t = (b_tilde_eff.detach() * w_rob * (Phi_n2 / (Phi_n2 + 0.05))).clamp(0.0, 1.0)  # [B, G, C]
                r_t = v_det - phi1_pre  # [B, G, C, d]

                G_hat = torch.einsum("bgc,bgcdi,bgcdj->bgij", mu_t, Phi_bar_pre, Phi_bar_pre)
                G_hat = 0.5 * (G_hat + G_hat.transpose(-1, -2))
                b_hat = torch.einsum("bgc,bgcdi,bgcd->bgi", mu_t, Phi_bar_pre, r_t)
                dL_base = (mu_t * ((v_pre_b - v_det) ** 2).sum(dim=-1)).sum(dim=-1)  # [B, G]
                dL_meta = (mu_t * ((v_pre_m - v_det) ** 2).sum(dim=-1)).sum(dim=-1)  # [B, G]

            # Trace-capped cross-world prior (H_meta, b_meta) — NEVER flushed; retains gamma_meta grad!
            H_m_tilde = gamma_meta * state.H_meta + G_hat
            tr_Hm = H_m_tilde.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            s_cap = (self.oab_H_max / (tr_Hm + 1e-6)).clamp(max=1.0)
            H_meta_next = s_cap * H_m_tilde
            H_meta_next = 0.5 * (H_meta_next + H_meta_next.transpose(-1, -2))
            b_meta_next = s_cap.squeeze(-1) * (gamma_meta * state.b_meta + b_hat)

            # Active-regime local posterior reset on mid-chunk switch OR Repair S2 flush E_{t1-1, m*}!
            pi_bar_c = pi_read.detach().mean(dim=1)  # [B, R]
            m_star_idx = pi_bar_c.argmax(dim=-1, keepdim=True)  # [B, 1]
            p_flush_c = torch.gather(E_env_end.detach(), dim=-1, index=m_star_idx).clamp(0.0, 1.0)  # [B, 1]
            cos_mid = (pi_0 * pi_bar_c).sum(dim=-1, keepdim=True) / (
                pi_0.norm(dim=-1, keepdim=True) * pi_bar_c.norm(dim=-1, keepdim=True) + 1e-8
            )
            gamma_end = (cos_mid * (1.0 - p_flush_c)).clamp(0.0, 1.0)  # [B, 1]

            H_loc_next = gamma_end[:, :, None, None] * (H_loc_eff + G_hat)
            H_loc_next = 0.5 * (H_loc_next + H_loc_next.transpose(-1, -2))
            b_loc_next = gamma_end[:, :, None] * (b_loc_eff + b_hat)
            L_base_next = (gamma_end * (L_base_eff + dL_base)).detach()
            L_meta_next = (gamma_end * (L_meta_eff + dL_meta)).detach()
            z_last_next = q_or_z_c[:, :, -1, :]  # keeps clean boundary continuity
            s_last_next = s_c[:, -1:].detach()
            pi_read_prev_next = pi_bar_c

        # Mix across regimes via pi_read: [B, C, R] x [B, G, R, C, d] -> [B, G, C, d]
        y_grp = torch.einsum("bcr,bgrcd->bgcd", pi_read, y_wy)

        # 7. Information-Time Prototype, Occupancy, Age & Active-Regime k_conf Updates
        w_ctx = pi_write * s_c.unsqueeze(-1)  # [B, C, R]
        delta_occ = w_ctx.sum(dim=1)          # [B, R]
        delta_mu = torch.einsum("bcr,bcd->brd", w_ctx, c_c)  # [B, R, d_ctx]
        occ_next = state.occ + delta_occ
        mu_bar_next = state.mu_bar + delta_mu

        # Gentle overflow cap (strictly inactive for occ <= 1e4; preserves exact direction mu & omega)
        occ_scale = (1e4 / occ_next.clamp(min=1e4)).detach()
        occ_next = occ_next * occ_scale
        mu_bar_next = mu_bar_next * occ_scale.unsqueeze(-1)

        s_sum = s_c.detach().sum(dim=1, keepdim=True)  # [B, 1]
        age_decay = torch.exp(-0.15 * s_sum)
        age_target = (s_c.detach().unsqueeze(-1) * pi_write.detach()).sum(dim=1) / (s_sum + 1e-6)
        age_next = age_decay * state.age + (1.0 - age_decay) * age_target

        # Detached active-regime k_conf update (reset cleanly on regime switch OR flush!)
        with torch.no_grad():
            p_conf_m = torch.sigmoid(4.0 * (-llr_tm.detach()))
            w_act_m = pi_write.detach() * alpha_fam.detach()
            w_conf_t = (w_act_m * p_conf_m).sum(dim=-1)               # [B, C]
            w_ok_t = (w_act_m * (1.0 - p_conf_m)).sum(dim=-1)         # [B, C]
            W_conf = w_conf_t.sum(dim=-1, keepdim=True)               # [B, 1]
            W_ok = w_ok_t.sum(dim=-1, keepdim=True)                   # [B, 1]

            pi_start = F.softmax(state.ell.detach(), dim=-1)          # [B, R]
            pi_end = pi_read[:, -1, :].detach()                       # [B, R]
            p_flush_k = (pi_end * E_env_end.detach()).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            cos_reg = (pi_start * pi_end).sum(dim=-1, keepdim=True) / (
                pi_start.norm(dim=-1, keepdim=True) * pi_end.norm(dim=-1, keepdim=True) + 1e-8
            )
            gamma_reg_k = (cos_reg * (1.0 - p_flush_k)).clamp(0.0, 1.0)  # [B, 1]
            u_bar_k = (w_conf_t[:, None, :, None] * k_c.detach()).sum(dim=2) / (W_conf.unsqueeze(-1) + 1e-4)
            decay_k = torch.exp(-1.5 * W_conf - 0.15 * W_ok).unsqueeze(-1)
            k_conf_next = gamma_reg_k.unsqueeze(-1) * (
                decay_k * state.k_conf.detach()
                + (1.0 - torch.exp(-1.5 * W_conf).unsqueeze(-1)) * u_bar_k
            )

        new_state = DFSDNv2State(
            S=S_next,
            C_probe=C_next,
            ell=ell_seq[:, -1, :],
            mu_bar=mu_bar_next,
            occ=occ_next,
            age=age_next,
            F_cusum=F_next,
            k_conf=k_conf_next,
            H_meta=H_meta_next,
            b_meta=b_meta_next,
            H_loc=H_loc_next,
            b_loc=b_loc_next,
            L_base=L_base_next,
            L_meta=L_meta_next,
            z_last=z_last_next,
            s_last=s_last_next,
            pi_read_prev=pi_read_prev_next,
            Phi_last=Phi_last_next,
            rb_b_pos=rb_b_pos_next,
            rb_b_neg=rb_b_neg_next,
            step_count=state.step_count + C_act,
        )
        return y_grp, new_state, pi_read, pi_write, F_seq, dE, tau_eb_diag

    # -----------------------------------------------------------------------
    # Forward & Streaming Entry Points
    # -----------------------------------------------------------------------

    def _finalize_output(self, y_grp: torch.Tensor, g_out: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm -> W_up -> * SiLU(W_g u) -> o_proj in input dtype."""
        B, G, L, d = y_grp.shape
        y_normed = self.y_norm(y_grp.to(self.y_norm.weight.dtype)).to(g_out.dtype)
        y_flat = y_normed.transpose(1, 2).contiguous().view(B, L, G * d)
        return self.o_proj(self.up_proj(y_flat) * g_out)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Chunk-vectorized causal forward pass `[B, T, D] -> [B, T, D]` (BF16 autocast-safe)."""
        B, T, _ = u.shape
        C = self.chunk_size

        q_or_z, k_all, v_all, c_all, s_all, g_obs_all, a_tilde_all, b_tilde_all, g_tr_all, g_out_all = (
            self._project_all(u)
        )
        state = self.init_state(B, u.device, u.dtype)

        ys: list[torch.Tensor] = []
        pi_r_list: list[torch.Tensor] = []
        pi_w_list: list[torch.Tensor] = []
        F_list: list[torch.Tensor] = []
        dE_list: list[torch.Tensor] = []
        tau_list: list[torch.Tensor] = []

        # Keep critical state recurrence strictly in FP32 even under BF16 autocast!
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            for start in range(0, T, C):
                end = min(T, start + C)
                y_c, state, pi_r, pi_w, F_c, dE_c, tau_c = self._step_chunk_fp32(
                    q_or_z[:, :, start:end, :],
                    None if k_all is None else k_all[:, :, start:end, :],
                    None if v_all is None else v_all[:, :, start:end, :],
                    c_all[:, start:end, :],
                    s_all[:, start:end],
                    g_obs_all[:, start:end],
                    a_tilde_all[:, :, start:end],
                    b_tilde_all[:, :, start:end],
                    None if g_tr_all is None else g_tr_all[:, :, start:end],
                    state,
                )
                ys.append(y_c)
                pi_r_list.append(pi_r.detach())
                pi_w_list.append(pi_w.detach())
                F_list.append(F_c.detach())
                dE_list.append(dE_c.detach())
                if tau_c is not None:
                    tau_list.append(tau_c.detach())

        self._last_pi_read = torch.cat(pi_r_list, dim=1)
        self._last_pi_write = torch.cat(pi_w_list, dim=1)
        self._last_F_cusum = torch.cat(F_list, dim=1)
        self._last_dE = torch.cat(dE_list, dim=1)
        self._last_tau_eb = torch.stack(tau_list, dim=1) if tau_list else None

        y_all = torch.cat(ys, dim=2)  # [B, G, T, d] fp32
        return self._finalize_output(y_all, g_out_all)

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: DFSDNv2State
    ) -> tuple[torch.Tensor, DFSDNv2State]:
        """O(1)-state streaming chunk update `[B, C_act, D] -> (out [B, C_act, D], new_state)`."""
        B, C_act, _ = u_chunk.shape
        q_or_z, k_all, v_all, c_all, s_all, g_obs_all, a_tilde_all, b_tilde_all, g_tr_all, g_out_all = (
            self._project_all(u_chunk)
        )

        # Sub-chunk at self.chunk_size if caller passes a chunk larger than self.chunk_size
        C = self.chunk_size
        cur_state = state
        ys: list[torch.Tensor] = []
        pi_r_list: list[torch.Tensor] = []
        pi_w_list: list[torch.Tensor] = []
        F_list: list[torch.Tensor] = []
        dE_list: list[torch.Tensor] = []
        tau_list: list[torch.Tensor] = []

        with torch.amp.autocast(device_type=u_chunk.device.type, enabled=False):
            for start in range(0, C_act, C):
                end = min(C_act, start + C)
                y_c, cur_state, pi_r, pi_w, F_c, dE_c, tau_c = self._step_chunk_fp32(
                    q_or_z[:, :, start:end, :],
                    None if k_all is None else k_all[:, :, start:end, :],
                    None if v_all is None else v_all[:, :, start:end, :],
                    c_all[:, start:end, :],
                    s_all[:, start:end],
                    g_obs_all[:, start:end],
                    a_tilde_all[:, :, start:end],
                    b_tilde_all[:, :, start:end],
                    None if g_tr_all is None else g_tr_all[:, :, start:end],
                    cur_state,
                )
                ys.append(y_c)
                pi_r_list.append(pi_r.detach())
                pi_w_list.append(pi_w.detach())
                F_list.append(F_c.detach())
                dE_list.append(dE_c.detach())
                if tau_c is not None:
                    tau_list.append(tau_c.detach())

        self._last_pi_read = torch.cat(pi_r_list, dim=1)
        self._last_pi_write = torch.cat(pi_w_list, dim=1)
        self._last_F_cusum = torch.cat(F_list, dim=1)
        self._last_dE = torch.cat(dE_list, dim=1)
        self._last_tau_eb = torch.stack(tau_list, dim=1) if tau_list else None

        y_all = torch.cat(ys, dim=2)
        return self._finalize_output(y_all, g_out_all), cur_state


__all__ = [
    "DFSDNv2State",
    "DFSDNv2Layer",
    "clone_df_sdn_state",
    "count_df_sdn_live_state_floats",
    "entmax15",
    "even_parity_probe_tag",
    "lindley_cusum_chunk",
    "linear_affine_scan",
    "cusum_3tuple_monoid_scan",
    "rb_cusum_chunk",
    "log_semiring_prefix_scan",
    "wy_chunk_augmented",
    "krylov_from_wy",
    "unrolled_cholesky_solve_5x5",
]
