"""Flagship #3: Unified `SBRM-PEBF-CSTE` Super-Rank Episodic Memory Layer.

Unifies:
  1. **IT-SBRM v2** (Information-Time Sticky HMM):
     - Context-invariant entity keys + deadzoned salience gate with training-only `1e-2` STE leak.
     - Bit-exact `M_t = I_R` distractor invariance (`0.0` drift over arbitrary distractor spans `L -> inf`).
     - Decoupled Token-0 world switch (`h_wake`, `h_ctx_birth`, occupied-only `h_pred_rev` — zero prototype cloning).
     - Exact `ceil(log2 C)` max-shifted parallel log-semiring prefix scan + closed-form `entmax-1.5` dormant freeze.
  2. **PEBF-MultiScale v2** (Regime-Filtered Conjugate Fusion + 3-Scale CUSUM + Orthogonal Key Split):
     - Orthogonal `(3/4 d) + (1/4 d)` entity + context key split (`12+4` at `d=16`, `24+8` at `d=32`) driven by the
       Sticky HMM's information-time regime prototypes (zero fixed-EMA `rho^L -> 0` washout).
     - Ridge-free partition-of-unity canonical in-place fusion (Prop 2.1' chunk-boundary parity `< 1e-4`, killing the
       Duplicate-Slot Noise Megaphone) gated strictly by active-regime overlap (`0.0` dormant touch).
     - Dual-scale Lindley-clamped (`.clamp(min=0.0)`, Lock L3) CUSUM: private per-slot `s_u` (`h_loc`) + per-regime
       global `F_m` (`h_glob`) guarded by detached cross-chunk conflicting-key trace `k_conf` (`d_dist`) so `CE-1b`
       cursed exceptions override locally with ZERO global flush, while true global shifts fire a one-shot
       edge-triggered `Delta E` flush with ZERO post-flush amnesia deadlock.
     - Outlier insertion damping: unconfirmed high-conflict outliers are strictly damped (`1 - lam_damp * u_out`),
       never boosted.
  3. **AP-CSTE v2** (Active-Budget Partitioned Capped-Simplex OT + Priority-Sampled Counterfactual Adjoint):
     - **Lock L1**: Unbounded additive slot log-priorities `ell_m` + per-regime frozen OT dual `lam_star_{h, m}` +
       bounded readout precision `nu_eff = nu_max * sigmoid((ell_m - lam_slot) / eps_ot)` preserving exact shift
       invariance `|dL/db_w| < 1e-12` (never capping `ell_m` by `log(nu_cap)`).
     - Active-budget partitioning protects dormant regimes' top `floor(M / R_occ)` slots bit-for-bit while running
       exact 1D Entropic OT Capped-Simplex over the remaining competing pool (`M_comp = M - |P_dorm|`).
     - Strict `O(T * M * D)` reverse Priority-Sampled counterfactual adjoint (zero `O(T^2)` tensors) with
       overflow-free cancelled weights `w_hat`, regime-aware causal overwrite mask `m^ow`, and Priority-Sampling
       uniforms `U_t` drawn strictly outside any gradient checkpointing.
  4. **Zero Auxiliary Loss**: `aux_probe_loss()` returns a zero scalar tensor with `requires_grad=False`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Precision & Scalar Helpers
# ---------------------------------------------------------------------------

def _inv_sigmoid(y: float) -> float:
    yc = min(1.0 - 1e-6, max(1e-6, float(y)))
    return math.log(yc / (1.0 - yc))


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Use FP32 for critical state math under BF16/FP16/FP32, preserving FP64 for exact verification."""
    return torch.float64 if dtype == torch.float64 else torch.float32


# ---------------------------------------------------------------------------
# Pure Mathematical Primitives (Vectorized, Zero-Loop, FP32/FP64-Exact)
# ---------------------------------------------------------------------------

def entmax15(logits: torch.Tensor, tau_pi: float = 0.75, dim: int = -1) -> torch.Tensor:
    """Exact closed-form differentiable `entmax-1.5(logits / tau_pi)`.

    Assigns exact `0.0` weight whenever `max_j logits_j - logits_m >= 2 * tau_pi`,
    guaranteeing bit-exact dormant regime freezing.
    """
    z = (logits - logits.amax(dim=dim, keepdim=True)) / (2.0 * float(tau_pi))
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
    disc = (1.0 / ks_v - var).clamp(min=0.0)
    sqrt_disc = torch.where(disc > 1e-12, torch.sqrt(disc.clamp(min=1e-12)), torch.zeros_like(disc))
    tau_k = m1 - sqrt_disc

    valid = (z_sorted > tau_k) & ((1.0 / ks_v - var) >= -1e-12)
    support_idx = valid.to(torch.long).sum(dim=dim, keepdim=True).clamp(min=1) - 1
    tau_star = torch.gather(tau_k, dim, support_idx)
    return F.relu(z - tau_star).pow(2)


def lindley_cusum_scan(
    delta: torch.Tensor,
    s_init: torch.Tensor,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Exact vectorized Page's CUSUM Lindley recursion with mandatory Lock L3 `.clamp(min=0.0)`.

    Computes `F_t = max(0, F_{t-1} + delta_t)` along `dim` in 2 vectorized ops:
        `F_t = max(0, F_{t0-1} + P_t, P_t - min_{t0 <= s <= t} P_{s-1})`
    where `P_t = sum_{s=t0}^t delta_s` and `P_{t0-1} = 0`.
    """
    P = torch.cumsum(delta, dim=dim)
    zero_shape = list(delta.shape)
    zero_shape[dim] = 1
    zeros = torch.zeros(zero_shape, dtype=delta.dtype, device=delta.device)
    P_prev = torch.cat([zeros, P.narrow(dim, 0, delta.shape[dim] - 1)], dim=dim)
    cmin = torch.cummin(P_prev, dim=dim).values
    return torch.maximum(s_init.unsqueeze(dim) + P, P - cmin).clamp(min=0.0)


def linear_affine_scan(
    a: torch.Tensor,
    c: torch.Tensor,
    b0: torch.Tensor,
    *,
    dim: int = 1,
) -> torch.Tensor:
    """Exact out-of-place `O(log C)` parallel associative scan for `b_t = a_t * b_{t-1} + c_t`."""
    c_len = a.shape[dim]
    aa = a
    cc = c
    step = 1
    while step < c_len:
        a_hi = aa.narrow(dim, step, c_len - step)
        a_lo = aa.narrow(dim, 0, c_len - step)
        c_hi = cc.narrow(dim, step, c_len - step)
        c_lo = cc.narrow(dim, 0, c_len - step)
        aa = torch.cat([aa.narrow(dim, 0, step), a_hi * a_lo], dim=dim)
        cc = torch.cat([cc.narrow(dim, 0, step), a_hi * c_lo + c_hi], dim=dim)
        step *= 2
    return aa * b0.unsqueeze(dim) + cc


def cusum_3tuple_monoid_scan(
    delta: torch.Tensor,
    s0: torch.Tensor,
    s_max: float = 6.0,
    *,
    dim: int = 1,
) -> torch.Tensor:
    """Exact out-of-place `O(log C)` 3-tuple associative scan for `S_t = clip_{[0, s_max]}(S_{t-1} + delta_t)`."""
    c_len = delta.shape[dim]
    d = delta
    lo = torch.zeros_like(d)
    hi = torch.full_like(d, float(s_max))
    step = 1
    while step < c_len:
        d_prev = d.narrow(dim, 0, c_len - step)
        lo_prev = lo.narrow(dim, 0, c_len - step)
        hi_prev = hi.narrow(dim, 0, c_len - step)
        d_cur = d.narrow(dim, step, c_len - step)
        lo_cur = lo.narrow(dim, step, c_len - step)
        hi_cur = hi.narrow(dim, step, c_len - step)
        d = torch.cat([d.narrow(dim, 0, step), d_prev + d_cur], dim=dim)
        lo = torch.cat([lo.narrow(dim, 0, step), (lo_prev + d_cur).clamp(lo_cur, hi_cur)], dim=dim)
        hi = torch.cat([hi.narrow(dim, 0, step), (hi_prev + d_cur).clamp(lo_cur, hi_cur)], dim=dim)
        step *= 2
    return (s0.unsqueeze(dim) + d).clamp(lo, hi)


def rb_cusum_chunk(
    delta_raw: torch.Tensor,     # [..., C, ...] signed raw CUSUM evidence (along dim=1)
    salience: torch.Tensor,      # broadcastable to delta_raw, in [0, 1]
    s_init: torch.Tensor,        # [...] without dim=1
    bp_init: torch.Tensor,       # [...] without dim=1
    bm_init: torch.Tensor,       # [...] without dim=1
    *,
    delta_plus: float = 1.00,
    tau_plus: float = 0.50,
    delta_minus: float = 0.35,
    tau_minus: float = 0.50,
    gamma_inh: float = 4.0,
    w_swa: float = 72.0,
    s_max: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `O(log C)` parallel Theorem 2 Asymmetric Refractory-Budget CUSUM (`RB-CUSUM`) over dim=1.

    Returns `(s_seq, bp_post, bm_post)` of exact shape `delta_raw.shape`.
    """
    dtype = delta_raw.dtype
    d_pos = F.relu(delta_raw)
    d_neg = F.relu(-delta_raw)
    r_base = 1.0 - math.exp(-1.0 / (8.0 * max(1.0, float(w_swa))))
    r_ref = (salience + (1.0 - salience) * (d_pos <= 1e-8).to(dtype) * r_base).clamp(0.0, 1.0)

    arg_p = (-d_pos / float(tau_plus)).clamp(min=-40.0, max=0.0)
    decay_p = torch.exp(arg_p)
    bp_post = linear_affine_scan((1.0 - r_ref) * decay_p, r_ref * decay_p, bp_init, dim=1)
    bp_prev = torch.cat([bp_init.unsqueeze(1), bp_post[:, :-1]], dim=1)
    bp_pre = (1.0 - r_ref) * bp_prev + r_ref

    arg_inh = (-float(gamma_inh) * d_pos).clamp(min=-40.0, max=0.0)
    arg_m = (-d_neg / float(tau_minus)).clamp(min=-40.0, max=0.0)
    decay_m = torch.exp((arg_inh + arg_m).clamp(min=-40.0, max=0.0))
    bm_post = linear_affine_scan((1.0 - r_ref) * decay_m, r_ref * decay_m, bm_init, dim=1)
    bm_prev = torch.cat([bm_init.unsqueeze(1), bm_post[:, :-1]], dim=1)
    bm_pre = (1.0 - r_ref) * bm_prev + r_ref
    bm_inh = bm_pre * torch.exp(arg_inh)

    inc_pos = bp_pre * float(delta_plus) * (-torch.expm1(arg_p))
    inc_neg = bm_inh * float(delta_minus) * (-torch.expm1(arg_m))
    s_seq = cusum_3tuple_monoid_scan(inc_pos - inc_neg, s_init, s_max=float(s_max), dim=1)
    return s_seq, bp_post, bm_post


def _log_semiring_hmm_scan(
    log_M: torch.Tensor,     # [B, C, R, R] (m, k)
    ell_init: torch.Tensor,  # [B, R]
) -> torch.Tensor:
    """Exact `ceil(log2 C)` max-shifted parallel log-semiring prefix scan for Sticky HMM posteriors.

    Returns normalized log-posteriors `ell_seq` of shape `[B, C, R]`.
    """
    B, C, R, _ = log_M.shape
    X = log_M
    # Shift each token matrix to keep entries O(1) before doubling
    X = X - X.amax(dim=(-2, -1), keepdim=True).clamp(min=-1e8)
    step = 1
    while step < C:
        X_prev = X[:, :-step]  # [B, C - step, R, R] (j, k)
        X_cur = X[:, step:]    # [B, C - step, R, R] (m, j)
        # (X_cur (x) X_prev)[m, k] = logsumexp_j (X_cur[m, j] + X_prev[j, k])
        prod = torch.logsumexp(X_cur.unsqueeze(-1) + X_prev.unsqueeze(-3), dim=-2)
        prod = prod - prod.amax(dim=(-2, -1), keepdim=True).clamp(min=-1e8)
        X = torch.cat([X[:, :step], prod], dim=1)
        step *= 2

    ell_seq = torch.logsumexp(X + ell_init[:, None, None, :], dim=-1)  # [B, C, R]
    ell_seq = ell_seq - torch.logsumexp(ell_seq, dim=-1, keepdim=True)
    return ell_seq


def solve_capped_simplex_dual_masked(
    ell: torch.Tensor,        # [B, H, N]
    comp_mask: torch.Tensor,  # [B, H, N] bool
    M_comp: torch.Tensor,     # [B, H] long (>= 1)
    eps_ot: float = 1.0,
    C_ref: float = 8.0,
    n_iter: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized safeguarded Newton-bisection solver for masked 1D Entropic OT Capped-Simplex.

    Solves `sum_{j in comp_mask} sigmoid((ell_j - lam) / eps_ot) = M_comp` for every `(b, h)`
    where `N_comp > M_comp`, and uses the exact shift-invariant mean reference
    `mean_{j in comp_mask}(ell_j) - eps_ot * log(M_comp / C_ref)` when `0 < N_comp <= M_comp`.

    Returns `(lam [B, H], p [B, H, N], pi [B, H, N])` with `sum_j pi_j === 1` whenever `N_comp > 0`.
    """
    dtype = ell.dtype
    comp_f = comp_mask.to(dtype)
    N_comp = comp_f.sum(dim=-1)  # [B, H]
    M_c_f = M_comp.to(dtype).clamp(min=1.0)
    has_any = N_comp > 0.5
    need_ot = N_comp > M_c_f

    # Case 1 (N_comp <= M_comp): exact shift-invariant mean dual
    safe_N = N_comp.clamp(min=1.0)
    mean_ell = (ell * comp_f).sum(dim=-1) / safe_N
    lam_under = mean_ell - float(eps_ot) * torch.log(M_c_f / max(1.0, float(C_ref)))
    lam_under = torch.where(has_any, lam_under, torch.zeros_like(lam_under))

    # Case 2 (N_comp > M_comp): safeguarded FP32/FP64 Newton-bisection
    ell_min = ell.masked_fill(~comp_mask, 1e9).amin(dim=-1)
    ell_max = ell.masked_fill(~comp_mask, -1e9).amax(dim=-1)
    denom_ot = (N_comp - M_c_f).clamp(min=1.0)
    logit_shift = float(eps_ot) * torch.log(M_c_f / denom_ot)
    lo = ell_min - logit_shift - 1e-4
    hi = ell_max - logit_shift + 1e-4
    lam_ot = 0.5 * (lo + hi)

    if bool(need_ot.any()):
        for _ in range(n_iter):
            p_it = comp_f * torch.sigmoid((ell - lam_ot.unsqueeze(-1)) / float(eps_ot))
            f = p_it.sum(dim=-1) - M_c_f
            df = -(p_it * (1.0 - p_it) * comp_f).sum(dim=-1) / float(eps_ot)
            lo = torch.where(f > 0.0, lam_ot, lo)
            hi = torch.where(f < 0.0, lam_ot, hi)
            mid = 0.5 * (lo + hi)
            step = torch.where(df.abs() > 1e-18, lam_ot - f / df.clamp(max=-1e-18), mid)
            inside = (step > lo) & (step < hi)
            lam_ot = torch.where(inside, step, mid)

    lam = torch.where(need_ot, lam_ot, lam_under)
    p = comp_f * torch.sigmoid((ell - lam.unsqueeze(-1)) / float(eps_ot))

    var = comp_f * p * (1.0 - p)
    var_sum = var.sum(dim=-1, keepdim=True)
    pi_ot = torch.where(
        var_sum > 1e-25,
        var / var_sum.clamp(min=1e-30),
        comp_f / safe_N.unsqueeze(-1),
    )
    pi_under = torch.where(has_any.unsqueeze(-1), comp_f / safe_N.unsqueeze(-1), torch.zeros_like(comp_f))
    pi = torch.where(need_ot.unsqueeze(-1), pi_ot, pi_under)
    return lam, p, pi


class _CappedSimplexDualFn(torch.autograd.Function):
    """Differentiable masked 1D Entropic OT dual root `lam*(ell)` via exact implicit differentiation.

    Forward solves `sum_{j in comp} sigmoid((ell_j - lam)/eps_ot) = M_comp` (or mean ref if `N_comp <= M_comp`).
    Backward returns exact `dL/d(ell_j) = pi_j * dL/d(lam)`, guaranteeing `sum_j pi_j === 1` and exact shift invariance.
    """

    @staticmethod
    def forward(
        ctx,
        ell: torch.Tensor,
        comp_mask: torch.Tensor,
        M_comp: torch.Tensor,
        eps_ot: float,
        C_ref: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            lam, p, pi = solve_capped_simplex_dual_masked(
                ell.detach(), comp_mask, M_comp, eps_ot=eps_ot, C_ref=C_ref
            )
        ctx.save_for_backward(pi)
        return lam, p, pi

    @staticmethod
    def backward(ctx, grad_lam: torch.Tensor, _grad_p: torch.Tensor, _grad_pi: torch.Tensor):
        (pi,) = ctx.saved_tensors
        if grad_lam is None:
            return None, None, None, None, None
        return pi * grad_lam.unsqueeze(-1), None, None, None, None


class _CounterfactualAdjointTap(torch.autograd.Function):
    """Exact `O(T * M_q * D)` AP-CSTE v2 Reverse Priority-Sampled Counterfactual Adjoint Bridge.

    - Forward: exact identity on `y_all` (zero change to forward outputs or streaming parity).
    - Backward: passes `grad_y_all` through unchanged AND runs the exact reverse Priority-Sampled
      counterfactual adjoint scan across chunks `c = N_c - 1 -> 0` with:
        1. Unit-normalized overflow-free weights `w_hat` (no NaN/Inf at `rho=1e-25, dc=120`),
        2. Regime-aware causal overwrite mask `m^ow(t, i; c)`,
        3. Regime-weighted query similarity `<pi_read_t, rho_i> * K(q_t, k_i)`,
        4. Exact shift-invariant dual cancellation `g_ell_c = scatter(ev_c) - pi_ot_c * sum(ev_c)`
           preserving `|dL/db_w| < 1e-12` identically!
    """

    @staticmethod
    def forward(
        ctx,
        y_all: torch.Tensor,          # [B, H, T, d]
        ell_stack: torch.Tensor,      # [B, H, N_c, M + C]
        cf_meta: dict[str, Any],
    ) -> torch.Tensor:
        ctx.cf_meta = cf_meta
        return y_all.clone()

    @staticmethod
    def backward(ctx, grad_y_all: torch.Tensor):
        with torch.amp.autocast(device_type=grad_y_all.device.type, enabled=False):
            return _CounterfactualAdjointTap._backward_impl(ctx.cf_meta, grad_y_all)

    @staticmethod
    def _backward_impl(meta: dict[str, Any], grad_y_all: torch.Tensor):
        D_all: torch.Tensor = meta["D_all"]                # [B, H, T, 1]
        y_det: torch.Tensor = meta["y_det"]                # [B, H, T, d]
        q_det: torch.Tensor = meta["q_det"]                # [B, H, T, d]
        c_src: torch.Tensor = meta["c_src"]                # [B, H, T] int32
        k_hit: torch.Tensor = meta["k_hit"]                # [B, H, T, d]
        rho_hit: torch.Tensor = meta["rho_hit"]            # [B, H, T, R]
        pi_read: torch.Tensor = meta["pi_read"]            # [B, T, R]
        U_ps: torch.Tensor = meta["U_ps"]                  # [B, H, T] in [2^-24, 1.0]
        ev_k: torch.Tensor = meta["ev_k"]                  # [B, H, N_c, C, d]
        ev_v: torch.Tensor = meta["ev_v"]                  # [B, H, N_c, C, d]
        ev_rho: torch.Tensor = meta["ev_rho"]              # [B, H, N_c, C, R]
        ev_valid: torch.Tensor = meta["ev_valid"]          # [B, H, N_c, C] bool
        ev_p: torch.Tensor = meta["ev_p"]                  # [B, H, N_c, C]
        ev_idx: torch.Tensor = meta["ev_idx"]              # [B, H, N_c, C] long
        pi_ot: torch.Tensor = meta["pi_ot"]                # [B, H, N_c, M + C]
        beta: torch.Tensor = meta["beta"]                  # [1, H, 1, 1]
        log_gamma_tilde: torch.Tensor = meta["log_gamma_tilde"]  # [1, H, 1]
        tau_ow: float = float(meta["tau_ow"])
        nu_max: float = float(meta["nu_max"])
        eps_ot: float = float(meta["eps_ot"])
        M: int = int(meta["M"])
        C: int = int(meta["C"])
        M_q: int = int(meta["M_q"])

        B, H, T, d = grad_y_all.shape
        N_c = ev_k.shape[2]
        R = rho_hit.shape[-1]
        w_dtype = D_all.dtype
        device = grad_y_all.device

        grad_ell_stack = torch.zeros((B, H, N_c, M + C), dtype=w_dtype, device=device)

        if N_c <= 1 or not bool(ev_valid[:, :, :-1, :].any()):
            return grad_y_all, grad_ell_stack, None

        # Pre-compute unit-normalized overflow-free query adjoints (#43 Patch 2)
        g_y = grad_y_all.to(w_dtype)
        g_v = g_y / D_all.clamp(min=1e-12)                              # [B, H, T, d]
        b_q = -(g_v * y_det).sum(dim=-1)                                # [B, H, T]
        rho0 = torch.linalg.vector_norm(g_v, dim=-1) + b_q.abs()        # [B, H, T]
        active_q = rho0 > 1e-30
        safe_rho = rho0.clamp(min=1e-30)
        g_hat = torch.where(active_q.unsqueeze(-1), g_v / safe_rho.unsqueeze(-1), torch.zeros_like(g_v))
        b_hat = torch.where(active_q, b_q / safe_rho, torch.zeros_like(b_q))
        log_rho0 = torch.where(active_q, torch.log(safe_rho), torch.full_like(safe_rho, -float("inf")))
        pi_read_h = pi_read.unsqueeze(1).expand(B, H, T, R)

        # Reverse Priority-Sampling bank (strictly O(M_q) per (B, H))
        pb_logp = torch.full((B, H, M_q), -float("inf"), dtype=w_dtype, device=device)
        pb_valid = torch.zeros((B, H, M_q), dtype=torch.bool, device=device)
        pb_log_rho = torch.full((B, H, M_q), -float("inf"), dtype=w_dtype, device=device)
        pb_ct = torch.zeros((B, H, M_q), dtype=torch.int32, device=device)
        pb_q = torch.zeros((B, H, M_q, d), dtype=w_dtype, device=device)
        pb_ghat = torch.zeros((B, H, M_q, d), dtype=w_dtype, device=device)
        pb_bhat = torch.zeros((B, H, M_q), dtype=w_dtype, device=device)
        pb_csrc = torch.full((B, H, M_q), -1, dtype=torch.int32, device=device)
        pb_khit = torch.zeros((B, H, M_q, d), dtype=w_dtype, device=device)
        pb_rhohit = torch.zeros((B, H, M_q, R), dtype=w_dtype, device=device)
        pb_piread = torch.zeros((B, H, M_q, R), dtype=w_dtype, device=device)
        pb_log_tau = torch.full((B, H), -float("inf"), dtype=w_dtype, device=device)

        log_g_2d = log_gamma_tilde.squeeze(-1)  # [1, H]

        for c in range(N_c - 1, -1, -1):
            # 1. Evaluate counterfactual adjoints for chunk c's evicted candidates from strictly future queries (c_t > c)
            if c < N_c - 1 and bool(ev_valid[:, :, c, :].any()) and bool(pb_valid.any()):
                delta_c = (pb_ct - (c + 1)).to(w_dtype)  # c_t - 1 - c >= 0
                decay_arg = delta_c * log_gamma_tilde    # <= 0
                decayed_rho = torch.where(
                    pb_valid & (decay_arg >= -25.0),
                    torch.exp((pb_log_rho + decay_arg).clamp(min=-80.0, max=80.0)),
                    torch.zeros_like(pb_log_rho),
                )
                tau_exp = torch.where(
                    torch.isfinite(pb_log_tau),
                    torch.exp(pb_log_tau.clamp(min=-80.0, max=80.0)),
                    torch.zeros_like(pb_log_tau),
                )
                w_hat = torch.where(
                    pb_valid,
                    torch.maximum(decayed_rho, tau_exp.unsqueeze(-1)),
                    torch.zeros_like(pb_log_rho),
                )

                ev_k_c = ev_k[:, :, c]          # [B, H, C, d]
                ev_v_c = ev_v[:, :, c]          # [B, H, C, d]
                ev_rho_c = ev_rho[:, :, c]      # [B, H, C, R]
                ev_val_c = ev_valid[:, :, c]    # [B, H, C]
                ev_p_c = ev_p[:, :, c]          # [B, H, C]
                ev_i_c = ev_idx[:, :, c]        # [B, H, C]
                pi_ot_c = pi_ot[:, :, c]        # [B, H, M + C]

                # Regime-aware causal overwrite mask m^ow(t, i; c)
                sim_hit = torch.matmul(pb_khit, ev_k_c.transpose(-1, -2))          # [B, H, M_q, C]
                ov_hit = torch.matmul(pb_rhohit, ev_rho_c.transpose(-1, -2))       # [B, H, M_q, C]
                is_ow = (pb_csrc.unsqueeze(-1) > c) & (sim_hit > tau_ow) & (ov_hit > 0.5)
                m_ow = (~is_ow).to(w_dtype)

                # Regime-weighted RBF counterfactual query-to-evicted inner product
                sim_qk = torch.matmul(pb_q, ev_k_c.transpose(-1, -2))              # [B, H, M_q, C]
                K_qk = torch.exp((beta * (sim_qk - 1.0)).clamp(min=-30.0, max=0.0))
                reg_q_ev = torch.matmul(pb_piread, ev_rho_c.transpose(-1, -2))     # [B, H, M_q, C]
                val_term = torch.matmul(pb_ghat, ev_v_c.transpose(-1, -2)) + pb_bhat.unsqueeze(-1)
                g_cf = (m_ow * w_hat.unsqueeze(-1) * reg_q_ev * K_qk * val_term).sum(dim=-2)  # [B, H, C]

                ev_contrib = torch.where(
                    ev_val_c,
                    (nu_max * ev_p_c * (1.0 - ev_p_c) / eps_ot) * g_cf,
                    torch.zeros_like(g_cf),
                )
                g_ell_c = torch.zeros((B, H, M + C), dtype=w_dtype, device=device)
                g_ell_c.scatter_add_(-1, ev_i_c.clamp(min=0, max=M + C - 1), ev_contrib)
                cf_sum = ev_contrib.sum(dim=-1, keepdim=True)
                # Exact shift-invariant dual cancellation (#43 Patch 1): sum_j g_ell_c[j] === 0!
                grad_ell_stack[:, :, c, :] = g_ell_c - pi_ot_c * cf_sum

            # 2. Push chunk c's active queries into Priority Bank for earlier chunks (c' <= c - 1)
            if c > 0:
                s0 = c * C
                s1 = min(T, s0 + C)
                c_act = s1 - s0
                # Shift existing priorities and sentinel by +log_gamma_tilde (gamma-invariant DLT order!)
                pb_logp_s = torch.where(pb_valid, pb_logp + log_gamma_tilde, torch.full_like(pb_logp, -float("inf")))
                pb_log_tau_s = torch.where(
                    torch.isfinite(pb_log_tau),
                    pb_log_tau + log_g_2d,
                    torch.full_like(pb_log_tau, -float("inf")),
                )

                act_c = active_q[:, :, s0:s1]
                lrho_c = log_rho0[:, :, s0:s1]
                u_c = U_ps[:, :, s0:s1].to(w_dtype).clamp(min=2.0 ** -24)
                logp_new = torch.where(act_c, lrho_c - torch.log(u_c), torch.full_like(lrho_c, -float("inf")))
                ct_new = torch.full((B, H, c_act), c, dtype=torch.int32, device=device)

                all_logp = torch.cat([pb_logp_s, logp_new], dim=-1)                # [B, H, M_q + c_act]
                all_valid = torch.cat([pb_valid, act_c], dim=-1)
                all_lrho = torch.cat([pb_log_rho, lrho_c], dim=-1)
                all_ct = torch.cat([pb_ct, ct_new], dim=-1)
                all_q = torch.cat([pb_q, q_det[:, :, s0:s1]], dim=-2)
                all_ghat = torch.cat([pb_ghat, g_hat[:, :, s0:s1]], dim=-2)
                all_bhat = torch.cat([pb_bhat, b_hat[:, :, s0:s1]], dim=-1)
                all_csrc = torch.cat([pb_csrc, c_src[:, :, s0:s1]], dim=-1)
                all_khit = torch.cat([pb_khit, k_hit[:, :, s0:s1]], dim=-2)
                all_rhohit = torch.cat([pb_rhohit, rho_hit[:, :, s0:s1]], dim=-2)
                all_piread = torch.cat([pb_piread, pi_read_h[:, :, s0:s1]], dim=-2)

                order = torch.argsort(all_logp, dim=-1, descending=True, stable=True)
                sel = order[..., :M_q]
                sel_d = sel.unsqueeze(-1).expand(-1, -1, -1, d)
                sel_r = sel.unsqueeze(-1).expand(-1, -1, -1, R)

                # Update (M_q + 1)-th sentinel threshold tau
                if all_logp.shape[-1] > M_q:
                    kth_idx = order[..., M_q : M_q + 1]
                    kth_logp = torch.gather(all_logp, -1, kth_idx).squeeze(-1)
                    pb_log_tau = torch.maximum(pb_log_tau_s, kth_logp)
                else:
                    pb_log_tau = pb_log_tau_s

                pb_logp = torch.gather(all_logp, -1, sel)
                pb_valid = torch.gather(all_valid, -1, sel)
                pb_log_rho = torch.gather(all_lrho, -1, sel)
                pb_ct = torch.gather(all_ct, -1, sel)
                pb_q = torch.gather(all_q, -2, sel_d)
                pb_ghat = torch.gather(all_ghat, -2, sel_d)
                pb_bhat = torch.gather(all_bhat, -1, sel)
                pb_csrc = torch.gather(all_csrc, -1, sel)
                pb_khit = torch.gather(all_khit, -2, sel_d)
                pb_rhohit = torch.gather(all_rhohit, -2, sel_r)
                pb_piread = torch.gather(all_piread, -2, sel_r)

        return grad_y_all, grad_ell_stack, None


# ---------------------------------------------------------------------------
# Streaming State Dataclass, Deep Cloner & Exact Float Counter
# ---------------------------------------------------------------------------

@dataclass
class SBRMPEBFCSTEState:
    """Bounded `O(1)` live streaming state for `SBRMPEBFCSTELayer`."""

    bank_k: torch.Tensor        # [B, H, M, d] float — unit orthogonal-split keys
    bank_v: torch.Tensor        # [B, H, M, d] float — posterior mean values
    bank_ell: torch.Tensor      # [B, H, M] float    — UNBOUNDED additive log-priorities (Lock L1)
    bank_s: torch.Tensor        # [B, H, M] float    — private per-slot local CUSUM s_u
    bank_rho: torch.Tensor      # [B, H, M, R] float — slot regime ownership distribution
    hmm_ell: torch.Tensor       # [B, R] float       — Sticky HMM log-posterior
    hmm_mu: torch.Tensor        # [B, R, d_ctx] float — unnormalized vMF context prototypes
    hmm_n: torch.Tensor         # [B, R] float       — regime occupancies
    hmm_age: torch.Tensor       # [B, R] float       — information-time LRU recency
    cusum_F: torch.Tensor       # [B, R] float       — per-regime Lindley-clamped global CUSUM
    lam_prev: torch.Tensor      # [B, H, R] float    — per-regime frozen OT dual lambda*_{h, m}
    k_conf: torch.Tensor        # [B, H, d_ent] float — detached cross-chunk conflicting-key trace
    bank_active: torch.Tensor   # [B, H, M] bool     — active slot mask
    bank_c_upd: torch.Tensor    # [B, H, M] int32    — last update chunk index (Patch-3 m^ow)
    lam_valid: torch.Tensor     # [B, R] bool        — per-regime dual initialized indicator
    step_count: int = 0
    chunk_count: int = 0
    rb_b_pos: torch.Tensor | None = None  # [B, R] float — RB-CUSUM positive burst budget (when use_rb_cusum=True)
    rb_b_neg: torch.Tensor | None = None  # [B, R] float — RB-CUSUM negative burst budget (when use_rb_cusum=True)


def clone_sbrm_cste_state(state: SBRMPEBFCSTEState) -> SBRMPEBFCSTEState:
    """Deep-clone an `SBRMPEBFCSTEState` without mutating the original."""
    return SBRMPEBFCSTEState(
        bank_k=state.bank_k.clone(),
        bank_v=state.bank_v.clone(),
        bank_ell=state.bank_ell.clone(),
        bank_s=state.bank_s.clone(),
        bank_rho=state.bank_rho.clone(),
        hmm_ell=state.hmm_ell.clone(),
        hmm_mu=state.hmm_mu.clone(),
        hmm_n=state.hmm_n.clone(),
        hmm_age=state.hmm_age.clone(),
        cusum_F=state.cusum_F.clone(),
        lam_prev=state.lam_prev.clone(),
        k_conf=state.k_conf.clone(),
        bank_active=state.bank_active.clone(),
        bank_c_upd=state.bank_c_upd.clone(),
        lam_valid=state.lam_valid.clone(),
        step_count=int(state.step_count),
        chunk_count=int(state.chunk_count),
        rb_b_pos=None if state.rb_b_pos is None else state.rb_b_pos.clone(),
        rb_b_neg=None if state.rb_b_neg is None else state.rb_b_neg.clone(),
    )


def count_sbrm_cste_live_state_floats(state: SBRMPEBFCSTEState) -> int:
    """Count exact floating-point elements currently stored in an `SBRMPEBFCSTEState`."""
    total = 0
    for field_name in (
        "bank_k",
        "bank_v",
        "bank_ell",
        "bank_s",
        "bank_rho",
        "hmm_ell",
        "hmm_mu",
        "hmm_n",
        "hmm_age",
        "cusum_F",
        "lam_prev",
        "k_conf",
        "rb_b_pos",
        "rb_b_neg",
    ):
        t = getattr(state, field_name)
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            total += int(t.numel())
    return total


# ---------------------------------------------------------------------------
# Flagship #3: Unified SBRM-PEBF-CSTE Mixer Layer
# ---------------------------------------------------------------------------

class SBRMPEBFCSTELayer(nn.Module):
    """Flagship #3: Unified `IT-SBRM v2` + `PEBF-MultiScale v2` + `AP-CSTE v2` Sequence Mixer.

    Drop-in Track A / Stage A2 sequence mixer with:
      - Lock L1 unbounded additive `ell_m` + bounded `nu_eff` + exact `|dL/db_w| < 1e-12` shift invariance,
      - Strict `O(T * M * D)` active-budget partitioned `AP-CSTE v2` counterfactual adjoint,
      - Orthogonal `(3/4 d) + (1/4 d)` entity+context key split + Sticky HMM (`M_t = I_R` distractor invariance),
      - Dual-scale Lindley-clamped CUSUM (`h_loc` / `h_glob` + `d_dist` `k_conf` guard) + outlier damping,
      - Zero auxiliary losses (`aux_probe_loss() == 0`, `requires_grad=False`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 32,
        iso_state: bool = False,
        use_rb_cusum: bool = False,
        window_size: int = 72,
        n_regimes: int = 4,
        n_archive_heads: int | None = None,
        nu_max: float = 4.0,
        eps_ot: float = 1.0,
        c_huber: float = 2.0,
        cusum_max: float = 6.0,
        tau_ow: float = 0.72,
        tau_pi: float = 0.75,
        tau_salience: float = 0.25,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        assert self.head_dim >= 4, f"head_dim ({self.head_dim}) must be >= 4 for orthogonal (3/4)+(1/4) split"
        self.chunk_size = int(chunk_size)
        self.iso_state = bool(iso_state)
        self.use_rb_cusum = bool(use_rb_cusum)
        self.window_size = int(window_size)
        self.n_regimes = int(n_regimes)

        # Orthogonal (3/4 d) + (1/4 d) entity + context key split (12+4 at d=16, 24+8 at d=32)
        self.d_ent = (3 * self.head_dim) // 4
        self.d_ctx_k = self.head_dim - self.d_ent
        self.d_ctx_hmm = self.n_heads * self.d_ctx_k

        # Iso-State vs Super-Rank effective bank sizing
        if self.iso_state:
            rb_extra = 2 * self.n_regimes if self.use_rb_cusum else 0
            non_slot = self.n_regimes * (self.d_ctx_hmm + 4) + self.n_heads * (self.n_regimes + self.d_ent) + rb_extra
            per_slot = self.n_heads * (2 * self.head_dim + 2 + self.n_regimes)
            gdn_budget = self.n_heads * self.head_dim * self.head_dim + 3 * self.d_model * 3
            max_iso_m = max(4, (gdn_budget - non_slot) // per_slot)
            self.epi_bank_size = min(max(4, self.head_dim // 2), max_iso_m)
        else:
            self.epi_bank_size = int(epi_bank_size)

        if n_archive_heads is None:
            self.n_archive_heads = max(1, self.n_heads // 4) if self.n_heads > 1 else 0
        else:
            self.n_archive_heads = int(n_archive_heads)
        if self.n_archive_heads < 0 or self.n_archive_heads >= self.n_heads:
            raise ValueError(
                f"n_archive_heads must satisfy 0 <= n_archive_heads < n_heads ({self.n_heads}), got {self.n_archive_heads}"
            )

        self.nu_max = float(nu_max)
        self.eps_ot = float(eps_ot)
        self.c_huber = float(c_huber)
        self.cusum_max = float(cusum_max)
        self.tau_ow = float(tau_ow)
        self.tau_pi = float(tau_pi)
        self.tau_salience = float(tau_salience)
        self._capacity_scale: float = 1.0
        self.priority_bank_size: int = max(4, self.epi_bank_size // 2)

        # ---- Projections (matched ~21.9K at d=64 / ~86.7K at d=128 -> <1.3% vs transformer_rope & gdn_hybrid) ----
        self.qkvg_proj = nn.Linear(self.d_model, 4 * self.d_model, bias=False)
        self.write_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        nn.init.zeros_(self.write_proj.bias)  # Exact Lock L1 gauge symmetry: dL/d(write_proj.bias) === 0

        # Information-Time Sticky HMM context direction & deadzoned salience gate
        self.ctx_proj = nn.Linear(self.d_model, self.d_ctx_hmm, bias=False)
        self.salience_proj = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.salience_proj.bias)

        self.o_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # ---- All Per-Head / Scalar / Gate / CUSUM Hyperparameters (shape has < 2 dims > 1 -> wd == 0.0!) ----
        # 1. RBF sharpness: beta_0 = softplus(2.0) + 1.0 ~= 3.13 (kills Step-0 beta=12 kernel starvation)
        self.epi_beta_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 2.0))
        # 2. RBF ridge >= 0.05 (init ~= 0.42)
        self.epi_ridge_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), -0.8))
        # 3. Anchored multi-timescale decay: only non-archival heads are trainable; archival head(s) pinned === 1.0!
        n_dec = self.n_heads - self.n_archive_heads
        dec_logits = torch.linspace(2.2, 4.5, n_dec) if n_dec > 1 else torch.tensor([3.5])
        self.epi_decay_logit = nn.Parameter(dec_logits.view(1, n_dec, 1, 1))
        # 4. Orthogonal split angle theta_h in [0.25, 0.90], init acos(sqrt(0.70)) ~= 0.5796 (cos^2=0.70, sin^2=0.30)
        theta_init = math.acos(math.sqrt(0.70))
        self.theta_ctx_logit = nn.Parameter(
            torch.full((1, self.n_heads, 1, 1), _inv_sigmoid((theta_init - 0.25) / 0.65))
        )
        # 5. Bounded Pseudo-Huber scale tau_rob in [0.5, 2.0], init 1.0
        self.tau_rob_logit = nn.Parameter(torch.full((1, self.n_heads), _inv_sigmoid((1.0 - 0.5) / 1.5)))
        # 6. Dual-scale CUSUM parameters: per-slot h_loc in [0.6, 2.6]; global h_glob in [1.2, 3.2] (or [1.10, 1.80] init 1.25 for RB-CUSUM)
        h_loc_targets = torch.linspace(1.4, 2.2, self.n_heads) if self.n_heads > 1 else torch.tensor([2.0])
        self.h_loc_logit = nn.Parameter(
            torch.tensor([_inv_sigmoid((float(v) - 0.6) / 2.0) for v in h_loc_targets]).view(1, self.n_heads)
        )
        if self.use_rb_cusum:
            self.h_glob_logit = nn.Parameter(torch.tensor([_inv_sigmoid((1.25 - 1.10) / 0.70)]))
        else:
            self.h_glob_logit = nn.Parameter(torch.tensor([_inv_sigmoid((2.4 - 1.2) / 2.0)]))
        # 7. CUSUM confirmation drift kappa_h in [0.35, 1.20], init [0.65 .. 0.80]
        kap_targets = torch.linspace(0.65, 0.80, self.n_heads) if self.n_heads > 1 else torch.tensor([0.72])
        self.cusum_kappa_logit = nn.Parameter(
            torch.tensor([_inv_sigmoid((float(v) - 0.35) / 0.85) for v in kap_targets]).view(1, self.n_heads)
        )
        # 8. Outlier insertion damping lam_damp in [0.25, 0.90], init 0.75 (unconfirmed outliers damped, never boosted!)
        self.lam_damp_logit = nn.Parameter(torch.full((1, self.n_heads), _inv_sigmoid((0.75 - 0.25) / 0.65)))
        # 9. Local slot override hazard scale lam_slot = 1.0 + softplus(raw) (init ~= 6.0, matching eta_fl)
        self.lam_slot_raw = nn.Parameter(torch.full((1, self.n_heads), 5.0))
        # 10. Global regime edge-triggered flush scale eta_fl = 1.5 + softplus(raw) (init ~= 6.0)
        self.eta_fl_raw = nn.Parameter(torch.tensor([4.5]))

        # Non-persistent diagnostics for inspection & verification
        self._last_cusum_F: torch.Tensor | None = None
        self._last_dE_glob: torch.Tensor | None = None
        self._last_E_env: torch.Tensor | None = None
        self._last_bank_s: torch.Tensor | None = None
        self._last_pi_read: torch.Tensor | None = None
        self._last_pi_write: torch.Tensor | None = None
        self._last_u_out: torch.Tensor | None = None
        self._last_k_conf: torch.Tensor | None = None

    def set_capacity_scale(self, scale: float) -> None:
        """Record capacity-schedule scale in `[0.0, 1.0]` for Track A trainer compatibility."""
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def aux_probe_loss(self) -> torch.Tensor:
        """Strictly zero auxiliary loss (`requires_grad=False`, zero `DetachedLocalPredictor`)."""
        return torch.zeros((), dtype=torch.float32, device=self.o_proj.weight.device, requires_grad=False)

    def get_last_diagnostics(self) -> dict[str, torch.Tensor | None]:
        return {
            "cusum_F": self._last_cusum_F,
            "dE_glob": self._last_dE_glob,
            "E_env": self._last_E_env,
            "bank_s": self._last_bank_s,
            "pi_read": self._last_pi_read,
            "pi_write": self._last_pi_write,
            "u_out": self._last_u_out,
            "k_conf": self._last_k_conf,
        }

    def effective_chunk_decay(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return per-head chunk decay `gamma_h` of shape `[1, H, 1]` with archival heads pinned === 1.0."""
        w_dt = _work_dtype(self.epi_decay_logit.dtype if dtype is None else dtype)
        g_dec = torch.sigmoid(self.epi_decay_logit.to(w_dt)).view(1, -1, 1)
        if self.n_archive_heads > 0:
            ones = torch.ones((1, self.n_archive_heads, 1), dtype=w_dt, device=g_dec.device)
            return torch.cat([g_dec, ones], dim=1)
        return g_dec

    def _hyperparams(
        self, w_dtype: torch.dtype
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        beta = F.softplus(self.epi_beta_raw.to(w_dtype)) + 1.0                                    # [1, H, 1, 1]
        ridge = F.softplus(self.epi_ridge_raw.to(w_dtype)) + 0.05                                 # [1, H, 1, 1]
        gamma = self.effective_chunk_decay(w_dtype)                                               # [1, H, 1]
        theta = 0.25 + 0.65 * torch.sigmoid(self.theta_ctx_logit.to(w_dtype))                     # [1, H, 1, 1]
        tau_rob = 0.5 + 1.5 * torch.sigmoid(self.tau_rob_logit.to(w_dtype))                       # [1, H]
        h_loc = 0.6 + 2.0 * torch.sigmoid(self.h_loc_logit.to(w_dtype))                           # [1, H]
        if self.use_rb_cusum:
            h_glob = 1.10 + 0.70 * torch.sigmoid(self.h_glob_logit.to(w_dtype))                   # [1] in [1.10, 1.80]
        else:
            h_glob = 1.2 + 2.0 * torch.sigmoid(self.h_glob_logit.to(w_dtype))                     # [1] in [1.20, 3.20]
        kappa = 0.35 + 0.85 * torch.sigmoid(self.cusum_kappa_logit.to(w_dtype))                   # [1, H]
        lam_damp = 0.25 + 0.65 * torch.sigmoid(self.lam_damp_logit.to(w_dtype))                   # [1, H]
        lam_slot = 1.0 + F.softplus(self.lam_slot_raw.to(w_dtype))                                # [1, H]
        eta_fl = 1.5 + F.softplus(self.eta_fl_raw.to(w_dtype))                                    # [1]
        return beta, ridge, gamma, theta, tau_rob, h_loc, h_glob, kappa, lam_damp, lam_slot, eta_fl

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> SBRMPEBFCSTEState:
        w_dt = _work_dtype(dtype)
        B, H, M, d, R = int(batch_size), self.n_heads, self.epi_bank_size, self.head_dim, self.n_regimes
        hmm_ell = torch.full((B, R), -30.0, dtype=w_dt, device=device)
        hmm_ell[:, 0] = 0.0
        rb_bp = torch.ones((B, R), dtype=w_dt, device=device) if self.use_rb_cusum else None
        rb_bm = torch.ones((B, R), dtype=w_dt, device=device) if self.use_rb_cusum else None
        return SBRMPEBFCSTEState(
            bank_k=torch.zeros((B, H, M, d), dtype=w_dt, device=device),
            bank_v=torch.zeros((B, H, M, d), dtype=w_dt, device=device),
            bank_ell=torch.zeros((B, H, M), dtype=w_dt, device=device),
            bank_s=torch.zeros((B, H, M), dtype=w_dt, device=device),
            bank_rho=torch.zeros((B, H, M, R), dtype=w_dt, device=device),
            hmm_ell=hmm_ell,
            hmm_mu=torch.zeros((B, R, self.d_ctx_hmm), dtype=w_dt, device=device),
            hmm_n=torch.zeros((B, R), dtype=w_dt, device=device),
            hmm_age=torch.zeros((B, R), dtype=w_dt, device=device),
            cusum_F=torch.zeros((B, R), dtype=w_dt, device=device),
            lam_prev=torch.zeros((B, H, R), dtype=w_dt, device=device),
            k_conf=torch.zeros((B, H, self.d_ent), dtype=w_dt, device=device),
            bank_active=torch.zeros((B, H, M), dtype=torch.bool, device=device),
            bank_c_upd=torch.full((B, H, M), -1, dtype=torch.int32, device=device),
            lam_valid=torch.zeros((B, R), dtype=torch.bool, device=device),
            step_count=0,
            chunk_count=0,
            rb_b_pos=rb_bp,
            rb_b_neg=rb_bm,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        H, M, d, R = self.n_heads, self.epi_bank_size, self.head_dim, self.n_regimes
        bank_floats = H * M * (2 * d + 2 + R)
        hmm_floats = R * (self.d_ctx_hmm + 4)
        aux_floats = H * (R + self.d_ent)
        rb_floats = 2 * R if self.use_rb_cusum else 0
        return B * (bank_floats + hmm_floats + aux_floats + rb_floats)

    def _project(
        self, u: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Project input `u [B, T, D]` into context-invariant entity keys, context features, values, gates, and logits."""
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        w_dt = _work_dtype(u.dtype)

        q_raw, k_raw, v_raw, g_raw = self.qkvg_proj(u).chunk(4, dim=-1)
        q_h = q_raw.view(B, T, H, d).transpose(1, 2).to(w_dt)
        k_h = k_raw.view(B, T, H, d).transpose(1, 2).to(w_dt)
        v_h = v_raw.view(B, T, H, d).transpose(1, 2).to(w_dt)
        g_sig = torch.sigmoid(g_raw)

        # Orthogonal (3/4 d) entity subspace (strictly context-invariant) + raw (1/4 d) context subspace
        q_ent = F.normalize(q_h[..., : self.d_ent], p=2, dim=-1, eps=1e-5)
        k_ent = F.normalize(k_h[..., : self.d_ent], p=2, dim=-1, eps=1e-5)
        q_ctx_raw = q_h[..., self.d_ent :]
        k_ctx_raw = k_h[..., self.d_ent :]

        # Linear-interior write logits (exact identity on (-16, +16) -> exact Lock L1 shift invariance)
        z_write = self.write_proj(u).transpose(1, 2).to(w_dt).clamp(-16.0, 16.0)  # [B, H, T]

        # Sticky HMM context direction & deadzoned salience gate with training-only 1e-2 STE leak (Repair S3)
        c_dir = F.normalize(self.ctx_proj(u).to(w_dt), p=2, dim=-1, eps=1e-5)  # [B, T, d_ctx_hmm]
        s_raw = torch.sigmoid(self.salience_proj(u).squeeze(-1).to(w_dt))      # [B, T]
        tau_s = self.tau_salience
        s_tilde = F.relu(s_raw - tau_s) / (1.0 - tau_s)
        if self.training:
            s_tilde = s_tilde + 1e-2 * (s_raw - s_raw.detach())

        return q_ent, k_ent, q_ctx_raw, k_ctx_raw, v_h, g_sig, z_write, c_dir, s_tilde

    def _run_sticky_hmm_chunk(
        self,
        k_ent_c: torch.Tensor,    # [B, H, C_act, d_ent]
        v_c: torch.Tensor,        # [B, H, C_act, d]
        c_dir_c: torch.Tensor,    # [B, C_act, d_ctx_hmm]
        s_tilde_c: torch.Tensor,  # [B, C_act]
        nu_bank: torch.Tensor,    # [B, H, M]
        beta: torch.Tensor,       # [1, H, 1, 1]
        ridge: torch.Tensor,      # [1, H, 1, 1]
        theta: torch.Tensor,      # [1, H, 1, 1]
        state: SBRMPEBFCSTEState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run vectorized Information-Time Sticky HMM for one chunk.

        Returns `(pi_read, pi_write, mu_unit, next_hmm_ell, next_hmm_mu, next_hmm_n, next_hmm_age)`.
        """
        B, H, C_act, _ = k_ent_c.shape
        R = self.n_regimes
        w_dt = k_ent_c.dtype
        device = k_ent_c.device

        # 1. Chunk-start regime weights, unit prototypes, and stick-breaking + LRU birth prior
        n0 = 0.25
        omega = state.hmm_n / (state.hmm_n + n0)  # [B, R]
        mu_unit = state.hmm_mu / (torch.linalg.vector_norm(state.hmm_mu, dim=-1, keepdim=True) + 1e-6)

        v_sb = (1.0 - 1e-3) * torch.exp((-2.0 * state.hmm_n).clamp(min=-40.0))
        one_minus_v = 1.0 - v_sb
        cp_full = torch.cumprod(one_minus_v, dim=-1)
        cp_excl = torch.cat([torch.ones((B, 1), dtype=w_dt, device=device), cp_full[:, :-1]], dim=-1)
        b_prior = v_sb * cp_excl + cp_full[:, -1:] * F.softmax(-4.0 * state.hmm_age, dim=-1)  # [B, R]

        # 2. Pre-HMM context-invariant per-regime predictive evidence (strictly detached pre-chunk bank)
        with torch.no_grad():
            if state.step_count == 0 or not bool(state.bank_active.any()):
                alpha_bar = torch.zeros((B, C_act, R), dtype=w_dt, device=device)
                l_pred = torch.zeros((B, C_act, R), dtype=w_dt, device=device)
            else:
                cos_th = torch.cos(theta.detach()).clamp(min=1e-4)  # [1, H, 1, 1]
                bank_k_ent = (state.bank_k[..., : self.d_ent].detach() / cos_th) * state.bank_active.unsqueeze(-1).to(w_dt)
                sim_ent = torch.matmul(k_ent_c.detach(), bank_k_ent.transpose(-1, -2))  # [B, H, C, M]
                sim_gate = ((sim_ent - 0.85) / 0.10).clamp(0.0, 1.0)
                K_ent = torch.exp((beta.detach() * (sim_ent - 1.0)).clamp(min=-30.0, max=0.0)) * sim_gate
                w_hm = K_ent * nu_bank.detach().unsqueeze(-2)  # [B, H, C, M]
                m_sum_r = torch.einsum("bhcm,bhmr->bhcr", w_hm, state.bank_rho.detach())  # [B, H, C, R]
                v_num_r = torch.einsum(
                    "bhcm,bhmd,bhmr->bhcrd", w_hm, state.bank_v.detach(), state.bank_rho.detach()
                )
                ridge_3d = ridge.detach().squeeze(-1)  # [1, H, 1]
                alpha_hr = m_sum_r / (ridge_3d.unsqueeze(-1) + m_sum_r)  # [B, H, C, R]
                v_hat_hr = v_num_r / (m_sum_r.unsqueeze(-1) + 1e-6)
                diff_hr = v_c.detach().unsqueeze(-2) - v_hat_hr
                e_rms_r = torch.sqrt((diff_hr * diff_hr).mean(dim=(1, 4)) + 1e-8)  # [B, C, R]
                v_ms = (v_c.detach() * v_c.detach()).mean(dim=(1, 3)).unsqueeze(-1)
                vh_ms = (v_hat_hr * v_hat_hr).mean(dim=(1, 4))
                s_rms_r = torch.sqrt(0.5 * (v_ms + vh_ms) + 1e-4)
                z_r = 2.0 * e_rms_r / s_rms_r
                alpha_bar = alpha_hr.mean(dim=1)  # [B, C, R]
                # Epsilon-contaminated Bayes LLR (dir2 §1.2: eps_pred=0.20, kappa_0=2.08, sigma_z=0.35)
                exp_arg = (2.08 - (z_r * z_r) / (2.0 * 0.35 * 0.35)).clamp(min=-30.0, max=20.0)
                l_pred = alpha_bar * torch.log(0.80 * torch.exp(exp_arg) + 0.20)

        # 3. Penalty-only context emission (<= 0, never fighting same-ctx silent flips)
        cos_cm = torch.einsum("btd,brd->btr", c_dir_c, mu_unit)  # [B, C, R]
        eps_c, kappa_pen, tau_nov = 0.01, 10.0, 0.45
        om_c = omega.unsqueeze(1) * (1.0 - eps_c)
        l_ctx_pen = s_tilde_c.unsqueeze(-1) * torch.log(
            (1.0 - om_c + om_c * torch.exp(-kappa_pen * F.relu(1.0 - cos_cm - tau_nov))).clamp(min=1e-12)
        )
        l_emit = l_pred + l_ctx_pen  # [B, C, R]

        # 4. Decoupled Token-0 transition matrix A_t [B, C, k, m] (Repair S1)
        off_mask = ~torch.eye(R, dtype=torch.bool, device=device)
        off_f = off_mask.to(w_dt)

        d_ctx = s_tilde_c.unsqueeze(-1) * omega.unsqueeze(1) * (1.0 - cos_cm)  # [B, C, R]
        w_cos = (omega.unsqueeze(1) * F.relu(cos_cm)).unsqueeze(-2).expand(B, C_act, R, R)
        m_star = w_cos.masked_fill(~off_mask, -1.0).amax(dim=-1).clamp(min=0.0)  # [B, C, R]

        h_wake = 0.96 * torch.tanh(6.0 * F.relu(d_ctx * m_star - 0.12))
        h_ctx_b = 0.25 * torch.tanh(6.0 * F.relu(d_ctx - 0.35))

        arch_w = omega.unsqueeze(1).unsqueeze(-2) * off_f  # [B, 1, k, m]
        arch_sum = arch_w.sum(dim=-1)  # [B, 1, k]
        has_arch = (arch_sum > 1e-9).to(w_dt)
        q_arch = arch_w / arch_sum.unsqueeze(-1).clamp(min=1e-12)
        h_pred_r = has_arch * 0.05 * (1.0 - torch.exp(-3.0 * alpha_bar))

        birth_w = b_prior.unsqueeze(1).unsqueeze(-2) * off_f
        q_birth = birth_w / birth_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        logits_wake = (
            (torch.log(omega.unsqueeze(1) + 1e-6) + 10.0 * cos_cm)
            .unsqueeze(-2)
            .expand(B, C_act, R, R)
            .masked_fill(~off_mask, -1e9)
        )
        q_wake = F.softmax(logits_wake, dim=-1)

        h_off_nonwake = (h_ctx_b + h_pred_r).clamp(max=1.0)
        h_tot = h_wake + (1.0 - h_wake) * h_off_nonwake
        A_off = h_wake.unsqueeze(-1) * q_wake + (1.0 - h_wake).unsqueeze(-1) * (
            h_ctx_b.unsqueeze(-1) * q_birth + h_pred_r.unsqueeze(-1) * q_arch
        )
        A_diag = (1.0 - h_tot).clamp(min=0.0)
        A = torch.where(off_mask, A_off, torch.diag_embed(A_diag))  # [B, C, k, m]

        A_T = A.transpose(-1, -2)  # [B, C, m, k]
        log_M = torch.where(
            A_T > 0.0,
            l_emit.unsqueeze(-1) + torch.log(A_T.clamp(min=1e-30)),
            torch.full_like(A_T, -1e9),
        )

        # 5. Parallel log-semiring prefix scan -> read/write posteriors
        ell_seq = _log_semiring_hmm_scan(log_M, state.hmm_ell)          # [B, C, R]
        pi_read = F.softmax(ell_seq, dim=-1)                            # [B, C, R]
        pi_write = entmax15(ell_seq, tau_pi=self.tau_pi, dim=-1)        # [B, C, R]

        # 6. Information-time chunk-end HMM state updates (zero drift on distractors!)
        sw = pi_write * s_tilde_c.unsqueeze(-1)                         # [B, C, R]
        mass_ctx = sw.sum(dim=1)                                        # [B, R]
        next_hmm_mu = state.hmm_mu + torch.einsum("btr,btd->brd", sw, c_dir_c)
        next_hmm_n = state.hmm_n + mass_ctx

        total_mass = mass_ctx.sum(dim=-1, keepdim=True)                 # [B, 1]
        has_ctx = total_mass > 0.0
        age_decay = torch.exp((-0.15 * total_mass).clamp(min=-20.0))
        age_upd = age_decay * state.hmm_age + (1.0 - age_decay) * (mass_ctx / total_mass.clamp(min=1e-8))
        next_hmm_age = torch.where(has_ctx, age_upd, state.hmm_age)
        next_hmm_ell = ell_seq[:, -1, :]

        return pi_read, pi_write, mu_unit, next_hmm_ell, next_hmm_mu, next_hmm_n, next_hmm_age

    def _step_chunk(
        self,
        q_ent_c: torch.Tensor,     # [B, H, C_act, d_ent]
        k_ent_c: torch.Tensor,     # [B, H, C_act, d_ent]
        q_ctx_raw_c: torch.Tensor, # [B, H, C_act, d_ctx_k]
        k_ctx_raw_c: torch.Tensor, # [B, H, C_act, d_ctx_k]
        v_c: torch.Tensor,         # [B, H, C_act, d]
        z_c: torch.Tensor,         # [B, H, C_act]
        c_dir_c: torch.Tensor,     # [B, C_act, d_ctx_hmm]
        s_tilde_c: torch.Tensor,   # [B, C_act]
        state: SBRMPEBFCSTEState,
        *,
        record_cf: bool = False,
    ) -> tuple[torch.Tensor, SBRMPEBFCSTEState, dict[str, Any] | None]:
        """Execute one exact causal chunk (bit-identical between `forward()` and `forward_streaming_chunk()`)."""
        with torch.amp.autocast(device_type=v_c.device.type, enabled=False):
            return self._step_chunk_impl(
                q_ent_c,
                k_ent_c,
                q_ctx_raw_c,
                k_ctx_raw_c,
                v_c,
                z_c,
                c_dir_c,
                s_tilde_c,
                state,
                record_cf=record_cf,
            )

    def _step_chunk_impl(
        self,
        q_ent_c: torch.Tensor,     # [B, H, C_act, d_ent]
        k_ent_c: torch.Tensor,     # [B, H, C_act, d_ent]
        q_ctx_raw_c: torch.Tensor, # [B, H, C_act, d_ctx_k]
        k_ctx_raw_c: torch.Tensor, # [B, H, C_act, d_ctx_k]
        v_c: torch.Tensor,         # [B, H, C_act, d]
        z_c: torch.Tensor,         # [B, H, C_act]
        c_dir_c: torch.Tensor,     # [B, C_act, d_ctx_hmm]
        s_tilde_c: torch.Tensor,   # [B, C_act]
        state: SBRMPEBFCSTEState,
        *,
        record_cf: bool = False,
    ) -> tuple[torch.Tensor, SBRMPEBFCSTEState, dict[str, Any] | None]:
        B, H, C_act, d = v_c.shape
        M, R = self.epi_bank_size, self.n_regimes
        w_dt = v_c.dtype
        device = v_c.device
        chunk_idx = int(state.chunk_count)

        beta, ridge, gamma, theta, tau_rob, h_loc, h_glob, kappa, lam_damp, lam_slot, eta_fl = self._hyperparams(w_dt)

        # ---- Stage 0: Lock L1 Bounded Readout Precision from Unbounded Additive `bank_ell` ----
        lam_dual_slot = torch.einsum("bhmr,bhr->bhm", state.bank_rho, state.lam_prev)  # [B, H, M]
        act_f = state.bank_active.to(w_dt)
        nu_bank = act_f * self.nu_max * torch.sigmoid((state.bank_ell - lam_dual_slot) / self.eps_ot)  # [B, H, M]

        # ---- Stage 1: Information-Time Sticky HMM ----
        (
            pi_read,
            pi_write,
            mu_unit,
            next_hmm_ell,
            next_hmm_mu,
            next_hmm_n,
            next_hmm_age,
        ) = self._run_sticky_hmm_chunk(
            k_ent_c, v_c, c_dir_c, s_tilde_c, nu_bank, beta, ridge, theta, state
        )

        # ---- Stage 2: Assemble Orthogonal `(3/4 d) + (1/4 d)` Entity + Context Keys & Queries ----
        c_hmm = torch.einsum("btr,brd->btd", pi_read, mu_unit) + s_tilde_c.unsqueeze(-1) * c_dir_c  # [B, C, H*d_ctx_k]
        c_hmm_h = c_hmm.view(B, C_act, H, self.d_ctx_k).transpose(1, 2)  # [B, H, C, d_ctx_k]
        k_ctx_c = F.normalize(k_ctx_raw_c + c_hmm_h, p=2, dim=-1, eps=1e-5)
        q_ctx_c = F.normalize(q_ctx_raw_c + c_hmm_h, p=2, dim=-1, eps=1e-5)

        cos_th = torch.cos(theta)  # [1, H, 1, 1]
        sin_th = torch.sin(theta)  # [1, H, 1, 1]
        k_c = torch.cat([cos_th * k_ent_c, sin_th * k_ctx_c], dim=-1)  # [B, H, C, d], exact unit norm
        q_c = torch.cat([cos_th * q_ent_c, sin_th * q_ctx_c], dim=-1)  # [B, H, C, d], exact unit norm

        # Shift-invariant reference for incoming tokens (strictly causal intra-chunk fallback for uninitialized regimes)
        cs_z = torch.cumsum(z_c, dim=-1)
        denom_ow = torch.arange(1, C_act + 1, dtype=w_dt, device=device)
        log_MC_ref = self.eps_ot * math.log(float(M) / max(1.0, float(self.chunk_size)))
        lam_fallback = cs_z / denom_ow - log_MC_ref  # [B, H, C]
        lam_ref_r = torch.where(
            state.lam_valid[:, None, None, :],
            state.lam_prev[:, :, None, :],
            lam_fallback.unsqueeze(-1),
        )  # [B, H, C, R]
        lam_ow_eff = torch.einsum("bcr,bhcr->bhc", pi_write, lam_ref_r)
        w_base_new = torch.sigmoid((z_c - lam_ow_eff) / self.eps_ot)  # [B, H, C], shift-invariant!

        # ---- Stage 3: Multi-Scale Dual Lindley CUSUM (Per-Slot `s_u` + Per-Regime `F_m` + `CE-1b` `d_dist`) ----
        tril_strict = torch.tril(torch.ones((C_act, C_act), dtype=w_dt, device=device), diagonal=-1)
        ov_kb = torch.einsum("bcr,bhmr->bhcm", pi_write, state.bank_rho)  # [B, H, C, M], exact 0 on dormant!

        if state.step_count == 0 or not bool(state.bank_active.any()):
            alpha0 = torch.zeros((B, H, C_act), dtype=w_dt, device=device)
            r_kk = torch.zeros((B, H, C_act, M), dtype=w_dt, device=device)
            p_fuse_pre = torch.zeros((B, H, C_act, M), dtype=w_dt, device=device)
            z_innov = torch.zeros((B, H, C_act), dtype=w_dt, device=device)
        else:
            S_kb = torch.matmul(k_c, state.bank_k.transpose(-1, -2))  # [B, H, C, M]
            # Sharp smooth key-match gate suppresses orthogonal cross-talk ~1e4x at default beta_0=3.13
            # while remaining strictly positive (>0) for live Step-0 CUSUM gradients on random d=128 inputs!
            match_kb = torch.sigmoid(20.0 * (S_kb - 0.75))
            A_kb = torch.exp((beta * (S_kb - 1.0)).clamp(min=-30.0, max=0.0)) * match_kb * nu_bank.unsqueeze(-2) * ov_kb
            m0 = A_kb.sum(dim=-1)  # [B, H, C]
            ridge_3d = ridge.squeeze(-1)  # [1, H, 1]
            alpha0 = m0 / (ridge_3d + m0)
            r_kk = A_kb / (ridge_3d.unsqueeze(-1) + m0.unsqueeze(-1))
            p_fuse_pre = A_kb / (m0.unsqueeze(-1) + 1e-6)
            with torch.no_grad():
                yhat_b = torch.matmul(A_kb.detach(), state.bank_v.detach()) / (m0.detach().unsqueeze(-1) + 1e-6)
                diff_b = v_c.detach() - yhat_b
                e_rms = torch.sqrt((diff_b * diff_b).mean(dim=-1) + 1e-8)
                s_rms = torch.sqrt(
                    0.5 * ((v_c.detach() * v_c.detach()).mean(dim=-1) + (yhat_b * yhat_b).mean(dim=-1)) + 1e-4
                )
                z_innov = 2.0 * e_rms / s_rms

        psi_z = self.c_huber * torch.tanh(z_innov / self.c_huber)  # [B, H, C]
        kap_3d = kappa.unsqueeze(-1)  # [1, H, 1]

        # 3a. Private Per-Slot Local CUSUM `s_u` (Lindley `.clamp(min=0.0)`)
        ds_slot = r_kk * (psi_z - kap_3d).unsqueeze(-1)  # [B, H, C, M]
        s_seq = lindley_cusum_scan(ds_slot, state.bank_s, dim=2).clamp(max=self.cusum_max)  # [B, H, C, M]
        s_prev_seq = torch.cat([state.bank_s.unsqueeze(2), s_seq[:, :, :-1, :]], dim=2)
        s_bar_prev = (p_fuse_pre * s_prev_seq).sum(dim=-1)  # [B, H, C]

        s_sc_loc = 4.5
        p_loc_prev = torch.sigmoid(s_sc_loc * (state.bank_s - h_loc.unsqueeze(-1)))          # [B, H, M]
        p_loc_seq = torch.sigmoid(s_sc_loc * (s_seq - h_loc.unsqueeze(-1).unsqueeze(-1)))    # [B, H, C, M]
        u_loc = F.relu(p_loc_seq - torch.cat([p_loc_prev.unsqueeze(2), p_loc_seq[:, :, :-1, :]], dim=2))
        p_loc_tok = (p_fuse_pre * p_loc_seq).sum(dim=-1)  # [B, H, C]

        # 3b. Cross-Chunk Distinct-Key Guard `d_dist` (`CE-1b`) + Per-Regime Global Lindley CUSUM `F_m`
        with torch.no_grad():
            S_ent_cc = torch.matmul(k_ent_c.detach(), k_ent_c.detach().transpose(-1, -2))  # [B, H, C, C]
            sim_prev = S_ent_cc.masked_fill(tril_strict == 0.0, -2.0).amax(dim=-1).clamp(min=0.0)
            d_intra = (1.0 - F.relu((sim_prev - 0.80) / 0.20)).clamp(0.0, 1.0)
            sim_kconf = (k_ent_c.detach() * state.k_conf.unsqueeze(2)).sum(dim=-1)
            d_cross = (1.0 - F.relu((sim_kconf - 0.25) / 0.25)).clamp(0.0, 1.0)
            d_dist = d_intra * d_cross  # strictly in [0, 1]

        # Apply distinct-key & prior-slot-conflict guard strictly to positive conflict drift so clean confirmations
        # (psi_z < kappa) ALWAYS drain F_m back to 0 at full alpha0 strength without sign inversion!
        raw_drift = psi_z - kap_3d                                               # [B, H, C]
        pos_drift = F.relu(raw_drift)                                            # >= 0
        neg_drift = -F.relu(-raw_drift)                                          # <= 0
        alpha_pos = alpha0 * d_dist * torch.sigmoid(4.0 * (0.5 - s_bar_prev))    # [B, H, C]
        d_glob_mean = (alpha_pos * pos_drift + alpha0 * neg_drift).mean(dim=1)   # [B, C]
        delta_F = pi_write * d_glob_mean.unsqueeze(-1)                           # [B, C, R]
        rb_bp_post: torch.Tensor | None = None
        rb_bm_post: torch.Tensor | None = None
        if self.use_rb_cusum:
            bp_init = state.rb_b_pos if state.rb_b_pos is not None else torch.ones((B, R), dtype=w_dt, device=device)
            bm_init = state.rb_b_neg if state.rb_b_neg is not None else torch.ones((B, R), dtype=w_dt, device=device)
            sal_rb = pi_write * s_tilde_c.unsqueeze(-1)                          # [B, C, R], 0 on dormant regimes
            F_seq, rb_bp_post, rb_bm_post = rb_cusum_chunk(
                delta_F,
                sal_rb,
                state.cusum_F,
                bp_init,
                bm_init,
                w_swa=float(self.window_size),
                s_max=self.cusum_max,
            )
            gamma_fl = 24.0
        else:
            F_seq = lindley_cusum_scan(delta_F, state.cusum_F, dim=1)            # [B, C, R]
            gamma_fl = 5.0

        # Edge-triggered one-shot global flush envelope (ZERO post-flush amnesia deadlock!)
        p_glob_prev = torch.sigmoid(gamma_fl * (state.cusum_F - h_glob))                     # [B, R]
        p_glob_raw = torch.sigmoid(gamma_fl * (F_seq - h_glob))                              # [B, C, R]
        E_env = torch.cummax(torch.maximum(p_glob_raw, p_glob_prev.unsqueeze(1)), dim=1).values
        E_rel = (E_env - p_glob_prev.unsqueeze(1)).clamp(min=0.0)                            # [B, C, R]
        E_rel_excl = torch.cat([torch.zeros((B, 1, R), dtype=w_dt, device=device), E_rel[:, :-1, :]], dim=1)
        dE_glob = (E_env - torch.cat([p_glob_prev.unsqueeze(1), E_env[:, :-1, :]], dim=1)).clamp(min=0.0)

        # Update detached cross-chunk conflicting-key trace `k_conf` (strictly ||k_conf||_2 <= 1)
        with torch.no_grad():
            conf_sig = torch.sigmoid(4.0 * (z_innov - kap_3d))
            w_conf = alpha0.detach() * conf_sig
            W_conf = w_conf.sum(dim=-1, keepdim=True)
            W_ok = (alpha0.detach() * (1.0 - conf_sig)).sum(dim=-1, keepdim=True)
            u_bar = (w_conf.unsqueeze(-1) * k_ent_c.detach()).sum(dim=2) / (W_conf + 1e-4)
            flush_att = (1.0 - (pi_write.detach().mean(dim=1) * E_env[:, -1, :].detach()).sum(dim=-1)).clamp(min=0.0)
            next_k_conf = flush_att[:, None, None] * (
                torch.exp(-1.5 * W_conf - 0.15 * W_ok) * state.k_conf
                + (1.0 - torch.exp(-1.5 * W_conf)) * u_bar
            )

        # 3c. Outlier Insertion Damping (unconfirmed high-conflict outliers strictly damped, NEVER boosted!)
        omega1 = torch.rsqrt(1.0 + (z_innov / tau_rob.unsqueeze(-1)).pow(2))                 # [B, H, C] in (0, 1]
        p_glob_tok = (pi_write * E_env).sum(dim=-1).unsqueeze(1)                             # [B, 1, C]
        p_conf_shift = 1.0 - (1.0 - p_loc_tok) * (1.0 - p_glob_tok)                          # [B, H, C]
        u_out = alpha0 * torch.sigmoid(3.0 * (psi_z - kap_3d)) * (1.0 - p_conf_shift)        # [B, H, C]
        r_mult = ((1.0 - p_conf_shift) * omega1 + p_conf_shift) * (1.0 - lam_damp.unsqueeze(-1) * u_out)
        nu_new = w_base_new * r_mult                                                         # [B, H, C]

        # ---- Stage 4: Strictly Causal `(M + C)` Intra-Chunk Pool Readout ----
        haz_loc_tok = lam_slot.unsqueeze(-1).unsqueeze(-1) * r_kk * u_loc                    # [B, H, C, M]
        H_loc_excl = torch.cat(
            [torch.zeros((B, H, 1, M), dtype=w_dt, device=device), torch.cumsum(haz_loc_tok, dim=2)[:, :, :-1, :]],
            dim=2,
        )
        H_loc_end = haz_loc_tok.sum(dim=2)                                                   # [B, H, M]

        E_bank_excl = torch.einsum("bhmr,btr->bhtm", state.bank_rho, E_rel_excl)             # [B, H, C, M]
        E_bank_end = torch.einsum("bhmr,br->bhm", state.bank_rho, E_rel[:, -1, :])           # [B, H, M]

        H_bank_excl = (H_loc_excl + eta_fl * E_bank_excl).clamp(max=20.0)
        reg_q_bank = torch.einsum("btr,bhmr->bhtm", pi_read, state.bank_rho)                 # [B, H, C, M]
        W_bank = nu_bank.unsqueeze(-2) * torch.exp(-H_bank_excl) * reg_q_bank
        K_qb = torch.exp((beta * (torch.matmul(q_c, state.bank_k.transpose(-1, -2)) - 1.0)).clamp(min=-30.0, max=0.0))
        att_bank = W_bank * K_qb                                                             # [B, H, C, M]

        # Strictly-earlier intra-chunk tokens (s < t): flush confirming pre-flip tokens while preserving flip-triggering new tokens
        is_pre_rule = torch.sigmoid(4.0 * (kap_3d - psi_z))                                  # [B, H, C]: ~1 old-rule, ~0 new-rule
        E_diff_ts = (E_rel_excl.unsqueeze(2) - E_rel.unsqueeze(1)).clamp(min=0.0)            # [B, t, s, R]
        E_intra_excl = torch.einsum("bsr,btsr->bts", pi_write, E_diff_ts).unsqueeze(1) * is_pre_rule.unsqueeze(-2)
        reg_q_intra = torch.einsum("btr,bsr->bts", pi_read, pi_write).unsqueeze(1)           # [B, 1, t, s]
        W_intra = nu_new.unsqueeze(-2) * torch.exp(-(eta_fl * E_intra_excl).clamp(max=20.0)) * reg_q_intra * tril_strict
        K_qq = torch.exp((beta * (torch.matmul(q_c, k_c.transpose(-1, -2)) - 1.0)).clamp(min=-30.0, max=0.0))
        att_intra = W_intra * K_qq                                                           # [B, H, C, C]

        num = torch.matmul(att_bank, state.bank_v) + torch.matmul(att_intra, v_c)
        den = ridge + att_bank.sum(dim=-1, keepdim=True) + att_intra.sum(dim=-1, keepdim=True)
        y_c = num / den                                                                      # [B, H, C, d]

        # ---- Stage 5: Regime-Filtered Ridge-Free Canonical Fusion (Prop 2.1') + Lock L1 `ell_m` ----
        bar_pi_w = pi_write.mean(dim=1)                                                      # [B, R]
        reg_active = bar_pi_w > 0.0                                                          # [B, R]
        c_w_bank = torch.einsum("bhmr,br->bhm", state.bank_rho, bar_pi_w)                    # [B, H, M]
        dormant_bank = state.bank_active & (c_w_bank == 0.0)                                 # bit-exact dormant!

        pi_write_h = pi_write.unsqueeze(1).expand(B, H, C_act, R)
        K_aug = torch.cat([state.bank_k, k_c], dim=-2)                                       # [B, H, M + C, d]
        nu_aug = torch.cat([nu_bank, nu_new], dim=-1)                                        # [B, H, M + C]
        rho_aug = torch.cat([state.bank_rho, pi_write_h], dim=-2)                            # [B, H, M + C, R]

        S_kk_raw = torch.matmul(k_c, K_aug.transpose(-1, -2))                                # [B, H, C, M + C]
        ov_aug = torch.einsum("bcr,bhur->bhcu", pi_write, rho_aug)                           # [B, H, C, M + C]
        S_reg = S_kk_raw * ov_aug

        # Strict causal pool mask: active bank slots (u < M) or strictly earlier intra-chunk tokens (u - M < j)
        M_strict_bank = state.bank_active.unsqueeze(-2).expand(B, H, C_act, M)
        M_strict_intra = tril_strict.bool().view(1, 1, C_act, C_act).expand(B, H, C_act, C_act)
        M_strict = torch.cat([M_strict_bank, M_strict_intra], dim=-1)                        # [B, H, C, M + C]

        max_s = S_reg.masked_fill(~M_strict, -2.0).amax(dim=-1)                              # [B, H, C]
        alpha_match = ((max_s - 0.75) / 0.20).clamp(0.0, 1.0)                                # [B, H, C]
        c_canon = torch.cat([act_f, 1.0 - alpha_match], dim=-1)                              # [B, H, M + C]

        # Key-match gated ridge-free partition-of-unity fusion router (exact Prop 2.1' even at beta_0=3.13!)
        match_gate = ((S_reg - 0.75) / 0.20).clamp(0.0, 1.0)
        A_kk = M_strict.to(w_dt) * torch.exp((beta * (S_kk_raw - 1.0)).clamp(min=-30.0, max=0.0)) * nu_aug.unsqueeze(-2) * ov_aug
        w_fuse_num = A_kk * match_gate * c_canon.unsqueeze(-2)
        p_fuse = w_fuse_num / (w_fuse_num.sum(dim=-1, keepdim=True) + 1e-8)                  # [B, H, C, M + C]

        E_new_end = torch.einsum("bsr,bsr->bs", pi_write, (E_rel[:, -1:, :] - E_rel).clamp(min=0.0)).unsqueeze(1)
        H_end_new = (eta_fl * is_pre_rule * E_new_end).clamp(max=20.0)                       # [B, H, C]
        H_end_bank = (H_loc_end + eta_fl * E_bank_end).clamp(max=20.0)                       # [B, H, M]

        m_j_u = (alpha_match * nu_new * torch.exp(-H_end_new)).unsqueeze(-1) * p_fuse        # [B, H, C, M + C]

        # Fuse into existing canonical bank slots (u < M); dormant slots stay BIT-EXACT UNTOUCHED!
        log_gamma_eff = c_w_bank * torch.log(gamma.clamp(min=1e-4))                          # [B, H, M] (0 on dormant/arch!)
        gamma_eff = torch.exp(log_gamma_eff)
        nu_surv_bank = gamma_eff * torch.exp(-H_end_bank) * nu_bank
        inc_mass_bank = m_j_u[..., :M].sum(dim=-2)                                           # [B, H, M]
        nu_fused_bank = nu_surv_bank + inc_mass_bank
        v_fused_bank_raw = (
            nu_surv_bank.unsqueeze(-1) * state.bank_v + torch.matmul(m_j_u[..., :M].transpose(-1, -2), v_c)
        ) / (nu_fused_bank.unsqueeze(-1) + 1e-8)
        v_fused_bank = torch.where(inc_mass_bank.unsqueeze(-1) > 0.0, v_fused_bank_raw, state.bank_v)

        # LOCK L1: Exact shift-invariant unbounded additive log-priority update (NEVER cap ell_m by log(nu_cap)!)
        ell_surv_bank = state.bank_ell + log_gamma_eff - H_end_bank
        fuse_w_jm = (alpha_match * r_mult).unsqueeze(-1) * p_fuse[..., :M]                   # [B, H, C, M]
        has_fuse_jm = fuse_w_jm > 1e-8
        has_any_fuse = has_fuse_jm.any(dim=2)                                                # [B, H, M]
        ell_in_jm = (z_c - H_end_new).unsqueeze(-1) + self.eps_ot * torch.log(fuse_w_jm.clamp(min=1e-8))
        m_ref = torch.maximum(
            ell_surv_bank,
            ell_in_jm.masked_fill(~has_fuse_jm, -1e9).amax(dim=2),
        ).detach()
        exp_surv = torch.exp(((ell_surv_bank - m_ref) / self.eps_ot).clamp(min=-60.0, max=60.0))
        exp_in = torch.where(
            has_fuse_jm,
            torch.exp(((ell_in_jm - m_ref.unsqueeze(2)) / self.eps_ot).clamp(min=-60.0, max=60.0)),
            torch.zeros_like(ell_in_jm),
        ).sum(dim=2)
        raw_ell_bank = torch.where(
            has_any_fuse,
            m_ref + self.eps_ot * torch.log((exp_surv + exp_in).clamp(min=1e-30)),
            ell_surv_bank,
        )
        floor_ell_bank = lam_dual_slot - 25.0
        ell_bank_next = torch.where(dormant_bank, state.bank_ell, torch.maximum(raw_ell_bank, floor_ell_bank))

        s_bank_next = torch.where(
            dormant_bank,
            state.bank_s,
            (1.0 - p_loc_seq[:, :, -1, :]) * s_seq[:, :, -1, :],
        )
        c_upd_bank = torch.where(
            (inc_mass_bank > 1e-4) & (~dormant_bank),
            torch.full_like(state.bank_c_upd, chunk_idx),
            state.bank_c_upd,
        )

        # Incoming novel candidates (u = M + j): absorb any intra-chunk duplicates cleanly
        nu_alloc_j = (1.0 - alpha_match) * nu_new * torch.exp(-H_end_new)                    # [B, H, C]
        inc_mass_new = m_j_u[..., M:].sum(dim=-2)                                            # [B, H, C]
        nu_fused_new = nu_alloc_j + inc_mass_new
        v_fused_new = torch.where(
            inc_mass_new.unsqueeze(-1) > 0.0,
            (nu_alloc_j.unsqueeze(-1) * v_c + torch.matmul(m_j_u[..., M:].transpose(-1, -2), v_c))
            / (nu_fused_new.unsqueeze(-1) + 1e-8),
            v_c,
        )
        # Unbounded additive incoming log-priority (shift-invariant & outlier-damped!)
        ell_new_next = (
            z_c
            - H_end_new
            + self.eps_ot * torch.log(r_mult.clamp(min=1e-4))
            + self.eps_ot * torch.log((1.0 - alpha_match).clamp(min=1e-4))
            + self.eps_ot * torch.log1p(inc_mass_new / (nu_alloc_j + 1e-8))
        )
        new_active = alpha_match < 0.95  # exact matches (>=0.95) fused 100% in-place -> zero duplicate slots!

        # ---- Stage 6: Active-Budget Partitioned 1D Entropic OT & Selection (AP-CSTE v2) ----
        cand_ell = torch.cat([ell_bank_next, ell_new_next], dim=-1)                          # [B, H, M + C_act]
        if self.use_rb_cusum:
            surv_active_bank = state.bank_active & (
                ((eta_fl.detach() * E_bank_end.detach()) < 3.0) | (inc_mass_bank.detach() > 0.05) | dormant_bank
            )
        else:
            surv_active_bank = state.bank_active
        cand_active = torch.cat([surv_active_bank, new_active], dim=-1)
        cand_k = torch.cat([state.bank_k, k_c], dim=-2)
        cand_v = torch.cat([v_fused_bank, v_fused_new], dim=-2)
        cand_s = torch.cat([s_bank_next, torch.zeros((B, H, C_act), dtype=w_dt, device=device)], dim=-1)
        cand_rho = torch.cat([state.bank_rho, pi_write_h], dim=-2)
        cand_c_upd = torch.cat([c_upd_bank, torch.full((B, H, C_act), chunk_idx, dtype=torch.int32, device=device)], dim=-1)

        with torch.no_grad():
            slot_primary_r = state.bank_rho.argmax(dim=-1)  # [B, H, M]
            reg_has_slot = torch.zeros((B, H, R), dtype=torch.bool, device=device)
            for r_idx in range(R):
                reg_has_slot[:, :, r_idx] = (state.bank_active & (slot_primary_r == r_idx)).any(dim=-1)
            R_occ = (reg_has_slot | reg_active[:, None, :]).sum(dim=-1).clamp(min=1)  # [B, H]
            quota_dorm = (M // R_occ).clamp(min=1)                                    # [B, H]

            prot_bank = torch.zeros((B, H, M), dtype=torch.bool, device=device)
            rank_base = torch.arange(M, device=device).view(1, 1, M).expand(B, H, M)
            for r_idx in range(R):
                is_dorm_r = dormant_bank & (slot_primary_r == r_idx)
                if bool(is_dorm_r.any()):
                    score_r = torch.where(is_dorm_r, ell_bank_next.detach(), torch.full_like(ell_bank_next, -1e9))
                    order_r = torch.argsort(score_r, dim=-1, descending=True, stable=True)
                    rank_pos = torch.empty_like(order_r)
                    rank_pos.scatter_(-1, order_r, rank_base)
                    prot_bank = prot_bank | (is_dorm_r & (rank_pos < quota_dorm.unsqueeze(-1)))

            prot_mask = torch.cat([prot_bank, torch.zeros((B, H, C_act), dtype=torch.bool, device=device)], dim=-1)
            comp_mask = cand_active & (~prot_mask)
            n_prot = prot_bank.sum(dim=-1)
            M_comp = (M - n_prot).clamp(min=1)

        lam_comp, p_comp, pi_comp = _CappedSimplexDualFn.apply(
            cand_ell, comp_mask, M_comp, self.eps_ot, float(self.chunk_size)
        )

        with torch.no_grad():
            sel_score = torch.where(
                prot_mask,
                torch.full_like(cand_ell, 1e9),
                torch.where(comp_mask, cand_ell.detach(), torch.full_like(cand_ell, -1e9)),
            )
            order = torch.argsort(sel_score, dim=-1, descending=True, stable=True)
            keep_idx = order[..., :M]       # [B, H, M]
            evict_idx = order[..., M:]      # [B, H, C_act]
            keep_active = torch.gather(cand_active, -1, keep_idx)
            evict_valid = torch.gather(comp_mask, -1, evict_idx)

        idx_d = keep_idx.unsqueeze(-1).expand(-1, -1, -1, d)
        idx_r = keep_idx.unsqueeze(-1).expand(-1, -1, -1, R)
        keep_f = keep_active.unsqueeze(-1)
        next_bank_ell = torch.where(keep_active, torch.gather(cand_ell, -1, keep_idx), torch.zeros_like(state.bank_ell))
        next_bank_k = torch.where(keep_f, torch.gather(cand_k, -2, idx_d), torch.zeros_like(state.bank_k))
        next_bank_v = torch.where(keep_f, torch.gather(cand_v, -2, idx_d), torch.zeros_like(state.bank_v))
        next_bank_s = torch.where(keep_active, torch.gather(cand_s, -1, keep_idx), torch.zeros_like(state.bank_s))
        next_bank_rho = torch.where(keep_f, torch.gather(cand_rho, -2, idx_r), torch.zeros_like(state.bank_rho))
        next_bank_c_upd = torch.where(
            keep_active, torch.gather(cand_c_upd, -1, keep_idx), torch.full_like(state.bank_c_upd, -1)
        )

        # Update per-regime frozen OT dual lambda*_{h, m} (dormant regimes stay BIT-EXACT FROZEN!)
        has_comp = comp_mask.any(dim=-1)                                                     # [B, H]
        upd_r = reg_active[:, None, :] & has_comp.unsqueeze(-1)                              # [B, H, R]
        next_lam_prev = torch.where(upd_r, lam_comp.unsqueeze(-1), state.lam_prev)
        next_lam_valid = state.lam_valid | (reg_active & has_comp.any(dim=1, keepdim=True))

        # Self-reset active regime global CUSUM after edge-triggered flush (re-armed, zero amnesia!)
        F_end_reset = (1.0 - E_env[:, -1, :]) * F_seq[:, -1, :].clamp(max=self.cusum_max)
        next_cusum_F = torch.where(reg_active, F_end_reset, state.cusum_F)

        next_rb_bp: torch.Tensor | None = None
        next_rb_bm: torch.Tensor | None = None
        if self.use_rb_cusum and rb_bp_post is not None and rb_bm_post is not None:
            bp_rearm = rb_bp_post[:, -1, :] + E_env[:, -1, :] * (1.0 - rb_bp_post[:, -1, :])
            bm_rearm = rb_bm_post[:, -1, :] + E_env[:, -1, :] * (1.0 - rb_bm_post[:, -1, :])
            prev_bp = state.rb_b_pos if state.rb_b_pos is not None else torch.ones((B, R), dtype=w_dt, device=device)
            prev_bm = state.rb_b_neg if state.rb_b_neg is not None else torch.ones((B, R), dtype=w_dt, device=device)
            next_rb_bp = torch.where(reg_active, bp_rearm, prev_bp)
            next_rb_bm = torch.where(reg_active, bm_rearm, prev_bm)

        next_state = SBRMPEBFCSTEState(
            bank_k=next_bank_k,
            bank_v=next_bank_v,
            bank_ell=next_bank_ell,
            bank_s=next_bank_s,
            bank_rho=next_bank_rho,
            hmm_ell=next_hmm_ell,
            hmm_mu=next_hmm_mu,
            hmm_n=next_hmm_n,
            hmm_age=next_hmm_age,
            cusum_F=next_cusum_F,
            lam_prev=next_lam_prev,
            k_conf=next_k_conf,
            bank_active=keep_active,
            bank_c_upd=next_bank_c_upd,
            lam_valid=next_lam_valid,
            step_count=state.step_count + C_act,
            chunk_count=chunk_idx + 1,
            rb_b_pos=next_rb_bp,
            rb_b_neg=next_rb_bm,
        )

        # Diagnostics
        self._last_cusum_F = F_seq.detach()
        self._last_dE_glob = dE_glob.detach()
        self._last_E_env = E_env.detach()
        self._last_bank_s = next_bank_s.detach()
        self._last_pi_read = pi_read.detach()
        self._last_pi_write = pi_write.detach()
        self._last_u_out = u_out.detach()
        self._last_k_conf = next_k_conf.detach()

        cf_pack: dict[str, Any] | None = None
        if record_cf:
            with torch.no_grad():
                att_all = torch.cat([att_bank.detach(), att_intra.detach()], dim=-1)
                max_att, win_idx = att_all.max(dim=-1)  # [B, H, C_act]
                c_pool = torch.cat(
                    [state.bank_c_upd, torch.full((B, H, C_act), chunk_idx, dtype=torch.int32, device=device)], dim=-1
                )
                c_src_c = torch.where(
                    max_att > 0.0,
                    torch.gather(c_pool, -1, win_idx),
                    torch.full_like(win_idx, -1, dtype=torch.int32),
                )
                k_pool = torch.cat([state.bank_k.detach(), k_c.detach()], dim=-2)
                rho_pool = torch.cat([state.bank_rho.detach(), pi_write_h.detach()], dim=-2)
                k_hit_c = torch.gather(k_pool, -2, win_idx.unsqueeze(-1).expand(-1, -1, -1, d))
                rho_hit_c = torch.gather(rho_pool, -2, win_idx.unsqueeze(-1).expand(-1, -1, -1, R))

                ev_d = evict_idx.unsqueeze(-1).expand(-1, -1, -1, d)
                ev_r = evict_idx.unsqueeze(-1).expand(-1, -1, -1, R)
                ev_k_c = torch.gather(cand_k.detach(), -2, ev_d)
                ev_v_c = torch.gather(cand_v.detach(), -2, ev_d)
                ev_rho_c = torch.gather(cand_rho.detach(), -2, ev_r)
                ev_p_c = torch.gather(p_comp.detach(), -1, evict_idx)

            cf_pack = {
                "cand_ell": cand_ell,
                "D_c": den.detach(),
                "y_det": y_c.detach(),
                "q_det": q_c.detach(),
                "c_src": c_src_c,
                "k_hit": k_hit_c,
                "rho_hit": rho_hit_c,
                "pi_read": pi_read.detach(),
                "ev_k": ev_k_c,
                "ev_v": ev_v_c,
                "ev_rho": ev_rho_c,
                "ev_valid": evict_valid,
                "ev_p": ev_p_c,
                "ev_idx": evict_idx,
                "pi_ot": pi_comp.detach(),
            }

        return y_c, next_state, cf_pack

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Chunk-recurrent parallel forward with exact `O(T * M * D)` AP-CSTE v2 counterfactual backward."""
        B, T, D = u.shape
        H, d, M, C, R = self.n_heads, self.head_dim, self.epi_bank_size, self.chunk_size, self.n_regimes
        w_dt = _work_dtype(u.dtype)
        device = u.device
        N_c = math.ceil(T / C)

        # Lock L1: Draw Priority-Sampling uniforms strictly OUTSIDE any chunk/checkpoint recomputation!
        need_cf = torch.is_grad_enabled() and N_c > 1
        U_ps = (
            (1.0 - torch.rand((B, H, T), dtype=torch.float32, device=device)).clamp(min=2.0 ** -24)
            if need_cf
            else None
        )

        q_ent, k_ent, q_ctx_raw, k_ctx_raw, v_all, g_sig, z_all, c_dir, s_tilde = self._project(u)
        state = self.init_state(B, device, u.dtype)

        ys: list[torch.Tensor] = []
        ell_taps: list[torch.Tensor] = []
        D_list: list[torch.Tensor] = []
        yd_list: list[torch.Tensor] = []
        qd_list: list[torch.Tensor] = []
        csrc_list: list[torch.Tensor] = []
        khit_list: list[torch.Tensor] = []
        rhohit_list: list[torch.Tensor] = []
        piread_list: list[torch.Tensor] = []
        evk_list: list[torch.Tensor] = []
        evv_list: list[torch.Tensor] = []
        evrho_list: list[torch.Tensor] = []
        evval_list: list[torch.Tensor] = []
        evp_list: list[torch.Tensor] = []
        evidx_list: list[torch.Tensor] = []
        piot_list: list[torch.Tensor] = []

        F_hist: list[torch.Tensor] = []
        dE_hist: list[torch.Tensor] = []
        E_hist: list[torch.Tensor] = []
        pr_hist: list[torch.Tensor] = []
        pw_hist: list[torch.Tensor] = []
        uout_hist: list[torch.Tensor] = []

        for ci in range(N_c):
            t0 = ci * C
            t1 = min(T, t0 + C)
            c_act = t1 - t0
            y_c, state, cf_pack = self._step_chunk(
                q_ent[:, :, t0:t1, :],
                k_ent[:, :, t0:t1, :],
                q_ctx_raw[:, :, t0:t1, :],
                k_ctx_raw[:, :, t0:t1, :],
                v_all[:, :, t0:t1, :],
                z_all[:, :, t0:t1],
                c_dir[:, t0:t1, :],
                s_tilde[:, t0:t1],
                state,
                record_cf=need_cf,
            )
            ys.append(y_c)
            if self._last_cusum_F is not None:
                F_hist.append(self._last_cusum_F)
                dE_hist.append(self._last_dE_glob)
                E_hist.append(self._last_E_env)
                pr_hist.append(self._last_pi_read)
                pw_hist.append(self._last_pi_write)
                uout_hist.append(self._last_u_out)

            if need_cf and cf_pack is not None:
                pad_c = C - c_act
                cand_ell_c = cf_pack["cand_ell"]
                pi_ot_c = cf_pack["pi_ot"]
                if pad_c > 0:
                    cand_ell_c = F.pad(cand_ell_c, (0, pad_c), value=0.0)
                    pi_ot_c = F.pad(pi_ot_c, (0, pad_c), value=0.0)
                    ev_k_c = F.pad(cf_pack["ev_k"], (0, 0, 0, pad_c), value=0.0)
                    ev_v_c = F.pad(cf_pack["ev_v"], (0, 0, 0, pad_c), value=0.0)
                    ev_rho_c = F.pad(cf_pack["ev_rho"], (0, 0, 0, pad_c), value=0.0)
                    ev_val_c = F.pad(cf_pack["ev_valid"], (0, pad_c), value=False)
                    ev_p_c = F.pad(cf_pack["ev_p"], (0, pad_c), value=0.0)
                    ev_i_c = F.pad(cf_pack["ev_idx"], (0, pad_c), value=0)
                else:
                    ev_k_c = cf_pack["ev_k"]
                    ev_v_c = cf_pack["ev_v"]
                    ev_rho_c = cf_pack["ev_rho"]
                    ev_val_c = cf_pack["ev_valid"]
                    ev_p_c = cf_pack["ev_p"]
                    ev_i_c = cf_pack["ev_idx"]

                ell_taps.append(cand_ell_c)
                D_list.append(cf_pack["D_c"])
                yd_list.append(cf_pack["y_det"])
                qd_list.append(cf_pack["q_det"])
                csrc_list.append(cf_pack["c_src"])
                khit_list.append(cf_pack["k_hit"])
                rhohit_list.append(cf_pack["rho_hit"])
                piread_list.append(cf_pack["pi_read"])
                evk_list.append(ev_k_c)
                evv_list.append(ev_v_c)
                evrho_list.append(ev_rho_c)
                evval_list.append(ev_val_c)
                evp_list.append(ev_p_c)
                evidx_list.append(ev_i_c)
                piot_list.append(pi_ot_c)

        if F_hist:
            self._last_cusum_F = torch.cat(F_hist, dim=1)
            self._last_dE_glob = torch.cat(dE_hist, dim=1)
            self._last_E_env = torch.cat(E_hist, dim=1)
            self._last_pi_read = torch.cat(pr_hist, dim=1)
            self._last_pi_write = torch.cat(pw_hist, dim=1)
            self._last_u_out = torch.cat(uout_hist, dim=2)

        y_all = torch.cat(ys, dim=2)  # [B, H, T, d]

        if need_cf and U_ps is not None:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                with torch.no_grad():
                    beta_det = F.softplus(self.epi_beta_raw.detach().to(w_dt)) + 1.0
                    gamma_det = self.effective_chunk_decay(w_dt).detach()
                    log_gamma_tilde = torch.log(gamma_det.clamp(min=1e-4)) / self.eps_ot  # [1, H, 1]
                cf_meta = {
                    "D_all": torch.cat(D_list, dim=2),
                    "y_det": torch.cat(yd_list, dim=2),
                    "q_det": torch.cat(qd_list, dim=2),
                    "c_src": torch.cat(csrc_list, dim=2),
                    "k_hit": torch.cat(khit_list, dim=2),
                    "rho_hit": torch.cat(rhohit_list, dim=2),
                    "pi_read": torch.cat(piread_list, dim=1),
                    "U_ps": U_ps,
                    "ev_k": torch.stack(evk_list, dim=2),
                    "ev_v": torch.stack(evv_list, dim=2),
                    "ev_rho": torch.stack(evrho_list, dim=2),
                    "ev_valid": torch.stack(evval_list, dim=2),
                    "ev_p": torch.stack(evp_list, dim=2),
                    "ev_idx": torch.stack(evidx_list, dim=2),
                    "pi_ot": torch.stack(piot_list, dim=2),
                    "beta": beta_det,
                    "log_gamma_tilde": log_gamma_tilde,
                    "tau_ow": self.tau_ow,
                    "nu_max": self.nu_max,
                    "eps_ot": self.eps_ot,
                    "M": M,
                    "C": C,
                    "M_q": self.priority_bank_size,
                }
                y_all = _CounterfactualAdjointTap.apply(y_all, torch.stack(ell_taps, dim=2), cf_meta)

        y_out = self.o_norm(y_all.to(self.o_norm.weight.dtype)).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y_out * g_sig.to(y_out.dtype))

    @torch.no_grad()
    def forward_streaming_chunk(
        self,
        u_chunk: torch.Tensor,
        state: SBRMPEBFCSTEState,
    ) -> tuple[torch.Tensor, SBRMPEBFCSTEState]:
        """Advance `O(1)` streaming state by `u_chunk` (`[B, C_act, D]`), sub-chunked at `chunk_size` for exact parity."""
        B, C_act, D = u_chunk.shape
        C = self.chunk_size
        q_ent, k_ent, q_ctx_raw, k_ctx_raw, v_all, g_sig, z_all, c_dir, s_tilde = self._project(u_chunk)
        cur_state = state
        ys: list[torch.Tensor] = []
        with torch.amp.autocast(device_type=u_chunk.device.type, enabled=False):
            for start in range(0, C_act, C):
                end = min(C_act, start + C)
                y_c, cur_state, _ = self._step_chunk(
                    q_ent[:, :, start:end, :],
                    k_ent[:, :, start:end, :],
                    q_ctx_raw[:, :, start:end, :],
                    k_ctx_raw[:, :, start:end, :],
                    v_all[:, :, start:end, :],
                    z_all[:, :, start:end],
                    c_dir[:, start:end, :],
                    s_tilde[:, start:end],
                    cur_state,
                    record_cf=False,
                )
                ys.append(y_c)
        y_all = torch.cat(ys, dim=2)
        y_out = self.o_norm(y_all.to(self.o_norm.weight.dtype)).transpose(1, 2).contiguous().view(B, C_act, D)
        return self.o_proj(y_out * g_sig.to(y_out.dtype)), cur_state


__all__ = [
    "SBRMPEBFCSTEState",
    "SBRMPEBFCSTELayer",
    "clone_sbrm_cste_state",
    "count_sbrm_cste_live_state_floats",
    "cusum_3tuple_monoid_scan",
    "entmax15",
    "lindley_cusum_scan",
    "linear_affine_scan",
    "rb_cusum_chunk",
    "solve_capped_simplex_dual_masked",
]
