"""Phase 8 Track A Flagship #2: `BayesDelta-SR v2` + Optional Final-Layer `ATCDLogitHead` (`ATCD-Head`).

Implements the mathematically locked Iso-State Two-Pass Robust Kalman-Delta Filter (`BayesDelta-SR v2`)
and Pure-Token Causal Action Inversion Readout (`ATCD-Head`) from:
  - `docs/28_phase8_pure_math_blueprint.md` (Tier 2 Flagship #2 + Lock L6)
  - `docs/phase8_math_research/dir1_surprise_revision.md` (§1 & §4)
  - `scripts/phase8/math_verify/verify_dir1_math.py` (Suites 2 & 4)

Mandatory Mathematical Locks Enforced:
  1. **Telescoping Edge-Triggered Flush Impulse (Zero Post-Flip Amnesia Deadlock)**:
     Uses strictly edge-triggered `u_flush = F.relu(p_flip[t] - p_flip[t-1])` driven by doubly-clamped
     Huber-CUSUM (`S in [0, 6.0]`) via exact O(log2 C) 3-tuple associative monoid scan. On a silent
     regime shift `A -> B`, `M_t` and `Sigma_t` flush ONCE and immediately lock onto Regime B
     (`u_flush -> 0.0`, `cos(M k, v_B) -> 1.0`) with zero self-amnesia.
  2. **Cross-Chunk `CE-1b` Distinct-Key Guard (`d_dist` & `k_conf`) + Pass-1 `no_grad` + `K_sig` Detach**:
     Tracks strictly detached conflicting-key trace `k_conf` (`||k_conf||_2 <= 1`) separating localized
     1-2 key exceptions (`CE-1b`: zero global flush, localized directional deflation `lambda_loc`) from
     multi-key global silent shifts (`>= 6/8` flip). Pass 1 executes under `torch.no_grad()` and Pass-2
     precision congruence detaches `K_sig = K_c.detach()` so all Bayesian/CUSUM scalars and projections
     receive clean finite Step-0 gradients while matching sequential PSD recurrence `< 1e-5`.
  3. **Exact Two-Sided Householder-WY Congruence + Lossless Iso-State Packing**:
     Merged single-RHS lower solve `(I + L_delta)[K_bar, M_tri]` + backward upper solve `(I + U_delta) K_tilde`
     yields exact symmetric PSD `Sigma_t` updates with `||(I + A_tilde)^-1||_inf <= 1 + (C-1)*beta_max`.
     Streaming state packs exact symmetric lower triangle `Sigma_tril` (`d*(d+1)//2` floats, lossless)
     and exact linear-projected context trace `c = W_cd c_t` (`r_c` floats, algebraically identical),
     keeping live state strictly `<= 1,600` floats/layer at `d=64, H=4` and `<= 5,248` at `d=128, H=4`.
  4. **Optional Final-Layer `ATCDLogitHead` (Lock L6)**:
     Pure vocab-centered consequent map `W_v (e_hat - e_bar)` (zero frozen `mu_obs` buffer), soft
     multi-lag cause-key latch via O(log T) log-space associative scan, double-blind write intent
     `eta_base(h_{t-2})`, pinned group-0 identity rotation `R(theta_0) === I`, exact 2-GEMM WY adjoint
     pullback `M_t^T g_t`, archival-safe 3-way mode gate, and folded single-GEMM tied-`E_hat^T` logits.
  5. **Opt-In Asymmetric Refractory-Budget CUSUM (`use_rb_cusum=True`, Theorem 2) & `C_sub=8` Lock**:
     `use_rb_cusum=False` (default) is bit-identical to Stage A1. Setting `use_rb_cusum=True` adds
     `+2` FP32 reservoir floats `(b^+, b^-) in [0, 1]^2` per group coupled to the deadzoned context
     input gate `s_tilde = [1 - rho_t - 0.25]_+ / 0.75` (Repair S3 `1e-2` train-only STE leak) +
     `8 * W_SWA` passive refill via exact O(log2 C) parallel linear-affine + 3-tuple scans, curing
     both multi-chunk `1D-ARC` Exam 4 false flushes (`0%`) and Exam 1 background-pixel drainage.
     Sub-chunk size is locked to `C_sub = min(chunk_size, 8)` so `||(I + A_tilde)^-1||_inf <= 7.86`.
  6. **Zero Auxiliary Loss**:
     `aux_probe_loss()` returns a zero scalar tensor with `requires_grad=False`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Scalar Parameter Transform Helpers & Lossless Symmetric Packing
# ---------------------------------------------------------------------------

def _inv_sigmoid(y: float) -> float:
    yc = min(1.0 - 1e-6, max(1e-6, float(y)))
    return math.log(yc / (1.0 - yc))


def _inv_softplus(y: float) -> float:
    yc = max(1e-6, float(y))
    if yc > 20.0:
        return yc
    return math.log(math.expm1(yc))


def _pack_sym_tril(mat: torch.Tensor, tril_rows: torch.Tensor, tril_cols: torch.Tensor) -> torch.Tensor:
    """Losslessly pack symmetric matrix `[..., d, d]` into lower-triangular vector `[..., d*(d+1)//2]`."""
    return mat[..., tril_rows, tril_cols].contiguous()


def _unpack_sym_tril(
    tril_vec: torch.Tensor, d: int, tril_rows: torch.Tensor, tril_cols: torch.Tensor
) -> torch.Tensor:
    """Losslessly unpack lower-triangular vector `[..., d*(d+1)//2]` into symmetric `[..., d, d]`."""
    out = tril_vec.new_zeros((*tril_vec.shape[:-1], d, d))
    out[..., tril_rows, tril_cols] = tril_vec
    out[..., tril_cols, tril_rows] = tril_vec
    return out


# ---------------------------------------------------------------------------
# Parallel Associative Scans & Exact Chunkwise WY Operators (FP32)
# ---------------------------------------------------------------------------

def _gated_ema_scan_logspace(
    log_a: torch.Tensor,       # [..., T] fp32 (<= 0)
    x_in: torch.Tensor,        # [..., T, F] fp32
    init_state: torch.Tensor,  # [..., F] fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact depth-ceil(log2 T) associative scan for `z_t = exp(log_a_t) * z_{t-1} + x_in_t`.

    Uses the log-space monoid:
        (log a1, b1) o (log a2, b2) = (log a1 + log a2, exp(clamp(log a2, -60)) * b1 + b2)
    Returns `(z_prev [..., T, F], z_curr [..., T, F], z_last [..., F])` in fp32.
    """
    T = log_a.shape[-1]
    a = log_a.clamp(min=-60.0, max=0.0)
    b = x_in

    step = 1
    while step < T:
        a_prev = a[..., :-step]
        b_prev = b[..., :-step, :]
        a_cur = a[..., step:]
        b_cur = b[..., step:, :]
        new_a = (a_prev + a_cur).clamp(min=-60.0, max=0.0)
        new_b = torch.exp(a_cur).unsqueeze(-1) * b_prev + b_cur
        a = torch.cat([a[..., :step], new_a], dim=-1)
        b = torch.cat([b[..., :step, :], new_b], dim=-2)
        step *= 2

    z_curr = torch.exp(a).unsqueeze(-1) * init_state.unsqueeze(-2) + b
    z_prev = torch.cat([init_state.unsqueeze(-2), z_curr[..., :-1, :]], dim=-2)
    z_last = z_curr[..., -1, :]
    return z_prev, z_curr, z_last


def _cusum_3tuple_parallel(delta: torch.Tensor, s0: torch.Tensor, s_max: float) -> torch.Tensor:
    """Exact depth-ceil(log2 C) 3-tuple associative monoid scan for doubly-clamped Page's CUSUM.

    Computes `S_i = clip(S_{i-1} + delta_i, 0, s_max)` for `i = 0 .. C-1` with exact associativity
    (Theorem 1.1(a)):
        (d1, l1, u1) o (d2, l2, u2) = (d1 + d2, clip_{[l2, u2]}(l1 + d2), clip_{[l2, u2]}(u1 + d2))

    Args:
        delta: `[..., C]` fp32 increments.
        s0: `[...]` fp32 prior CUSUM state entering the chunk.
        s_max: Upper clamp ceiling `S_max` (default 6.0).
    Returns:
        S_seq: `[..., C]` fp32 sequence of CUSUM values.
    """
    C = delta.shape[-1]
    d = delta
    lo = torch.zeros_like(delta)
    hi = torch.full_like(delta, float(s_max))
    step = 1
    while step < C:
        d_prev = d[..., :-step]
        lo_prev = lo[..., :-step]
        hi_prev = hi[..., :-step]
        d_cur = d[..., step:]
        lo_cur = lo[..., step:]
        hi_cur = hi[..., step:]
        new_d = d_prev + d_cur
        new_lo = (lo_prev + d_cur).clamp(min=lo_cur, max=hi_cur)
        new_hi = (hi_prev + d_cur).clamp(min=lo_cur, max=hi_cur)
        d = torch.cat([d[..., :step], new_d], dim=-1)
        lo = torch.cat([lo[..., :step], new_lo], dim=-1)
        hi = torch.cat([hi[..., :step], new_hi], dim=-1)
        step *= 2
    return (s0.unsqueeze(-1) + d).clamp(min=lo, max=hi)


def _linear_affine_scan_parallel(
    a: torch.Tensor,   # [..., C] fp32/fp64
    c: torch.Tensor,   # [..., C] fp32/fp64
    b0: torch.Tensor,  # [...] fp32/fp64
) -> torch.Tensor:
    """Exact depth-ceil(log2 C) associative scan for `b_t = a_t * b_{t-1} + c_t` (zero token loops)."""
    C = a.shape[-1]
    aa = a
    cc = c
    step = 1
    while step < C:
        a_prev = aa[..., :-step]
        c_prev = cc[..., :-step]
        a_cur = aa[..., step:]
        c_cur = cc[..., step:]
        new_a = a_cur * a_prev
        new_c = a_cur * c_prev + c_cur
        aa = torch.cat([aa[..., :step], new_a], dim=-1)
        cc = torch.cat([cc[..., :step], new_c], dim=-1)
        step *= 2
    return aa * b0.unsqueeze(-1) + cc


def rb_cusum_chunk_parallel(
    delta_raw: torch.Tensor,  # [..., C] signed raw CUSUM evidence
    salience: torch.Tensor,   # [..., C] in [0, 1] deadzoned boundary salience s_tilde_t
    s_prev: torch.Tensor,     # [...] prior CUSUM state S_{t0-1}
    bp_prev: torch.Tensor,    # [...] prior positive refractory budget b^+_{t0-1} in [0, 1]
    bm_prev: torch.Tensor,    # [...] prior negative refractory budget b^-_{t0-1} in [0, 1]
    *,
    delta_plus: float = 1.00,
    tau_plus: float = 0.50,
    delta_minus: float = 0.35,
    tau_minus: float = 0.50,
    gamma_inh: float = 4.0,
    w_swa: float = 72.0,
    s_max: float = 6.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(log2 C) chunk-parallel Asymmetric Refractory-Budget CUSUM (`RB-CUSUM`, Theorem 2).

    Decouples burst ceiling (`delta_plus=1.00, delta_minus=0.35`) from saturation rate (`tau=0.50`)
    with conflict-inhibited negative drift (`gamma_inh=4.0`) and `8 * W_SWA` slow passive refill.
    Returns `(S_vec [..., C], bp_next [...], bm_next [...])`.
    """
    d_pos = F.relu(delta_raw)
    d_neg = F.relu(-delta_raw)

    r_base = 1.0 - math.exp(-1.0 / (8.0 * max(1.0, float(w_swa))))
    no_pos = (d_pos.detach() <= 1e-8).to(delta_raw.dtype)
    # Mathematically strictly in [0, 1] whenever salience in [0, 1]; avoids zero-gradient clamp deadzone on STE!
    r_ref = salience + (1.0 - salience) * no_pos * r_base
    one_m_r = 1.0 - r_ref

    neg_dp = (-d_pos / float(tau_plus)).clamp(min=-60.0)
    decay_p = torch.exp(neg_dp)
    a_p = one_m_r * decay_p
    c_p = r_ref * decay_p
    bp_post = _linear_affine_scan_parallel(a_p, c_p, bp_prev)
    bp_lag = torch.cat([bp_prev.unsqueeze(-1), bp_post[..., :-1]], dim=-1)
    bp_pre = one_m_r * bp_lag + r_ref

    neg_inh = (-float(gamma_inh) * d_pos).clamp(min=-60.0)
    neg_dm = (-d_neg / float(tau_minus)).clamp(min=-60.0)
    inh = torch.exp(neg_inh)
    decay_m = torch.exp((neg_inh + neg_dm).clamp(min=-60.0))
    a_m = one_m_r * decay_m
    c_m = r_ref * decay_m
    bm_post = _linear_affine_scan_parallel(a_m, c_m, bm_prev)
    bm_lag = torch.cat([bm_prev.unsqueeze(-1), bm_post[..., :-1]], dim=-1)
    bm_pre = one_m_r * bm_lag + r_ref
    bm_inh = bm_pre * inh

    inc_pos = bp_pre * float(delta_plus) * (-torch.expm1(neg_dp))
    inc_neg = bm_inh * float(delta_minus) * (-torch.expm1(neg_dm))
    S_vec = _cusum_3tuple_parallel(inc_pos - inc_neg, s_prev, s_max)
    return S_vec, bp_post[..., -1], bm_post[..., -1]


def _wy_mean_chunk(
    M_prev: torch.Tensor,     # [..., d, d] fp32
    K_c: torch.Tensor,        # [..., C, d] fp32 (unit keys)
    V_c: torch.Tensor,        # [..., C, d] fp32
    Q_c: torch.Tensor,        # [..., C, d] fp32
    log_alpha: torch.Tensor,  # [..., C] fp32 (<= 0)
    beta: torch.Tensor,       # [..., C] fp32 in (0, 0.98]
    *,
    I_C: torch.Tensor | None = None,
    tril0: torch.Tensor | None = None,
    tril_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact chunkwise Gated DeltaNet WY update & causal readout in FP32.

    Matches sequential recurrence:
        M_t = alpha_t * (M_{t-1} - beta_t * (M_{t-1} k_t) k_t^T) + beta_t * v_t k_t^T
        y_t = M_t q_t
    Returns `(Y [..., C, d], M_next [..., d, d], U [..., C, d], L [..., C], Gamma [..., C, C])`.
    """
    C = K_c.shape[-2]
    dtype, device = K_c.dtype, K_c.device
    if I_C is None:
        I_C = torch.eye(C, dtype=dtype, device=device)
    if tril0 is None:
        tril0 = torch.tril(torch.ones((C, C), dtype=dtype, device=device))
    if tril_s is None:
        tril_s = torch.tril(torch.ones((C, C), dtype=dtype, device=device), diagonal=-1)

    L = torch.cumsum(log_alpha, dim=-1)  # [..., C]
    L_diff = (L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-60.0, max=0.0)
    Gamma = torch.exp(L_diff) * tril0
    KK = torch.matmul(K_c, K_c.transpose(-1, -2))
    A = (beta.unsqueeze(-1) * (KK * Gamma)) * tril_s

    e_L = torch.exp(L.clamp(min=-60.0))
    rhs = beta.unsqueeze(-1) * (V_c - e_L.unsqueeze(-1) * torch.matmul(K_c, M_prev.transpose(-1, -2)))
    U = torch.linalg.solve_triangular(I_C + A, rhs, upper=False, unitriangular=True)

    QK = torch.matmul(Q_c, K_c.transpose(-1, -2))
    Y = e_L.unsqueeze(-1) * torch.matmul(Q_c, M_prev.transpose(-1, -2)) + torch.matmul(QK * Gamma, U)

    e_end = torch.exp((L[..., -1:] - L).clamp(min=-60.0, max=0.0))
    e_tot = torch.exp(L[..., -1].clamp(min=-60.0)).unsqueeze(-1).unsqueeze(-1)
    M_next = e_tot * M_prev + torch.matmul((e_end.unsqueeze(-1) * U).transpose(-1, -2), K_c)
    return Y, M_next, U, L, Gamma


def _apply_block_rot(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply exact 2x2 block rotation `R(theta) in SO(d)`.

    Args:
        x: `[..., d]` with even `d`.
        theta: `[..., d // 2]` rotation angles.
    """
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    c = torch.cos(theta)
    s = torch.sin(theta)
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    return torch.stack((y0, y1), dim=-1).flatten(-2)


# ---------------------------------------------------------------------------
# Streaming State Dataclasses, Deep Cloner & Exact Float Counter
# ---------------------------------------------------------------------------

@dataclass
class BayesDeltaSRv2State:
    """Exact O(1) FP32 streaming state for `BayesDeltaSRv2Layer`.

    `Sigma_tril` stores the exact lossless lower triangle (`d*(d+1)//2` floats) of symmetric PSD
    `Sigma_t in S_+^{G x d x d}`, and `c` stores the exact linear-projected gated context trace
    `W_cd c_t in R^{r_c}` (algebraically identical to `W_cd (rho_t c_{t-1} + (1 - rho_t) u_t)`).
    When `use_rb_cusum=True`, `rb_bp` and `rb_bm` store the `+2` FP32 refractory budgets per group.
    """

    M: torch.Tensor                  # [B, H, d, d] fp32
    Sigma_tril: torch.Tensor         # [B, G, d*(d+1)//2] fp32
    S: torch.Tensor                  # [B, G] fp32
    c: torch.Tensor                  # [B, r_c] fp32
    k_conf: torch.Tensor             # [B, G, d] fp32
    step_count: int = 0
    rb_bp: torch.Tensor | None = None  # [B, G] fp32 (init 1.0 when use_rb_cusum=True)
    rb_bm: torch.Tensor | None = None  # [B, G] fp32 (init 1.0 when use_rb_cusum=True)


@dataclass
class ATCDHeadState:
    """Exact O(1) FP32 streaming state for final-layer `ATCDLogitHead`."""

    k_reg: torch.Tensor     # [B, G, d] fp32 (soft multi-lag latched cause key)
    h_prev: torch.Tensor    # [B, D] fp32 (previous token hidden state for r_t & h_{t-2})
    eta_next: torch.Tensor  # [B, G] fp32 (double-blind write intent prepared from h_{t-2})
    step_count: int = 0


def clone_bayes_delta_state(state: Any) -> Any:
    """Deep-clone `BayesDeltaSRv2State`, `ATCDHeadState`, or nested state containers."""
    if state is None or isinstance(state, (int, float, bool, str)):
        return state
    if isinstance(state, torch.Tensor):
        return state.clone()
    if isinstance(state, BayesDeltaSRv2State):
        return BayesDeltaSRv2State(
            M=state.M.clone(),
            Sigma_tril=state.Sigma_tril.clone(),
            S=state.S.clone(),
            c=state.c.clone(),
            k_conf=state.k_conf.clone(),
            step_count=int(state.step_count),
            rb_bp=None if state.rb_bp is None else state.rb_bp.clone(),
            rb_bm=None if state.rb_bm is None else state.rb_bm.clone(),
        )
    if isinstance(state, ATCDHeadState):
        return ATCDHeadState(
            k_reg=state.k_reg.clone(),
            h_prev=state.h_prev.clone(),
            eta_next=state.eta_next.clone(),
            step_count=int(state.step_count),
        )
    if isinstance(state, tuple):
        return tuple(clone_bayes_delta_state(x) for x in state)
    if isinstance(state, list):
        return [clone_bayes_delta_state(x) for x in state]
    if isinstance(state, dict):
        return {k: clone_bayes_delta_state(v) for k, v in state.items()}
    raise TypeError(f"Unsupported state type for clone_bayes_delta_state: {type(state)!r}")


def count_bayes_delta_live_state_floats(state: Any) -> int:
    """Count exact live floating-point elements in a `BayesDeltaSRv2State` / `ATCDHeadState` tree."""
    if state is None or isinstance(state, (int, float, bool, str)):
        return 0
    if isinstance(state, torch.Tensor):
        return int(state.numel()) if state.is_floating_point() else 0
    if isinstance(state, BayesDeltaSRv2State):
        total = (
            state.M.numel()
            + state.Sigma_tril.numel()
            + state.S.numel()
            + state.c.numel()
            + state.k_conf.numel()
        )
        if state.rb_bp is not None:
            total += state.rb_bp.numel()
        if state.rb_bm is not None:
            total += state.rb_bm.numel()
        return int(total)
    if isinstance(state, ATCDHeadState):
        return int(state.k_reg.numel() + state.h_prev.numel() + state.eta_next.numel())
    if isinstance(state, (tuple, list)):
        return sum(count_bayes_delta_live_state_floats(x) for x in state)
    if isinstance(state, dict):
        return sum(count_bayes_delta_live_state_floats(v) for v in state.values())
    raise TypeError(f"Unsupported state type for count_bayes_delta_live_state_floats: {type(state)!r}")


# ---------------------------------------------------------------------------
# Flagship #2 Core Mixer: BayesDeltaSRv2Layer
# ---------------------------------------------------------------------------

class BayesDeltaSRv2Layer(nn.Module):
    """Flagship #2: `BayesDelta-SR v2` Iso-State Two-Pass Robust Kalman-Delta Filter.

    Drop-in Track A sequence mixer matching `TrackABlock` / `Stage2` API with zero auxiliary loss,
    exact `forward()` vs `forward_streaming_chunk()` parity, BF16-autocast safety (FP32 recurrent
    state & Householder-WY solves), and strict Iso-State / parameter parity across Stage A1 (`d=64`)
    and Stage A2 (`d=128`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 32,
        iso_state: bool = False,
        n_groups: int | None = None,
        c_huber: float = 2.0,
        cusum_max: float = 6.0,
        use_rb_cusum: bool = False,
        window_size: int = 72,
        rb_delta_plus: float = 1.00,
        rb_tau_plus: float = 0.50,
        rb_delta_minus: float = 0.35,
        rb_tau_minus: float = 0.50,
        rb_gamma_inh: float = 4.0,
        rb_tau_s: float = 0.25,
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
        self.c_huber = float(c_huber)
        self.cusum_max = float(cusum_max)
        self.use_rb_cusum = bool(use_rb_cusum)
        self.window_size = int(window_size)
        self.rb_delta_plus = float(rb_delta_plus)
        self.rb_tau_plus = float(rb_tau_plus)
        self.rb_delta_minus = float(rb_delta_minus)
        self.rb_tau_minus = float(rb_tau_minus)
        self.rb_gamma_inh = float(rb_gamma_inh)
        self.rb_tau_s = float(rb_tau_s)
        self._capacity_scale: float = 1.0

        # Group count G: iso_state=True uses G=1; iso_state=False uses G=H//2 (GQA-2) when even & >=4.
        if n_groups is not None:
            G = int(n_groups)
            if G < 1 or G > self.n_heads or (self.n_heads % G != 0):
                raise ValueError(f"n_groups ({G}) must divide n_heads ({self.n_heads})")
        elif self.iso_state:
            G = 1
        else:
            G = (self.n_heads // 2) if (self.n_heads >= 4 and self.n_heads % 2 == 0) else 1
        self.n_groups = G
        self.heads_per_group = self.n_heads // self.n_groups

        # Scaling lock (Theorem 1.1(b') / Trap #2): C_sub = min(chunk_size, 8) caps ||(I + A)^-1||_inf <= 7.86.
        self.sub_chunk_size = min(self.chunk_size, 8)

        self.ctx_rank = max(12, self.d_model // 5)
        self._sym_tril_size = self.head_dim * (self.head_dim + 1) // 2

        # 1. Data-dependent gated context trace projections (exact linear-projected scan)
        self.rho_proj = nn.Linear(self.d_model, 1, bias=True)
        self.ctx_down = nn.Linear(self.d_model, self.ctx_rank, bias=False)
        self.ctx_norm = nn.RMSNorm(self.ctx_rank, eps=1e-5)

        # 2. Q, V, G (H heads) and grouped K (G groups) + context-bound key/query fusion
        self.qvg_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_groups * self.head_dim, bias=False)
        self.q_ctx_proj = nn.Linear(self.ctx_rank, self.d_model, bias=False)
        self.k_ctx_proj = nn.Linear(self.ctx_rank, self.n_groups * self.head_dim, bias=False)

        # 3. Base retention & write-intent projections per precision group
        self.alpha_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        self.eta_proj = nn.Linear(self.d_model, self.n_groups, bias=True)

        # 4. Output norm & projection
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # 5. Bounded OOD-safe Bayesian & CUSUM 1D scalar parameters (shape=(G,) -> weight_decay == 0.0!)
        #    lambda_0 === 1.0 (fixed, eliminates sigma_ale^2 - lambda_0 collinearity)
        self.sig_ale2_logit = nn.Parameter(torch.full((self.n_groups,), _inv_sigmoid((0.50 - 0.15) / 1.85)))
        self.tau_rob_logit = nn.Parameter(torch.full((self.n_groups,), _inv_sigmoid((1.00 - 0.50) / 1.50)))
        self.lam_loc_logit = nn.Parameter(torch.full((self.n_groups,), _inv_sigmoid((0.30 - 0.10) / 0.30)))
        self.cusum_kappa_logit = nn.Parameter(torch.full((self.n_groups,), _inv_sigmoid((0.72 - 0.20) / 1.30)))
        h_init = 1.25 if self.use_rb_cusum else 2.20
        sharp_init = 10.0 if self.use_rb_cusum else 2.50
        self.cusum_h_logit = nn.Parameter(torch.full((self.n_groups,), _inv_sigmoid((h_init - 0.50) / 3.50)))
        self.cusum_sharp_raw = nn.Parameter(torch.full((self.n_groups,), _inv_softplus(sharp_init - 1.0)))
        self.lam_rst_raw = nn.Parameter(torch.full((self.n_groups,), _inv_softplus(3.00)))      # 0.5 + 3.0 = 3.5

        # Non-persistent index & triangular mask buffers (zero state_dict bloat, zero per-chunk allocs)
        tril_idx = torch.tril_indices(self.head_dim, self.head_dim)
        self.register_buffer("_tril_rows", tril_idx[0], persistent=False)
        self.register_buffer("_tril_cols", tril_idx[1], persistent=False)
        C_sub = self.sub_chunk_size
        self.register_buffer("_I_sub", torch.eye(C_sub, dtype=torch.float32), persistent=False)
        self.register_buffer("_tril0_sub", torch.tril(torch.ones((C_sub, C_sub), dtype=torch.float32)), persistent=False)
        self.register_buffer(
            "_tril_s_sub", torch.tril(torch.ones((C_sub, C_sub), dtype=torch.float32), diagonal=-1), persistent=False
        )
        self.register_buffer(
            "_triu_s_sub", torch.triu(torch.ones((C_sub, C_sub), dtype=torch.float32), diagonal=1), persistent=False
        )

        # Standard Track A linear init + locked bias defaults
        self._init_weights()

        # Non-persistent detached diagnostics
        self._last_cusum_S: torch.Tensor | None = None
        self._last_p_flip: torch.Tensor | None = None
        self._last_u_flush: torch.Tensor | None = None
        self._last_z_innov: torch.Tensor | None = None
        self._last_d_dist: torch.Tensor | None = None
        self._last_k_conf: torch.Tensor | None = None
        self._last_beta_star: torch.Tensor | None = None
        self._last_delta_star: torch.Tensor | None = None

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.rho_proj.bias, 3.0)
        if self.n_groups > 1:
            # Multi-timescale retention across groups while keeping every row strictly live
            alpha_biases = torch.linspace(4.0, 5.0, self.n_groups)
            with torch.no_grad():
                self.alpha_proj.bias.copy_(alpha_biases)
        else:
            nn.init.constant_(self.alpha_proj.bias, 4.5)
        nn.init.constant_(self.eta_proj.bias, -0.5)

    def set_capacity_scale(self, scale: float) -> None:
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def aux_probe_loss(self) -> torch.Tensor:
        """Strictly zero auxiliary loss (`requires_grad=False`) per Phase 8 Lock."""
        return torch.zeros((), device=self.o_proj.weight.device, dtype=torch.float32)

    def get_last_surprise_signals(self) -> dict[str, torch.Tensor | None]:
        return {
            "cusum_S": self._last_cusum_S,
            "p_flip": self._last_p_flip,
            "u_flush": self._last_u_flush,
            "z_innov": self._last_z_innov,
            "d_dist": self._last_d_dist,
            "k_conf": self._last_k_conf,
            "beta_star": self._last_beta_star,
            "delta_star": self._last_delta_star,
        }

    def bayesian_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return bounded FP32 per-group scalars `(sig_ale2, tau_rob, lam_loc, kappa, h_cus, s_sr, lam_rst)`."""
        sig_ale2 = 0.15 + 1.85 * torch.sigmoid(self.sig_ale2_logit.float())
        tau_rob = 0.50 + 1.50 * torch.sigmoid(self.tau_rob_logit.float())
        lam_loc = 0.10 + 0.30 * torch.sigmoid(self.lam_loc_logit.float())
        kappa = 0.20 + 1.30 * torch.sigmoid(self.cusum_kappa_logit.float())
        h_cus = 0.50 + 3.50 * torch.sigmoid(self.cusum_h_logit.float())
        s_sr = 1.00 + F.softplus(self.cusum_sharp_raw.float())
        lam_rst = 0.50 + F.softplus(self.lam_rst_raw.float())
        return sig_ale2, tau_rob, lam_loc, kappa, h_cus, s_sr, lam_rst

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> BayesDeltaSRv2State:
        B = int(batch_size)
        rb_bp = torch.ones((B, self.n_groups), dtype=torch.float32, device=device) if self.use_rb_cusum else None
        rb_bm = torch.ones((B, self.n_groups), dtype=torch.float32, device=device) if self.use_rb_cusum else None
        return BayesDeltaSRv2State(
            M=torch.zeros((B, self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=device),
            Sigma_tril=torch.zeros((B, self.n_groups, self._sym_tril_size), dtype=torch.float32, device=device),
            S=torch.zeros((B, self.n_groups), dtype=torch.float32, device=device),
            c=torch.zeros((B, self.ctx_rank), dtype=torch.float32, device=device),
            k_conf=torch.zeros((B, self.n_groups, self.head_dim), dtype=torch.float32, device=device),
            step_count=0,
            rb_bp=rb_bp,
            rb_bm=rb_bm,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        rb_extra = (2 * G) if self.use_rb_cusum else 0
        return B * (H * d * d + G * self._sym_tril_size + G + self.ctx_rank + G * d + rb_extra)

    def _get_chunk_masks(
        self, C_act: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if C_act == self.sub_chunk_size:
            return self._I_sub, self._tril0_sub, self._tril_s_sub, self._triu_s_sub
        I_C = torch.eye(C_act, dtype=torch.float32, device=device)
        tril0 = torch.tril(torch.ones((C_act, C_act), dtype=torch.float32, device=device))
        tril_s = torch.tril(torch.ones((C_act, C_act), dtype=torch.float32, device=device), diagonal=-1)
        triu_s = torch.triu(torch.ones((C_act, C_act), dtype=torch.float32, device=device), diagonal=1)
        return I_C, tril0, tril_s, triu_s

    def _compute_context_and_salience(
        self, u: torch.Tensor, c_init: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute causal context trace plus deadzoned context-input salience `s_tilde` (Repair S3 STE)."""
        rho_logit = self.rho_proj(u).squeeze(-1).float()  # [B, T]
        u_cd = self.ctx_down(u).float()                   # [B, T, r_c]
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            log_rho = F.logsigmoid(rho_logit)
            one_minus_rho = torch.sigmoid(-rho_logit)
            x_in = one_minus_rho.unsqueeze(-1) * u_cd
            z_prev, z_curr, z_last = _gated_ema_scan_logspace(log_rho, x_in, c_init.float())
            s_hard = F.relu(one_minus_rho - self.rb_tau_s) / (1.0 - self.rb_tau_s)
            sal_all = (
                s_hard + 1e-2 * (one_minus_rho - one_minus_rho.detach())
                if self.training
                else s_hard
            )
        c_tilde_prev = self.ctx_norm(z_prev.to(u.dtype))
        c_tilde_curr = self.ctx_norm(z_curr.to(u.dtype))
        return c_tilde_prev, c_tilde_curr, z_last, sal_all

    def compute_context_trace(
        self, u: torch.Tensor, c_init: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact causal context trace `(c_tilde_prev [B,T,r_c], c_tilde_curr [B,T,r_c], c_last [B,r_c])`."""
        c_tilde_prev, c_tilde_curr, z_last, _ = self._compute_context_and_salience(u, c_init)
        return c_tilde_prev, c_tilde_curr, z_last

    def _project_with_ctx(
        self, u: torch.Tensor, c_tilde_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        q_u, v_u, g_u = self.qvg_proj(u).chunk(3, dim=-1)
        k_u = self.k_proj(u)
        q_raw = q_u + self.q_ctx_proj(c_tilde_prev)
        k_raw = k_u + self.k_ctx_proj(c_tilde_prev)

        q_f = F.normalize(q_raw.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k_raw.view(B, T, G, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v_u.view(B, T, H, d).transpose(1, 2).float()
        g_sig = torch.sigmoid(g_u)

        log_alpha_base = F.logsigmoid(self.alpha_proj(u).transpose(1, 2).float())  # [B, G, T]
        eta_base = torch.sigmoid(self.eta_proj(u).transpose(1, 2).float())         # [B, G, T]
        return q_f, k_f, v_f, g_sig, log_alpha_base, eta_base

    def step_chunk_core(
        self,
        q_c: torch.Tensor,         # [B, H, C_act, d] fp32
        k_c: torch.Tensor,         # [B, G, C_act, d] fp32
        v_c: torch.Tensor,         # [B, H, C_act, d] fp32
        log_a0: torch.Tensor,      # [B, G, C_act] fp32
        eta_b: torch.Tensor,       # [B, G, C_act] fp32
        M_st: torch.Tensor,        # [B, H, d, d] fp32
        Sig_st: torch.Tensor,      # [B, G, d, d] fp32
        S_st: torch.Tensor,        # [B, G] fp32
        k_conf_st: torch.Tensor,   # [B, G, d] fp32
        *,
        sal_c: torch.Tensor | None = None,
        rb_bp_st: torch.Tensor | None = None,
        rb_bm_st: torch.Tensor | None = None,
        return_wy: bool = False,
        return_rb: bool = False,
    ) -> tuple[Any, ...]:
        """Execute one exact Two-Pass `BayesDelta-SR v2` chunk in FP32.

        Pass 1 runs strictly under `torch.no_grad()`; Pass 2 detaches `K_sig = k_c.detach()` inside
        the two-sided Householder-WY congruence for `Sigma_t` while keeping live `k_c` in mean WY `M_t`.
        When `self.use_rb_cusum=False`, runs bit-identical Stage A1 3-tuple CUSUM; when `True`, runs
        exact O(log2 C) Asymmetric Refractory-Budget CUSUM (`RB-CUSUM`, Theorem 2).
        """
        B, G, C_act, d = k_c.shape
        H = self.n_heads
        hpg = self.heads_per_group
        dev = k_c.device
        lam0 = 1.0
        c_H = self.c_huber
        S_max = self.cusum_max

        I_C, tril0, tril_s, triu_s = self._get_chunk_masks(C_act, dev)
        sig_ale2, tau_rob, lam_loc, kappa, h_cus, s_sr, lam_rst = self.bayesian_hyperparams()
        sig_ale2_g = sig_ale2.view(1, G, 1)
        tau_rob_g = tau_rob.view(1, G, 1)
        lam_loc_g = lam_loc.view(1, G, 1)
        kappa_g = kappa.view(1, G, 1)
        h_cus_g = h_cus.view(1, G, 1)
        s_sr_g = s_sr.view(1, G, 1)
        lam_rst_g = lam_rst.view(1, G, 1)

        # ---- Pass 1: Strictly under torch.no_grad() ----
        with torch.no_grad():
            L0 = torch.cumsum(log_a0, dim=-1)
            L0_prev = torch.cat([torch.zeros((B, G, 1), dtype=torch.float32, device=dev), L0[..., :-1]], dim=-1)
            KK0 = torch.matmul(k_c, k_c.transpose(-1, -2))
            dec0 = torch.exp((L0_prev.unsqueeze(-1) - L0.unsqueeze(-2)).clamp(min=-60.0, max=0.0)) * tril_s
            quad0 = torch.exp(L0_prev.clamp(min=-60.0)) * (torch.matmul(k_c, Sig_st) * k_c).sum(dim=-1)
            n0 = (quad0 + (dec0 * (KK0 * KK0) * eta_b.unsqueeze(-2)).sum(dim=-1)).clamp(min=0.0)
            a_conf0 = n0 / (lam0 + n0)
            beta0 = (eta_b / (sig_ale2_g * (lam0 + n0) + eta_b)).clamp(max=0.98)

            Gamma0 = torch.exp((L0.unsqueeze(-1) - L0.unsqueeze(-2)).clamp(min=-60.0, max=0.0)) * tril_s
            A0 = Gamma0 * KK0 * beta0.unsqueeze(-2)
            k_h0 = k_c.repeat_interleave(hpg, dim=1) if hpg > 1 else k_c
            A0_h = A0.repeat_interleave(hpg, dim=1) if hpg > 1 else A0
            L0_h = L0.repeat_interleave(hpg, dim=1) if hpg > 1 else L0
            rhs0 = v_c - torch.exp(L0_h.clamp(min=-60.0)).unsqueeze(-1) * torch.matmul(k_h0, M_st.transpose(-1, -2))
            E0 = torch.linalg.solve_triangular(I_C + A0_h, rhs0, upper=False, unitriangular=True)
            Vhat0 = v_c - E0

            E0_g = E0.view(B, G, hpg, C_act, d)
            Vc_g = v_c.view(B, G, hpg, C_act, d)
            Vh_g = Vhat0.view(B, G, hpg, C_act, d)
            e_rms_det = torch.sqrt((E0_g * E0_g).mean(dim=(2, 4)) + 1e-8)
            s_rms_det = torch.sqrt(0.5 * ((Vc_g * Vc_g).mean(dim=(2, 4)) + (Vh_g * Vh_g).mean(dim=(2, 4))) + 1e-4)
            ratio_det = e_rms_det / s_rms_det

            # Distinct-key guard d_dist in [0, 1] combining intra-chunk & cross-chunk k_conf
            sim_prev = KK0.masked_fill(tril_s == 0, -2.0).max(dim=-1).values.clamp(min=0.0)
            d_intra = (1.0 - F.relu((sim_prev - 0.80) / 0.20)).clamp(min=0.0, max=1.0)
            sim_kconf = (k_c * k_conf_st.unsqueeze(-2)).sum(dim=-1)
            d_cross = (1.0 - F.relu((sim_kconf - 0.25) / 0.25)).clamp(min=0.0, max=1.0)
            d_dist0 = d_intra * d_cross

        # ---- Differentiable Epistemic Innovation + 3-Tuple / RB-CUSUM + Telescoping Flush Impulse ----
        z = (2.0 * ratio_det) / torch.sqrt(1.0 + 1.0 / (sig_ale2_g * (lam0 + n0)))
        delta_cus = a_conf0 * d_dist0 * (c_H * torch.tanh(z / c_H) - kappa_g)
        if self.use_rb_cusum:
            bp_in = torch.ones((B, G), dtype=torch.float32, device=dev) if rb_bp_st is None else rb_bp_st
            bm_in = torch.ones((B, G), dtype=torch.float32, device=dev) if rb_bm_st is None else rb_bm_st
            if sal_c is None:
                sal_in = torch.zeros((B, G, C_act), dtype=torch.float32, device=dev)
            elif sal_c.ndim == 2:
                sal_in = sal_c.unsqueeze(1).expand(B, G, C_act)
            else:
                sal_in = sal_c
            S_vec, rb_bp_next, rb_bm_next = rb_cusum_chunk_parallel(
                delta_cus,
                sal_in,
                S_st,
                bp_in,
                bm_in,
                delta_plus=self.rb_delta_plus,
                tau_plus=self.rb_tau_plus,
                delta_minus=self.rb_delta_minus,
                tau_minus=self.rb_tau_minus,
                gamma_inh=self.rb_gamma_inh,
                w_swa=float(self.window_size),
                s_max=S_max,
            )
        else:
            S_vec = _cusum_3tuple_parallel(delta_cus, S_st, S_max)
            rb_bp_next = None
            rb_bm_next = None

        p_prev = torch.sigmoid(s_sr.view(1, G) * (S_st - h_cus.view(1, G)))
        p_flip = torch.sigmoid(s_sr_g * (S_vec - h_cus_g))
        p_shift = torch.cat([p_prev.unsqueeze(-1), p_flip[..., :-1]], dim=-1)
        u_flush = F.relu(p_flip - p_shift)

        # ---- Strictly Detached Cross-Chunk Conflicting-Key Trace Update ----
        with torch.no_grad():
            conf_prob = torch.sigmoid(4.0 * (z - kappa_g))
            w_conf = a_conf0 * conf_prob
            W_conf = w_conf.sum(dim=-1, keepdim=True)
            W_ok = (a_conf0 * (1.0 - conf_prob)).sum(dim=-1, keepdim=True)
            u_bar = (w_conf.unsqueeze(-1) * k_c).sum(dim=-2) / (W_conf + 1e-4)
            decay_conf = torch.exp((-1.5 * W_conf - 0.15 * W_ok).clamp(min=-60.0))
            gain_conf = 1.0 - torch.exp((-1.5 * W_conf).clamp(min=-60.0))
            k_conf_next = decay_conf * k_conf_st + gain_conf * u_bar

        # ---- Pass 2: Pseudo-Huber IRLS + Detached-K Two-Sided Householder-WY Congruence ----
        z_scaled_sq = (z / tau_rob_g).pow(2)
        inv_one_plus = 1.0 / (1.0 + z_scaled_sq)
        w1 = torch.sqrt(inv_one_plus)
        w2 = w1 * inv_one_plus

        log_a_star = log_a0 - lam_rst_g * u_flush
        L_star = torch.cumsum(log_a_star, dim=-1)
        L_star_prev = torch.cat([torch.zeros((B, G, 1), dtype=torch.float32, device=dev), L_star[..., :-1]], dim=-1)
        delta_star = lam_loc_g * (1.0 - w2)
        omega_star = eta_b * ((1.0 - p_flip) * w1 + p_flip)

        # Detached K_sig inside Sigma_t congruence (eliminates 4th-power stiff W_k backward spikes)
        K_sig = k_c.detach()
        KK_sig = torch.matmul(K_sig, K_sig.transpose(-1, -2))
        L_del = tril_s * KK_sig * delta_star.unsqueeze(-2)
        U_del = triu_s * KK_sig * delta_star.unsqueeze(-2)

        rhs_m = torch.cat([K_sig, tril_s * KK_sig], dim=-1)  # [B, G, C_act, d + C_act]
        sol_m = torch.linalg.solve_triangular(I_C + L_del, rhs_m, upper=False, unitriangular=True)
        K_bar = sol_m[..., :d]
        M_tri = sol_m[..., d:]

        dec_star = torch.exp((L_star_prev.unsqueeze(-1) - L_star.unsqueeze(-2)).clamp(min=-60.0, max=0.0)) * tril_s
        quad_star0 = torch.exp(L_star_prev.clamp(min=-60.0)) * (torch.matmul(K_bar, Sig_st) * K_bar).sum(dim=-1)
        n_star = (quad_star0 + (dec_star * (eta_b * w2).unsqueeze(-2) * (M_tri * M_tri)).sum(dim=-1)).clamp(min=0.0)

        K_tilde = torch.linalg.solve_triangular(I_C + U_del, K_sig, upper=True, unitriangular=True)
        B_c = torch.matmul(delta_star.unsqueeze(-1) * K_sig, Sig_st)
        Sig_mid = Sig_st - torch.matmul(K_tilde.transpose(-1, -2), B_c)
        e_end_s = torch.exp((L_star[..., -1:] - L_star).clamp(min=-60.0, max=0.0))
        e_tot_s = torch.exp(L_star[..., -1].clamp(min=-60.0)).unsqueeze(-1).unsqueeze(-1)
        Sig_end = e_tot_s * (
            Sig_mid - torch.matmul(torch.matmul(Sig_mid, K_sig.transpose(-1, -2)), delta_star.unsqueeze(-1) * K_tilde)
        ) + torch.matmul(K_tilde.transpose(-1, -2), (eta_b * w2 * e_end_s).unsqueeze(-1) * K_tilde)
        Sig_next = 0.5 * (Sig_end + Sig_end.transpose(-1, -2))
        S_next = S_vec[..., -1]

        # ---- Pass 2: Precision-Damped Kalman-WY Mean Update & Readout (Live k_c!) ----
        beta_star = (omega_star / (sig_ale2_g * (lam0 + n_star) + omega_star)).clamp(max=0.98)
        k_h = k_c.repeat_interleave(hpg, dim=1) if hpg > 1 else k_c
        la_h = log_a_star.repeat_interleave(hpg, dim=1) if hpg > 1 else log_a_star
        be_h = beta_star.repeat_interleave(hpg, dim=1) if hpg > 1 else beta_star
        y_c, M_next, U_c, L_h, Gamma_h = _wy_mean_chunk(
            M_st, k_h, v_c, q_c, la_h, be_h, I_C=I_C, tril0=tril0, tril_s=tril_s
        )

        diag = (S_vec, p_flip, u_flush, z, d_dist0, beta_star, delta_star)
        if return_wy and return_rb:
            wy_cache = (M_st, U_c, k_h, L_h, Gamma_h)
            return y_c, M_next, Sig_next, S_next, k_conf_next, diag, wy_cache, (rb_bp_next, rb_bm_next)
        if return_wy:
            wy_cache = (M_st, U_c, k_h, L_h, Gamma_h)
            return y_c, M_next, Sig_next, S_next, k_conf_next, diag, wy_cache
        if return_rb:
            return y_c, M_next, Sig_next, S_next, k_conf_next, diag, (rb_bp_next, rb_bm_next)
        return y_c, M_next, Sig_next, S_next, k_conf_next, diag

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        C = self.sub_chunk_size

        c_init = torch.zeros((B, self.ctx_rank), dtype=torch.float32, device=u.device)
        c_tilde_prev, _, _, sal_all = self._compute_context_and_salience(u, c_init)
        q_f, k_f, v_f, g_sig, log_a_all, eta_all = self._project_with_ctx(u, c_tilde_prev)

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            M_st = torch.zeros((B, H, d, d), dtype=torch.float32, device=u.device)
            Sig_st = torch.zeros((B, G, d, d), dtype=torch.float32, device=u.device)
            S_st = torch.zeros((B, G), dtype=torch.float32, device=u.device)
            k_conf_st = torch.zeros((B, G, d), dtype=torch.float32, device=u.device)
            rb_bp_st = torch.ones((B, G), dtype=torch.float32, device=u.device) if self.use_rb_cusum else None
            rb_bm_st = torch.ones((B, G), dtype=torch.float32, device=u.device) if self.use_rb_cusum else None

            ys: list[torch.Tensor] = []
            s_list: list[torch.Tensor] = []
            p_list: list[torch.Tensor] = []
            u_list: list[torch.Tensor] = []
            z_list: list[torch.Tensor] = []
            d_list: list[torch.Tensor] = []
            b_list: list[torch.Tensor] = []
            del_list: list[torch.Tensor] = []

            for start in range(0, T, C):
                end = min(T, start + C)
                y_c, M_st, Sig_st, S_st, k_conf_st, diag, rb_next = self.step_chunk_core(
                    q_f[:, :, start:end, :],
                    k_f[:, :, start:end, :],
                    v_f[:, :, start:end, :],
                    log_a_all[:, :, start:end],
                    eta_all[:, :, start:end],
                    M_st,
                    Sig_st,
                    S_st,
                    k_conf_st,
                    sal_c=sal_all[:, start:end] if self.use_rb_cusum else None,
                    rb_bp_st=rb_bp_st,
                    rb_bm_st=rb_bm_st,
                    return_rb=True,
                )
                rb_bp_st, rb_bm_st = rb_next
                ys.append(y_c)
                S_vec, p_flip, u_flush, z, d_dist, beta_star, delta_star = diag
                s_list.append(S_vec.detach())
                p_list.append(p_flip.detach())
                u_list.append(u_flush.detach())
                z_list.append(z.detach())
                d_list.append(d_dist.detach())
                b_list.append(beta_star.detach())
                del_list.append(delta_star.detach())

            y_all = torch.cat(ys, dim=2)

        self._last_cusum_S = torch.cat(s_list, dim=-1)
        self._last_p_flip = torch.cat(p_list, dim=-1)
        self._last_u_flush = torch.cat(u_list, dim=-1)
        self._last_z_innov = torch.cat(z_list, dim=-1)
        self._last_d_dist = torch.cat(d_list, dim=-1)
        self._last_k_conf = k_conf_st.detach()
        self._last_beta_star = torch.cat(b_list, dim=-1)
        self._last_delta_star = torch.cat(del_list, dim=-1)

        y_out = self.o_norm(y_all.to(u.dtype)).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y_out * g_sig)

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: BayesDeltaSRv2State
    ) -> tuple[torch.Tensor, BayesDeltaSRv2State]:
        B, C_tot, D = u_chunk.shape
        C = self.sub_chunk_size

        c_tilde_prev, _, c_last, sal_all = self._compute_context_and_salience(u_chunk, state.c)
        q_f, k_f, v_f, g_sig, log_a_all, eta_all = self._project_with_ctx(u_chunk, c_tilde_prev)

        with torch.amp.autocast(device_type=u_chunk.device.type, enabled=False):
            M_st = state.M.float()
            Sig_st = _unpack_sym_tril(state.Sigma_tril.float(), self.head_dim, self._tril_rows, self._tril_cols)
            S_st = state.S.float()
            k_conf_st = state.k_conf.float()
            if self.use_rb_cusum:
                rb_bp_st = (
                    torch.ones((B, self.n_groups), dtype=torch.float32, device=u_chunk.device)
                    if state.rb_bp is None
                    else state.rb_bp.float()
                )
                rb_bm_st = (
                    torch.ones((B, self.n_groups), dtype=torch.float32, device=u_chunk.device)
                    if state.rb_bm is None
                    else state.rb_bm.float()
                )
            else:
                rb_bp_st = None
                rb_bm_st = None

            ys: list[torch.Tensor] = []
            s_list: list[torch.Tensor] = []
            p_list: list[torch.Tensor] = []
            u_list: list[torch.Tensor] = []
            z_list: list[torch.Tensor] = []
            d_list: list[torch.Tensor] = []
            b_list: list[torch.Tensor] = []
            del_list: list[torch.Tensor] = []

            for start in range(0, C_tot, C):
                end = min(C_tot, start + C)
                y_c, M_st, Sig_st, S_st, k_conf_st, diag, rb_next = self.step_chunk_core(
                    q_f[:, :, start:end, :],
                    k_f[:, :, start:end, :],
                    v_f[:, :, start:end, :],
                    log_a_all[:, :, start:end],
                    eta_all[:, :, start:end],
                    M_st,
                    Sig_st,
                    S_st,
                    k_conf_st,
                    sal_c=sal_all[:, start:end] if self.use_rb_cusum else None,
                    rb_bp_st=rb_bp_st,
                    rb_bm_st=rb_bm_st,
                    return_rb=True,
                )
                rb_bp_st, rb_bm_st = rb_next
                ys.append(y_c)
                S_vec, p_flip, u_flush, z, d_dist, beta_star, delta_star = diag
                s_list.append(S_vec)
                p_list.append(p_flip)
                u_list.append(u_flush)
                z_list.append(z)
                d_list.append(d_dist)
                b_list.append(beta_star)
                del_list.append(delta_star)

            y_all = torch.cat(ys, dim=2)
            Sig_tril_next = _pack_sym_tril(Sig_st, self._tril_rows, self._tril_cols)

        self._last_cusum_S = torch.cat(s_list, dim=-1).detach()
        self._last_p_flip = torch.cat(p_list, dim=-1).detach()
        self._last_u_flush = torch.cat(u_list, dim=-1).detach()
        self._last_z_innov = torch.cat(z_list, dim=-1).detach()
        self._last_d_dist = torch.cat(d_list, dim=-1).detach()
        self._last_k_conf = k_conf_st.detach()
        self._last_beta_star = torch.cat(b_list, dim=-1).detach()
        self._last_delta_star = torch.cat(del_list, dim=-1).detach()

        y_out = self.o_norm(y_all.to(u_chunk.dtype)).transpose(1, 2).contiguous().view(B, C_tot, D)
        out = self.o_proj(y_out * g_sig)
        new_state = BayesDeltaSRv2State(
            M=M_st,
            Sigma_tril=Sig_tril_next,
            S=S_st,
            c=c_last,
            k_conf=k_conf_st,
            step_count=state.step_count + C_tot,
            rb_bp=rb_bp_st,
            rb_bm=rb_bm_st,
        )
        return out, new_state


# ---------------------------------------------------------------------------
# Optional Final-Layer Readout: ATCDLogitHead (`ATCD-Head @ BayesDelta-SR v2`)
# ---------------------------------------------------------------------------

class ATCDLogitHead(nn.Module):
    """Final-layer Pure-Token Causal Action Inversion Head (`ATCD-Head`, Lock L6).

    Mounts on Layer `L - 1` alongside a `BayesDeltaSRv2Layer`:
      - Pure vocab-centered linear consequent map `psi_v^{cen}(x) = W_v (e_hat_x - e_bar)` (NO frozen
        `mu_obs` buffer per Lock L6!).
      - Soft multi-lag cause-key latch `k_reg` via O(log T) log-space scan.
      - Double-blind write intent `eta_base(h_{t-2}) in [0.25, 1)` (blind to `x_{t-1}` and `x_t`).
      - Phase-synchronized context rotation (`g=0` pinned `R(theta_0) === I`; `g >= 1` driven by `c_tilde`).
      - Exact 2-GEMM WY adjoint pullback `M_t^T g_t`.
      - Archival-safe 3-way bounded mode gate + ONE folded single-GEMM tied-`E_hat^T` logit projection.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        n_groups: int | None = None,
        iso_state: bool = False,
        chunk_size: int = 8,
        g_rank: int | None = None,
        ctx_rank: int | None = None,
        allow_stat_mode: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for 2x2 block rotation R(theta)")

        if n_groups is not None:
            G = int(n_groups)
            if G < 1 or G > self.n_heads or (self.n_heads % G != 0):
                raise ValueError(f"n_groups ({G}) must divide n_heads ({self.n_heads})")
        elif iso_state:
            G = 1
        else:
            G = (self.n_heads // 2) if (self.n_heads >= 4 and self.n_heads % 2 == 0) else 1
        self.n_groups = G
        self.heads_per_group = self.n_heads // self.n_groups
        self.chunk_size = int(chunk_size)
        self.ctx_rank = max(12, self.d_model // 5) if ctx_rank is None else int(ctx_rank)
        self.g_rank = max(16, int(round(3 * self.d_model / 8))) if g_rank is None else int(g_rank)
        self.allow_stat_mode = bool(allow_stat_mode)

        # Shared hidden normalization
        self.h_norm = nn.RMSNorm(self.d_model, eps=1e-5)

        # Pure vocab-centered linear consequent map W_v [H, d, d] (ZERO frozen mu_obs buffer!)
        self.W_v = nn.Parameter(torch.empty(self.n_heads, self.head_dim, self.head_dim))
        nn.init.normal_(self.W_v, mean=0.0, std=1.0 / math.sqrt(float(self.head_dim)))

        # Low-rank desired-outcome query g_tau = norm_2(W_g_up W_g_down RMSNorm(h_tau))
        self.g_down = nn.Linear(self.d_model, self.g_rank, bias=False)
        self.g_up = nn.Linear(self.g_rank, self.d_model, bias=False)
        nn.init.normal_(self.g_down.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.g_up.weight, mean=0.0, std=0.02)

        # Soft multi-lag cause-key latch gate r_t & strictly double-blind write intent eta_base(h_{t-2})
        self.r_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        self.eta_proj = nn.Linear(self.d_model, self.n_groups, bias=True)
        nn.init.normal_(self.r_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.r_proj.bias)
        nn.init.normal_(self.eta_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.eta_proj.bias)

        # Phase-synchronized rotation: group g=0 pinned to R(0) === I; groups g>=1 driven by c_tilde
        self._n_rot_groups = max(0, self.n_groups - 1)
        if self._n_rot_groups > 0:
            self.theta_proj: nn.Linear | None = nn.Linear(
                self.ctx_rank, self._n_rot_groups * (self.head_dim // 2), bias=False
            )
            nn.init.normal_(self.theta_proj.weight, mean=0.0, std=0.02)
            self.alpha_theta_logit: nn.Parameter | None = nn.Parameter(torch.zeros(self._n_rot_groups))
        else:
            self.theta_proj = None
            self.alpha_theta_logit = None

        # Archival-safe 3-way mode gate + positive scalar temperatures (all 1D / bias -> weight_decay == 0.0)
        self.mode_proj = nn.Linear(self.d_model, 3, bias=True)
        nn.init.normal_(self.mode_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.mode_proj.bias)
        self.gamma_hit_raw = nn.Parameter(torch.zeros(1))
        self.mode_tau_raw = nn.Parameter(
            torch.tensor([_inv_softplus(1.5), _inv_softplus(1.0), _inv_softplus(0.5)], dtype=torch.float32)
        )

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> ATCDHeadState:
        B = int(batch_size)
        eta0 = 0.25 + 0.75 * torch.sigmoid(self.eta_proj.bias.detach().float()).view(1, self.n_groups)
        return ATCDHeadState(
            k_reg=torch.zeros((B, self.n_groups, self.head_dim), dtype=torch.float32, device=device),
            h_prev=torch.zeros((B, self.d_model), dtype=torch.float32, device=device),
            eta_next=eta0.expand(B, self.n_groups).contiguous().to(device),
            step_count=0,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        return B * (self.n_groups * self.head_dim + self.d_model + self.n_groups)

    def aux_probe_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.W_v.device, dtype=torch.float32)

    def compute_vocab_basis(
        self, tok_emb_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute single tied normalized vocab basis `(E_hat_heads [V,H,d], E_hat_flat [V,D], e_hat_mean [H,d])`."""
        V, D = tok_emb_weight.shape
        E_f = tok_emb_weight.float()
        E_bar = E_f - E_f.mean(dim=0, keepdim=True)
        E_heads = E_bar.view(V, self.n_heads, self.head_dim)
        E_hat_heads = E_heads / (E_heads.norm(dim=-1, keepdim=True) + 1e-8)
        E_hat_flat = E_hat_heads.reshape(V, D)
        e_hat_mean = E_hat_heads.mean(dim=0)
        return E_hat_heads, E_hat_flat, e_hat_mean

    def compute_consequent_values(
        self,
        tokens: torch.Tensor,         # [B, T] long
        E_hat_heads: torch.Tensor,    # [V, H, d] fp32
        e_hat_mean: torch.Tensor,     # [H, d] fp32
    ) -> torch.Tensor:
        """Pure vocab-centered consequent map `psi_v^{cen}(x_t) = W_v (e_hat_{x_t} - e_bar)` -> `[B, H, T, d]`."""
        e_tok = E_hat_heads[tokens] - e_hat_mean.unsqueeze(0).unsqueeze(0)  # [B, T, H, d]
        v_bthd = torch.einsum("hij,bthj->bthi", self.W_v.float(), e_tok)
        return v_bthd.transpose(1, 2).contiguous()  # [B, H, T, d]

    def compute_rotations(self, c_tilde: torch.Tensor | None, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        """Compute group rotation angles `theta_g [B, T, G, d//2]` with `g=0` strictly pinned to `0.0`."""
        B, T = batch_size, seq_len
        half = self.head_dim // 2
        theta_0 = torch.zeros((B, T, 1, half), dtype=torch.float32, device=device)
        if self._n_rot_groups == 0 or c_tilde is None or self.theta_proj is None or self.alpha_theta_logit is None:
            if self.n_groups == 1:
                return theta_0
            return torch.zeros((B, T, self.n_groups, half), dtype=torch.float32, device=device)
        raw = self.theta_proj(c_tilde).float().view(B, T, self._n_rot_groups, half)
        scale = torch.sigmoid(self.alpha_theta_logit.float()).view(1, 1, self._n_rot_groups, 1)
        return torch.cat([theta_0, scale * raw], dim=2)

    @staticmethod
    def wy_adjoint_pullback(
        M_prev: torch.Tensor,   # [B, H, d, d] fp32
        U_c: torch.Tensor,      # [B, H, C, d] fp32
        K_c: torch.Tensor,      # [B, H, C, d] fp32
        L_c: torch.Tensor,      # [B, H, C] fp32
        Gamma_c: torch.Tensor,  # [B, H, C, C] fp32
        G_c: torch.Tensor,      # [B, H, C, d] fp32
    ) -> torch.Tensor:
        """Exact 2-GEMM WY adjoint pullback computing `M_t^T g_t` (`[B, H, C, d]`) without materializing `M_t`."""
        e_L = torch.exp(L_c.clamp(min=-60.0)).unsqueeze(-1)
        return e_L * torch.matmul(G_c, M_prev) + torch.matmul(
            torch.matmul(G_c, U_c.transpose(-1, -2)) * Gamma_c, K_c
        )

    def _mode_weights_and_temps(
        self, h_norm: torch.Tensor, y_fwd_bthd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h_norm.shape
        y_flat = y_fwd_bthd.reshape(B, T, self.d_model)
        y_norm = y_flat.norm(dim=-1)
        c_fwd = (y_norm / (y_norm + 1.0)).detach()  # bounded in [0, 1), archival-norm safe!
        gamma_hit = F.softplus(self.gamma_hit_raw.float())

        mode_logits = self.mode_proj(h_norm).float()
        hit_bonus = torch.zeros_like(mode_logits)
        hit_bonus[..., 1] = gamma_hit * c_fwd
        mode_logits = mode_logits + hit_bonus
        if not self.allow_stat_mode:
            mode_logits = mode_logits.clone()
            mode_logits[..., 2] = -1e9
        pi_mode = F.softmax(mode_logits, dim=-1)

        taus = F.softplus(self.mode_tau_raw.float()) + 0.5
        return pi_mode, taus[0], taus[1], taus[2]

    def compute_folded_logits(
        self,
        Mt_g_bthd: torch.Tensor,    # [B, T, H, d] fp32
        y_fwd_bthd: torch.Tensor,   # [B, T, H, d] fp32
        h_norm: torch.Tensor,       # [B, T, D]
        theta_g: torch.Tensor,      # [B, T, G, d//2] fp32
        E_hat_flat: torch.Tensor,   # [V, D] fp32
    ) -> torch.Tensor:
        """Compute exact folded single-GEMM logits `d_tau @ E_hat^T -> [B, T, V]`."""
        B, T, H, d = Mt_g_bthd.shape
        G, hpg = self.n_groups, self.heads_per_group

        theta_h = theta_g.repeat_interleave(hpg, dim=2) if hpg > 1 else theta_g
        q_inv = _apply_block_rot(Mt_g_bthd, -theta_h)  # [B, T, H, d]
        q_inv_sum = q_inv.view(B, T, G, hpg, d).sum(dim=3)  # [B, T, G, d]
        d_inv = torch.zeros((B, T, G, hpg, d), dtype=torch.float32, device=Mt_g_bthd.device)
        d_inv[:, :, :, 0, :] = q_inv_sum
        d_inv_flat = d_inv.reshape(B, T, self.d_model)

        d_fwd = torch.einsum("hij,bthi->bthj", self.W_v.float(), y_fwd_bthd).reshape(B, T, self.d_model)
        pi_mode, tau_inv, tau_fwd, tau_stat = self._mode_weights_and_temps(h_norm, y_fwd_bthd)

        d_tau = (
            pi_mode[..., 0:1] * tau_inv * d_inv_flat
            + pi_mode[..., 1:2] * tau_fwd * d_fwd
            + pi_mode[..., 2:3] * tau_stat * h_norm.float()
        )
        return torch.matmul(d_tau, E_hat_flat.transpose(-1, -2))

    def compute_explicit_logits(
        self,
        M_seq: torch.Tensor,        # [B, T, H, d, d] fp32
        y_fwd_bthd: torch.Tensor,   # [B, T, H, d] fp32
        g_tau_bthd: torch.Tensor,   # [B, T, H, d] fp32
        h_norm: torch.Tensor,       # [B, T, D]
        theta_g: torch.Tensor,      # [B, T, G, d//2] fp32
        E_hat_heads: torch.Tensor,  # [V, H, d] fp32
        e_hat_mean: torch.Tensor,   # [H, d] fp32
    ) -> torch.Tensor:
        """Reference explicit un-folded logits for exact `log_softmax` parity verification (`< 1e-5`)."""
        B, T, H, d = g_tau_bthd.shape
        V = E_hat_heads.shape[0]
        hpg = self.heads_per_group
        E_hat_flat = E_hat_heads.reshape(V, self.d_model)

        l_inv = torch.zeros((B, T, V), dtype=torch.float32, device=M_seq.device)
        for h_idx in range(H):
            g_idx = h_idx // hpg
            e_w = E_hat_heads[:, g_idx * hpg, :]  # [V, d]
            e_w_rot = _apply_block_rot(
                e_w.view(1, 1, V, d).expand(B, T, V, d),
                theta_g[:, :, g_idx : g_idx + 1, :].expand(B, T, V, d // 2),
            )
            Me = torch.einsum("btij,btvj->btvi", M_seq[:, :, h_idx], e_w_rot)
            l_inv = l_inv + torch.einsum("bti,btvi->btv", g_tau_bthd[:, :, h_idx], Me)

        psi_v_all = torch.einsum("hij,vhj->vhi", self.W_v.float(), E_hat_heads - e_hat_mean.unsqueeze(0))
        l_fwd = torch.einsum("bthi,vhi->btv", y_fwd_bthd, psi_v_all)
        l_stat = torch.matmul(h_norm.float(), E_hat_flat.transpose(-1, -2))

        pi_mode, tau_inv, tau_fwd, tau_stat = self._mode_weights_and_temps(h_norm, y_fwd_bthd)
        return (
            pi_mode[..., 0:1] * tau_inv * l_inv
            + pi_mode[..., 1:2] * tau_fwd * l_fwd
            + pi_mode[..., 2:3] * tau_stat * l_stat
        )

    def _prepare_causal_keys_and_eta(
        self,
        tokens: torch.Tensor,        # [B, T]
        h: torch.Tensor,             # [B, T, D]
        E_hat_heads: torch.Tensor,   # [V, H, d]
        state: ATCDHeadState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ATCDHeadState]:
        """Compute `(k_write_unrot [B,G,T,d], q_fwd_unrot [B,G,T,d], eta_base [B,G,T], h_norm [B,T,D], next_state)`."""
        B, T, D = h.shape
        G, hpg = self.n_groups, self.heads_per_group

        h_norm = self.h_norm(h)
        h_prev_seq = torch.cat([state.h_prev.unsqueeze(1).to(h.dtype), h[:, :-1, :]], dim=1)
        h_prev_norm = self.h_norm(h_prev_seq)

        # Soft multi-lag cause-key latch r_t(h_{t-1}) -> k_reg_t = (1 - r_t) k_reg_{t-1} + r_t e_hat_{x_t, g*hpg}
        r_logit = self.r_proj(h_prev_norm).transpose(1, 2).float()  # [B, G, T]
        cause_slots = [g * hpg for g in range(G)]
        e_cause = E_hat_heads[:, cause_slots, :][tokens].permute(0, 2, 1, 3).contiguous()  # [B, G, T, d]
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            log_1m_r = F.logsigmoid(-r_logit)
            r_val = torch.sigmoid(r_logit)
            k_reg_prev, k_reg_curr, k_reg_last = _gated_ema_scan_logspace(
                log_1m_r, r_val.unsqueeze(-1) * e_cause, state.k_reg.float()
            )
            k_write_unrot = F.normalize(k_reg_prev, p=2, dim=-1, eps=1e-5)
            q_fwd_unrot = F.normalize(k_reg_curr, p=2, dim=-1, eps=1e-5)

        # Double-blind write intent eta_base_t from h_{t-2} (blind to x_{t-1} AND x_t!)
        if T == 1:
            eta_base = state.eta_next.float().unsqueeze(-1)  # [B, G, 1]
            eta_next_val = 0.25 + 0.75 * torch.sigmoid(self.eta_proj(self.h_norm(state.h_prev.to(h.dtype))).float())
        else:
            # For t=0: state.eta_next (from h_{-2}); for t>=1: h_{t-2} = h_prev_seq[:, :-1]
            h_prev2_norm = h_prev_norm[:, :-1, :]  # [B, T-1, D] -> indices h_{-1}, h_0, ..., h_{T-3}
            eta_rest = 0.25 + 0.75 * torch.sigmoid(self.eta_proj(h_prev2_norm).transpose(1, 2).float())
            eta_base = torch.cat([state.eta_next.float().unsqueeze(-1), eta_rest], dim=-1)  # [B, G, T]
            # Next chunk's t=0 needs h_{T-2} = h_prev_seq[:, -1]
            eta_next_val = 0.25 + 0.75 * torch.sigmoid(self.eta_proj(h_prev_norm[:, -1, :]).float())

        next_state = ATCDHeadState(
            k_reg=k_reg_last,
            h_prev=h[:, -1, :].detach().float(),
            eta_next=eta_next_val.detach(),
            step_count=state.step_count + T,
        )
        return k_write_unrot, q_fwd_unrot, eta_base, h_norm, next_state

    def forward_on_bayes_layer(
        self,
        tokens: torch.Tensor,              # [B, T] long
        h: torch.Tensor,                   # [B, T, D]
        tok_emb_weight: torch.Tensor,      # [V, D]
        bayes_layer: BayesDeltaSRv2Layer,
    ) -> torch.Tensor:
        """Full differentiable ATCD-Head forward reusing `bayes_layer`'s precision/CUSUM/WY engine."""
        B, T, _ = h.shape
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        hpg = self.heads_per_group
        C = bayes_layer.sub_chunk_size

        E_hat_heads, E_hat_flat, e_hat_mean = self.compute_vocab_basis(tok_emb_weight)
        atcd_state = self.init_state(B, h.device, h.dtype)
        k_write_unrot, q_fwd_unrot, eta_base, h_norm, _ = self._prepare_causal_keys_and_eta(
            tokens, h, E_hat_heads, atcd_state
        )

        # Phase-synchronized context trace from BayesDelta-SR v2
        c_init = torch.zeros((B, bayes_layer.ctx_rank), dtype=torch.float32, device=h.device)
        c_tilde_prev, c_tilde_curr, _, sal_all = bayes_layer._compute_context_and_salience(h, c_init)
        theta_prev = self.compute_rotations(c_tilde_prev, B, T, h.device)  # [B, T, G, d//2]
        theta_curr = self.compute_rotations(c_tilde_curr, B, T, h.device)  # [B, T, G, d//2]

        v_f = self.compute_consequent_values(tokens, E_hat_heads, e_hat_mean)  # [B, H, T, d]
        g_raw = self.g_up(self.g_down(h_norm)).view(B, T, H, d).transpose(1, 2).float()
        g_f = F.normalize(g_raw, p=2, dim=-1, eps=1e-5)  # [B, H, T, d]
        log_a_all = F.logsigmoid(bayes_layer.alpha_proj(h).transpose(1, 2).float())  # [B, G, T]

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            k_rot = _apply_block_rot(k_write_unrot, theta_prev.transpose(1, 2))  # [B, G, T, d]
            q_rot_g = _apply_block_rot(q_fwd_unrot, theta_curr.transpose(1, 2))  # [B, G, T, d]
            q_rot_h = q_rot_g.repeat_interleave(hpg, dim=1) if hpg > 1 else q_rot_g

            M_st = torch.zeros((B, H, d, d), dtype=torch.float32, device=h.device)
            Sig_st = torch.zeros((B, G, d, d), dtype=torch.float32, device=h.device)
            S_st = torch.zeros((B, G), dtype=torch.float32, device=h.device)
            k_conf_st = torch.zeros((B, G, d), dtype=torch.float32, device=h.device)
            rb_bp_st = torch.ones((B, G), dtype=torch.float32, device=h.device) if bayes_layer.use_rb_cusum else None
            rb_bm_st = torch.ones((B, G), dtype=torch.float32, device=h.device) if bayes_layer.use_rb_cusum else None

            y_fwds: list[torch.Tensor] = []
            mt_gs: list[torch.Tensor] = []

            for start in range(0, T, C):
                end = min(T, start + C)
                y_c, M_st, Sig_st, S_st, k_conf_st, _, wy_cache, rb_next = bayes_layer.step_chunk_core(
                    q_rot_h[:, :, start:end, :],
                    k_rot[:, :, start:end, :],
                    v_f[:, :, start:end, :],
                    log_a_all[:, :, start:end],
                    eta_base[:, :, start:end],
                    M_st,
                    Sig_st,
                    S_st,
                    k_conf_st,
                    sal_c=sal_all[:, start:end] if bayes_layer.use_rb_cusum else None,
                    rb_bp_st=rb_bp_st,
                    rb_bm_st=rb_bm_st,
                    return_wy=True,
                    return_rb=True,
                )
                rb_bp_st, rb_bm_st = rb_next
                M_prev_c, U_c, k_h_c, L_h_c, Gamma_h_c = wy_cache
                mt_g_c = self.wy_adjoint_pullback(
                    M_prev_c, U_c, k_h_c, L_h_c, Gamma_h_c, g_f[:, :, start:end, :]
                )
                y_fwds.append(y_c)
                mt_gs.append(mt_g_c)

            y_fwd_bthd = torch.cat(y_fwds, dim=2).transpose(1, 2).contiguous()
            Mt_g_bthd = torch.cat(mt_gs, dim=2).transpose(1, 2).contiguous()
            logits = self.compute_folded_logits(Mt_g_bthd, y_fwd_bthd, h_norm, theta_curr, E_hat_flat)
        return logits

    @torch.no_grad()
    def forward_streaming_chunk_on_bayes_layer(
        self,
        tokens_chunk: torch.Tensor,        # [B, C_tot] long
        h_chunk: torch.Tensor,             # [B, C_tot, D]
        tok_emb_weight: torch.Tensor,      # [V, D]
        bayes_layer: BayesDeltaSRv2Layer,
        bayes_state: BayesDeltaSRv2State,
        atcd_state: ATCDHeadState,
    ) -> tuple[torch.Tensor, BayesDeltaSRv2State, ATCDHeadState]:
        """Exact O(1)-state streaming chunk forward matching `forward_on_bayes_layer()` `< 1e-4`."""
        B, C_tot, _ = h_chunk.shape
        hpg = self.heads_per_group
        C = bayes_layer.sub_chunk_size

        E_hat_heads, E_hat_flat, e_hat_mean = self.compute_vocab_basis(tok_emb_weight)
        k_write_unrot, q_fwd_unrot, eta_base, h_norm, next_atcd = self._prepare_causal_keys_and_eta(
            tokens_chunk, h_chunk, E_hat_heads, atcd_state
        )

        c_tilde_prev, c_tilde_curr, c_last, sal_all = bayes_layer._compute_context_and_salience(h_chunk, bayes_state.c)
        theta_prev = self.compute_rotations(c_tilde_prev, B, C_tot, h_chunk.device)
        theta_curr = self.compute_rotations(c_tilde_curr, B, C_tot, h_chunk.device)

        v_f = self.compute_consequent_values(tokens_chunk, E_hat_heads, e_hat_mean)
        g_raw = self.g_up(self.g_down(h_norm)).view(B, C_tot, self.n_heads, self.head_dim).transpose(1, 2).float()
        g_f = F.normalize(g_raw, p=2, dim=-1, eps=1e-5)
        log_a_all = F.logsigmoid(bayes_layer.alpha_proj(h_chunk).transpose(1, 2).float())

        with torch.amp.autocast(device_type=h_chunk.device.type, enabled=False):
            k_rot = _apply_block_rot(k_write_unrot, theta_prev.transpose(1, 2))
            q_rot_g = _apply_block_rot(q_fwd_unrot, theta_curr.transpose(1, 2))
            q_rot_h = q_rot_g.repeat_interleave(hpg, dim=1) if hpg > 1 else q_rot_g

            M_st = bayes_state.M.float()
            Sig_st = _unpack_sym_tril(
                bayes_state.Sigma_tril.float(),
                bayes_layer.head_dim,
                bayes_layer._tril_rows,
                bayes_layer._tril_cols,
            )
            S_st = bayes_state.S.float()
            k_conf_st = bayes_state.k_conf.float()
            if bayes_layer.use_rb_cusum:
                rb_bp_st = (
                    torch.ones((B, bayes_layer.n_groups), dtype=torch.float32, device=h_chunk.device)
                    if bayes_state.rb_bp is None
                    else bayes_state.rb_bp.float()
                )
                rb_bm_st = (
                    torch.ones((B, bayes_layer.n_groups), dtype=torch.float32, device=h_chunk.device)
                    if bayes_state.rb_bm is None
                    else bayes_state.rb_bm.float()
                )
            else:
                rb_bp_st = None
                rb_bm_st = None

            y_fwds: list[torch.Tensor] = []
            mt_gs: list[torch.Tensor] = []

            for start in range(0, C_tot, C):
                end = min(C_tot, start + C)
                y_c, M_st, Sig_st, S_st, k_conf_st, _, wy_cache, rb_next = bayes_layer.step_chunk_core(
                    q_rot_h[:, :, start:end, :],
                    k_rot[:, :, start:end, :],
                    v_f[:, :, start:end, :],
                    log_a_all[:, :, start:end],
                    eta_base[:, :, start:end],
                    M_st,
                    Sig_st,
                    S_st,
                    k_conf_st,
                    sal_c=sal_all[:, start:end] if bayes_layer.use_rb_cusum else None,
                    rb_bp_st=rb_bp_st,
                    rb_bm_st=rb_bm_st,
                    return_wy=True,
                    return_rb=True,
                )
                rb_bp_st, rb_bm_st = rb_next
                M_prev_c, U_c, k_h_c, L_h_c, Gamma_h_c = wy_cache
                mt_g_c = self.wy_adjoint_pullback(
                    M_prev_c, U_c, k_h_c, L_h_c, Gamma_h_c, g_f[:, :, start:end, :]
                )
                y_fwds.append(y_c)
                mt_gs.append(mt_g_c)

            y_fwd_bthd = torch.cat(y_fwds, dim=2).transpose(1, 2).contiguous()
            Mt_g_bthd = torch.cat(mt_gs, dim=2).transpose(1, 2).contiguous()
            logits = self.compute_folded_logits(Mt_g_bthd, y_fwd_bthd, h_norm, theta_curr, E_hat_flat)
            Sig_tril_next = _pack_sym_tril(Sig_st, bayes_layer._tril_rows, bayes_layer._tril_cols)

        next_bayes = BayesDeltaSRv2State(
            M=M_st,
            Sigma_tril=Sig_tril_next,
            S=S_st,
            c=c_last,
            k_conf=k_conf_st,
            step_count=bayes_state.step_count + C_tot,
            rb_bp=rb_bp_st,
            rb_bm=rb_bm_st,
        )
        return logits, next_bayes, next_atcd

    def forward(
        self,
        tokens: torch.Tensor,
        h: torch.Tensor,
        tok_emb_weight: torch.Tensor,
        *,
        bayes_layer: BayesDeltaSRv2Layer | None = None,
    ) -> torch.Tensor:
        """Forward entrypoint; delegates to `forward_on_bayes_layer` (or a default precision filter if omitted)."""
        if bayes_layer is not None:
            return self.forward_on_bayes_layer(tokens, h, tok_emb_weight, bayes_layer)
        # Standalone fallback: pure vocab-centered folded readout with static mode + identity rotation
        E_hat_heads, E_hat_flat, e_hat_mean = self.compute_vocab_basis(tok_emb_weight)
        B, T, _ = h.shape
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        hpg = self.heads_per_group
        atcd_state = self.init_state(B, h.device, h.dtype)
        k_write_unrot, q_fwd_unrot, eta_base, h_norm, _ = self._prepare_causal_keys_and_eta(
            tokens, h, E_hat_heads, atcd_state
        )
        v_f = self.compute_consequent_values(tokens, E_hat_heads, e_hat_mean)
        g_f = F.normalize(self.g_up(self.g_down(h_norm)).view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        theta_zero = torch.zeros((B, T, G, d // 2), dtype=torch.float32, device=h.device)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            k_h = k_write_unrot.repeat_interleave(hpg, dim=1) if hpg > 1 else k_write_unrot
            q_h = q_fwd_unrot.repeat_interleave(hpg, dim=1) if hpg > 1 else q_fwd_unrot
            beta_h = (eta_base / (0.5 + eta_base)).clamp(max=0.98)
            beta_h = beta_h.repeat_interleave(hpg, dim=1) if hpg > 1 else beta_h
            log_a_h = torch.zeros_like(beta_h)
            M_st = torch.zeros((B, H, d, d), dtype=torch.float32, device=h.device)
            y_fwds, mt_gs = [], []
            C = min(self.chunk_size, 8)
            for start in range(0, T, C):
                end = min(T, start + C)
                y_c, M_next, U_c, L_c, Gamma_c = _wy_mean_chunk(
                    M_st,
                    k_h[:, :, start:end, :],
                    v_f[:, :, start:end, :],
                    q_h[:, :, start:end, :],
                    log_a_h[:, :, start:end],
                    beta_h[:, :, start:end],
                )
                mt_g_c = self.wy_adjoint_pullback(M_st, U_c, k_h[:, :, start:end, :], L_c, Gamma_c, g_f[:, :, start:end, :])
                M_st = M_next
                y_fwds.append(y_c)
                mt_gs.append(mt_g_c)
            y_fwd_bthd = torch.cat(y_fwds, dim=2).transpose(1, 2).contiguous()
            Mt_g_bthd = torch.cat(mt_gs, dim=2).transpose(1, 2).contiguous()
            return self.compute_folded_logits(Mt_g_bthd, y_fwd_bthd, h_norm, theta_zero, E_hat_flat)


__all__ = [
    "BayesDeltaSRv2State",
    "BayesDeltaSRv2Layer",
    "ATCDHeadState",
    "ATCDLogitHead",
    "clone_bayes_delta_state",
    "count_bayes_delta_live_state_floats",
    "rb_cusum_chunk_parallel",
]
