"""Occam's-Razor Minimal Kalman/RLS Fast-Weight DeltaNet Ablation Suite.

Isolates the minimal algebraic core behind `BayesDelta-SR v2`'s OOD and noise gains
with single-pass Block-Woodbury Cholesky-WY (zero token loops, zero Pass-1/Pass-2
double work, zero auxiliary losses):

  1. `kalman_delta_minimal` (`use_huber=False, use_flush=False`):
     Pure 5-line Matrix Kalman / RLS Fast-Weight DeltaNet with shared SPD covariance
     `Sigma [B, G, d, d]` (`0 < lam_min <= Sigma <= I`, losslessly packed as `Sigma_tril`):
       - Block-RLS Cholesky-Kalman gain: `g_t = (omega_t Sigma_{t-1} k_t) / (r + omega_t k_t^T Sigma_{t-1} k_t)`
       - Chunk-WY fast-weight update:    `M_t = alpha_t M_{t-1} + (v_t - alpha_t M_{t-1} k_t) g_t^T`
       - Woodbury SPD covariance step:   `Sigma_post = Sigma_0 - Z^T Z`, `Sigma_next = rho_c Sigma_post + (1 - rho_c) I`
  2. `kalman_delta_huber` (`use_huber=True, use_flush=False`):
     Adds ONLY a 2-line detached shrinkage-aware Huber variance damping on `omega_t`
     reusing the pre-chunk prediction `k_c @ M^T` already needed for `rhs` (zero extra solves).
  3. `kalman_delta_flush` (`use_huber=True, use_flush=True`):
     Adds ONLY a lightweight telescoping CUSUM flush (`u_flush = relu(p_t - p_{t-1})`,
     with optional `use_rb_cusum=True` for Stage A2 `1D-ARC`).

Backbone matches `GatedDeltaNetFastLayer` & `BayesDeltaSRv2Layer` (no `ShortConv1d` / `ctx_trace`)
with `gdn_hybrid`'s L2-normalized Q/K, `alpha_proj.bias = 3.0`, `eta_proj.bias = -0.5`,
`o_norm = RMSNorm(d_h)`, and `SiLU` output gate `g = silu(W_g u)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import (
    _cusum_3tuple_parallel,
    rb_cusum_chunk_parallel,
)


def _inv_sigmoid(y: float) -> float:
    yc = min(1.0 - 1e-6, max(1e-6, float(y)))
    return math.log(yc / (1.0 - yc))


def _inv_softplus(y: float) -> float:
    yc = max(1e-6, float(y))
    return yc if yc > 20.0 else math.log(math.expm1(yc))


def _pack_sym_tril(mat: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    return mat[..., rows, cols].contiguous()


def _unpack_sym_tril(vec: torch.Tensor, d: int, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    out = vec.new_zeros((*vec.shape[:-1], d, d))
    out[..., rows, cols] = vec
    out[..., cols, rows] = vec
    return out


@dataclass
class MinimalKalmanDeltaState:
    """Exact O(1) FP32 streaming state for `MinimalKalmanDeltaLayer`."""

    M: torch.Tensor                    # [B, H, d, d] fp32 fast weights
    Sigma_tril: torch.Tensor           # [B, G, d*(d+1)//2] fp32 lossless lower triangle of SPD Sigma
    S: torch.Tensor | None = None      # [B, G] fp32 CUSUM state (only when use_flush=True)
    rb_bp: torch.Tensor | None = None  # [B, G] fp32 RB-CUSUM pos budget (only when use_flush & use_rb_cusum)
    rb_bm: torch.Tensor | None = None  # [B, G] fp32 RB-CUSUM neg budget (only when use_flush & use_rb_cusum)
    step_count: int = 0


def clone_minimal_kalman_state(state: MinimalKalmanDeltaState) -> MinimalKalmanDeltaState:
    """Deep-clone `MinimalKalmanDeltaState` without mutating the original."""
    return MinimalKalmanDeltaState(
        M=state.M.clone(),
        Sigma_tril=state.Sigma_tril.clone(),
        S=None if state.S is None else state.S.clone(),
        rb_bp=None if state.rb_bp is None else state.rb_bp.clone(),
        rb_bm=None if state.rb_bm is None else state.rb_bm.clone(),
        step_count=int(state.step_count),
    )


def count_minimal_kalman_live_state_floats(state: MinimalKalmanDeltaState) -> int:
    """Count exact live floating-point elements in `MinimalKalmanDeltaState`."""
    extra = sum(t.numel() for t in (state.S, state.rb_bp, state.rb_bm) if t is not None)
    return int(state.M.numel() + state.Sigma_tril.numel() + extra)


class MinimalKalmanDeltaLayer(nn.Module):
    """Minimal single-pass Block-Woodbury Cholesky-WY Kalman/RLS DeltaNet."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        iso_state: bool = False,
        n_groups: int | None = None,
        use_huber: bool = False,
        use_flush: bool = False,
        use_rb_cusum: bool = False,
        window_size: int = 72,
        c_huber: float = 2.0,
        cusum_max: float = 6.0,
        alpha_bias_init: float = 3.0,
        eta_bias_init: float = -0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if use_flush and not use_huber:
            raise ValueError("use_flush=True requires use_huber=True (nested 3-arm ablation ladder)")

        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.chunk_size, self.sub_chunk_size = int(chunk_size), min(int(chunk_size), 8)
        self.iso_state = bool(iso_state)
        self.use_huber, self.use_flush = bool(use_huber), bool(use_flush)
        self.use_rb_cusum = bool(use_rb_cusum and self.use_flush)
        self.window_size, self.c_huber, self.cusum_max = int(window_size), float(c_huber), float(cusum_max)
        self._alpha_bias_init, self._eta_bias_init = float(alpha_bias_init), float(eta_bias_init)
        self._capacity_scale: float = 1.0

        if n_groups is not None:
            G = int(n_groups)
            if G < 1 or G > self.n_heads or (self.n_heads % G != 0):
                raise ValueError(f"n_groups ({G}) must divide n_heads ({self.n_heads})")
        elif self.iso_state:
            G = 1
        else:
            G = (self.n_heads // 2) if (self.n_heads >= 4 and self.n_heads % 2 == 0) else 1
        self.n_groups, self.heads_per_group = G, self.n_heads // G
        self._sym_tril_size = self.head_dim * (self.head_dim + 1) // 2

        # Backbone matching GatedDeltaNetFastLayer / ExactGatedDeltaNetLayer (zero confounders)
        self.qvg_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, G * self.head_dim, bias=False)
        self.alpha_proj = nn.Linear(self.d_model, G, bias=True)
        self.eta_proj = nn.Linear(self.d_model, G, bias=True)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-5)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        # Bounded 1D scalar parameters (shape=(G,) -> automatic WD=0.0!)
        self.sig_ale2_logit = nn.Parameter(torch.full((G,), _inv_sigmoid((0.50 - 0.15) / 1.85)))
        self.tau_rob_logit: nn.Parameter | None = (
            nn.Parameter(torch.full((G,), _inv_sigmoid((1.00 - 0.50) / 1.50))) if self.use_huber else None
        )
        if self.use_flush:
            h_init, sharp_init = (1.25, 10.0) if self.use_rb_cusum else (2.20, 2.50)
            self.cusum_kappa_logit: nn.Parameter | None = nn.Parameter(torch.full((G,), _inv_sigmoid((0.72 - 0.20) / 1.30)))
            self.cusum_h_logit: nn.Parameter | None = nn.Parameter(torch.full((G,), _inv_sigmoid((h_init - 0.50) / 3.50)))
            self.cusum_sharp_raw: nn.Parameter | None = nn.Parameter(torch.full((G,), _inv_softplus(sharp_init - 1.0)))
            self.lam_rst_raw: nn.Parameter | None = nn.Parameter(torch.full((G,), _inv_softplus(3.00)))
        else:
            self.cusum_kappa_logit = self.cusum_h_logit = self.cusum_sharp_raw = self.lam_rst_raw = None

        tril_idx = torch.tril_indices(self.head_dim, self.head_dim)
        self.register_buffer("_tril_rows", tril_idx[0], persistent=False)
        self.register_buffer("_tril_cols", tril_idx[1], persistent=False)
        self.register_buffer("_I_d", torch.eye(self.head_dim, dtype=torch.float32), persistent=False)
        C_sub = self.sub_chunk_size
        self.register_buffer("_I_sub", torch.eye(C_sub, dtype=torch.float32), persistent=False)
        self.register_buffer("_tril0_sub", torch.tril(torch.ones((C_sub, C_sub), dtype=torch.float32)), persistent=False)
        self.register_buffer("_tril_s_sub", torch.tril(torch.ones((C_sub, C_sub), dtype=torch.float32), diagonal=-1), persistent=False)

        self._init_weights()
        self._last_w_hub: torch.Tensor | None = None
        self._last_u_flush: torch.Tensor | None = None
        self._last_cusum_S: torch.Tensor | None = None

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.alpha_proj.bias, self._alpha_bias_init)
        nn.init.constant_(self.eta_proj.bias, self._eta_bias_init)

    def set_capacity_scale(self, scale: float) -> None:
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def aux_probe_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.o_proj.weight.device, dtype=torch.float32)

    def get_last_diagnostics(self) -> dict[str, torch.Tensor | None]:
        return {"w_hub": self._last_w_hub, "u_flush": self._last_u_flush, "cusum_S": self._last_cusum_S}

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> MinimalKalmanDeltaState:
        del dtype
        B = int(batch_size)
        eye_tril = _pack_sym_tril(self._I_d.to(device=device, dtype=torch.float32), self._tril_rows, self._tril_cols)
        return MinimalKalmanDeltaState(
            M=torch.zeros((B, self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=device),
            Sigma_tril=eye_tril.view(1, 1, self._sym_tril_size).expand(B, self.n_groups, -1).contiguous(),
            S=torch.zeros((B, self.n_groups), dtype=torch.float32, device=device) if self.use_flush else None,
            rb_bp=torch.ones((B, self.n_groups), dtype=torch.float32, device=device) if self.use_rb_cusum else None,
            rb_bm=torch.ones((B, self.n_groups), dtype=torch.float32, device=device) if self.use_rb_cusum else None,
            step_count=0,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        extra = (G + (2 * G if self.use_rb_cusum else 0)) if self.use_flush else 0
        return int(batch_size) * (H * d * d + G * self._sym_tril_size + extra)

    def _get_masks(self, c_act: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if c_act == self.sub_chunk_size:
            return self._I_sub.float(), self._tril0_sub.float(), self._tril_s_sub.float()
        ones = torch.ones((c_act, c_act), dtype=torch.float32, device=device)
        return torch.eye(c_act, dtype=torch.float32, device=device), torch.tril(ones), torch.tril(ones, diagonal=-1)

    def _project(self, u: torch.Tensor) -> tuple[torch.Tensor, ...]:
        B, T, _ = u.shape
        H, G, d = self.n_heads, self.n_groups, self.head_dim
        q_u, v_u, g_u = self.qvg_proj(u).chunk(3, dim=-1)
        q_f = F.normalize(q_u.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(self.k_proj(u).view(B, T, G, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v_u.view(B, T, H, d).transpose(1, 2).float()
        a_logit = self.alpha_proj(u).transpose(1, 2).float()
        return q_f, k_f, v_f, F.silu(g_u), F.logsigmoid(a_logit), torch.sigmoid(self.eta_proj(u).transpose(1, 2).float()), a_logit

    def _kalman_chunk_core(
        self,
        q_c: torch.Tensor, k_c: torch.Tensor, v_flat: torch.Tensor,
        log_a0: torch.Tensor, eta_c: torch.Tensor,
        M_flat: torch.Tensor, Sig: torch.Tensor,
        S_st: torch.Tensor | None, rb_bp_st: torch.Tensor | None, rb_bm_st: torch.Tensor | None,
        *,
        r_g: torch.Tensor, I_c: torch.Tensor, tril0: torch.Tensor, tril_s: torch.Tensor,
        sal_c: torch.Tensor | None = None, pre_decay: tuple[Any, ...] | None = None,
    ) -> tuple[Any, ...]:
        """Single-pass Block-Woodbury Cholesky-WY Kalman/RLS chunk step (exact SPD, zero token loops)."""
        B, G, C_act, d = k_c.shape
        hpg = self.heads_per_group
        kM = torch.matmul(k_c, M_flat)  # reused for both Huber/CUSUM innovation & WY rhs

        # ---- Surgical Switch 1: 2-line detached Huber observation-variance inflation ----
        w_hub = u_flush = S_vec = a_conf = z = None
        if self.use_huber:
            assert self.tau_rob_logit is not None
            e_L0 = torch.exp(torch.cumsum(log_a0, dim=-1).clamp(min=-60.0)) if pre_decay is None else pre_decay[3]
            with torch.no_grad():
                pred_pre = e_L0.unsqueeze(-1) * kM
                k_n2 = (k_c * k_c).sum(dim=-1)
                s_prior_raw = (torch.matmul(k_c, Sig) * k_c).sum(dim=-1)
                a_shrink = (k_n2 - s_prior_raw).clamp(min=0.0, max=1.0)
                n_eff = (r_g * a_shrink / s_prior_raw.clamp(min=1e-4)).clamp_min(0.0)
                a_conf = n_eff / (1.0 + n_eff)
                v_exp = a_shrink.unsqueeze(-1) * v_flat
                e_rms = torch.sqrt((v_exp - pred_pre).pow(2).mean(dim=-1) + 1e-8)
                s_rms = torch.sqrt(0.5 * (v_exp.pow(2).mean(dim=-1) + pred_pre.pow(2).mean(dim=-1)) + 1e-4)
                ratio_det = e_rms / s_rms
            z = (2.0 * ratio_det) / torch.sqrt(1.0 + 1.0 / (r_g * (1.0 + n_eff)))
            tau_rob = (0.50 + 1.50 * torch.sigmoid(self.tau_rob_logit.float())).view(1, G, 1)
            w_hub = 1.0 - a_conf * (1.0 - torch.rsqrt(1.0 + (z / tau_rob).pow(2)))

        # ---- Surgical Switch 2: 3-line telescoping CUSUM flush (+ optional Stage A2 RB-CUSUM) ----
        if self.use_flush:
            assert self.cusum_kappa_logit is not None and self.cusum_h_logit is not None
            assert self.cusum_sharp_raw is not None and self.lam_rst_raw is not None
            assert S_st is not None and a_conf is not None and z is not None and w_hub is not None
            kappa = (0.20 + 1.30 * torch.sigmoid(self.cusum_kappa_logit.float())).view(1, G, 1)
            h_cus = (0.50 + 3.50 * torch.sigmoid(self.cusum_h_logit.float())).view(1, G, 1)
            s_sr = (1.00 + F.softplus(self.cusum_sharp_raw.float())).view(1, G, 1)
            lam_rst = (0.50 + F.softplus(self.lam_rst_raw.float())).view(1, G, 1)
            delta_cus = a_conf * (self.c_huber * torch.tanh(z / self.c_huber) - kappa)
            if self.use_rb_cusum:
                assert rb_bp_st is not None and rb_bm_st is not None and sal_c is not None
                S_vec, rb_bp_next, rb_bm_next = rb_cusum_chunk_parallel(
                    delta_cus, sal_c, S_st, rb_bp_st, rb_bm_st, w_swa=float(self.window_size), s_max=self.cusum_max
                )
            else:
                S_vec, rb_bp_next, rb_bm_next = _cusum_3tuple_parallel(delta_cus, S_st, self.cusum_max), None, None
            p_prev = torch.sigmoid(s_sr.squeeze(-1) * (S_st - h_cus.squeeze(-1)))
            p_flip = torch.sigmoid(s_sr * (S_vec - h_cus))
            u_flush = F.relu(p_flip - torch.cat([p_prev.unsqueeze(-1), p_flip[..., :-1]], dim=-1))
            log_a_eff = log_a0 - lam_rst * u_flush
            omega = eta_c * ((1.0 - p_flip) * w_hub + p_flip)
            S_next: torch.Tensor | None = S_vec[..., -1]
        else:
            log_a_eff, omega = log_a0, (eta_c if w_hub is None else eta_c * w_hub)
            S_next = rb_bp_next = rb_bm_next = None

        # ---- Core 5-Line Block-Woodbury Cholesky-Kalman / RLS Covariance & Gain Update ----
        if pre_decay is not None and not self.use_huber and pre_decay[6] is not None:
            sqrt_w, k_til = pre_decay[6], pre_decay[7]
        else:
            sqrt_w = torch.sqrt(omega.clamp_min(1e-12))
            k_til = sqrt_w.unsqueeze(-1) * k_c
        S_K = torch.matmul(k_til, Sig)
        r_I = r_g.unsqueeze(-1) * I_c if (pre_decay is None or pre_decay[8] is None) else pre_decay[8]
        L_ch = torch.linalg.cholesky(r_I + torch.matmul(S_K, k_til.transpose(-1, -2)))
        Z = torch.linalg.solve_triangular(L_ch, S_K, upper=False)
        G_gain = (sqrt_w / torch.diagonal(L_ch, dim1=-2, dim2=-1)).unsqueeze(-1) * Z
        Sig_post = Sig - torch.matmul(Z.transpose(-1, -2), Z)

        # ---- Core 4-Line Exact Chunk-WY Mean Update & Causal Readout ----
        if pre_decay is not None and not self.use_flush:
            _, Gamma0, Gamma_s, e_L, e_end, e_tot = pre_decay[:6]
            rho_end, one_m_rho_I = pre_decay[9], pre_decay[10]
        else:
            L_a = torch.cumsum(log_a_eff, dim=-1)
            exp_diff = torch.exp((L_a.unsqueeze(-1) - L_a.unsqueeze(-2)).clamp(min=-60.0, max=0.0))
            Gamma0, Gamma_s = exp_diff * tril0, exp_diff * tril_s
            e_L = torch.exp(L_a.clamp(min=-60.0))
            L_end = L_a[..., -1:]
            e_end = torch.exp((L_end - L_a).clamp(min=-60.0, max=0.0))
            e_tot = torch.exp(L_end.clamp(min=-60.0)).unsqueeze(-1)
            rho_end = e_tot.clamp(max=1.0 - 1e-4)
            one_m_rho_I = (1.0 - rho_end) * self._I_d.float()

        A_m = Gamma_s * torch.matmul(k_c, G_gain.transpose(-1, -2))
        U = torch.linalg.solve_triangular(I_c + A_m, v_flat - e_L.unsqueeze(-1) * kM, upper=False, unitriangular=True)
        M_t = M_flat.view(B, G, d, hpg, d).permute(0, 1, 3, 2, 4)
        U_h = U.view(B, G, C_act, hpg, d).transpose(2, 3)
        QG = torch.matmul(q_c, G_gain.unsqueeze(2).transpose(-1, -2)) * Gamma0.unsqueeze(2)
        y_c = e_L[:, :, None, :, None] * torch.matmul(q_c, M_t) + torch.matmul(QG, U_h)

        M_next = e_tot * M_flat + torch.matmul(G_gain.transpose(-1, -2), e_end.unsqueeze(-1) * U)
        Sig_next = rho_end * (0.5 * (Sig_post + Sig_post.transpose(-1, -2))) + one_m_rho_I
        return y_c, M_next, Sig_next, S_next, rb_bp_next, rb_bm_next, (w_hub, u_flush, S_vec)

    def _run_sequence(
        self, u: torch.Tensor, M_init: torch.Tensor, Sig_init: torch.Tensor,
        S_init: torch.Tensor | None, rb_bp_init: torch.Tensor | None, rb_bm_init: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        B, T, D = u.shape
        G, hpg, d, C = self.n_groups, self.heads_per_group, self.head_dim, self.sub_chunk_size
        q_f, k_f, v_f, g_act, log_a_all, eta_all, a_logit = self._project(u)
        q_g = q_f.view(B, G, hpg, T, d)
        v_flat_all = v_f.view(B, G, hpg, T, d).permute(0, 1, 3, 2, 4).reshape(B, G, T, hpg * d)

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            r_g = (0.15 + 1.85 * torch.sigmoid(self.sig_ale2_logit.float())).view(1, G, 1)
            I_d_f = self._I_d.float()
            I_sub_f, t0_sub_f, ts_sub_f = self._I_sub.float(), self._tril0_sub.float(), self._tril_s_sub.float()
            sal_all: torch.Tensor | None = None
            if self.use_rb_cusum:
                one_m_a = torch.sigmoid(-a_logit)
                s_hard = F.relu(one_m_a - 0.25) / 0.75
                sal_all = s_hard + 1e-2 * (one_m_a - one_m_a.detach()) if self.training else s_hard

            M_flat = M_init.float().view(B, G, hpg, d, d).permute(0, 1, 4, 2, 3).reshape(B, G, d, hpg * d).contiguous()
            Sig = Sig_init.float()
            S_st = None if S_init is None else S_init.float()
            rb_bp_st = None if rb_bp_init is None else rb_bp_init.float()
            rb_bm_st = None if rb_bm_init is None else rb_bm_init.float()
            ys, w_list, u_list, s_list = [], [], [], []

            def _record(diag: tuple[torch.Tensor | None, ...]) -> None:
                if diag[0] is not None: w_list.append(diag[0].detach())
                if diag[1] is not None: u_list.append(diag[1].detach())
                if diag[2] is not None: s_list.append(diag[2].detach())

            n_full, t_full = T // C, (T // C) * C
            if n_full > 0:
                la_f = log_a_all[:, :, :t_full].view(B, G, n_full, C)
                q_full = q_g[:, :, :, :t_full, :].view(B, G, hpg, n_full, C, d)
                k_full = k_f[:, :, :t_full, :].view(B, G, n_full, C, d)
                v_full = v_flat_all[:, :, :t_full, :].view(B, G, n_full, C, hpg * d)
                eta_f = eta_all[:, :, :t_full].view(B, G, n_full, C)
                sal_f = None if sal_all is None else sal_all[:, :, :t_full].view(B, G, n_full, C)

                L_f = torch.cumsum(la_f, dim=-1)
                e_L_f = torch.exp(L_f.clamp(min=-60.0))
                r_I_sub = r_g.unsqueeze(-1) * I_sub_f
                sw_f = torch.sqrt(eta_f.clamp_min(1e-12)) if not self.use_huber else None
                kt_f = sw_f.unsqueeze(-1) * k_full if sw_f is not None else None
                if not self.use_flush:
                    exp_df = torch.exp((L_f.unsqueeze(-1) - L_f.unsqueeze(-2)).clamp(min=-60.0, max=0.0))
                    G0_f, Gs_f = exp_df * t0_sub_f, exp_df * ts_sub_f
                    Le_f = L_f[..., -1:]
                    e_end_f = torch.exp((Le_f - L_f).clamp(min=-60.0, max=0.0))
                    e_tot_f = torch.exp(Le_f.clamp(min=-60.0)).unsqueeze(-1)
                    rho_f = e_tot_f.clamp(max=1.0 - 1e-4)
                    omr_I_f = (1.0 - rho_f) * I_d_f
                else:
                    G0_f = Gs_f = e_end_f = e_tot_f = rho_f = omr_I_f = None

                for ci in range(n_full):
                    pre: tuple[Any, ...] = (
                        (L_f[:, :, ci], G0_f[:, :, ci], Gs_f[:, :, ci], e_L_f[:, :, ci], e_end_f[:, :, ci], e_tot_f[:, :, ci],
                         None if sw_f is None else sw_f[:, :, ci], None if kt_f is None else kt_f[:, :, ci],
                         r_I_sub, rho_f[:, :, ci], omr_I_f[:, :, ci])
                        if not self.use_flush
                        else (L_f[:, :, ci], None, None, e_L_f[:, :, ci], None, None, None, None, r_I_sub, None, None)
                    )
                    y_c, M_flat, Sig, S_st, rb_bp_st, rb_bm_st, diag = self._kalman_chunk_core(
                        q_full[:, :, :, ci], k_full[:, :, ci], v_full[:, :, ci], la_f[:, :, ci], eta_f[:, :, ci],
                        M_flat, Sig, S_st, rb_bp_st, rb_bm_st, r_g=r_g,
                        I_c=I_sub_f, tril0=t0_sub_f, tril_s=ts_sub_f,
                        sal_c=None if sal_f is None else sal_f[:, :, ci], pre_decay=pre,
                    )
                    ys.append(y_c)
                    _record(diag)

            if t_full < T:
                I_r, t0_r, ts_r = self._get_masks(T - t_full, u.device)
                y_c, M_flat, Sig, S_st, rb_bp_st, rb_bm_st, diag = self._kalman_chunk_core(
                    q_g[:, :, :, t_full:, :], k_f[:, :, t_full:, :], v_flat_all[:, :, t_full:, :],
                    log_a_all[:, :, t_full:], eta_all[:, :, t_full:], M_flat, Sig, S_st, rb_bp_st, rb_bm_st,
                    r_g=r_g, I_c=I_r, tril0=t0_r, tril_s=ts_r,
                    sal_c=None if sal_all is None else sal_all[:, :, t_full:], pre_decay=None,
                )
                ys.append(y_c)
                _record(diag)

            y_all = torch.cat(ys, dim=3).reshape(B, self.n_heads, T, d)
            M_out = M_flat.view(B, G, d, hpg, d).permute(0, 1, 3, 4, 2).reshape(B, self.n_heads, d, d).contiguous()

        self._last_w_hub = torch.cat(w_list, dim=-1) if w_list else None
        self._last_u_flush = torch.cat(u_list, dim=-1) if u_list else None
        self._last_cusum_S = torch.cat(s_list, dim=-1) if s_list else None
        y_out = self.o_norm(y_all.to(u.dtype)).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y_out * g_act), M_out, Sig, S_st, rb_bp_st, rb_bm_st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B = u.shape[0]
        M0 = torch.zeros((B, self.n_heads, self.head_dim, self.head_dim), dtype=torch.float32, device=u.device)
        Sig0 = self._I_d.to(device=u.device, dtype=torch.float32).view(1, 1, self.head_dim, self.head_dim).expand(B, self.n_groups, -1, -1).contiguous()
        S0 = torch.zeros((B, self.n_groups), dtype=torch.float32, device=u.device) if self.use_flush else None
        bp0 = torch.ones((B, self.n_groups), dtype=torch.float32, device=u.device) if self.use_rb_cusum else None
        bm0 = torch.ones((B, self.n_groups), dtype=torch.float32, device=u.device) if self.use_rb_cusum else None
        out, *_ = self._run_sequence(u, M0, Sig0, S0, bp0, bm0)
        return out

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: MinimalKalmanDeltaState
    ) -> tuple[torch.Tensor, MinimalKalmanDeltaState]:
        Sig0 = _unpack_sym_tril(state.Sigma_tril.float(), self.head_dim, self._tril_rows, self._tril_cols)
        out, M_next, Sig_next, S_next, bp_next, bm_next = self._run_sequence(
            u_chunk, state.M, Sig0, state.S, state.rb_bp, state.rb_bm
        )
        new_state = MinimalKalmanDeltaState(
            M=M_next,
            Sigma_tril=_pack_sym_tril(Sig_next, self._tril_rows, self._tril_cols),
            S=S_next, rb_bp=bp_next, rb_bm=bm_next,
            step_count=state.step_count + int(u_chunk.shape[1]),
        )
        return out, new_state


__all__ = [
    "MinimalKalmanDeltaState",
    "MinimalKalmanDeltaLayer",
    "clone_minimal_kalman_state",
    "count_minimal_kalman_live_state_floats",
]
