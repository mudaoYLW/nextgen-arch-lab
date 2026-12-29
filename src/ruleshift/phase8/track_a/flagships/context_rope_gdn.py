"""Context-RoPE + Iso-State Wide-Key Rectangular Anchored GDN (`cr_gdn_wide`, `cr_gdn_pure`) & Controls.

Ultra-minimal 4-line subtractive-algebraic primitive suite (zero HMM, zero CUSUM, zero probes, zero aux loss):
  1. `gdn_s45_conv` : Control (`ShortConv1d(k=4)`, `alpha_bias=4.5`, `beta=sigmoid(eta)`, `sigmoid(g)`).
  2. `gdn_ctx_add`  : Stripped `bayes_delta_sr_v2` ablation (additive `ctx_trace`, grouped `k/alpha/eta`, no `ShortConv1d`).
  3. `cr_gdn_wide`  : Context-RoPE (`SO(2)^{d_k/2}` by `pi*W_phi(RMSNorm(c_{t-1}))`) + Wide-Key (`H//2, 2*d, d`) + Half-Archive.
  4. `cr_gdn_pure`  : Identical to `cr_gdn_wide`, except ALL heads pinned `log_alpha === 0.0` (pure directional Householder).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import _gated_ema_scan_logspace
from ruleshift.phase8.track_a.models import CausalShortConv1d


def _apply_context_rope(x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Apply exact `SO(2)^{d_k/2}` pairwise rotation `(x1*cos - x2*sin, x1*sin + x2*cos)` in FP32."""
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = torch.cos(phi.float()), torch.sin(phi.float())
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _wy_chunkwise_rect(
    q_c: torch.Tensor,    # [B, H, N_c, C, d_k] fp32
    k_c: torch.Tensor,    # [B, H, N_c, C, d_k] fp32
    v_c: torch.Tensor,    # [B, H, N_c, C, d_v] fp32
    log_a: torch.Tensor,  # [B, H, N_c, C] fp32 (<= 0)
    b_c: torch.Tensor,    # [B, H, N_c, C] fp32
    M: torch.Tensor,      # [B, H, d_v, d_k] fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Tensor-Core chunkwise WY Delta Rule for arbitrary rectangular `(d_k, d_v)` in FP32."""
    N_c, C, d_v, device = q_c.shape[2], q_c.shape[3], v_c.shape[-1], q_c.device
    L = torch.cumsum(log_a, dim=-1)
    exp_diff = torch.exp((L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-60.0, max=0.0))
    idx = torch.arange(C, device=device)
    G_strict, G_causal = exp_diff * (idx[:, None] > idx[None, :]), exp_diff * (idx[:, None] >= idx[None, :])

    A = b_c.unsqueeze(-1) * G_strict * torch.matmul(k_c, k_c.transpose(-1, -2))
    eye = torch.eye(C, dtype=torch.float32, device=device).view(1, 1, 1, C, C)
    exp_L = torch.exp(L.clamp(min=-60.0, max=0.0))

    rhs = torch.cat([b_c.unsqueeze(-1) * v_c, (b_c * exp_L).unsqueeze(-1) * k_c], dim=-1)
    UW = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    U_wy, W_wy = UW[..., :d_v], UW[..., d_v:]
    qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_causal

    ys: list[torch.Tensor] = []
    for ci in range(N_c):
        Mt = M.transpose(-1, -2)
        U_c = U_wy[:, :, ci] - torch.matmul(W_wy[:, :, ci], Mt)
        ys.append(exp_L[:, :, ci].unsqueeze(-1) * torch.matmul(q_c[:, :, ci], Mt) + torch.matmul(qk[:, :, ci], U_c))
        L_end = L[:, :, ci, -1:]
        decay_end = torch.exp(L_end.clamp(min=-60.0, max=0.0)).unsqueeze(-1)
        k_scaled = torch.exp((L_end - L[:, :, ci]).clamp(min=-60.0, max=0.0)).unsqueeze(-1) * k_c[:, :, ci]
        M = decay_end * M + torch.matmul(U_c.transpose(-1, -2), k_scaled)
    return torch.cat(ys, dim=2), M


@dataclass
class ContextRoPEGDNState:
    M: torch.Tensor                     # [B, H_mem, d_v, d_k] fp32
    conv_q: torch.Tensor | None = None  # [B, H_mem * d_k, k - 1]
    conv_k: torch.Tensor | None = None  # [B, n_groups * d_k, k - 1]
    conv_v: torch.Tensor | None = None  # [B, H_mem * d_v, k - 1]
    c: torch.Tensor | None = None       # [B, r_c] fp32
    step_count: int = 0


def clone_context_rope_gdn_state(state: ContextRoPEGDNState) -> ContextRoPEGDNState:
    return ContextRoPEGDNState(
        M=state.M.clone(),
        conv_q=None if state.conv_q is None else state.conv_q.clone(),
        conv_k=None if state.conv_k is None else state.conv_k.clone(),
        conv_v=None if state.conv_v is None else state.conv_v.clone(),
        c=None if state.c is None else state.c.clone(),
        step_count=int(state.step_count),
    )


def count_context_rope_gdn_live_state_floats(state: ContextRoPEGDNState) -> int:
    return int(state.M.numel() + sum(t.numel() for t in (state.conv_q, state.conv_k, state.conv_v, state.c) if t is not None))


class ContextRoPEGDNLayer(nn.Module):
    """Unified Context-RoPE Wide-Key Rectangular Anchored GDN & zero-confounder control layer."""

    def __init__(
        self, d_model: int, n_heads: int, *, chunk_size: int = 8, iso_state: bool = False,
        wide_key: bool = False, n_groups: int | None = None, use_short_conv: bool = True,
        short_conv_k: int = 4, ctx_mode: str = "rope", archive_frac: float = 0.5,
        alpha_bias: float = 4.5, eta_bias: float = -0.5, rho_bias: float = 3.0, **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        if d_model % n_heads != 0 or ctx_mode not in ("none", "add", "rope"):
            raise ValueError(f"Invalid config: d_model={d_model}, n_heads={n_heads}, ctx_mode={ctx_mode!r}")

        self.d_model, self.n_heads, self.head_dim = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        self.chunk_size, self.iso_state, self.wide_key, self.ctx_mode = int(chunk_size), bool(iso_state), bool(wide_key), ctx_mode
        self.use_short_conv = bool(use_short_conv) and int(short_conv_k) > 1
        self.short_conv_k = int(short_conv_k) if self.use_short_conv else 1

        self.H_mem = max(1, self.n_heads // 2) if self.wide_key else self.n_heads
        self.d_k, self.d_v = (2 * self.head_dim) if self.wide_key else self.head_dim, self.head_dim
        if self.ctx_mode == "rope" and (self.d_k % 2 != 0):
            raise ValueError(f"Context-RoPE requires even d_k, got {self.d_k}")

        G = self.H_mem if n_groups is None else int(n_groups)
        if G < 1 or G > self.H_mem or (self.H_mem % G != 0):
            raise ValueError(f"n_groups ({G}) must divide H_mem ({self.H_mem})")
        self.n_groups, self.heads_per_group = G, self.H_mem // G

        self.archive_frac = float(archive_frac)
        self.n_archive = 0 if self.archive_frac <= 0.0 else (G if self.archive_frac >= 1.0 else min(G, max(1, int(G * self.archive_frac))))
        self.n_decay = G - self.n_archive

        q_dim, k_dim, v_dim = self.H_mem * self.d_k, G * self.d_k, self.H_mem * self.d_v
        self.q_proj, self.k_proj = nn.Linear(self.d_model, q_dim, bias=False), nn.Linear(self.d_model, k_dim, bias=False)
        self.v_proj, self.g_proj = nn.Linear(self.d_model, v_dim, bias=False), nn.Linear(self.d_model, v_dim, bias=False)
        self.conv_q = CausalShortConv1d(q_dim, self.short_conv_k) if self.use_short_conv else None
        self.conv_k = CausalShortConv1d(k_dim, self.short_conv_k) if self.use_short_conv else None
        self.conv_v = CausalShortConv1d(v_dim, self.short_conv_k) if self.use_short_conv else None

        self.ctx_rank = max(8, self.d_model // 4) if self.ctx_mode != "none" else 0
        self.rho_proj = nn.Linear(self.d_model, 1, bias=True) if self.ctx_rank > 0 else None
        self.ctx_down = nn.Linear(self.d_model, self.ctx_rank, bias=False) if self.ctx_rank > 0 else None
        self.ctx_norm = nn.RMSNorm(self.ctx_rank, eps=1e-5) if self.ctx_rank > 0 else None
        self.phi_proj = nn.Linear(self.ctx_rank, G * (self.d_k // 2), bias=False) if self.ctx_mode == "rope" else None
        self.q_ctx_proj = nn.Linear(self.ctx_rank, q_dim, bias=False) if self.ctx_mode == "add" else None
        self.k_ctx_proj = nn.Linear(self.ctx_rank, k_dim, bias=False) if self.ctx_mode == "add" else None

        self.alpha_proj = nn.Linear(self.d_model, self.n_decay, bias=True) if self.n_decay > 0 else None
        self.eta_proj = nn.Linear(self.d_model, G, bias=True)
        self.o_norm, self.o_proj = nn.RMSNorm(self.d_v, eps=1e-5), nn.Linear(v_dim, self.d_model, bias=False)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if self.alpha_proj is not None:
            nn.init.constant_(self.alpha_proj.bias, float(alpha_bias))
        nn.init.constant_(self.eta_proj.bias, float(eta_bias))
        if self.rho_proj is not None:
            nn.init.constant_(self.rho_proj.bias, float(rho_bias))

    def set_capacity_scale(self, scale: float) -> None: del scale
    def aux_probe_loss(self) -> torch.Tensor: return torch.zeros((), device=self.o_proj.weight.device, dtype=torch.float32)

    def state_floats(self, batch_size: int = 1) -> int:
        conv_f = (self.H_mem * self.d_k + self.n_groups * self.d_k + self.H_mem * self.d_v) * (self.short_conv_k - 1) if self.use_short_conv else 0
        return int(batch_size) * (self.H_mem * self.d_v * self.d_k + conv_f + self.ctx_rank)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> ContextRoPEGDNState:
        B = int(batch_size)
        return ContextRoPEGDNState(
            M=torch.zeros((B, self.H_mem, self.d_v, self.d_k), dtype=torch.float32, device=device),
            conv_q=None if self.conv_q is None else self.conv_q.init_state(B, device, dtype),
            conv_k=None if self.conv_k is None else self.conv_k.init_state(B, device, dtype),
            conv_v=None if self.conv_v is None else self.conv_v.init_state(B, device, dtype),
            c=torch.zeros((B, self.ctx_rank), dtype=torch.float32, device=device) if self.ctx_rank > 0 else None,
        )

    def _run(self, u: torch.Tensor, state: ContextRoPEGDNState, *, streaming: bool) -> tuple[torch.Tensor, ContextRoPEGDNState]:
        B, T, _ = u.shape
        H, G, hpg, dk, dv, C = self.H_mem, self.n_groups, self.heads_per_group, self.d_k, self.d_v, self.chunk_size
        q_raw, k_raw, v_raw = self.q_proj(u), self.k_proj(u), self.v_proj(u)

        cq_next = ck_next = cv_next = None
        if self.use_short_conv:
            if streaming:
                q_raw, cq_next = self.conv_q.forward_streaming_chunk(q_raw, state.conv_q)  # type: ignore[union-attr,arg-type]
                k_raw, ck_next = self.conv_k.forward_streaming_chunk(k_raw, state.conv_k)  # type: ignore[union-attr,arg-type]
                v_raw, cv_next = self.conv_v.forward_streaming_chunk(v_raw, state.conv_v)  # type: ignore[union-attr,arg-type]
            else:
                q_raw, k_raw, v_raw = self.conv_q(q_raw), self.conv_k(k_raw), self.conv_v(v_raw)  # type: ignore[misc]

        phi_raw = c_next = None
        if self.ctx_mode != "none":
            rho_logit, u_cd = self.rho_proj(u).squeeze(-1).float(), self.ctx_down(u).float()  # type: ignore[misc]
            with torch.amp.autocast(device_type=u.device.type, enabled=False):
                z_prev, _, c_next = _gated_ema_scan_logspace(
                    F.logsigmoid(rho_logit), torch.sigmoid(-rho_logit).unsqueeze(-1) * u_cd, state.c.float()  # type: ignore[union-attr]
                )
            c_tilde = self.ctx_norm(z_prev.to(u.dtype))  # type: ignore[misc]
            if self.ctx_mode == "add":
                q_raw, k_raw = q_raw + self.q_ctx_proj(c_tilde), k_raw + self.k_ctx_proj(c_tilde)  # type: ignore[misc]
            else:
                phi_raw = self.phi_proj(c_tilde)  # type: ignore[misc]

        alpha_raw = None if self.alpha_proj is None else self.alpha_proj(u)
        eta_raw, g_raw = self.eta_proj(u), self.g_proj(u)

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            q = F.normalize(q_raw.view(B, T, H, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
            k = F.normalize(k_raw.view(B, T, G, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
            v = v_raw.view(B, T, H, dv).transpose(1, 2).float()
            if self.ctx_mode == "rope":
                phi = math.pi * phi_raw.view(B, T, G, dk // 2).transpose(1, 2).float()  # type: ignore[union-attr]
                q, k = _apply_context_rope(q, phi.repeat_interleave(hpg, 1) if hpg > 1 else phi), _apply_context_rope(k, phi)

            if self.n_decay == 0:
                log_a = torch.zeros((B, G, T), dtype=torch.float32, device=u.device)
            else:
                la_dec = F.logsigmoid(alpha_raw.transpose(1, 2).float())  # type: ignore[union-attr]
                log_a = la_dec if self.n_archive == 0 else torch.cat([torch.zeros((B, self.n_archive, T), dtype=torch.float32, device=u.device), la_dec], dim=1)
            beta = torch.sigmoid(eta_raw.transpose(1, 2).float())
            if hpg > 1:
                k, log_a, beta = k.repeat_interleave(hpg, 1), log_a.repeat_interleave(hpg, 1), beta.repeat_interleave(hpg, 1)

            pad = 0 if T <= C else (C - (T % C)) % C
            N_c, C_eff = (1, T) if T <= C else ((T + pad) // C, C)
            if pad > 0:
                q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
                log_a, beta = F.pad(log_a, (0, pad), value=0.0), F.pad(beta, (0, pad), value=0.0)
            y_all, M_next = _wy_chunkwise_rect(
                q.view(B, H, N_c, C_eff, dk), k.view(B, H, N_c, C_eff, dk), v.view(B, H, N_c, C_eff, dv),
                log_a.view(B, H, N_c, C_eff), beta.view(B, H, N_c, C_eff), state.M.float(),
            )
            y = y_all[:, :, :T, :]

        y_out = self.o_norm(y.to(u.dtype)).transpose(1, 2).contiguous().view(B, T, H * dv)
        st_next = ContextRoPEGDNState(M=M_next, conv_q=cq_next, conv_k=ck_next, conv_v=cv_next, c=c_next, step_count=state.step_count + T)
        return self.o_proj(y_out * torch.sigmoid(g_raw)), st_next

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        st = ContextRoPEGDNState(
            M=torch.zeros((u.shape[0], self.H_mem, self.d_v, self.d_k), dtype=torch.float32, device=u.device),
            c=torch.zeros((u.shape[0], self.ctx_rank), dtype=torch.float32, device=u.device) if self.ctx_rank > 0 else None,
        )
        return self._run(u, st, streaming=False)[0]

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: ContextRoPEGDNState) -> tuple[torch.Tensor, ContextRoPEGDNState]:
        return self._run(u_chunk, state, streaming=True)


__all__ = ["_apply_context_rope", "_wy_chunkwise_rect", "ContextRoPEGDNState", "ContextRoPEGDNLayer", "clone_context_rope_gdn_state", "count_context_rope_gdn_live_state_floats"]
