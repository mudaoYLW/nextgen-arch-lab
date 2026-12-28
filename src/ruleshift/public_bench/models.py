"""Strictly Fair 1-Mixer-Per-Block Sequence Models for Public Benchmarks (MQAR & Real Natural Language LM).

Every architecture shares the EXACT SAME:
  - `d_model`, `n_layers`, `n_heads`, `d_ff` (SwiGLU), Pre-RMSNorm, `N(0, 0.02)` init, tied embedding/LM head,
  - 1 sequence-mixing layer + 1 SwiGLU FFN per block (strict `< 4%` parameter parity across all models!).

Architectures (`PUBLIC_ARCHS`):
  1. `transformer_rope` : Standard Causal Transformer (PyTorch FlashAttention SDPA + QK-Norm + RoPE).
  2. `transformer_nope` : Standard Causal Transformer without RoPE (strong length-extrapolation baseline).
  3. `transformer_swa`  : Sliding-Window Attention Transformer (`W = window_size`, O(1) cache).
  4. `gdn_exact`        : Exact Per-Token Gated DeltaNet (Yang et al., ICLR 2025) with causal ShortConv1d(k=4),
                          per-token alpha_t in (0, 1), Householder beta_t in (0, 2), and exact WY chunkwise solve.
  5. `gdn_fla`          : Official `fla.layers.GatedDeltaNet` (`flash-linear-attention`, CUDA Triton kernels).
  6. `gdn_hybrid`       : Alternating 1:1 `[SWA, gdn_exact]` — exact matched-layout control for `tri_memory`!
  7. `tri_memory`       : Alternating 1:1 `[SWA, TriMemoryFastLayer]` (faithful A10 primitive, bounded epi KV).
  8. `tri_memory_wy`    : Alternating 1:1 `[SWA, TriMemoryWYLayer]` where System 2 IS exact per-token WY GDN
                          and System 3 IS Content-Overwrite Episodic KV — strictly nesting `gdn_hybrid`!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.stream.models import (
    GatedCausalAttention,
    GatedDeltaNetFastLayer,
    StaticKVCache,
    SwiGLU,
    TriMemoryFastLayer,
    TriMemoryState,
)


PUBLIC_ARCHS: tuple[str, ...] = (
    "transformer_rope",
    "transformer_nope",
    "transformer_swa",
    "gdn_exact",
    "gdn_fla",
    "gdn_fla_hybrid",
    "gdn_hybrid",
    "tri_memory",
    "tri_memory_no_epi",
    "tri_memory_wy",
    "tri_memory_v2",
    "tri_memory_v2_no_scratch",
    "dual_memory_otm",
    "dual_memory_otm_decay",
    "dual_memory_otm_anchored",
)


def has_official_fla() -> bool:
    """Return True if official `flash-linear-attention` (`fla.layers.GatedDeltaNet`) is importable."""
    try:
        from fla.layers import GatedDeltaNet  # noqa: F401
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class PublicModelConfig:
    vocab_size: int = 8192
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.667
    window_size: int = 64
    chunk_size: int = 32
    epi_bank_size: int = 256
    epi_write_thresh: float = 0.05
    rope_theta: float = 10000.0
    short_conv_k: int = 4
    tie_embeddings: bool = True
    # TriMemory-V2 / DualMemory-OTM capacity-scheduled training defaults
    v2_p_zero: float = 0.25
    v2_p_tight: float = 0.35
    v2_evict_consolidate: bool = False
    v3_noise_std: float = 0.05
    v3_m_lo_frac: float = 0.125

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


# ---------------------------------------------------------------------------
# Causal Depthwise ShortConv1d (standard in Gated DeltaNet / Mamba-2)
# ---------------------------------------------------------------------------

class CausalShortConv1d(nn.Module):
    """Exact causal depthwise 1D convolution with streaming state parity."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(dim, dim, kernel_size=self.kernel_size, groups=dim, padding=0, bias=True)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.dim, self.kernel_size - 1, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        return F.silu(self.conv(xt).transpose(1, 2))

    @torch.no_grad()
    def forward_streaming_chunk(self, x: torch.Tensor, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xt = x.transpose(1, 2)  # [B, D, C]
        cat = torch.cat([prev.to(xt.dtype), xt], dim=2)
        out = F.silu(self.conv(cat).transpose(1, 2))
        new_prev = cat[:, :, -(self.kernel_size - 1) :].detach()
        return out, new_prev


# ---------------------------------------------------------------------------
# Faithful Per-Token Gated DeltaNet with Causal ShortConv1d (Yang et al., ICLR 2025)
# ---------------------------------------------------------------------------

class ExactGatedDeltaNetLayer(nn.Module):
    """Exact Per-Token Gated DeltaNet with ShortConv1d(k=4) on Q/K/V, L2-norm Q/K, and chunkwise WY recurrence."""

    def __init__(self, d_model: int, n_heads: int, *, chunk_size: int = 32, short_conv_k: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.short_conv_k = int(short_conv_k)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)

        if self.short_conv_k > 1:
            self.q_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
            self.k_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
            self.v_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, 3.0)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -0.5)

        self.o_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, Any]:
        st: dict[str, Any] = {
            "M": torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device),
        }
        if self.q_conv is not None:
            st["qc"] = self.q_conv.init_state(batch_size, device, dtype)
            st["kc"] = self.k_conv.init_state(batch_size, device, dtype)
            st["vc"] = self.v_conv.init_state(batch_size, device, dtype)
        return st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size

        q = self.q_proj(u)
        k = self.k_proj(u)
        v = self.v_proj(u)
        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        else:
            q = F.silu(q)
            k = F.silu(k)
            v = F.silu(v)
        g = F.silu(self.g_proj(u))

        log_a = F.logsigmoid(self.decay_proj(u).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_proj(u).transpose(1, 2).float())

        pad = (C - (T_orig % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_a = F.pad(log_a, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)
        T = q.shape[1]
        N_c = T // C

        q_c = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        k_c = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        v_c = v.view(B, T, H, d).transpose(1, 2).float().view(B, H, N_c, C, d)

        M = torch.zeros(B, H, d, d, dtype=torch.float32, device=u.device)
        y_all, _ = GatedDeltaNetFastLayer._wy_chunkwise(
            q_c, k_c, v_c, log_a.view(B, H, N_c, C), beta.view(B, H, N_c, C), M
        )
        y = y_all[:, :, :T_orig, :].to(u.dtype)
        y = self.o_norm(y).transpose(1, 2).contiguous().view(B, T_orig, D)
        return self.o_proj(y * g)

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q = self.q_proj(u_chunk)
        k = self.k_proj(u_chunk)
        v = self.v_proj(u_chunk)
        new_st = dict(state)
        if self.q_conv is not None:
            q, new_st["qc"] = self.q_conv.forward_streaming_chunk(q, state["qc"])
            k, new_st["kc"] = self.k_conv.forward_streaming_chunk(k, state["kc"])
            v, new_st["vc"] = self.v_conv.forward_streaming_chunk(v, state["vc"])
        else:
            q = F.silu(q)
            k = F.silu(k)
            v = F.silu(v)
        g = F.silu(self.g_proj(u_chunk))

        q_f = F.normalize(q.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, C_act, H, d).transpose(1, 2).float()
        log_a = F.logsigmoid(self.decay_proj(u_chunk).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_proj(u_chunk).transpose(1, 2).float())

        y, new_M = GatedDeltaNetFastLayer._wy_chunkwise(
            q_f.unsqueeze(2), k_f.unsqueeze(2), v_f.unsqueeze(2),
            log_a.unsqueeze(2), beta.unsqueeze(2), state["M"],
        )
        new_st["M"] = new_M
        y_out = self.o_norm(y.to(u_chunk.dtype)).transpose(1, 2).contiguous().view(B, C_act, D)
        return self.o_proj(y_out * g), new_st


# ---------------------------------------------------------------------------
# TriMemoryWYLayer: Exact Per-Token WY GDN (Sys2) + Bounded Content-Overwrite Episodic KV (Sys3)
# Strictly nests `gdn_hybrid` when `enable_episodic=False` for exact causal ablation!
# ---------------------------------------------------------------------------

class TriMemoryWYLayer(nn.Module):
    """Exact Per-Token WY Gated DeltaNet (System 2) + Bounded Content-Overwrite Episodic KV (System 3).

    Uses the EXACT same ShortConv1d + per-token WY Gated DeltaNet recurrence as `ExactGatedDeltaNetLayer`,
    paired with System 3 Content-Overwrite Episodic KV via acyclic Bayesian confidence fusion:
        y = alpha * y_epi + (1 - alpha) * y_lin.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 32,
        epi_bank_size: int = 256,
        epi_write_thresh: float = 0.05,
        short_conv_k: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.short_conv_k = int(short_conv_k)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        if self.short_conv_k > 1:
            self.q_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
            self.k_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
            self.v_conv: CausalShortConv1d | None = CausalShortConv1d(d_model, self.short_conv_k)
        else:
            self.q_conv = self.k_conv = self.v_conv = None

        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, 3.0)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -0.5)
        self.write_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.0)

        self.epi_beta_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        self.epi_ow_logit = nn.Parameter(torch.linspace(-2.0, 2.5, n_heads).view(1, n_heads, 1, 1))
        self.epi_ridge_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5))

        self.o_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _epi_hyperparams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = F.softplus(self.epi_beta_raw) + 1.0
        eta_ow = torch.sigmoid(self.epi_ow_logit)
        ridge = F.softplus(self.epi_ridge_raw) + 0.01
        return beta, eta_ow, ridge

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, Any]:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        st: dict[str, Any] = {
            "tri": TriMemoryState(
                M=torch.zeros(batch_size, H, d, d, dtype=torch.float32, device=device),
                bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
                bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
                bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
                step_count=0,
            ),
        }
        if self.q_conv is not None:
            st["qc"] = self.q_conv.init_state(batch_size, device, dtype)
            st["kc"] = self.k_conv.init_state(batch_size, device, dtype)
            st["vc"] = self.v_conv.init_state(batch_size, device, dtype)
        return st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size

        q = self.q_proj(u)
        k = self.k_proj(u)
        v = self.v_proj(u)
        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_proj(u))

        log_a = F.logsigmoid(self.decay_proj(u).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_proj(u).transpose(1, 2).float())
        w = torch.sigmoid(self.write_proj(u).transpose(1, 2).float())

        pad = (C - (T_orig % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_a = F.pad(log_a, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)
            w = F.pad(w, (0, pad), value=0.0)
        T = q.shape[1]
        N_c = T // C

        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, H, d).transpose(1, 2).float()

        # System 2: Exact Per-Token WY Gated DeltaNet
        M = torch.zeros(B, H, d, d, dtype=torch.float32, device=u.device)
        y_lin, _ = GatedDeltaNetFastLayer._wy_chunkwise(
            q_f.view(B, H, N_c, C, d),
            k_f.view(B, H, N_c, C, d),
            v_f.view(B, H, N_c, C, d),
            log_a.view(B, H, N_c, C),
            beta.view(B, H, N_c, C),
            M,
        )

        # System 3: Bounded Content-Overwrite Episodic Attention (chunk-causal)
        epi_beta, eta_ow, epi_ridge = self._epi_hyperparams()
        chunk_id = torch.arange(T, device=u.device) // C
        strictly_later = chunk_id[:, None] > chunk_id[None, :]

        s_kk = torch.matmul(k_f, k_f.transpose(-1, -2))
        ow_tok = F.relu((s_kk - 0.72) * (3.0 / 0.28)) * (eta_ow * w[:, :, :, None]) * strictly_later
        haz_chunk = ow_tok.view(B, H, N_c, C, T).sum(dim=3)
        cum_haz = torch.cumsum(haz_chunk, dim=2)
        cum_haz_before = torch.cat(
            [torch.zeros(B, H, 1, T, dtype=torch.float32, device=u.device), cum_haz[:, :, :-1, :]], dim=2
        )
        alive_chunk = torch.exp(-cum_haz_before.clamp(max=20.0))

        sim = torch.matmul(q_f, k_f.transpose(-1, -2)).view(B, H, N_c, C, T)
        kern = torch.exp((epi_beta.unsqueeze(-1) * (sim - 1.0)).clamp(min=-30.0, max=0.0))
        causal_c = strictly_later.view(1, 1, N_c, C, T)
        att_w = (kern * w[:, :, None, None, :] * alive_chunk[:, :, :, None, :] * causal_c).view(B, H, T, T)
        w_sum = att_w.sum(dim=-1, keepdim=True)
        y_epi = torch.matmul(att_w, v_f) / (w_sum + 1e-6)
        alpha = w_sum / (epi_ridge + w_sum)

        y = (alpha * y_epi + (1.0 - alpha) * y_lin)[:, :, :T_orig, :].to(u.dtype)
        y = self.o_norm(y).transpose(1, 2).contiguous().view(B, T_orig, D)
        return self.o_proj(y * g)

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q = self.q_proj(u_chunk)
        k = self.k_proj(u_chunk)
        v = self.v_proj(u_chunk)
        new_st = dict(state)
        if self.q_conv is not None:
            q, new_st["qc"] = self.q_conv.forward_streaming_chunk(q, state["qc"])
            k, new_st["kc"] = self.k_conv.forward_streaming_chunk(k, state["kc"])
            v, new_st["vc"] = self.v_conv.forward_streaming_chunk(v, state["vc"])
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_proj(u_chunk))

        q_f = F.normalize(q.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, C_act, H, d).transpose(1, 2).float()
        log_a = F.logsigmoid(self.decay_proj(u_chunk).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_proj(u_chunk).transpose(1, 2).float())
        w = torch.sigmoid(self.write_proj(u_chunk).transpose(1, 2).float())

        tri: TriMemoryState = state["tri"]
        y_lin, new_M = GatedDeltaNetFastLayer._wy_chunkwise(
            q_f.unsqueeze(2), k_f.unsqueeze(2), v_f.unsqueeze(2),
            log_a.unsqueeze(2), beta.unsqueeze(2), tri.M,
        )

        epi_beta, eta_ow, epi_ridge = self._epi_hyperparams()
        sim = torch.matmul(q_f, tri.bank_k.transpose(-1, -2))
        kern = torch.exp((epi_beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
        att_w = kern * tri.bank_w[:, :, None, :]
        w_sum = att_w.sum(dim=-1, keepdim=True)
        y_epi = torch.matmul(att_w, tri.bank_v) / (w_sum + 1e-6)
        alpha = w_sum / (epi_ridge + w_sum)

        s_ow = F.relu((torch.matmul(k_f, tri.bank_k.transpose(-1, -2)) - 0.72) * (3.0 / 0.28))
        haz_sum = (eta_ow * w[:, :, :, None] * s_ow).sum(dim=2)
        new_bank_w = tri.bank_w * torch.exp(-haz_sum.clamp(max=20.0))
        new_bank_k = tri.bank_k.clone()
        new_bank_v = tri.bank_v.clone()

        M_epi = new_bank_w.shape[2]
        k_ins = min(C_act, M_epi)
        w_cand = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w))
        w_sorted, cand_idx = torch.sort(w_cand, dim=-1, descending=True)
        slot_w_sorted, slot_idx = torch.topk(new_bank_w, k=k_ins, dim=-1, largest=False)
        replace = w_sorted[:, :, :k_ins] > slot_w_sorted
        if bool(replace.any()):
            cand_k = torch.gather(k_f, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
            cand_v = torch.gather(v_f, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
            cand_w = w_sorted[:, :, :k_ins]
            cur_k = torch.gather(new_bank_k, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
            cur_v = torch.gather(new_bank_v, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
            cur_w = torch.gather(new_bank_w, 2, slot_idx)
            rep_d = replace.unsqueeze(-1)
            new_bank_k.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_k, cur_k))
            new_bank_v.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_v, cur_v))
            new_bank_w.scatter_(2, slot_idx, torch.where(replace, cand_w, cur_w))

        new_st["tri"] = TriMemoryState(new_M, new_bank_k, new_bank_v, new_bank_w, tri.step_count + C_act)
        y = (alpha * y_epi + (1.0 - alpha) * y_lin).to(u_chunk.dtype)
        y_out = self.o_norm(y).transpose(1, 2).contiguous().view(B, C_act, D)
        return self.o_proj(y_out * g), new_st


# ---------------------------------------------------------------------------
# TriMemory-V2: Overflow-Consolidated Tri-Memory Layer (docs/16 pre-registered)
#   1. Full-hypersphere sharp linear Q/K/V projections (no ShortConv1d / SiLU collapse).
#   2. System 2: Exact per-token write-gated WY Gated DeltaNet (`log_a = w * logsigmoid`,
#      `beta = 2 * w * sigmoid` -> zero idle-token decay & interference).
#   3. System 3: Capacity-scheduled differentiable STE Top-K eviction + System-2 drop-path
#      during training (eliminates System-2 gradient starvation & forces sparse write gate).
#   4. Streaming Eviction-to-Delta Consolidation: alive evicted slots are refreshed into
#      System 2 `M_t` via Gershgorin-stabilized Delta consolidation (zero stale transfer).
# ---------------------------------------------------------------------------

class TriMemoryV2Layer(nn.Module):
    """Capacity-Scheduled Tri-Memory Layer (V2) with Zero-[B,H,T,T] Fused Triton System 3 & Fused System 2 WY Scan.

    All parameters receive direct gradients during training (zero dead parameters):
      1. Full-hypersphere sharp linear Q/K/V projections (no ShortConv1d / SiLU orthant collapse).
      2. System 2: Exact per-token write-gated WY Gated DeltaNet (`log_a = w * logsigmoid`, `beta = 2 * w * sigmoid`)
         with fused Triton chunk-recurrent state scan (`enable_scratchpad=False` for controlled ablation).
      3. System 3: Learnable per-head overwrite threshold `tau_ow in (0.35, 0.90)` + capacity-scheduled
         differentiable STE Top-K eviction & System-2 drop-path (with optional curriculum `set_capacity_scale`)
         + Flash-style fused Triton overwrite hazard & RBF attention (zero `[B, H, T, T]` tensors in HBM).
      4. Optional non-parametric streaming eviction refresh (`evict_consolidate=False` by default, ablated via `@cons`).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 32,
        epi_bank_size: int = 256,
        epi_write_thresh: float = 0.05,
        p_zero: float = 0.25,
        p_tight: float = 0.35,
        enable_scratchpad: bool = True,
        evict_consolidate: bool = False,
        evict_cons_eta: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.p_zero = float(p_zero)
        self.p_tight = float(p_tight)
        self.enable_scratchpad = bool(enable_scratchpad)
        self.evict_consolidate = bool(evict_consolidate)
        self.evict_cons_eta = float(evict_cons_eta)
        self._capacity_scale: float = 1.0

        # Clean full-hypersphere linear projections (identical footprint to TriMemoryFastLayer)
        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.write_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.2)
        if self.enable_scratchpad:
            self.decay_proj: nn.Linear | None = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.decay_proj.bias, 3.0)
            self.beta_proj: nn.Linear | None = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.beta_proj.bias, -0.5)
        else:
            self.decay_proj = None
            self.beta_proj = None

        self.epi_beta_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        self.epi_ow_logit = nn.Parameter(torch.linspace(-2.0, 2.5, n_heads).view(1, n_heads, 1, 1))
        # Learnable per-head cosine overwrite threshold tau_ow = 0.35 + 0.55 * sigmoid(...) (init ~ 0.72)
        self.epi_ow_thresh_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.7205))
        self.epi_ridge_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5))

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(1, n_heads)))

    def set_capacity_scale(self, scale: float) -> None:
        """Set training capacity-constraint curriculum scale in `[0.0, 1.0]` (ignored at eval/streaming)."""
        self._capacity_scale = float(max(0.0, min(1.0, scale)))

    def _epi_hyperparams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = F.softplus(self.epi_beta_raw) + 1.0
        eta_ow = torch.sigmoid(self.epi_ow_logit)
        tau_ow = 0.35 + 0.55 * torch.sigmoid(self.epi_ow_thresh_logit)  # in (0.35, 0.90), init 0.72
        ridge = F.softplus(self.epi_ridge_raw) + 0.01
        return beta, eta_ow, tau_ow, ridge

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> TriMemoryState:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return TriMemoryState(
            M=torch.zeros(batch_size, H, d, d, dtype=torch.float32, device=device),
            bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
            step_count=0,
        )

    def _project(
        self, u: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, H, d).transpose(1, 2).float()
        g_f = torch.sigmoid(g.view(B, T, H, d).transpose(1, 2).float())
        w = torch.sigmoid(self.write_proj(u).transpose(1, 2).float())
        if self.enable_scratchpad and self.decay_proj is not None and self.beta_proj is not None:
            # Write-gated per-token WY GDN gates: idle tokens (w -> 0) cause ZERO decay and ZERO interference!
            log_a: torch.Tensor | None = w * F.logsigmoid(self.decay_proj(u).transpose(1, 2).float())
            beta: torch.Tensor | None = 2.0 * w * torch.sigmoid(self.beta_proj(u).transpose(1, 2).float())
        else:
            log_a = None
            beta = None
        return q_f, k_f, v_f, g_f, w, log_a, beta

    @staticmethod
    def _wy_chunkwise_fused(
        q_c: torch.Tensor,      # [B, H, N_c, C, d]
        k_c: torch.Tensor,      # [B, H, N_c, C, d]
        v_c: torch.Tensor,      # [B, H, N_c, C, d]
        log_a: torch.Tensor,    # [B, H, N_c, C]
        b_c: torch.Tensor,      # [B, H, N_c, C]
        M: torch.Tensor,        # [B, H, d, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact per-token WY Gated DeltaNet using fused Triton chunk-recurrent state scan (zero Python loop)."""
        from ruleshift.public_bench.triton_ops import fused_wy_state_scan

        B, H, N_c, C, d = q_c.shape
        device = q_c.device
        L = torch.cumsum(log_a, dim=-1)  # [B, H, N_c, C]
        L_diff = (L.unsqueeze(-1) - L.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        idx = torch.arange(C, device=device)
        strict_lower = idx[:, None] > idx[None, :]
        causal_lower = idx[:, None] >= idx[None, :]
        G_strict = torch.exp(L_diff) * strict_lower
        G_causal = torch.exp(L_diff) * causal_lower

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        A = b_c.unsqueeze(-1) * G_strict * kk
        eye = torch.eye(C, dtype=torch.float32, device=device).view(1, 1, 1, C, C)
        exp_L = torch.exp(L.clamp(min=-30.0, max=0.0))

        rhs = torch.cat([b_c.unsqueeze(-1) * v_c, (b_c * exp_L).unsqueeze(-1) * k_c], dim=-1)
        UW = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
        U_wy, W_wy = UW.chunk(2, dim=-1)

        L_end = L[:, :, :, -1:]  # [B, H, N_c, 1]
        decay_end = torch.exp(L_end.squeeze(-1).clamp(min=-30.0, max=0.0))  # [B, H, N_c]
        k_scaled = torch.exp((L_end - L).clamp(min=-30.0, max=0.0)).unsqueeze(-1) * k_c

        # Scan transposed state M^T ([B, H, dk, dv]) across all N_c chunks in one fused Triton launch
        U_all, H_states, M_fin_T = fused_wy_state_scan(U_wy, W_wy, k_scaled, decay_end, M.transpose(-1, -2))

        qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_causal
        y_inter = exp_L.unsqueeze(-1) * torch.matmul(q_c, H_states)
        y_intra = torch.matmul(qk, U_all)
        y_all = (y_inter + y_intra).reshape(B, H, N_c * C, d)
        return y_all, M_fin_T.transpose(-1, -2)

    @staticmethod
    def _apply_ste_topk_capacity(
        w_alive: torch.Tensor,     # [B, H, N_c, T], strictly 0 on non-causal positions
        k_bh: torch.Tensor,        # [B, H] int64 capacities in [1, T]
        *,
        ste_slope: float = 12.0,
    ) -> torch.Tensor:
        """Exact hard Top-K mask per (batch, head, chunk) with detached-threshold STE gradient into `w_alive`."""
        B, H, N_c, T = w_alive.shape
        if int(k_bh.min().item()) >= T:
            return (w_alive > 0.0).to(w_alive.dtype)
        k_scan = min(T, int(k_bh.max().item()) + 1)
        top_vals, top_idx = torch.topk(w_alive, k=k_scan, dim=-1, largest=True, sorted=True)  # [B, H, N_c, k_scan]
        rank = torch.arange(k_scan, device=w_alive.device).view(1, 1, 1, k_scan)
        keep_rank = (rank < k_bh[:, :, None, None]) & (top_vals > 0.0)
        hard_keep = torch.zeros_like(w_alive)
        hard_keep.scatter_(-1, top_idx, keep_rank.to(w_alive.dtype))

        idx_k = (k_bh - 1).clamp(min=0, max=k_scan - 1)[:, :, None, None].expand(B, H, N_c, 1)
        idx_k1 = k_bh.clamp(min=0, max=k_scan - 1)[:, :, None, None].expand(B, H, N_c, 1)
        v_k = torch.gather(top_vals, -1, idx_k)
        v_k1 = torch.gather(top_vals, -1, idx_k1)
        has_evict = (k_bh[:, :, None, None] < T) & (v_k1 > 0.0)
        # Detach threshold tau so backward gradients do not accumulate across all T slots onto boundary elements v_k/v_k1
        tau = (0.5 * (v_k + v_k1)).detach()
        soft_keep = torch.sigmoid(ste_slope * (w_alive - tau))
        ste_keep = torch.where(has_evict, hard_keep + (soft_keep - soft_keep.detach()), hard_keep)
        return ste_keep * (w_alive > 0.0).to(w_alive.dtype)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        from ruleshift.public_bench.triton_ops import fused_episodic_rbf_attn, fused_overwrite_hazard

        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size
        pad = (C - (T_orig % C)) % C
        u_pad = F.pad(u, (0, 0, 0, pad)) if pad > 0 else u
        T = u_pad.shape[1]
        N_c = T // C

        q_f, k_f, v_f, g_f, w, log_a, beta = self._project(u_pad)
        if pad > 0:
            w = w.clone()
            w[:, :, T_orig:] = 0.0
            if log_a is not None and beta is not None:
                log_a = log_a.clone()
                beta = beta.clone()
                log_a[:, :, T_orig:] = 0.0
                beta[:, :, T_orig:] = 0.0

        # ---- System 2: Exact Per-Token Write-Gated WY Gated DeltaNet ----
        # Fast path: when official `fla` is installed on CUDA with head_dim >= 64, `chunk_gated_delta_rule`
        # is mathematically identical to our WY recurrence (verified max err 3e-6 fwd, 3e-5 bwd) and ~4x faster.
        # Otherwise falls back cleanly to our fused Triton WY scan (CUDA) or exact PyTorch WY (CPU).
        if self.enable_scratchpad and log_a is not None and beta is not None:
            y_lin: torch.Tensor | None
            if u.is_cuda and d >= 64 and has_official_fla():
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule

                y_fla, _ = chunk_gated_delta_rule(
                    q_f.transpose(1, 2).contiguous(),
                    k_f.transpose(1, 2).contiguous(),
                    v_f.transpose(1, 2).contiguous(),
                    g=log_a.transpose(1, 2).contiguous(),
                    beta=beta.transpose(1, 2).contiguous(),
                    scale=1.0,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=False,
                )
                y_lin = y_fla.transpose(1, 2).float()
            else:
                M = torch.zeros(B, H, d, d, dtype=torch.float32, device=u.device)
                y_lin, _ = self._wy_chunkwise_fused(
                    q_f.view(B, H, N_c, C, d),
                    k_f.view(B, H, N_c, C, d),
                    v_f.view(B, H, N_c, C, d),
                    log_a.view(B, H, N_c, C),
                    beta.view(B, H, N_c, C),
                    M,
                )
        else:
            y_lin = None

        # ---- System 3: Zero-[B,H,T,T] Fused Overwrite Hazard + Capacity-Aware Episodic RBF ----
        epi_beta, eta_ow, tau_ow, epi_ridge = self._epi_hyperparams()
        chunk_id = torch.arange(T, device=u.device) // C
        haz_chunk = fused_overwrite_hazard(k_f, w, eta_ow, tau_ow, C)  # [B, H, N_c, T], zero [B,H,T,T] alloc!
        cum_haz = torch.cumsum(haz_chunk, dim=2)
        cum_haz_before = torch.cat(
            [torch.zeros(B, H, 1, T, dtype=torch.float32, device=u.device), cum_haz[:, :, :-1, :]],
            dim=2,
        )
        alive_chunk = torch.exp(-cum_haz_before.clamp(max=20.0))  # [B, H, N_c, T]
        causal_chunk = (torch.arange(N_c, device=u.device)[:, None] > chunk_id[None, :]).to(w.dtype)  # [N_c, T]
        # Exact streaming parity: apply `epi_write_thresh` identically to `w_cand` in `forward_streaming_chunk`
        w_epi = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w)) if self.epi_write_thresh > 0.0 else w
        w_alive = w_epi[:, :, None, :] * alive_chunk * causal_chunk[None, None, :, :]  # [B, H, N_c, T]

        epi_keep_head: torch.Tensor | None = None
        if self.training:
            scale = self._capacity_scale
            eff_p_zero = (self.p_zero * scale) if self.enable_scratchpad else 0.0
            eff_p_tight = self.p_tight * scale
            k_full_target = min(self.epi_bank_size, T)
            k_full = int(round(T - scale * max(0, T - k_full_target)))
            if eff_p_zero > 0.0 or eff_p_tight > 0.0 or k_full < T:
                u_mode = torch.rand(B, H, device=u.device)
                is_zero = u_mode < eff_p_zero
                is_tight = (u_mode >= eff_p_zero) & (u_mode < (eff_p_zero + eff_p_tight))
                if eff_p_zero > 0.0:
                    epi_keep_head = (~is_zero).to(w.dtype)
                k_lo = max(4, min(self.epi_bank_size, T) // 16)
                k_hi = max(k_lo + 1, min(self.epi_bank_size, max(k_lo + 2, T // 3)))
                k_tight = torch.randint(k_lo, k_hi + 1, (B, H), device=u.device)
                k_bh = torch.where(is_tight, k_tight, torch.full((B, H), k_full, dtype=torch.long, device=u.device))
                if bool((k_bh < T).any()):
                    cap_mask = self._apply_ste_topk_capacity(w_alive, k_bh)
                    w_alive = w_alive * cap_mask
        elif self.epi_bank_size < T:
            k_bh = torch.full((B, H), self.epi_bank_size, dtype=torch.long, device=u.device)
            cap_mask = self._apply_ste_topk_capacity(w_alive, k_bh)
            w_alive = w_alive * cap_mask

        # Flash-style fused Triton RBF attention on CUDA (zero [B,H,T,T] alloc; exact eager CPU fallback)
        y_epi, w_sum = fused_episodic_rbf_attn(q_f, k_f, v_f, w_alive, epi_beta, C)
        alpha = w_sum / (epi_ridge + w_sum)
        if epi_keep_head is not None:
            alpha = alpha * epi_keep_head[:, :, None, None]

        if y_lin is not None:
            y_comb = alpha * y_epi + (1.0 - alpha) * y_lin
        else:
            y_comb = alpha * y_epi
        y = (g_f * y_comb)[:, :, :T_orig, :].to(u.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T_orig, D))

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: TriMemoryState) -> tuple[torch.Tensor, TriMemoryState]:
        """O(1)-memory infinite-stream chunk step (exact parity with `forward`; optional non-parametric eviction refresh)."""
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q_f, k_f, v_f, g_f, w, log_a, beta = self._project(u_chunk)

        # System 2: Exact Per-Token Write-Gated WY Gated DeltaNet
        if self.enable_scratchpad and log_a is not None and beta is not None:
            y_lin: torch.Tensor | None
            if u_chunk.is_cuda and d >= 64 and C_act >= 16 and has_official_fla():
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule

                y_fla, new_Mt = chunk_gated_delta_rule(
                    q_f.transpose(1, 2).contiguous(),
                    k_f.transpose(1, 2).contiguous(),
                    v_f.transpose(1, 2).contiguous(),
                    g=log_a.transpose(1, 2).contiguous(),
                    beta=beta.transpose(1, 2).contiguous(),
                    scale=1.0,
                    initial_state=state.M.transpose(-1, -2).contiguous(),
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=False,
                )
                y_lin = y_fla.transpose(1, 2).float()
                new_M = new_Mt.transpose(-1, -2).float()
            else:
                y_lin, new_M = GatedDeltaNetFastLayer._wy_chunkwise(
                    q_f.unsqueeze(2),
                    k_f.unsqueeze(2),
                    v_f.unsqueeze(2),
                    log_a.unsqueeze(2),
                    beta.unsqueeze(2),
                    state.M,
                )
        else:
            y_lin = None
            new_M = state.M

        # System 3: Bounded Content-Overwrite Episodic Read & Update
        epi_beta, eta_ow, tau_ow, epi_ridge = self._epi_hyperparams()
        sim = torch.matmul(q_f, state.bank_k.transpose(-1, -2))
        kern = torch.exp((epi_beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
        att_w = kern * state.bank_w[:, :, None, :]
        w_sum = att_w.sum(dim=-1, keepdim=True)
        y_epi = torch.matmul(att_w, state.bank_v) / (w_sum + 1e-6)
        alpha = w_sum / (epi_ridge + w_sum)

        ow_scale = 3.0 / (1.0 - tau_ow).clamp_min(0.05)
        s_ow = F.relu((torch.matmul(k_f, state.bank_k.transpose(-1, -2)) - tau_ow) * ow_scale)
        haz_sum = (eta_ow * w[:, :, :, None] * s_ow).sum(dim=2)
        new_bank_w = state.bank_w * torch.exp(-haz_sum.clamp(max=20.0))
        new_bank_k = state.bank_k.clone()
        new_bank_v = state.bank_v.clone()

        M_epi = new_bank_w.shape[2]
        k_ins = min(C_act, M_epi)
        w_cand = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w)) if self.epi_write_thresh > 0.0 else w
        w_sorted, cand_idx = torch.sort(w_cand, dim=-1, descending=True)
        slot_w_sorted, slot_idx = torch.topk(new_bank_w, k=k_ins, dim=-1, largest=False)
        replace = w_sorted[:, :, :k_ins] > slot_w_sorted
        if bool(replace.any()):
            cand_k = torch.gather(k_f, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
            cand_v = torch.gather(v_f, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
            cand_w = w_sorted[:, :, :k_ins]
            cur_k = torch.gather(new_bank_k, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
            cur_v = torch.gather(new_bank_v, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
            cur_w = torch.gather(new_bank_w, 2, slot_idx)

            # Optional non-parametric Eviction-to-Delta refresh (off by default; ablated explicitly via @cons)
            if self.enable_scratchpad and self.evict_consolidate and self.evict_cons_eta > 0.0:
                ev_w = torch.where(replace & (cur_w > 1e-3), cur_w, torch.zeros_like(cur_w))
                if bool((ev_w > 0.0).any()):
                    v_hat_ev = torch.matmul(cur_k, new_M.transpose(-1, -2))
                    err_ev = ev_w.unsqueeze(-1) * (cur_v - v_hat_ev)
                    gram_ev = torch.matmul(cur_k, cur_k.transpose(-1, -2)).abs()
                    rho_ev = (ev_w.unsqueeze(-2) * gram_ev).sum(dim=-1).amax(dim=-1).clamp_min(1.0)
                    scale_ev = self.evict_cons_eta / rho_ev
                    new_M = new_M + scale_ev[..., None, None] * torch.matmul(err_ev.transpose(-1, -2), cur_k)

            rep_d = replace.unsqueeze(-1)
            new_bank_k.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_k, cur_k))
            new_bank_v.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_v, cur_v))
            new_bank_w.scatter_(2, slot_idx, torch.where(replace, cand_w, cur_w))

        new_st = TriMemoryState(new_M, new_bank_k, new_bank_v, new_bank_w, state.step_count + C_act)
        y_comb = (alpha * y_epi + (1.0 - alpha) * y_lin) if y_lin is not None else (alpha * y_epi)
        y = (g_f * y_comb).to(u_chunk.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, C_act, D)), new_st


# ---------------------------------------------------------------------------
# CompactEpisodicV3Layer: True O(T * M * D) Pointer-Indirected Episodic Memory
# ---------------------------------------------------------------------------

class CompactEpisodicV3Layer(nn.Module):
    """True O(T * M * D) FLOPs & O(T * D + (T/C) * M) memory bounded content-overwrite episodic layer.

    Built directly from Phase 4's Occam's-razor discovery (`tri_memory_v2_no_scratch`):
      - Alternating 1:1 with Sliding-Window Attention (`dual_memory_otm`).
      - Zero System 2 GDN overhead; full capacity dedicated to sharp hypersphere RBF episodic memory
        with learnable per-head overwrite threshold `tau_ow`.
      - Pointer-indirected chunk-recurrent compact bank (`compact_ops.py`) gives:
          * Strictly O(T * M * D) training forward & backward FLOPs (linear in sequence length T!).
          * Strictly O(T * D + (T/C) * M) activation memory (zero `[B,H,T,T]` and zero `[B,H,N_c,T]`).
          * Zero train/streaming inference discrepancy (bit-identical eviction & overwrite dynamics).
      - Training-time Noisy Top-M exploration jitter (`noise_std`) + tight capacity regularization
        (`p_tight`) ensure dropped tokens get explored and `write_proj` learns sharp context sparsity.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 32,
        epi_bank_size: int = 256,
        epi_write_thresh: float = 0.05,
        p_tight: float = 0.35,
        noise_std: float = 0.05,
        m_lo_frac: float = 0.125,
        use_chunk_decay: bool = False,
        n_archive_heads: int = 0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.p_tight = float(p_tight)
        self.noise_std = float(noise_std)
        self.m_lo_frac = float(m_lo_frac)
        self.use_chunk_decay = bool(use_chunk_decay)
        self.n_archive_heads = int(n_archive_heads) if self.use_chunk_decay else 0
        if self.n_archive_heads < 0 or self.n_archive_heads >= n_heads:
            raise ValueError(f"n_archive_heads must satisfy 0 <= n_archive_heads < n_heads ({n_heads}), got {n_archive_heads}")
        self._capacity_scale: float = 1.0

        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.write_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.0)

        self.epi_beta_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), 11.0))
        self.epi_ow_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), 1.5))
        self.epi_ow_thresh_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.72))
        self.epi_ridge_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.0))
        arch_mask = torch.zeros((1, n_heads, 1, 1), dtype=torch.bool)
        if self.use_chunk_decay:
            if self.n_archive_heads > 0:
                # Anchored Multi-Timescale Decay: last `n_archive_heads` stay pinned at gamma_h == 1.0
                # (infinite-horizon archival exact recall), while remaining heads learn cross-doc decay.
                n_dec = n_heads - self.n_archive_heads
                dec_logits = torch.linspace(2.2, 4.5, n_dec) if n_dec > 1 else torch.tensor([3.5])
                init_logits = torch.cat([dec_logits, torch.zeros(self.n_archive_heads)], dim=0)
                arch_mask[:, n_dec:, :, :] = True
            else:
                # Unpinned multi-timescale decay gamma_h = sigmoid(logit) in ~[0.924, 0.9975] per 32-tok chunk.
                init_logits = torch.linspace(2.5, 6.0, n_heads) if n_heads > 1 else torch.tensor([4.5])
            self.epi_decay_logit: nn.Parameter | None = nn.Parameter(init_logits.view(1, n_heads, 1, 1))
        else:
            self.epi_decay_logit = None
        self.register_buffer("_archive_head_mask", arch_mask, persistent=False)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(1, n_heads)))

    def set_capacity_scale(self, scale: float) -> None:
        """Scale training-time tight-capacity & exploration noise in [0.0, 1.0]."""
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def effective_chunk_decay(self) -> torch.Tensor | None:
        """Return effective per-head chunk decay tensor `[1, H, 1, 1]`, with anchored archive heads pinned to 1.0."""
        if self.epi_decay_logit is None:
            return None
        g = torch.sigmoid(self.epi_decay_logit)
        if self.n_archive_heads > 0:
            g = torch.where(self._archive_head_mask, torch.ones_like(g), g)
        return g

    def _epi_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        beta = F.softplus(self.epi_beta_raw) + 1.0
        eta_ow = torch.sigmoid(self.epi_ow_logit)
        tau_ow = 0.35 + 0.55 * torch.sigmoid(self.epi_ow_thresh_logit)  # in (0.35, 0.90), init 0.72
        ridge = F.softplus(self.epi_ridge_raw) + 0.01
        chunk_decay = self.effective_chunk_decay()
        return beta, eta_ow, tau_ow, ridge, chunk_decay

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> TriMemoryState:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return TriMemoryState(
            M=torch.zeros(batch_size, H, 1, 1, dtype=torch.float32, device=device),
            bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
            step_count=0,
        )

    def _project(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).contiguous()
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).contiguous()
        v_f = v.view(B, T, H, d).transpose(1, 2).float().contiguous()
        w = torch.sigmoid(self.write_proj(u).transpose(1, 2).float()).contiguous()
        return q_f, k_f, v_f, g, w

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        from ruleshift.public_bench.compact_ops import fused_compact_episodic_memory

        B, T_orig, D = u.shape
        H = self.n_heads
        C = self.chunk_size
        M = self.epi_bank_size
        pad = (C - (T_orig % C)) % C
        u_pad = F.pad(u, (0, 0, 0, pad)) if pad > 0 else u
        T = u_pad.shape[1]
        N_c = T // C

        q_f, k_f, v_f, g, w = self._project(u_pad)
        if pad > 0:
            w = w.clone()
            w[:, :, T_orig:] = 0.0
        w_epi = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w)) if self.epi_write_thresh > 0.0 else w

        epi_beta, eta_ow, tau_ow, epi_ridge, chunk_decay = self._epi_hyperparams()

        m_eff_bh: torch.Tensor | None = None
        noise_scores: torch.Tensor | None = None
        if self.training and N_c > 1:
            scale = self._capacity_scale
            eff_p_tight = self.p_tight * scale
            if eff_p_tight > 0.0 and M >= 8:
                u_mode = torch.rand(B, H, device=u.device)
                is_tight = u_mode < eff_p_tight
                m_lo = max(4, int(min(M, T) * self.m_lo_frac))
                m_hi = max(m_lo + 1, min(M, max(m_lo + 2, T // 3)))
                if m_lo < M:
                    m_tight = torch.randint(m_lo, min(M, m_hi) + 1, (B, H), device=u.device)
                    m_eff_bh = torch.where(is_tight, m_tight, torch.full((B, H), M, dtype=torch.long, device=u.device))
            eff_noise = self.noise_std * scale
            if eff_noise > 0.0:
                noise_scores = eff_noise * torch.rand(B, H, N_c - 1, M + C, dtype=torch.float32, device=u.device)

        y_epi, w_sum = fused_compact_episodic_memory(
            q_f,
            k_f,
            v_f,
            w_epi,
            epi_beta,
            eta_ow,
            tau_ow,
            C,
            M,
            chunk_decay=chunk_decay,
            m_eff_bh=m_eff_bh,
            noise_scores=noise_scores,
        )
        alpha = w_sum / (epi_ridge + w_sum)
        y = (alpha * y_epi)[:, :, :T_orig, :].to(u.dtype).transpose(1, 2).reshape(B, T_orig, D)
        return self.o_proj(y * torch.sigmoid(g[:, :T_orig, :]))

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: TriMemoryState) -> tuple[torch.Tensor, TriMemoryState]:
        """O(1)-memory streaming step matching `forward()` bit-identically (even under heavy eviction M << T)."""
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        M_epi = state.bank_w.shape[2]
        q_f, k_f, v_f, g, w = self._project(u_chunk)
        w_c = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w)) if self.epi_write_thresh > 0.0 else w

        with torch.amp.autocast(device_type=u_chunk.device.type, enabled=False):
            epi_beta, eta_ow, tau_ow, epi_ridge, chunk_decay = self._epi_hyperparams()
            if state.step_count == 0:
                y_epi = torch.zeros((B, H, C_act, d), dtype=torch.float32, device=u_chunk.device)
                w_sum = torch.zeros((B, H, C_act, 1), dtype=torch.float32, device=u_chunk.device)
                w_dec = state.bank_w
            else:
                sim = torch.matmul(q_f, state.bank_k.transpose(-1, -2))
                kern = torch.exp((epi_beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
                att_w = kern * state.bank_w[:, :, None, :]
                w_sum = att_w.sum(dim=-1, keepdim=True)
                y_epi = torch.matmul(att_w, state.bank_v) / (w_sum + 1e-6)

                ow_scale = 3.0 / (1.0 - tau_ow).clamp_min(0.05)
                s_ow = F.relu((torch.matmul(k_f, state.bank_k.transpose(-1, -2)) - tau_ow) * ow_scale)
                haz_sum = (eta_ow * w_c[:, :, :, None] * s_ow).sum(dim=2)
                haz_sum = torch.where(state.bank_w > 0.0, haz_sum, torch.zeros_like(haz_sum))
                w_dec = state.bank_w * torch.exp(-haz_sum.clamp(max=20.0))
                if chunk_decay is not None:
                    gamma_step = chunk_decay.reshape(1, H, 1) ** (float(C_act) / float(self.chunk_size))
                    w_dec = w_dec * gamma_step

            # Exact Top-M merge matching `fused_compact_episodic_memory`
            cand_w = torch.cat([w_dec, w_c], dim=-1)               # [B, H, M + C_act]
            cand_k = torch.cat([state.bank_k, k_f], dim=2)         # [B, H, M + C_act, d]
            cand_v = torch.cat([state.bank_v, v_f], dim=2)
            score = torch.where(cand_w > 0.0, cand_w, torch.full_like(cand_w, -1.0))
            _, top_src = torch.topk(score, k=M_epi, dim=-1, largest=True, sorted=True)
            top_src_d = top_src.unsqueeze(-1).expand(-1, -1, -1, d)
            next_w = torch.gather(cand_w, -1, top_src)
            keep = next_w > 0.0
            keep_d = keep.unsqueeze(-1)
            new_bank_w = torch.where(keep, next_w, torch.zeros_like(next_w))
            new_bank_k = torch.where(keep_d, torch.gather(cand_k, 2, top_src_d), torch.zeros_like(state.bank_k))
            new_bank_v = torch.where(keep_d, torch.gather(cand_v, 2, top_src_d), torch.zeros_like(state.bank_v))

            new_st = TriMemoryState(state.M, new_bank_k, new_bank_v, new_bank_w, state.step_count + C_act)
            alpha = w_sum / (epi_ridge + w_sum)
            y = (alpha * y_epi).to(u_chunk.dtype).transpose(1, 2).reshape(B, C_act, D)
        return self.o_proj(y * torch.sigmoid(g)), new_st


# ---------------------------------------------------------------------------
# Official `fla` GatedDeltaNet Drop-In Wrapper (when `flash-linear-attention` is installed)
# ---------------------------------------------------------------------------

class OfficialFLAGatedDeltaNetWrapper(nn.Module):
    """Wrapper around official `fla.layers.GatedDeltaNet` matching our block interface."""

    def __init__(self, d_model: int, n_heads: int, *, layer_idx: int = 0) -> None:
        super().__init__()
        from fla.layers import GatedDeltaNet

        head_dim = d_model // n_heads
        self.layer_idx = layer_idx
        self.gdn = GatedDeltaNet(
            hidden_size=d_model,
            num_heads=n_heads,
            head_dim=head_dim,
            expand_v=1.0,
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
            layer_idx=layer_idx,
        )

    def forward(self, u: torch.Tensor, *, past_key_values: Any = None, use_cache: bool = False) -> torch.Tensor:
        out = self.gdn(u, past_key_values=past_key_values, use_cache=use_cache)
        return out[0] if isinstance(out, tuple) else out


# ---------------------------------------------------------------------------
# Strict 1-Mixer-Per-Block Sequence LM
# ---------------------------------------------------------------------------

class PublicBlock(nn.Module):
    def __init__(self, mixer_type: str, cfg: PublicModelConfig, *, layer_idx: int, d_ff: int) -> None:
        super().__init__()
        self.mixer_type = mixer_type
        self.norm1 = nn.RMSNorm(cfg.d_model)
        if mixer_type == "full_rope":
            self.mixer: nn.Module = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=None, rope_theta=cfg.rope_theta, use_rope=True
            )
        elif mixer_type == "full_nope":
            self.mixer = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=None, rope_theta=cfg.rope_theta, use_rope=False
            )
        elif mixer_type == "swa":
            self.mixer = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=cfg.window_size, rope_theta=cfg.rope_theta, use_rope=True
            )
        elif mixer_type == "gdn_exact":
            self.mixer = ExactGatedDeltaNetLayer(
                cfg.d_model, cfg.n_heads, chunk_size=cfg.chunk_size, short_conv_k=cfg.short_conv_k
            )
        elif mixer_type == "gdn_fla":
            self.mixer = OfficialFLAGatedDeltaNetWrapper(cfg.d_model, cfg.n_heads, layer_idx=layer_idx)
        elif mixer_type == "tri_a10":
            self.mixer = TriMemoryFastLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
            )
        elif mixer_type == "tri_a10_no_epi":
            self.mixer = TriMemoryFastLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                enable_episodic=False,
            )
        elif mixer_type == "tri_wy":
            self.mixer = TriMemoryWYLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                short_conv_k=cfg.short_conv_k,
            )
        elif mixer_type == "tri_v2":
            self.mixer = TriMemoryV2Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                p_zero=cfg.v2_p_zero,
                p_tight=cfg.v2_p_tight,
                evict_consolidate=cfg.v2_evict_consolidate,
                enable_scratchpad=True,
            )
        elif mixer_type == "tri_v2_no_scratch":
            self.mixer = TriMemoryV2Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                p_zero=0.0,
                p_tight=cfg.v2_p_tight,
                evict_consolidate=False,
                enable_scratchpad=False,
            )
        elif mixer_type == "compact_epi_v3":
            self.mixer = CompactEpisodicV3Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                p_tight=cfg.v2_p_tight,
                noise_std=cfg.v3_noise_std,
                m_lo_frac=cfg.v3_m_lo_frac,
                use_chunk_decay=False,
            )
        elif mixer_type == "compact_epi_v3_decay":
            self.mixer = CompactEpisodicV3Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                p_tight=cfg.v2_p_tight,
                noise_std=cfg.v3_noise_std,
                m_lo_frac=cfg.v3_m_lo_frac,
                use_chunk_decay=True,
                n_archive_heads=0,
            )
        elif mixer_type == "compact_epi_v3_anchored":
            self.mixer = CompactEpisodicV3Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=cfg.epi_bank_size,
                epi_write_thresh=cfg.epi_write_thresh,
                p_tight=cfg.v2_p_tight,
                noise_std=cfg.v3_noise_std,
                m_lo_frac=cfg.v3_m_lo_frac,
                use_chunk_decay=True,
                n_archive_heads=(max(1, cfg.n_heads // 4) if cfg.n_heads > 1 else 0),
            )
        else:
            raise ValueError(f"Unknown mixer_type {mixer_type!r}")

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
        if self.mixer_type in ("full_rope", "full_nope", "swa"):
            return None
        if self.mixer_type in ("tri_a10", "tri_a10_no_epi"):
            return self.mixer.init_state(batch_size, device)
        if self.mixer_type in (
            "gdn_exact", "tri_wy", "tri_v2", "tri_v2_no_scratch",
            "compact_epi_v3", "compact_epi_v3_decay", "compact_epi_v3_anchored",
        ):
            return self.mixer.init_state(batch_size, device, dtype)
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm1(x)
        if self.mixer_type in ("full_rope", "full_nope", "swa"):
            m_out, _ = self.mixer(u)
        else:
            m_out = self.mixer(u)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x

    @torch.no_grad()
    def forward_streaming_chunk(self, x_chunk: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        u = self.norm1(x_chunk)
        if self.mixer_type in ("full_rope", "full_nope", "swa"):
            m_out, new_state = self.mixer(u, kv_cache=state, use_cache=True)
        elif self.mixer_type in (
            "gdn_exact", "tri_a10", "tri_a10_no_epi", "tri_wy",
            "tri_v2", "tri_v2_no_scratch", "compact_epi_v3", "compact_epi_v3_decay", "compact_epi_v3_anchored",
        ):
            m_out, new_state = self.mixer.forward_streaming_chunk(u, state)
        elif self.mixer_type == "gdn_fla":
            m_out = self.mixer(u, past_key_values=state, use_cache=True)
            new_state = state
        else:
            raise NotImplementedError(f"Chunk streaming not supported for mixer_type={self.mixer_type!r}")
        x = x_chunk + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state


def _layer_schedule(arch: str, n_layers: int) -> list[str]:
    if arch == "transformer_rope":
        return ["full_rope"] * n_layers
    if arch == "transformer_nope":
        return ["full_nope"] * n_layers
    if arch == "transformer_swa":
        return ["swa"] * n_layers
    if arch == "gdn_exact":
        return ["gdn_exact"] * n_layers
    if arch == "gdn_fla":
        return ["gdn_fla"] * n_layers
    if arch == "gdn_fla_hybrid":
        return ["swa" if (i % 2 == 0) else "gdn_fla" for i in range(n_layers)]
    if arch == "gdn_hybrid":
        return ["swa" if (i % 2 == 0) else "gdn_exact" for i in range(n_layers)]
    if arch == "tri_memory":
        return ["swa" if (i % 2 == 0) else "tri_a10" for i in range(n_layers)]
    if arch == "tri_memory_no_epi":
        return ["swa" if (i % 2 == 0) else "tri_a10_no_epi" for i in range(n_layers)]
    if arch == "tri_memory_wy":
        return ["swa" if (i % 2 == 0) else "tri_wy" for i in range(n_layers)]
    if arch == "tri_memory_v2":
        return ["swa" if (i % 2 == 0) else "tri_v2" for i in range(n_layers)]
    if arch == "tri_memory_v2_no_scratch":
        return ["swa" if (i % 2 == 0) else "tri_v2_no_scratch" for i in range(n_layers)]
    if arch == "dual_memory_otm":
        return ["swa" if (i % 2 == 0) else "compact_epi_v3" for i in range(n_layers)]
    if arch == "dual_memory_otm_decay":
        return ["swa" if (i % 2 == 0) else "compact_epi_v3_decay" for i in range(n_layers)]
    if arch == "dual_memory_otm_anchored":
        return ["swa" if (i % 2 == 0) else "compact_epi_v3_anchored" for i in range(n_layers)]
    raise ValueError(f"Unknown public arch {arch!r}; choose from {PUBLIC_ARCHS}")


class PublicSequenceLM(nn.Module):
    """Strictly 1-mixer-per-block Causal LM for fair public benchmarks (MQAR & Real Text LM)."""

    def __init__(self, arch: str, cfg: PublicModelConfig, *, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.arch = arch
        self.cfg = cfg
        self.grad_checkpoint = bool(grad_checkpoint)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        d_ff = int(round(cfg.d_model * cfg.ffn_mult / 16.0)) * 16
        schedule = _layer_schedule(arch, cfg.n_layers)
        blks: list[PublicBlock] = []
        fla_idx = 0
        for i, mt in enumerate(schedule):
            idx = fla_idx if mt == "gdn_fla" else i
            if mt == "gdn_fla":
                fla_idx += 1
            blks.append(PublicBlock(mt, cfg, layer_idx=idx, d_ff=d_ff))
        self.blocks = nn.ModuleList(blks)
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Standard GPT-2/LLaMA init applied UNIFORMLY across ALL architectures (including gdn_fla Linear projections,
        # matching fla's own GatedDeltaNetPreTrainedModel._init_weights while preserving A_log / dt_bias / ShortConv).
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        if not cfg.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        res_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_layers))
        for blk in self.blocks:
            for m in blk.ffn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            for m in blk.mixer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            o_proj = getattr(blk.mixer, "o_proj", None)
            if o_proj is None and hasattr(blk.mixer, "gdn"):
                o_proj = getattr(blk.mixer.gdn, "o_proj", None)
            if o_proj is not None:
                nn.init.normal_(o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def num_parameters(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight), id(self.lm_head.weight)}
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_capacity_scale(self, scale: float) -> None:
        """Set training-time V2 capacity-dropout curriculum scale in [0.0, 1.0] across all TriMemoryV2 blocks."""
        for blk in self.blocks:
            raw_blk = getattr(blk, "_orig_mod", blk)
            mixer = getattr(raw_blk, "mixer", None)
            if hasattr(mixer, "set_capacity_scale"):
                mixer.set_capacity_scale(scale)

    def set_rope_yarn_scale(self, scale: float, *, orig_max_len: int = 2048) -> None:
        """Enable/reset YaRN (Peng et al., ICLR 2024) inference context scaling on full-RoPE attention layers.

        Local sliding-window (`swa`) layers are intentionally kept unscaled (`rope_scale=1.0`) because their
        attention span never exceeds `window_size`. Pass `scale=1.0` to restore exact native RoPE.
        """
        for blk in self.blocks:
            raw_blk = getattr(blk, "_orig_mod", blk)
            if getattr(raw_blk, "mixer_type", None) == "full_rope":
                mixer = raw_blk.mixer
                mixer.rope_scale = float(scale)
                mixer.yarn_orig_max_len = int(orig_max_len)

    def set_epi_bank_size(self, bank_size: int) -> None:
        """Override episodic bank capacity `M` at inference time (e.g. zero-retrain Iso-State sensitivity sweep)."""
        for blk in self.blocks:
            raw_blk = getattr(blk, "_orig_mod", blk)
            mixer = getattr(raw_blk, "mixer", None)
            if mixer is not None and hasattr(mixer, "epi_bank_size"):
                mixer.epi_bank_size = int(bank_size)

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute final normalized hidden states `[B, T, D]` before `lm_head` (enables chunked CE)."""
        x = self.tok_emb(tokens)
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.final_norm(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_features(tokens))

    @torch.no_grad()
    def forward_streaming(
        self,
        tokens: torch.Tensor,
        *,
        chunk_size: int | None = None,
        return_last_only: bool = False,
        return_last_n: int | None = None,
    ) -> torch.Tensor:
        """Chunk-streaming inference with O(1) state for SWA / GDN / TriMemory and pre-allocated StaticKVCache for full attention.

        When `return_last_only=True` (or `return_last_n=k`), only the final 1 (or `k`) token vocabulary
        logits `[B, k, V]` are projected, avoiding `[B, T, V]` logit OOM at `T >= 4096` and isolating true
        persistent sequence-state / KV-cache memory.
        """
        B, T = tokens.shape
        C = self.cfg.chunk_size if chunk_size is None else int(chunk_size)
        dev = tokens.device
        dtype = self.tok_emb.weight.dtype
        kv_dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else dtype
        keep_n: int | None = 1 if return_last_only else (int(return_last_n) if return_last_n is not None else None)
        raw_blocks = [getattr(blk, "_orig_mod", blk) for blk in self.blocks]
        raw_final_norm = getattr(self.final_norm, "_orig_mod", self.final_norm)
        uses_fla = any(blk.mixer_type == "gdn_fla" for blk in raw_blocks)

        if self.arch == "gdn_fla" and keep_n is None:
            return self.forward(tokens)

        fla_cache: Any = None
        if uses_fla:
            from fla.models.utils import Cache

            fla_cache = Cache()

        states: list[Any] = []
        head_dim = self.cfg.d_model // self.cfg.n_heads
        for blk in raw_blocks:
            if blk.mixer_type == "gdn_fla":
                states.append(fla_cache)
            elif blk.mixer_type in ("full_rope", "full_nope"):
                states.append(
                    StaticKVCache.allocate(
                        B, self.cfg.n_heads, T, head_dim, device=dev, dtype=kv_dtype
                    )
                )
            else:
                states.append(blk.init_state(B, dev, dtype))

        logits_chunks: list[torch.Tensor] = []
        tail_h: list[torch.Tensor] = []
        for start in range(0, T, C):
            end = min(T, start + C)
            x = self.tok_emb(tokens[:, start:end])
            for li, blk in enumerate(raw_blocks):
                x, states[li] = blk.forward_streaming_chunk(x, states[li])
            if keep_n is not None:
                if end > T - keep_n:
                    tail_h.append(x)
            else:
                logits_chunks.append(self.lm_head(raw_final_norm(x)))
        if keep_n is not None:
            h_cat = torch.cat(tail_h, dim=1)[:, -keep_n:, :]
            return self.lm_head(raw_final_norm(h_cat))
        return torch.cat(logits_chunks, dim=1)

    @torch.no_grad()
    def generate_streaming_greedy(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        *,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """True autoregressive greedy decoding using strict chunk-streaming state / StaticKVCache.

        Unlike teacher-forced `forward_streaming(..., return_last_n=k)`, each generated token after the
        first is fed back into the model's live streaming state, preventing teacher-forcing from masking
        stale-value errors on multi-token answers (e.g., RULER `mv_niah`).
        """
        if max_new_tokens <= 0:
            return prompt_tokens[:, :0]
        B, T_prompt = prompt_tokens.shape
        T_total = T_prompt + max_new_tokens - 1
        C = self.cfg.chunk_size if chunk_size is None else int(chunk_size)
        dev = prompt_tokens.device
        dtype = self.tok_emb.weight.dtype
        kv_dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else dtype
        raw_blocks = [getattr(blk, "_orig_mod", blk) for blk in self.blocks]
        raw_final_norm = getattr(self.final_norm, "_orig_mod", self.final_norm)
        uses_fla = any(blk.mixer_type == "gdn_fla" for blk in raw_blocks)

        fla_cache: Any = None
        if uses_fla:
            from fla.models.utils import Cache

            fla_cache = Cache()

        states: list[Any] = []
        head_dim = self.cfg.d_model // self.cfg.n_heads
        for blk in raw_blocks:
            if blk.mixer_type == "gdn_fla":
                states.append(fla_cache)
            elif blk.mixer_type in ("full_rope", "full_nope"):
                states.append(
                    StaticKVCache.allocate(
                        B, self.cfg.n_heads, T_total, head_dim, device=dev, dtype=kv_dtype
                    )
                )
            else:
                states.append(blk.init_state(B, dev, dtype))

        x_last: torch.Tensor | None = None
        for start in range(0, T_prompt, C):
            end = min(T_prompt, start + C)
            x = self.tok_emb(prompt_tokens[:, start:end])
            for li, blk in enumerate(raw_blocks):
                x, states[li] = blk.forward_streaming_chunk(x, states[li])
            x_last = x[:, -1:, :]

        assert x_last is not None
        pred = self.lm_head(raw_final_norm(x_last)).argmax(dim=-1)  # [B, 1]
        preds: list[torch.Tensor] = [pred]

        for _ in range(max_new_tokens - 1):
            x = self.tok_emb(pred)
            for li, blk in enumerate(raw_blocks):
                x, states[li] = blk.forward_streaming_chunk(x, states[li])
            pred = self.lm_head(raw_final_norm(x)).argmax(dim=-1)  # [B, 1]
            preds.append(pred)

        return torch.cat(preds, dim=1)


def build_public_model(arch: str, cfg: PublicModelConfig | None = None, *, grad_checkpoint: bool = False, **overrides: Any) -> PublicSequenceLM:
    if cfg is None:
        cfg = PublicModelConfig(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = PublicModelConfig(**base)
    return PublicSequenceLM(arch, cfg, grad_checkpoint=grad_checkpoint)


def split_weight_decay_params(model: nn.Module, *, weight_decay: float) -> list[dict[str, Any]]:
    """Split trainable parameters into AdamW decay / no-decay groups.

    Only applies weight decay to genuine multi-axis matrix/conv weights (`sum(s > 1 for s in p.shape) >= 2`),
    excluding embeddings (`tok_emb`, `lm_head`), 1D biases/norms, AND reshaped per-head scalar parameters
    like `(1, H, 1, 1)` (`epi_decay_logit`, `epi_beta_raw`, `epi_ow_logit`, `epi_ow_thresh_logit`, `epi_ridge_raw`).
    """
    decay_p: list[nn.Parameter] = []
    nodecay_p: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = sum(s > 1 for s in p.shape) >= 2
        if is_matrix and "tok_emb" not in name and "lm_head" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    return [
        {"params": decay_p, "weight_decay": float(weight_decay)},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]
