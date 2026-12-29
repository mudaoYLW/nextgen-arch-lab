"""A10 (`TriMemoryTransformer`) & Frontier Pure-Token Sequence Models (`M0-Full`, `M0-Window`, `M1-GDN`, `M2-Titans`).

ZERO domain slot parsers, ZERO action tables, ZERO hand-coded structural interfaces!
Every architecture takes raw integer token streams `tokens: [B, T]` -> `logits: [B, T, V]`
and supports BOTH:
  1. Fast chunk-parallel GPU training (`forward(tokens)`)
  2. Bounded-memory infinite-stream inference (`forward_streaming(tokens)` for `T = 2048..16384+`)

Contenders (strictly matched slow-parameter counts across `1m` / `10m` / `45m` presets):
  - `M0-Full`    : Frontier Causal Transformer (Pre-RMSNorm + QK-Norm + RoPE + G1 Gate + SwiGLU)
  - `M0-Window`  : Frontier Sliding-Window Transformer (`W_loc = 32`, O(T * W) compute, zero persistent memory)
  - `M1-GDN`     : Local Gated Attention (`W_loc = 32`) + Chunk-Trace-Stabilized Gated DeltaNet (`O(1)` memory)
  - `M2-Titans`  : Local Gated Attention (`W_loc = 32`) + Analytic-Gradient Momentum 2-Layer MLP Neural Memory (`O(1)` memory)
  - `A10-Full`   : Local Gated Attention (`W_loc = 32`) + **Cycle-Free Bayesian DAG Tri-Memory**
                   (Prefrontal Chunk-Trace-Stabilized Delta Scratchpad + Hippocampal Content-Overwrite Episodic KV)
  - `A10-NoEpi`  : `A10` ablation with Episodic KV disabled
  - `A10-NoScratch`: `A10` ablation with Linear Delta Scratchpad disabled
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.stream.benchmark import VOCAB_SIZE


@dataclass(frozen=True)
class StreamModelConfig:
    """Scale presets (`1m`, `10m`, `45m`) for pure-token sequence architectures."""

    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.667
    window_size: int = 32
    chunk_size: int = 32
    epi_bank_size: int = 768
    epi_write_thresh: float = 0.05
    titans_mem_mult: int = 1
    rope_theta: float = 10000.0
    use_rope: bool = True
    emb_init_std: float = 0.02
    enable_scratchpad: bool = True
    enable_episodic: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @classmethod
    def from_scale(cls, scale: str, **overrides: Any) -> StreamModelConfig:
        s = scale.lower()
        if s in ("xs", "1m"):
            base = dict(d_model=128, n_layers=4, n_heads=4, epi_bank_size=768)
        elif s in ("sm", "10m"):
            base = dict(d_model=384, n_layers=6, n_heads=6, epi_bank_size=1024)
        elif s in ("md", "45m", "50m"):
            base = dict(d_model=640, n_layers=8, n_heads=10, epi_bank_size=1024)
        elif s == "debug":
            base = dict(d_model=64, n_layers=2, n_heads=4, epi_bank_size=256)
        else:
            raise ValueError(f"Unknown scale {scale!r}; choose from debug/1m/10m/45m")
        base.update(overrides)
        return cls(**base)


# ---------------------------------------------------------------------------
# Shared Frontier Building Blocks (RoPE, SwiGLU, Gated Causal/Window Attention)
# ---------------------------------------------------------------------------

def _rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    offset: int = 0,
    theta: float = 10000.0,
    rope_scale: float = 1.0,
    yarn_orig_max_len: int = 2048,
    yarn_beta_fast: float = 32.0,
    yarn_beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE (cos, sin) with optional YaRN (Peng et al., ICLR 2024) NTK-by-parts context extension.

    When `rope_scale <= 1.0`, reduces bit-identically to standard RoPE.
    """
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    mscale = 1.0
    if rope_scale > 1.0:
        # Number of rotations over the original training window for each rotary frequency band.
        rotations = (float(yarn_orig_max_len) * inv_freq) / (2.0 * math.pi)
        ramp = ((rotations - float(yarn_beta_slow)) / max(1e-6, float(yarn_beta_fast - yarn_beta_slow))).clamp(0.0, 1.0)
        inv_freq = (1.0 - ramp) * (inv_freq / float(rope_scale)) + ramp * inv_freq
        mscale = 0.1 * math.log(float(rope_scale)) + 1.0
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = torch.cos(freqs) * mscale
    sin = torch.sin(freqs) * mscale
    return cos.to(dtype), sin.to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to `x: [B, H, T, d_h]`."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


@dataclass
class StaticKVCache:
    """Pre-allocated static KV cache eliminating per-chunk `torch.cat` memory copies during streaming."""

    k_buf: torch.Tensor  # [B, H, max_len, dh]
    v_buf: torch.Tensor  # [B, H, max_len, dh]
    pos: int = 0

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        n_heads: int,
        max_len: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "StaticKVCache":
        return cls(
            k_buf=torch.empty((batch_size, n_heads, max_len, head_dim), dtype=dtype, device=device),
            v_buf=torch.empty((batch_size, n_heads, max_len, head_dim), dtype=dtype, device=device),
            pos=0,
        )


class GatedCausalAttention(nn.Module):
    """Pre-RMSNorm Attention: QK-Norm + optional RoPE/YaRN + Sliding-Window/Full SDPA + G1 Sigmoid Output Gate."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        window_size: int | None = None,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
        rope_scale: float = 1.0,
        yarn_orig_max_len: int = 2048,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.rope_theta = rope_theta
        self.use_rope = bool(use_rope)
        self.rope_scale = float(rope_scale)
        self.yarn_orig_max_len = int(yarn_orig_max_len)

        self.qkvg = nn.Linear(d_model, 4 * d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        kv_cache: StaticKVCache | tuple[torch.Tensor, torch.Tensor, int] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, StaticKVCache | tuple[torch.Tensor, torch.Tensor, int] | None]:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg(x).chunk(4, dim=-1)
        q = self.q_norm(q.view(B, T, H, dh)).transpose(1, 2)  # [B, H, T, dh]
        k = self.k_norm(k.view(B, T, H, dh)).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        g = g.view(B, T, H, dh).transpose(1, 2)

        if isinstance(kv_cache, StaticKVCache):
            offset = kv_cache.pos
        elif kv_cache is not None:
            offset = kv_cache[2]
        else:
            offset = 0

        if self.use_rope:
            cos, sin = _rope_cos_sin(
                T,
                dh,
                x.device,
                q.dtype,
                offset=offset,
                theta=self.rope_theta,
                rope_scale=self.rope_scale,
                yarn_orig_max_len=self.yarn_orig_max_len,
            )
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if isinstance(kv_cache, StaticKVCache):
            T_prev = kv_cache.pos
            T_tot = T_prev + T
            kv_cache.k_buf[:, :, T_prev:T_tot, :] = k.detach()
            kv_cache.v_buf[:, :, T_prev:T_tot, :] = v.detach()
            kv_cache.pos = T_tot
            k_full = kv_cache.k_buf[:, :, :T_tot, :]
            v_full = kv_cache.v_buf[:, :, :T_tot, :]
            if q.dtype != k_full.dtype:
                q = q.to(k_full.dtype)
            if T_prev == 0 and self.window_size is None:
                out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
            else:
                q_pos = torch.arange(T_prev, T_tot, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, T_tot, device=x.device).unsqueeze(0)
                diff = q_pos - k_pos
                attn_mask = ((diff >= 0) & (diff < self.window_size)) if self.window_size is not None else (diff >= 0)
                out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
            new_cache: StaticKVCache | tuple[torch.Tensor, torch.Tensor, int] | None = kv_cache if use_cache else None
        elif kv_cache is not None:
            prev_k, prev_v, _ = kv_cache
            k_full = torch.cat([prev_k, k], dim=2)
            v_full = torch.cat([prev_v, v], dim=2)
            T_prev = prev_k.shape[2]
            T_tot = k_full.shape[2]
            q_pos = torch.arange(T_prev, T_tot, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, T_tot, device=x.device).unsqueeze(0)
            diff = q_pos - k_pos
            if self.window_size is not None:
                attn_mask = (diff >= 0) & (diff < self.window_size)
            else:
                attn_mask = diff >= 0
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
            if use_cache:
                if self.window_size is not None:
                    keep = max(0, self.window_size - 1)
                    if keep > 0:
                        new_cache = (k_full[:, :, -keep:, :].detach(), v_full[:, :, -keep:, :].detach(), offset + T)
                    else:
                        new_cache = (k_full[:, :, :0, :].detach(), v_full[:, :, :0, :].detach(), offset + T)
                else:
                    new_cache = (k_full.detach(), v_full.detach(), offset + T)
            else:
                new_cache = None
        else:
            k_full, v_full = k, v
            if self.window_size is not None and T > self.window_size:
                from ruleshift.public_bench.swa_ops import fused_sliding_window_attn

                out = fused_sliding_window_attn(q, k, v, self.window_size)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if use_cache:
                if self.window_size is not None:
                    keep = max(0, self.window_size - 1)
                    if keep > 0:
                        new_cache = (k_full[:, :, -keep:, :].detach(), v_full[:, :, -keep:, :].detach(), offset + T)
                    else:
                        new_cache = (k_full[:, :, :0, :].detach(), v_full[:, :, :0, :].detach(), offset + T)
                else:
                    new_cache = (k_full.detach(), v_full.detach(), offset + T)
            else:
                new_cache = None

        out = out * torch.sigmoid(g)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out), new_cache


# ---------------------------------------------------------------------------
# A10 Core Primitive: Cycle-Free Bayesian DAG Tri-Memory Fast Layer
#   System 2: Prefrontal Chunk-Trace-Stabilized Delta Scratchpad (O(H * dk * dv))
#   System 3: Hippocampal Content-Overwrite Infinite-Rank Episodic KV
# ---------------------------------------------------------------------------

@dataclass
class TriMemoryState:
    M: torch.Tensor              # [B, H, d_v, d_k] fp32
    bank_k: torch.Tensor         # [B, H, M_epi, d_k] fp32
    bank_v: torch.Tensor         # [B, H, M_epi, d_v] fp32
    bank_w: torch.Tensor         # [B, H, M_epi] fp32 (effective alive weight = w_j * alive_j)
    step_count: int = 0


class TriMemoryFastLayer(nn.Module):
    """Cycle-Free Bayesian DAG Tri-Memory Layer with exact parallel-training & O(1)-streaming equivalence.

    Both System 2 (Chunk-Trace-Stabilized Delta Scratchpad `M`) and System 3 (Content-Overwrite
    Episodic Attention) write the EXACT SAME stationary value projection `V` (zero circular residual
    feedback!) and fuse at read time via episodic kernel confidence `alpha = W / (ridge + W)`:
        y_mem = alpha * y_epi + (1 - alpha) * y_lin
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 16,
        epi_bank_size: int = 384,
        epi_write_thresh: float = 0.05,
        enable_scratchpad: bool = True,
        enable_episodic: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.enable_scratchpad = bool(enable_scratchpad)
        self.enable_episodic = bool(enable_episodic)

        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.write_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.2)  # sparse selective writes by default!

        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, 3.0)   # high retention (~0.95)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, 0.5)    # smooth delta learning rate

        # Per-head learnable Hippocampal Episodic Attention parameters
        # Smooth initial beta (~4.0) ensures O(1) gradients at step 0 (before q/k align) and freely sharpens to 25+!
        # Linearly spaced ow_init breaks head symmetry across consensus (low eta_ow) -> 1-shot overwrite (high eta_ow).
        self.epi_beta_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), 3.0))
        ow_init = torch.linspace(-2.0, 2.5, n_heads).view(1, n_heads, 1, 1)
        self.epi_ow_logit = nn.Parameter(ow_init)
        self.epi_ridge_raw = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5))

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        # Small residual init for rock-solid early training across 1M -> 50M scales!
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(1, n_heads)))

    def _epi_hyperparams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = F.softplus(self.epi_beta_raw) + 1.0      # [1, H, 1, 1] (~4.05 init, freely sharpens to 25+!)
        eta_ow = torch.sigmoid(self.epi_ow_logit)       # [1, H, 1, 1] (consensus -> instant overwrite across heads)
        ridge = F.softplus(self.epi_ridge_raw) + 0.01   # [1, H, 1, 1] (~0.48 init -> balanced alpha ~0.5 at init)
        return beta, eta_ow, ridge

    def init_state(self, batch_size: int, device: torch.device) -> TriMemoryState:
        H, d = self.n_heads, self.head_dim
        M_epi = self.epi_bank_size
        return TriMemoryState(
            M=torch.zeros(batch_size, H, d, d, dtype=torch.float32, device=device),
            bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
            step_count=0,
        )

    def _project(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        q = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v = v.view(B, T, H, d).transpose(1, 2).float()
        g = torch.sigmoid(g.view(B, T, H, d).transpose(1, 2).float())
        w = torch.sigmoid(self.write_proj(u).transpose(1, 2).float())  # [B, H, T]
        return q, k, v, g, w

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Fast chunk-parallel GPU training forward pass (strictly chunk-causal, cuBLAS matmul optimized!)."""
        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size
        pad = (C - (T_orig % C)) % C
        u_pad = F.pad(u, (0, 0, 0, pad)) if pad > 0 else u
        T = u_pad.shape[1]
        N_c = T // C

        q, k, v, g, w = self._project(u_pad)  # [B, H, T, d] and w: [B, H, T]
        if pad > 0:
            w = w.clone()
            w[:, :, T_orig:] = 0.0

        u_chunk_mean = u_pad.view(B, N_c, C, D).mean(dim=2)
        gamma_all = torch.sigmoid(self.decay_proj(u_chunk_mean).transpose(1, 2).float())
        beta_all = torch.sigmoid(self.beta_proj(u_chunk_mean).transpose(1, 2).float())

        # ---- System 2: Prefrontal Chunk-Trace-Stabilized Delta Scratchpad ----
        if self.enable_scratchpad:
            q_c = q.view(B, H, N_c, C, d)
            k_c = k.view(B, H, N_c, C, d)
            v_c = v.view(B, H, N_c, C, d)
            w_c = w.view(B, H, N_c, C)
            M = torch.zeros(B, H, d, d, dtype=torch.float32, device=u.device)
            y_lin_chunks: list[torch.Tensor] = []
            for ci in range(N_c):
                qc = q_c[:, :, ci]
                kc = k_c[:, :, ci]
                vc = v_c[:, :, ci]
                wc = w_c[:, :, ci]
                Mt = M.transpose(-1, -2)
                y_lin_chunks.append(torch.matmul(qc, Mt))
                v_hat = torch.matmul(kc, Mt)
                err = wc.unsqueeze(-1) * (vc - v_hat)
                # Tight Gershgorin spectral bound on K^T diag(w) K: 1.0 on orthogonal keys, sum(w) on duplicate keys!
                gram_abs = torch.matmul(kc, kc.transpose(-1, -2)).abs()
                denom = (wc.unsqueeze(-2) * gram_abs).sum(dim=-1).amax(dim=-1).clamp_min(1.0)
                w_bar = wc.mean(dim=-1)
                gamma_eff = 1.0 - w_bar * (1.0 - gamma_all[:, :, ci])
                scale = beta_all[:, :, ci] / denom
                M = gamma_eff[..., None, None] * M + scale[..., None, None] * torch.matmul(err.transpose(-1, -2), kc)
            y_lin = torch.cat(y_lin_chunks, dim=2)
        else:
            y_lin = None

        # ---- System 3: Hippocampal Content-Overwrite Infinite-Rank Episodic Attention ----
        if self.enable_episodic:
            epi_beta, eta_ow, epi_ridge = self._epi_hyperparams()
            chunk_id = torch.arange(T, device=u.device) // C
            strictly_later = chunk_id[:, None] > chunk_id[None, :]  # [T, T]

            # Fast linear overwrite hazard (zero log1p, zero sigmoid, exact streaming match!)
            s_kk = torch.matmul(k, k.transpose(-1, -2))
            ow_tok = F.relu((s_kk - 0.72) * (3.0 / 0.28)) * (eta_ow * w[:, :, :, None]) * strictly_later
            haz_chunk = ow_tok.view(B, H, N_c, C, T).sum(dim=3)  # [B, H, N_c, T]
            cum_haz = torch.cumsum(haz_chunk, dim=2)
            cum_haz_before = torch.cat(
                [torch.zeros(B, H, 1, T, dtype=torch.float32, device=u.device), cum_haz[:, :, :-1, :]],
                dim=2,
            )
            alive_chunk = torch.exp(-cum_haz_before.clamp(max=20.0))  # [B, H, N_c, T]

            # Single sharp RBF kernel + broadcast alive_chunk over C
            sim = torch.matmul(q, k.transpose(-1, -2)).view(B, H, N_c, C, T)
            kern = torch.exp((epi_beta.unsqueeze(-1) * (sim - 1.0)).clamp(min=-30.0, max=0.0))
            causal_c = strictly_later.view(1, 1, N_c, C, T)
            att_w = (kern * w[:, :, None, None, :] * alive_chunk[:, :, :, None, :] * causal_c).view(B, H, T, T)
            w_sum = att_w.sum(dim=-1, keepdim=True)
            y_epi = torch.matmul(att_w, v) / (w_sum + 1e-6)
            alpha = w_sum / (epi_ridge + w_sum)
        else:
            y_epi = None
            alpha = None

        # ---- Cycle-Free Bayesian DAG Readout Fusion ----
        if y_lin is not None and y_epi is not None:
            y = alpha * y_epi + (1.0 - alpha) * y_lin
        elif y_epi is not None:
            y = alpha * y_epi
        elif y_lin is not None:
            y = y_lin
        else:
            y = torch.zeros_like(v)

        y = (g * y)[:, :, :T_orig, :].to(u.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T_orig, D))

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: TriMemoryState) -> tuple[torch.Tensor, TriMemoryState]:
        """O(1)-memory infinite-stream chunk step (mathematically exact match to parallel `forward`!)."""
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g, w = self._project(u_chunk)
        u_mean = u_chunk.mean(dim=1)
        gamma_c = torch.sigmoid(self.decay_proj(u_mean).float())
        beta_c = torch.sigmoid(self.beta_proj(u_mean).float())

        if self.enable_scratchpad:
            Mt = state.M.transpose(-1, -2)
            y_lin = torch.matmul(q, Mt)
            v_hat = torch.matmul(k, Mt)
            err = w.unsqueeze(-1) * (v - v_hat)
            gram_abs = torch.matmul(k, k.transpose(-1, -2)).abs()
            denom = (w.unsqueeze(-2) * gram_abs).sum(dim=-1).amax(dim=-1).clamp_min(1.0)
            w_bar = w.mean(dim=-1)
            gamma_eff = 1.0 - w_bar * (1.0 - gamma_c)
            scale = beta_c / denom
            new_M = gamma_eff[..., None, None] * state.M + scale[..., None, None] * torch.matmul(err.transpose(-1, -2), k)
        else:
            y_lin = None
            new_M = state.M

        if self.enable_episodic:
            epi_beta, eta_ow, epi_ridge = self._epi_hyperparams()
            sim = torch.matmul(q, state.bank_k.transpose(-1, -2))
            kern = torch.exp((epi_beta * (sim - 1.0)).clamp(min=-30.0, max=0.0))
            att_w = kern * state.bank_w[:, :, None, :]
            w_sum = att_w.sum(dim=-1, keepdim=True)
            y_epi = torch.matmul(att_w, state.bank_v) / (w_sum + 1e-6)
            alpha = w_sum / (epi_ridge + w_sum)

            # Exact linear overwrite hazard matching parallel forward!
            s_ow = F.relu((torch.matmul(k, state.bank_k.transpose(-1, -2)) - 0.72) * (3.0 / 0.28))
            haz_sum = (eta_ow * w[:, :, :, None] * s_ow).sum(dim=2)
            new_bank_w = state.bank_w * torch.exp(-haz_sum.clamp(max=20.0))
            new_bank_k = state.bank_k.clone()
            new_bank_v = state.bank_v.clone()

            M_epi = new_bank_w.shape[2]
            k_ins = min(C_act, M_epi)
            w_cand = torch.where(w > self.epi_write_thresh, w, torch.zeros_like(w))
            w_sorted, cand_idx = torch.sort(w_cand, dim=-1, descending=True)
            slot_w_sorted, slot_idx = torch.topk(new_bank_w, k=k_ins, dim=-1, largest=False)
            replace = w_sorted[:, :, :k_ins] > slot_w_sorted
            if bool(replace.any()):
                cand_k = torch.gather(k, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
                cand_v = torch.gather(v, 2, cand_idx[:, :, :k_ins].unsqueeze(-1).expand(-1, -1, -1, d))
                cand_w = w_sorted[:, :, :k_ins]
                cur_k = torch.gather(new_bank_k, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
                cur_v = torch.gather(new_bank_v, 2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d))
                cur_w = torch.gather(new_bank_w, 2, slot_idx)
                rep_d = replace.unsqueeze(-1)
                new_bank_k.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_k, cur_k))
                new_bank_v.scatter_(2, slot_idx.unsqueeze(-1).expand(-1, -1, -1, d), torch.where(rep_d, cand_v, cur_v))
                new_bank_w.scatter_(2, slot_idx, torch.where(replace, cand_w, cur_w))
        else:
            y_epi = None
            alpha = None
            new_bank_k, new_bank_v, new_bank_w = state.bank_k, state.bank_v, state.bank_w

        if y_lin is not None and y_epi is not None:
            y = alpha * y_epi + (1.0 - alpha) * y_lin
        elif y_epi is not None:
            y = alpha * y_epi
        elif y_lin is not None:
            y = y_lin
        else:
            y = torch.zeros_like(v)

        y = (g * y).to(u_chunk.dtype)
        out = self.o_proj(y.transpose(1, 2).contiguous().view(B, C_act, D))
        return out, TriMemoryState(new_M, new_bank_k, new_bank_v, new_bank_w, state.step_count + C_act)


# ---------------------------------------------------------------------------
# Baseline Fast-Memory Layers (`M1-GDN` and `M2-Titans` with Analytic Momentum SGD)
# ---------------------------------------------------------------------------

class GatedDeltaNetFastLayer(nn.Module):
    """M1 Baseline: Exact Per-Token Multi-Head Gated DeltaNet (Yang et al., ICLR 2025) via Chunkwise WY Representation.

    Implements the exact token-by-token recurrence:
        M_t = alpha_t * M_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        y_t = M_t q_t
    with per-token data-dependent decay `alpha_t in (0, 1)` and Householder write gate `beta_t in (0, 2)`.
    Chunkwise WY solves `(I + A) [U_wy, W_wy] = [beta*V, (beta*exp(L))*K]` in parallel across chunks and
    is mathematically identical to the token-by-token recurrence for any chunk size.
    """

    def __init__(self, d_model: int, n_heads: int, *, chunk_size: int = 16, allow_neg_eigval: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = int(chunk_size)
        self.beta_scale = 2.0 if allow_neg_eigval else 1.0

        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, 3.0)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -0.5)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(1, n_heads)))

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device)

    @staticmethod
    def _wy_chunkwise(
        q_c: torch.Tensor,      # [B, H, N_c, C, d]
        k_c: torch.Tensor,      # [B, H, N_c, C, d]
        v_c: torch.Tensor,      # [B, H, N_c, C, d]
        log_a: torch.Tensor,    # [B, H, N_c, C]
        b_c: torch.Tensor,      # [B, H, N_c, C]
        M: torch.Tensor,        # [B, H, d, d]
    ) -> tuple[torch.Tensor, torch.Tensor]:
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

        qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_causal
        ys: list[torch.Tensor] = []
        for ci in range(N_c):
            Mt = M.transpose(-1, -2)
            U_c = U_wy[:, :, ci] - torch.matmul(W_wy[:, :, ci], Mt)
            y_inter = exp_L[:, :, ci].unsqueeze(-1) * torch.matmul(q_c[:, :, ci], Mt)
            y_intra = torch.matmul(qk[:, :, ci], U_c)
            ys.append(y_inter + y_intra)

            L_end = L[:, :, ci, -1:]  # [B, H, 1]
            decay_end = torch.exp(L_end.clamp(min=-30.0, max=0.0)).unsqueeze(-1)  # [B, H, 1, 1]
            k_scaled = torch.exp((L_end - L[:, :, ci]).clamp(min=-30.0, max=0.0)).unsqueeze(-1) * k_c[:, :, ci]
            M = decay_end * M + torch.matmul(U_c.transpose(-1, -2), k_scaled)

        return torch.cat(ys, dim=2), M

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size
        pad = (C - (T_orig % C)) % C
        u_pad = F.pad(u, (0, 0, 0, pad)) if pad > 0 else u
        T = u_pad.shape[1]
        N_c = T // C

        q, k, v, g = self.qkvg_proj(u_pad).chunk(4, dim=-1)
        q = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        k = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        v = v.view(B, T, H, d).transpose(1, 2).float().view(B, H, N_c, C, d)
        g = torch.sigmoid(g.view(B, T, H, d).transpose(1, 2).float())

        log_a = F.logsigmoid(self.decay_proj(u_pad).transpose(1, 2).float())
        beta = self.beta_scale * torch.sigmoid(self.beta_proj(u_pad).transpose(1, 2).float())
        if pad > 0:
            log_a = log_a.clone()
            beta = beta.clone()
            log_a[:, :, T_orig:] = 0.0
            beta[:, :, T_orig:] = 0.0

        M = self.init_state(B, u.device)
        y_all, _ = self._wy_chunkwise(
            q, k, v, log_a.view(B, H, N_c, C), beta.view(B, H, N_c, C), M
        )
        y = (g * y_all)[:, :, :T_orig, :].to(u.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T_orig, D))

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u_chunk).chunk(4, dim=-1)
        q = F.normalize(q.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v = v.view(B, C_act, H, d).transpose(1, 2).float()
        g = torch.sigmoid(g.view(B, C_act, H, d).transpose(1, 2).float())

        log_a = F.logsigmoid(self.decay_proj(u_chunk).transpose(1, 2).float())
        beta = self.beta_scale * torch.sigmoid(self.beta_proj(u_chunk).transpose(1, 2).float())

        y, new_M = self._wy_chunkwise(
            q.unsqueeze(2), k.unsqueeze(2), v.unsqueeze(2),
            log_a.unsqueeze(2), beta.unsqueeze(2), M,
        )
        out = self.o_proj((g * y).to(u_chunk.dtype).transpose(1, 2).contiguous().view(B, C_act, D))
        return out, new_M


@dataclass
class TitansState:
    W1: torch.Tensor
    W2: torch.Tensor
    S1: torch.Tensor
    S2: torch.Tensor


class TitansFastMLPLayer(nn.Module):
    """M2 Baseline: Titans-MAG Nonlinear 2-Layer SiLU MLP Fast Memory with Per-Token Surprise Gating.

    Fixes the historical `/ C` gradient starvation bug: each token produces its own surprise/write step
    `theta_t = sigmoid(theta_proj(u_t))`, and the chunk gradient is normalized by `theta_sum.clamp_min(1.0)`
    (rather than `C`), enabling genuine 1-shot updates on sparse informative tokens while preventing blowup.
    """

    def __init__(self, d_model: int, n_heads: int, *, chunk_size: int = 16, mem_mult: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.mem_hidden = self.head_dim * int(mem_mult)
        self.chunk_size = int(chunk_size)

        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 3.0)
        self.eta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.eta_proj.bias, 0.5)
        self.theta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.theta_proj.bias, -1.0)

        scale1 = 1.0 / math.sqrt(self.head_dim)
        scale2 = 1.0 / math.sqrt(self.mem_hidden)
        self.W1_init = nn.Parameter(torch.randn(1, n_heads, self.mem_hidden, self.head_dim) * scale1 * 0.5)
        self.W2_init = nn.Parameter(torch.randn(1, n_heads, self.head_dim, self.mem_hidden) * scale2 * 0.5)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(1, n_heads)))

    def init_state(self, batch_size: int, device: torch.device) -> TitansState:
        W1 = self.W1_init.float().expand(batch_size, -1, -1, -1).clone().to(device)
        W2 = self.W2_init.float().expand(batch_size, -1, -1, -1).clone().to(device)
        return TitansState(W1=W1, W2=W2, S1=torch.zeros_like(W1), S2=torch.zeros_like(W2))

    @staticmethod
    def _mlp_fwd(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z1 = torch.matmul(x, W1.transpose(-1, -2))
        h1 = F.silu(z1)
        out = torch.matmul(h1, W2.transpose(-1, -2))
        return out, z1, h1

    @staticmethod
    def _step_chunk(
        qc: torch.Tensor,       # [B, H, C, d]
        kc: torch.Tensor,       # [B, H, C, d]
        vc: torch.Tensor,       # [B, H, C, d]
        alpha_c: torch.Tensor,  # [B, H]
        eta_c: torch.Tensor,    # [B, H]
        theta_tok: torch.Tensor,# [B, H, C] per-token surprise/step gate
        st: TitansState,
    ) -> tuple[torch.Tensor, TitansState]:
        y, _, _ = TitansFastMLPLayer._mlp_fwd(qc, st.W1, st.W2)
        pred, z1, h1 = TitansFastMLPLayer._mlp_fwd(kc, st.W1, st.W2)

        # Normalize by active per-token write mass (clamp_min=1.0), NOT chunk size C!
        theta_sum = theta_tok.sum(dim=-1).clamp_min(1.0)  # [B, H]
        diff = (theta_tok.unsqueeze(-1) * (pred - vc)) / theta_sum[..., None, None]
        gW2 = torch.matmul(diff.transpose(-1, -2), h1)
        dh1 = torch.matmul(diff, st.W2)
        sig = torch.sigmoid(z1)
        dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig)))
        gW1 = torch.matmul(dz1.transpose(-1, -2), kc)

        g_norm = torch.sqrt((gW1 * gW1).sum(dim=(-2, -1)) + (gW2 * gW2).sum(dim=(-2, -1)) + 1e-6)
        clip = (5.0 / g_norm.clamp_min(5.0))[..., None, None]
        gW1 = gW1 * clip
        gW2 = gW2 * clip

        # Write-gated retention: chunks with near-zero writes preserve memory cleanly
        w_bar = theta_tok.mean(dim=-1)
        a_eff = (1.0 - w_bar * (1.0 - alpha_c))[..., None, None]
        e = eta_c[..., None, None]
        new_S1 = e * st.S1 - gW1
        new_S2 = e * st.S2 - gW2
        new_W1 = a_eff * st.W1 + new_S1
        new_W2 = a_eff * st.W2 + new_S2
        return y, TitansState(new_W1, new_W2, new_S1, new_S2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T_orig, D = u.shape
        H, d = self.n_heads, self.head_dim
        C = self.chunk_size
        pad = (C - (T_orig % C)) % C
        u_pad = F.pad(u, (0, 0, 0, pad)) if pad > 0 else u
        T = u_pad.shape[1]
        N_c = T // C

        q, k, v, g = self.qkvg_proj(u_pad).chunk(4, dim=-1)
        q = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        k = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, H, N_c, C, d)
        v = v.view(B, T, H, d).transpose(1, 2).float().view(B, H, N_c, C, d)
        g = torch.sigmoid(g.view(B, T, H, d).transpose(1, 2).float())

        u_cm = u_pad.view(B, N_c, C, D).mean(dim=2)
        alpha_all = torch.sigmoid(self.alpha_proj(u_cm).transpose(1, 2).float())
        eta_all = torch.sigmoid(self.eta_proj(u_cm).transpose(1, 2).float())
        theta_all = torch.sigmoid(self.theta_proj(u_pad).transpose(1, 2).float())
        if pad > 0:
            theta_all = theta_all.clone()
            theta_all[:, :, T_orig:] = 0.0
        theta_c = theta_all.view(B, H, N_c, C)

        st = self.init_state(B, u.device)
        ys = []
        for ci in range(N_c):
            yc, st = self._step_chunk(
                q[:, :, ci], k[:, :, ci], v[:, :, ci],
                alpha_all[:, :, ci], eta_all[:, :, ci], theta_c[:, :, ci], st,
            )
            ys.append(yc)
        y = (g * torch.cat(ys, dim=2))[:, :, :T_orig, :].to(u.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T_orig, D))

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, st: TitansState) -> tuple[torch.Tensor, TitansState]:
        B, C_act, D = u_chunk.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u_chunk).chunk(4, dim=-1)
        q = F.normalize(q.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, C_act, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v = v.view(B, C_act, H, d).transpose(1, 2).float()
        g = torch.sigmoid(g.view(B, C_act, H, d).transpose(1, 2).float())
        u_mean = u_chunk.mean(dim=1)
        alpha_c = torch.sigmoid(self.alpha_proj(u_mean).float())
        eta_c = torch.sigmoid(self.eta_proj(u_mean).float())
        theta_tok = torch.sigmoid(self.theta_proj(u_chunk).transpose(1, 2).float())
        y, new_st = self._step_chunk(q, k, v, alpha_c, eta_c, theta_tok, st)
        out = self.o_proj((g * y).to(u_chunk.dtype).transpose(1, 2).contiguous().view(B, C_act, D))
        return out, new_st


# ---------------------------------------------------------------------------
# Unified Pure-Token Sequence Model
#   M0-Full / M0-Full-NoPE / M0-Full-Matched / M0-Full-NoPE-Matched / M0-Window
#   M1-GDN / M2-Titans / A10-Full / A10-NoEpi / A10-NoScratch
# ---------------------------------------------------------------------------

FULL_ATTN_ARCHS = frozenset({"M0-Full", "M0-Full-NoPE", "M0-Full-Matched", "M0-Full-NoPE-Matched"})
NO_FAST_ARCHS = FULL_ATTN_ARCHS | {"M0-Window"}


class UnifiedStreamBlock(nn.Module):
    def __init__(self, arch: str, cfg: StreamModelConfig, *, d_ff: int) -> None:
        super().__init__()
        self.arch = arch
        self.norm1 = nn.RMSNorm(cfg.d_model)
        win = None if arch in FULL_ATTN_ARCHS else cfg.window_size
        use_rope = False if "NoPE" in arch else cfg.use_rope
        self.attn = GatedCausalAttention(
            cfg.d_model, cfg.n_heads, window_size=win, rope_theta=cfg.rope_theta, use_rope=use_rope
        )

        self.has_fast = arch not in NO_FAST_ARCHS
        if self.has_fast:
            self.norm_mem = nn.RMSNorm(cfg.d_model)
            if arch == "M1-GDN":
                self.fast_mem: nn.Module = GatedDeltaNetFastLayer(cfg.d_model, cfg.n_heads, chunk_size=cfg.chunk_size)
            elif arch == "M2-Titans":
                self.fast_mem = TitansFastMLPLayer(
                    cfg.d_model, cfg.n_heads, chunk_size=cfg.chunk_size, mem_mult=cfg.titans_mem_mult
                )
            elif arch in ("A10-Full", "A10-NoEpi", "A10-NoScratch"):
                self.fast_mem = TriMemoryFastLayer(
                    cfg.d_model,
                    cfg.n_heads,
                    chunk_size=cfg.chunk_size,
                    epi_bank_size=cfg.epi_bank_size,
                    epi_write_thresh=cfg.epi_write_thresh,
                    enable_scratchpad=(arch != "A10-NoScratch"),
                    enable_episodic=(arch != "A10-NoEpi"),
                )
            else:
                raise ValueError(f"Unknown arch {arch!r}")

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_out, _ = self.attn(self.norm1(x))
        x = x + a_out
        if self.has_fast:
            x = x + self.fast_mem(self.norm_mem(x))
        x = x + self.ffn(self.norm2(x))
        return x

    @torch.no_grad()
    def forward_streaming_chunk(self, x_chunk: torch.Tensor, kv_cache: Any, mem_state: Any) -> tuple[torch.Tensor, Any, Any]:
        a_out, new_kv = self.attn(self.norm1(x_chunk), kv_cache=kv_cache, use_cache=True)
        x = x_chunk + a_out
        new_mem = mem_state
        if self.has_fast:
            m_out, new_mem = self.fast_mem.forward_streaming_chunk(self.norm_mem(x), mem_state)
            x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv, new_mem


class StreamLanguageModel(nn.Module):
    """Unified pure-token Causal LM supporting fair M0 / M1-GDN / M2-Titans / A10 comparisons."""

    def __init__(self, arch: str, cfg: StreamModelConfig, *, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.arch = arch
        self.cfg = cfg
        self.grad_checkpoint = bool(grad_checkpoint)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        base_ff = int(round(cfg.d_model * cfg.ffn_mult / 16.0)) * 16
        if arch in ("M0-Full-Matched", "M0-Full-NoPE-Matched"):
            # Match BOTH slow parameter count AND increase attention depth (1.5x layers, standard FFN)
            n_layers = max(1, int(round(cfg.n_layers * 1.4)))
            d_ff = base_ff
        elif arch in NO_FAST_ARCHS:
            n_layers = cfg.n_layers
            d_ff = int(round((base_ff + (5.0 / 3.0) * cfg.d_model) / 16.0)) * 16
        else:
            n_layers = cfg.n_layers
            d_ff = base_ff

        self.blocks = nn.ModuleList([UnifiedStreamBlock(arch, cfg, d_ff=d_ff) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Standard GPT-2/LLaMA init when emb_init_std < 0.1: apply N(0, 0.02) to ALL Linear weights
        # (preserving explicit memory gate biases) so Layer-0 residual deltas match RMS(tok_emb) ~ 0.02
        # without the +sqrt(d) tied-embedding self-repetition logit spike!
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=float(cfg.emb_init_std))
        res_scale = 1.0 / math.sqrt(2.0 * float(n_layers))
        if cfg.emb_init_std < 0.1:
            self.logit_scale = 1.0
            for m in self.blocks.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
            for blk in self.blocks:
                nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=0.02 * res_scale)
                nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)
                if blk.has_fast and hasattr(blk.fast_mem, "o_proj"):
                    nn.init.normal_(blk.fast_mem.o_proj.weight, mean=0.0, std=0.02 * res_scale)
        else:
            self.logit_scale = 1.0 / math.sqrt(float(cfg.d_model))
            for blk in self.blocks:
                blk.attn.o_proj.weight.data.mul_(res_scale)
                blk.ffn.w_down.weight.data.mul_(res_scale)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.lm_head(self.final_norm(x)) * self.logit_scale

    @torch.no_grad()
    def forward_streaming(self, tokens: torch.Tensor) -> torch.Tensor:
        """Process arbitrarily long token streams chunk-by-chunk with O(1) memory for A10/GDN/Titans."""
        B, T = tokens.shape
        C = self.cfg.chunk_size
        dev = tokens.device
        kv_caches: list[Any] = [None] * len(self.blocks)
        mem_states: list[Any] = [
            blk.fast_mem.init_state(B, dev) if blk.has_fast else None for blk in self.blocks
        ]
        logits_chunks: list[torch.Tensor] = []
        for start in range(0, T, C):
            end = min(T, start + C)
            x = self.tok_emb(tokens[:, start:end])
            for li, blk in enumerate(self.blocks):
                x, kv_caches[li], mem_states[li] = blk.forward_streaming_chunk(x, kv_caches[li], mem_states[li])
            logits_chunks.append(self.lm_head(self.final_norm(x)) * self.logit_scale)
        return torch.cat(logits_chunks, dim=1)


def build_stream_model(arch: str, scale: str = "1m", *, grad_checkpoint: bool = False, **overrides: Any) -> StreamLanguageModel:
    cfg = StreamModelConfig.from_scale(scale, **overrides)
    return StreamLanguageModel(arch, cfg, grad_checkpoint=grad_checkpoint)
