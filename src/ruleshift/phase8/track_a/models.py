"""Phase 8 Track A Stage A1 Sequence Architectures (Pure, Readable PyTorch — Zero Triton).

Implements all 6 pre-registered matched-parameter (`< 5%` non-embedding spread) architectures
from `docs/22_phase8_preregistration.md`, reusing read-only primitives from
`ruleshift.public_bench.models` and `ruleshift.stream.models`:

  1. `transformer_rope`         : Full causal attention + QK-Norm + RoPE (O(T) KV cache).
  2. `gdn_hybrid`               : 1:1 `[SWA, ExactGatedDeltaNetLayer]` (O(1) dense linear state).
  3. `ttt_linear_hybrid`        : 1:1 `[SWA, TTTLinearLayer]` — faithful Sun et al. analytic-gradient
                                  linear fast weight `(W_t, b_t)` in fp32, residual LayerNorm, L2 Q/K,
                                  ZERO `/C` gradient choking, active-mass gated step size, exact
                                  end-to-end meta-gradients.
  4. `static_dual_memory`       : 1:1 `[SWA, CompactEpisodicV3Layer(anchored)]` (Phase 6 static baseline).
  5. `surprise_dual_memory`     : 1:1 `[SWA, SurpriseCompactEpisodicLayer]` — strictly detached
                                  heteroscedastic probe `P_theta(sg(u_{t-1})) -> (u_hat, log_sigma)` (zero
                                  aux gradient into shared trunk) + context-bound key projection `c_t`
                                  + causal event-weighted Huber-CUSUM `S_t` multiplicatively gating
                                  overwrite hazard (zero raw `e_mem` bypass). Supports `M=32` & `M=8` Iso-State.
  6. `surprise_fast_slow_hybrid`: 1:1 `[SWA, SurpriseFastSlowHybridLayer]` — per-head 50/50 split:
                                  50% dense `ExactGatedDeltaNet` heads + 50% `SurpriseCompactEpisodic`
                                  archival (`gamma === 1.0`) heads.

Strict Parity Guarantees:
  - Identical `d_model=64, n_layers=4, n_heads=4 (d_head=16), window_size=12, chunk_size=8`, Pre-RMSNorm,
    SwiGLU, `N(0, 0.02)` init + `1 / sqrt(2 * n_layers)` residual scaling on `o_proj` & `ffn.w_down`,
    `split_track_a_weight_decay_params`, exact `forward()` & `forward_streaming()` equivalence (`< 1e-4`),
    and exact `state_floats(batch_size=1, seq_len=...)` accounting verified against live state tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.public_bench.models import (
    CausalShortConv1d,
    CompactEpisodicV3Layer,
    ExactGatedDeltaNetLayer,
    split_weight_decay_params,
)
from ruleshift.stream.models import (
    GatedCausalAttention,
    GatedDeltaNetFastLayer,
    StaticKVCache,
    SwiGLU,
    TriMemoryState,
)


TRACK_A_ARCHS: tuple[str, ...] = (
    "transformer_rope",
    "gdn_hybrid",
    "ttt_linear_hybrid",
    "static_dual_memory",
    "surprise_dual_memory",
    "surprise_fast_slow_hybrid",
)


@dataclass(frozen=True)
class TrackAModelConfig:
    vocab_size: int = 64
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    ffn_mult: float = 2.667
    window_size: int = 12
    chunk_size: int = 8
    epi_bank_size: int = 32
    epi_write_thresh: float = 0.05
    rope_theta: float = 10000.0
    short_conv_k: int = 4
    tie_embeddings: bool = True
    iso_state: bool = False
    # Episodic training exploration/capacity regularization (shared identically by static & surprise)
    p_tight: float = 0.35
    noise_std: float = 0.05
    m_lo_frac: float = 0.25

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def effective_epi_bank_size(self) -> int:
        if self.iso_state:
            # Exact Iso-State: 2 * M * d_head == d_head^2  =>  M == d_head // 2 (= 8 for d_head=16)
            return max(4, self.head_dim // 2)
        return int(self.epi_bank_size)


# ---------------------------------------------------------------------------
# Shared Helpers: Causal EMA Scan, State Cloning, Live State Float Counter
# ---------------------------------------------------------------------------

def _causal_ema_scan(
    x: torch.Tensor,         # [B, H, L]
    lam: torch.Tensor,       # [1, H] in (0, 1)
    init_ema: torch.Tensor,  # [B, H]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal 1st-order IIR exponential moving average across length L."""
    L = x.shape[-1]
    cur = init_ema
    one_minus_lam = 1.0 - lam
    outs: list[torch.Tensor] = []
    for t in range(L):
        cur = one_minus_lam * cur + lam * x[:, :, t]
        outs.append(cur)
    return torch.stack(outs, dim=-1), cur


def _causal_vec_ema_scan(
    u: torch.Tensor,       # [B, L, D]
    rho: torch.Tensor,     # scalar tensor in (0, 1)
    init_c: torch.Tensor,  # [B, D] fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly causal O(L*D) running context trace: `c_t = rho * c_{t-1} + (1 - rho) * u_t`.

    Returns `(c_prev [B, L, D], c_curr [B, L, D], c_last [B, D])` in fp32.
    """
    u_f = u.float()
    L = u_f.shape[1]
    cur = init_c.float()
    one_minus_rho = 1.0 - rho
    prevs: list[torch.Tensor] = []
    currs: list[torch.Tensor] = []
    for t in range(L):
        prevs.append(cur)
        cur = rho * cur + one_minus_rho * u_f[:, t, :]
        currs.append(cur)
    return torch.stack(prevs, dim=1), torch.stack(currs, dim=1), cur


def _inv_sigmoid(y: float) -> float:
    yc = min(1.0 - 1e-6, max(1e-6, float(y)))
    return math.log(yc / (1.0 - yc))


def clone_state_tree(obj: Any) -> Any:
    """Deep-clone any streaming state tree (tensors, tuples, dicts, dataclasses) without touching originals."""
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, StaticKVCache):
        return StaticKVCache(k_buf=obj.k_buf.clone(), v_buf=obj.v_buf.clone(), pos=int(obj.pos))
    if isinstance(obj, TriMemoryState):
        return TriMemoryState(
            M=obj.M.clone(),
            bank_k=obj.bank_k.clone(),
            bank_v=obj.bank_v.clone(),
            bank_w=obj.bank_w.clone(),
            step_count=int(obj.step_count),
        )
    if isinstance(obj, TTTLinearState):
        return TTTLinearState(W=obj.W.clone(), b=obj.b.clone(), step_count=int(obj.step_count))
    if isinstance(obj, SurpriseEpisodicState):
        return SurpriseEpisodicState(
            bank_k=obj.bank_k.clone(),
            bank_v=obj.bank_v.clone(),
            bank_w=obj.bank_w.clone(),
            last_u=obj.last_u.clone(),
            ctx_trace=obj.ctx_trace.clone(),
            ema_loc_pers=obj.ema_loc_pers.clone(),
            cusum_S=obj.cusum_S.clone(),
            step_count=int(obj.step_count),
        )
    if isinstance(obj, SurpriseFastSlowState):
        return SurpriseFastSlowState(
            fast_state=clone_state_tree(obj.fast_state),
            slow_state=clone_state_tree(obj.slow_state),
        )
    if isinstance(obj, tuple):
        return tuple(clone_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [clone_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: clone_state_tree(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported state object type for cloning: {type(obj)!r}")


def count_live_state_floats(obj: Any) -> int:
    """Count exact total floating-point elements currently stored in a live streaming state tree."""
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return 0
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) if obj.is_floating_point() else 0
    if isinstance(obj, StaticKVCache):
        return int(obj.k_buf.numel() + obj.v_buf.numel())
    if isinstance(obj, TriMemoryState):
        return int(obj.M.numel() + obj.bank_k.numel() + obj.bank_v.numel() + obj.bank_w.numel())
    if isinstance(obj, TTTLinearState):
        return int(obj.W.numel() + obj.b.numel())
    if isinstance(obj, SurpriseEpisodicState):
        return int(
            obj.bank_k.numel()
            + obj.bank_v.numel()
            + obj.bank_w.numel()
            + obj.last_u.numel()
            + obj.ctx_trace.numel()
            + obj.ema_loc_pers.numel()
            + obj.cusum_S.numel()
        )
    if isinstance(obj, SurpriseFastSlowState):
        return count_live_state_floats(obj.fast_state) + count_live_state_floats(obj.slow_state)
    if isinstance(obj, (tuple, list)):
        return sum(count_live_state_floats(x) for x in obj)
    if isinstance(obj, dict):
        return sum(count_live_state_floats(v) for v in obj.values())
    raise TypeError(f"Unsupported state object type for counting: {type(obj)!r}")


# ---------------------------------------------------------------------------
# Arm 3: Faithful Sun et al. TTT-Linear Layer (Zero `/C` Choking)
# ---------------------------------------------------------------------------

@dataclass
class TTTLinearState:
    W: torch.Tensor      # [B, H, d, d] fp32
    b: torch.Tensor      # [B, H, 1, d] fp32
    step_count: int = 0


class TTTLinearLayer(nn.Module):
    """Faithful Sun et al. (ICML 2024) Analytic-Gradient Linear Test-Time Training Layer.

    Inner model per head h:
        Z(x) = x @ W_t^T + b_t
        f(x; W_t, b_t) = x + LayerNorm(Z(x))
    Inner objective on chunk keys k_c (L2-normalized Q/K):
        L_inner(W_t, b_t) = 0.5 * || LayerNorm(Z(k_c)) - (v_c - k_c) ||_2^2
    Update rule:
      - Exact analytic gradient through LayerNorm in fp32 (zero autograd-in-forward overhead).
      - Active-mass normalized per-token gated step size:
            step_w_t = (lr_base_h / head_dim) * eta_t / max(1.0, sum_{s in chunk} eta_s)
        eliminating the historical `/ C` gradient choking bug on sparse informative tokens!
      - End-to-end differentiable meta-gradients flow cleanly into `W_0, b_0, ln_weight, ln_bias,
        lr_base_logit, qkvg_proj, eta_proj`.
      - Strictly chunk-causal (`y_c` reads `(W, b)` from strictly earlier chunks `< c`), giving
        exact `0.0` causality diff and bit-identical parallel vs O(1) streaming parity.
    """

    def __init__(self, d_model: int, n_heads: int, *, chunk_size: int = 8) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.chunk_size = int(chunk_size)

        self.qkvg_proj = nn.Linear(d_model, 4 * d_model, bias=False)
        self.eta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.eta_proj.bias, -0.5)

        # Meta-learned initial fast weights (W_0, b_0), inner LayerNorm affine, and per-head base LR.
        # Official Sun et al. fan-in init std = 1 / sqrt(head_dim) keeps std(z_k) ~ 1/sqrt(d) and prevents
        # Chunk-0 inv_std ~ 50 clip saturation (which would otherwise zero out d(loss)/d(lr_base_logit)!).
        self.W_0 = nn.Parameter(torch.empty(1, n_heads, self.head_dim, self.head_dim))
        nn.init.normal_(self.W_0, mean=0.0, std=1.0 / math.sqrt(float(self.head_dim)))
        self.b_0 = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim))
        self.ln_weight = nn.Parameter(torch.ones(1, n_heads, 1, self.head_dim))
        self.ln_bias = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim))
        # 4 * sigmoid(-1.1) ~= 1.0 init with headroom up to 4.0
        self.lr_base_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.1))

        self.o_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self._last_chunk0_g_norm: torch.Tensor | None = None

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> TTTLinearState:
        W = self.W_0.float().expand(batch_size, -1, -1, -1).contiguous().to(device)
        b = self.b_0.float().expand(batch_size, -1, -1, -1).contiguous().to(device)
        return TTTLinearState(W=W, b=b, step_count=0)

    def state_floats(self, batch_size: int = 1) -> int:
        return int(batch_size) * self.n_heads * (self.head_dim * self.head_dim + self.head_dim)

    def _ln_fwd(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-head fp32 LayerNorm returning `(ln_out, z_hat, inv_std)` for exact analytic backward."""
        mu = z.mean(dim=-1, keepdim=True)
        diff = z - mu
        var = (diff * diff).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + 1e-5)
        z_hat = diff * inv_std
        ln_out = z_hat * self.ln_weight.float() + self.ln_bias.float()
        return ln_out, z_hat, inv_std

    def _step_chunk(
        self,
        q_c: torch.Tensor,    # [B, H, C_act, d] fp32
        k_c: torch.Tensor,    # [B, H, C_act, d] fp32
        v_c: torch.Tensor,    # [B, H, C_act, d] fp32
        eta_c: torch.Tensor,  # [B, H, C_act] fp32
        state: TTTLinearState,
    ) -> tuple[torch.Tensor, TTTLinearState]:
        # 1. Strictly causal read from pre-chunk fast state (W, b)
        z_q = torch.matmul(q_c, state.W.transpose(-1, -2)) + state.b
        ln_q, _, _ = self._ln_fwd(z_q)
        y_c = q_c + ln_q

        # 2. Exact analytic gradient of L_inner = 0.5 * ||LN(k_c W^T + b) - (v_c - k_c)||_2^2
        z_k = torch.matmul(k_c, state.W.transpose(-1, -2)) + state.b
        ln_k, z_hat, inv_std = self._ln_fwd(z_k)
        target = v_c - k_c
        d_ln = ln_k - target  # [B, H, C_act, d]

        ln_w = self.ln_weight.float()
        dy = d_ln * ln_w
        mean_dy = dy.mean(dim=-1, keepdim=True)
        mean_dy_zhat = (dy * z_hat).mean(dim=-1, keepdim=True)
        g_z = inv_std * (dy - mean_dy - z_hat * mean_dy_zhat)  # exact dL/dZ

        # 3. Active-mass normalized step size with standard 1/head_dim scaling (ZERO /C choking, scale-invariant!)
        eta_sum = eta_c.sum(dim=-1).clamp_min(1.0)  # [B, H]
        lr_base = 4.0 * torch.sigmoid(self.lr_base_logit.float()).squeeze(-1)  # [1, H, 1] (~1.0 at init)
        step_w = (lr_base / float(self.head_dim)) * (eta_c / eta_sum.unsqueeze(-1))  # [B, H, C_act]

        g_z_scaled = step_w.unsqueeze(-1) * g_z  # [B, H, C_act, d]
        dW = torch.matmul(g_z_scaled.transpose(-1, -2), k_c)  # [B, H, d, d]
        db = g_z_scaled.sum(dim=2, keepdim=True)              # [B, H, 1, d]

        # Gentle Frobenius norm clip for OOD length stability (inactive at init: g_norm ~ 0.3-1.3 << 5.0)
        g_norm = torch.sqrt((dW * dW).sum(dim=(-2, -1)) + (db * db).sum(dim=(-2, -1)) + 1e-6)
        if state.step_count == 0:
            self._last_chunk0_g_norm = g_norm.detach()
        clip = (5.0 / g_norm.clamp_min(5.0))[..., None, None]
        new_W = state.W - dW * clip
        new_b = state.b - db * clip
        return y_c, TTTLinearState(W=new_W, b=new_b, step_count=state.step_count + q_c.shape[2])

    def _project(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, H, d).transpose(1, 2).float()
        g_sig = torch.sigmoid(g)
        eta = torch.sigmoid(self.eta_proj(u).transpose(1, 2).float())
        return q_f, k_f, v_f, g_sig, eta

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, D = u.shape
        C = self.chunk_size
        q_f, k_f, v_f, g_sig, eta = self._project(u)
        state = self.init_state(B, u.device, u.dtype)
        ys: list[torch.Tensor] = []
        for start in range(0, T, C):
            end = min(T, start + C)
            y_c, state = self._step_chunk(
                q_f[:, :, start:end, :],
                k_f[:, :, start:end, :],
                v_f[:, :, start:end, :],
                eta[:, :, start:end],
                state,
            )
            ys.append(y_c)
        y_all = torch.cat(ys, dim=2).to(u.dtype)
        y_out = self.o_norm(y_all).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(y_out * g_sig)

    @torch.no_grad()
    def forward_streaming_chunk(self, u_chunk: torch.Tensor, state: TTTLinearState) -> tuple[torch.Tensor, TTTLinearState]:
        B, C_act, D = u_chunk.shape
        q_f, k_f, v_f, g_sig, eta = self._project(u_chunk)
        y_c, new_state = self._step_chunk(q_f, k_f, v_f, eta, state)
        y_out = self.o_norm(y_c.to(u_chunk.dtype)).transpose(1, 2).contiguous().view(B, C_act, D)
        return self.o_proj(y_out * g_sig), new_state


# ---------------------------------------------------------------------------
# Arm 5: SurpriseCompactEpisodicLayer (A-MathUpgrade: Huber-CUSUM + Context-Bound Keys + Heteroscedastic Probe)
# ---------------------------------------------------------------------------

class DetachedLocalPredictor(nn.Module):
    """Lightweight heteroscedastic predictive-coding probe `P_theta(sg(u_{t-1})) -> (u_hat, log_sigma)`.

    STRICT ISOLATION INVARIANT:
      Both inputs and targets passed into this probe are ALWAYS `.detach()`ed before use, AND
      the normalized surprise `e_loc` uses `u_hat.detach()` and `log_sigma.detach()`. Consequently:
        1. `aux_probe_loss().backward()` produces EXACT ZERO gradients on every shared trunk parameter.
        2. `main_loss.backward()` produces EXACT ZERO gradients on every probe parameter (no reward hacking).
    """

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h_dim = max(12, d_model // 5) if hidden_dim is None else int(hidden_dim)
        self.fc1 = nn.Linear(d_model, h_dim, bias=True)
        self.fc2_mu = nn.Linear(h_dim, d_model, bias=True)
        self.fc2_logsig = nn.Linear(h_dim, d_model, bias=True)
        nn.init.zeros_(self.fc2_logsig.bias)

    def forward(self, u_prev_sg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.fc1(u_prev_sg))
        u_hat = self.fc2_mu(h)
        log_sigma = self.fc2_logsig(h).clamp(min=-2.0, max=2.0)
        return u_hat, log_sigma


@dataclass
class SurpriseEpisodicState:
    bank_k: torch.Tensor        # [B, H, M, d] fp32
    bank_v: torch.Tensor        # [B, H, M, d] fp32
    bank_w: torch.Tensor        # [B, H, M] fp32
    last_u: torch.Tensor        # [B, 1, D_in] fp32 (detached previous token hidden for cross-chunk probe)
    ctx_trace: torch.Tensor     # [B, D_in] fp32 (causal O(D) running context trace c_t for context-bound keys)
    ema_loc_pers: torch.Tensor  # [B, H] fp32 (causal persistence EMA of heteroscedastic e_loc)
    cusum_S: torch.Tensor       # [B, H] fp32 (causal event-weighted Huber-CUSUM statistic S_t)
    step_count: int = 0


class SurpriseCompactEpisodicLayer(nn.Module):
    """Endogenous Surprise-Driven Bounded Content-Overwrite Episodic Memory Layer (`A-MathUpgrade`).

    Grounded in `docs/23_phase8_math_blackboard.md` §1.2-1.3 & `docs/22_phase8_preregistration.md` §6.2:
      1. Heteroscedastic detached predictive-coding probe `P_theta(sg(u_{t-1})) -> (u_hat, log_sigma)`:
         trained by detached Gaussian NLL (zero trunk gradient); normalizes out predictable-variance
         background jitter via `e_loc = mean(((sg(u_t) - sg(u_hat)) / sg(sigma))^2)`.
      2. Context-bound key projection: causal $O(D)$ running context trace `c_t = rho_c c_{t-1} + (1 - rho_c) u_t`
         fused into keys `k_t = normalize(W_k u_t + W_kc c_{t-1})` to prevent cross-world entity overlap
         self-overwrites in Exam 2 non-reset BWT.
      3. Causal event-weighted Huber-CUSUM (`S_t`):
            `z_t = ||sg(v_t) - sg(y_mem_{t-1})||_2 / sqrt(d_head)`
            `psi_t = c_huber * tanh(z_t / c_huber)`
            `S_t = clamp(S_{t-1} + alpha_{t-1} * (psi_t - kappa_h), 0.0, cusum_max)`
         gating overwrite hazard STRICTLY multiplicatively via `ow_cusum_gate = sigmoid(sharp * (S_t - h_cusum))`
         with ZERO additive raw instantaneous `e_mem` bypass (rejecting 20% aleatoric glitches while firing
         rapidly on 2-3 consecutive silent rule-flip conflicts).
    """

    def __init__(
        self,
        d_in: int,
        n_heads: int,
        *,
        d_out: int | None = None,
        chunk_size: int = 8,
        epi_bank_size: int = 32,
        epi_write_thresh: float = 0.05,
        p_tight: float = 0.35,
        noise_std: float = 0.05,
        m_lo_frac: float = 0.25,
        use_chunk_decay: bool = True,
        n_archive_heads: int = 1,
        apply_o_proj: bool = True,
        probe_hidden_dim: int | None = None,
        c_huber: float = 2.0,
        cusum_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_in if d_out is None else d_out)
        assert self.d_out % n_heads == 0
        self.n_heads = int(n_heads)
        self.head_dim = self.d_out // self.n_heads
        self.chunk_size = int(chunk_size)
        self.epi_bank_size = int(epi_bank_size)
        self.epi_write_thresh = float(epi_write_thresh)
        self.p_tight = float(p_tight)
        self.noise_std = float(noise_std)
        self.m_lo_frac = float(m_lo_frac)
        self.use_chunk_decay = bool(use_chunk_decay)
        self.n_archive_heads = int(n_archive_heads) if self.use_chunk_decay else 0
        if self.n_archive_heads < 0 or self.n_archive_heads >= self.n_heads:
            if self.use_chunk_decay:
                raise ValueError(
                    f"n_archive_heads must satisfy 0 <= n_archive_heads < n_heads ({self.n_heads}), got {n_archive_heads}"
                )
        self.apply_o_proj = bool(apply_o_proj)
        self.c_huber = float(c_huber)
        self.cusum_max = float(cusum_max)
        self._capacity_scale: float = 1.0

        # 1. Strictly detached heteroscedastic predictive-coding probe (zero gradient leakage into trunk!)
        self.local_probe = DetachedLocalPredictor(self.d_in, hidden_dim=probe_hidden_dim)

        # 2. Episodic QKVG + low-rank context-bound key fusion `W_kc c_{t-1}`
        self.qkvg_proj = nn.Linear(self.d_in, 4 * self.d_out, bias=False)
        ctx_rank = max(12, self.d_in // 5)
        self.ctx_decay_logit = nn.Parameter(torch.tensor([3.0]))  # sigmoid(3.0) ~= 0.9526
        self.k_ctx_down = nn.Linear(self.d_in, ctx_rank, bias=False)
        self.k_ctx_norm = nn.RMSNorm(ctx_rank)
        self.k_ctx_up = nn.Linear(ctx_rank, self.d_out, bias=False)

        self.write_proj = nn.Linear(self.d_in, self.n_heads, bias=True)
        nn.init.constant_(self.write_proj.bias, -1.8)

        # Episodic RBF + overwrite + anchored multi-timescale decay hyperparams (matching CompactEpisodicV3Layer)
        self.epi_beta_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 11.0))
        self.epi_ow_logit = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 1.5))
        self.epi_ow_thresh_logit = nn.Parameter(torch.full((1, self.n_heads, 1, 1), 0.72))
        self.epi_ridge_raw = nn.Parameter(torch.full((1, self.n_heads, 1, 1), -1.0))

        arch_mask = torch.zeros((1, self.n_heads, 1, 1), dtype=torch.bool)
        if self.use_chunk_decay:
            if self.n_archive_heads > 0:
                n_dec = self.n_heads - self.n_archive_heads
                dec_logits = torch.linspace(2.2, 4.5, n_dec) if n_dec > 1 else torch.tensor([3.5])
                init_logits = torch.cat([dec_logits, torch.zeros(self.n_archive_heads)], dim=0)
                arch_mask[:, n_dec:, :, :] = True
            else:
                init_logits = torch.linspace(2.5, 6.0, self.n_heads) if self.n_heads > 1 else torch.tensor([4.5])
            self.epi_decay_logit: nn.Parameter | None = nn.Parameter(init_logits.view(1, self.n_heads, 1, 1))
        else:
            self.epi_decay_logit = None
        self.register_buffer("_archive_head_mask", arch_mask, persistent=False)

        # Causal local persistence EMA rates aligned with timescale ordering:
        # fast-decay head (h=0) reacts rapidly; archival head (h=H-1, gamma===1.0) is slowest/most noise-immune!
        pers_init = torch.linspace(1.5, -1.0, self.n_heads) if self.n_heads > 1 else torch.tensor([0.25])
        self.pers_loc_logit = nn.Parameter(pers_init.clone().view(1, self.n_heads))

        # 3. Causal Event-Weighted Huber-CUSUM Parameters (aligned with archival head ordering!):
        # kappa_h in (0.2, 1.5), init [0.65 .. 0.80]; h_cusum in (0.5, 4.0), init [1.90 .. 2.15]; sharp ~= 3.0.
        # Guarantees: single z=10 spike -> ow_cusum_gate < 0.17 (<< 0.35), 3x z=3 conflicts -> > 0.93 (>> 0.70)!
        kappa_targets = torch.linspace(0.65, 0.80, self.n_heads) if self.n_heads > 1 else torch.tensor([0.72])
        h_targets = torch.linspace(1.90, 2.15, self.n_heads) if self.n_heads > 1 else torch.tensor([2.00])
        kappa_logits = torch.tensor([_inv_sigmoid((float(v) - 0.2) / 1.3) for v in kappa_targets])
        h_logits = torch.tensor([_inv_sigmoid((float(v) - 0.5) / 3.5) for v in h_targets])
        self.cusum_kappa_logit = nn.Parameter(kappa_logits.view(1, self.n_heads))
        self.cusum_h_logit = nn.Parameter(h_logits.view(1, self.n_heads))
        self.cusum_sharp_raw = nn.Parameter(torch.full((1, self.n_heads), 1.85))  # softplus(1.85)+1 ~= 3.0

        # Surprise-Prior write bias weights (zero raw instantaneous e_mem bypass — uses heteroscedastic e_loc + CUSUM S_t!)
        self.alpha_loc = nn.Parameter(torch.full((1, self.n_heads, 1), 1.2))
        self.alpha_pers = nn.Parameter(torch.full((1, self.n_heads, 1), 0.6))
        self.alpha_cusum = nn.Parameter(torch.full((1, self.n_heads, 1), 1.0))

        self.o_proj: nn.Linear | None = nn.Linear(self.d_out, self.d_out, bias=False) if self.apply_o_proj else None

        # Non-persistent diagnostics & latest detached probe loss
        self._last_probe_loss: torch.Tensor | None = None
        self._last_e_loc: torch.Tensor | None = None
        self._last_cusum_S: torch.Tensor | None = None
        self._last_ctx_trace: torch.Tensor | None = None
        self._last_keys: torch.Tensor | None = None

    def set_capacity_scale(self, scale: float) -> None:
        self._capacity_scale = max(0.0, min(1.0, float(scale)))

    def effective_chunk_decay(self) -> torch.Tensor | None:
        if self.epi_decay_logit is None:
            return None
        g = torch.sigmoid(self.epi_decay_logit)
        if self.n_archive_heads > 0:
            g = torch.where(self._archive_head_mask, torch.ones_like(g), g)
        return g

    def cusum_hyperparams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(kappa_h [1, H], h_cusum [1, H], cusum_sharp [1, H])`."""
        kappa = 0.2 + 1.3 * torch.sigmoid(self.cusum_kappa_logit.float())
        h_thr = 0.5 + 3.5 * torch.sigmoid(self.cusum_h_logit.float())
        sharp = F.softplus(self.cusum_sharp_raw.float()) + 1.0
        return kappa, h_thr, sharp

    def step_huber_cusum(
        self,
        z_t: torch.Tensor,      # [B, H, L] fp32 innovation ||sg(v_t) - sg(y_mem)||_2 / sqrt(d_head)
        alpha_t: torch.Tensor,  # [B, H, L] fp32 readout confidence in [0, 1]
        S_prev: torch.Tensor,   # [B, H] fp32 prior CUSUM state
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal event-weighted Huber-CUSUM scan returning `(S_seq [B,H,L], S_last [B,H], ow_cusum_gate [B,H,L])`."""
        kappa, h_thr, sharp = self.cusum_hyperparams()
        c = float(self.c_huber)
        psi = c * torch.tanh(z_t.float() / c)
        delta = alpha_t.float() * (psi - kappa.unsqueeze(-1))
        cur = S_prev.float()
        s_outs: list[torch.Tensor] = []
        L = z_t.shape[-1]
        for t in range(L):
            cur = (cur + delta[:, :, t]).clamp(min=0.0, max=self.cusum_max)
            s_outs.append(cur)
        S_seq = torch.stack(s_outs, dim=-1)
        ow_cusum_gate = torch.sigmoid(sharp.unsqueeze(-1) * (S_seq - h_thr.unsqueeze(-1)))
        return S_seq, cur, ow_cusum_gate

    def _epi_hyperparams(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        beta = F.softplus(self.epi_beta_raw) + 1.0
        eta_ow = torch.sigmoid(self.epi_ow_logit)
        tau_ow = 0.35 + 0.55 * torch.sigmoid(self.epi_ow_thresh_logit)
        ridge = F.softplus(self.epi_ridge_raw) + 0.01
        chunk_decay = self.effective_chunk_decay()
        return beta, eta_ow, tau_ow, ridge, chunk_decay

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> SurpriseEpisodicState:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return SurpriseEpisodicState(
            bank_k=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_v=torch.zeros(batch_size, H, M_epi, d, dtype=torch.float32, device=device),
            bank_w=torch.zeros(batch_size, H, M_epi, dtype=torch.float32, device=device),
            last_u=torch.zeros(batch_size, 1, self.d_in, dtype=torch.float32, device=device),
            ctx_trace=torch.zeros(batch_size, self.d_in, dtype=torch.float32, device=device),
            ema_loc_pers=torch.zeros(batch_size, H, dtype=torch.float32, device=device),
            cusum_S=torch.zeros(batch_size, H, dtype=torch.float32, device=device),
            step_count=0,
        )

    def state_floats(self, batch_size: int = 1) -> int:
        H, d, M_epi = self.n_heads, self.head_dim, self.epi_bank_size
        return int(batch_size) * (H * M_epi * (2 * d + 1) + 2 * self.d_in + 2 * H)

    def aux_probe_loss(self) -> torch.Tensor:
        if self._last_probe_loss is None:
            return next(self.parameters()).new_zeros(())
        return self._last_probe_loss

    def get_last_surprise_signals(self) -> dict[str, torch.Tensor | None]:
        return {
            "e_loc": self._last_e_loc,
            "cusum_S": self._last_cusum_S,
            "ctx_trace": self._last_ctx_trace,
            "keys": self._last_keys,
        }

    def _compute_local_surprise(
        self, u: torch.Tensor, prev_u: torch.Tensor, *, is_stream_start: bool, record_loss: bool
    ) -> torch.Tensor:
        """Run strictly detached heteroscedastic probe `P_theta(sg(u_{t-1})) -> (u_hat, log_sigma)`."""
        u_curr_sg = u.detach()
        prev_0 = torch.zeros_like(u_curr_sg[:, :1, :]) if is_stream_start else prev_u.detach().to(u_curr_sg.dtype)
        u_prev_sg = torch.cat([prev_0, u_curr_sg[:, :-1, :]], dim=1)
        u_hat, log_sigma = self.local_probe(u_prev_sg)

        if record_loss:
            # Constant +2.0 offset keeps NLL strictly >= 0 with exact identical gradients (since log_sigma >= -2.0)
            if is_stream_start:
                if u.shape[1] > 1:
                    err2 = (u_curr_sg[:, 1:, :].float() - u_hat[:, 1:, :].float()).pow(2)
                    ls = log_sigma[:, 1:, :].float()
                    self._last_probe_loss = (0.5 * (err2 * torch.exp(-2.0 * ls) + 2.0 * ls) + 2.0).mean()
                else:
                    self._last_probe_loss = (u_hat * 0.0 + log_sigma * 0.0).sum()
            else:
                err2 = (u_curr_sg.float() - u_hat.float()).pow(2)
                ls = log_sigma.float()
                self._last_probe_loss = (0.5 * (err2 * torch.exp(-2.0 * ls) + 2.0 * ls) + 2.0).mean()

        # Normalize local prediction error by learned heteroscedastic scale sg(sigma) -> zero trunk/probe cross-leak!
        sigma_det = torch.exp(log_sigma.detach().float())
        z_loc = (u_curr_sg.float() - u_hat.detach().float()) / sigma_det
        e_loc = (z_loc * z_loc).mean(dim=-1)
        if is_stream_start:
            e_loc = e_loc.clone()
            e_loc[:, 0] = 0.0
        return e_loc  # [B, L]

    def _project_with_ctx(
        self, u: torch.Tensor, c_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = u.shape
        H, d = self.n_heads, self.head_dim
        q, k_u, v, g = self.qkvg_proj(u).chunk(4, dim=-1)
        k_ctx = self.k_ctx_up(self.k_ctx_norm(self.k_ctx_down(c_prev.to(u.dtype))))
        k = k_u + k_ctx
        q_f = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, T, H, d).transpose(1, 2).float()
        g_sig = torch.sigmoid(g)
        w_base = self.write_proj(u).transpose(1, 2).float()
        return q_f, k_f, v_f, g_sig, w_base

    def _step_chunk(
        self,
        q_c: torch.Tensor,         # [B, H, C_act, d] fp32
        k_c: torch.Tensor,         # [B, H, C_act, d] fp32
        v_c: torch.Tensor,         # [B, H, C_act, d] fp32
        w_base_c: torch.Tensor,    # [B, H, C_act] fp32 (logits)
        e_loc_c: torch.Tensor,     # [B, C_act] fp32 (detached heteroscedastic surprise)
        u_last_c: torch.Tensor,    # [B, 1, D_in] fp32 (detached)
        c_last_c: torch.Tensor,    # [B, D_in] fp32
        state: SurpriseEpisodicState,
        *,
        m_eff_bh: torch.Tensor | None = None,
        noise_c: torch.Tensor | None = None,
        update_bank: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, SurpriseEpisodicState]:
        B, H, C_act, d = q_c.shape
        M_epi = state.bank_w.shape[2]
        epi_beta, eta_ow, tau_ow, epi_ridge, chunk_decay = self._epi_hyperparams()

        # 1. Causal heteroscedastic local surprise persistence EMA
        e_loc_h = e_loc_c.unsqueeze(1).expand(B, H, C_act)
        lam_loc = torch.sigmoid(self.pers_loc_logit.float())
        s_pers, new_ema_loc = _causal_ema_scan(e_loc_h, lam_loc, state.ema_loc_pers)

        # 2. Strictly causal bank readout + confidence-gated innovation z_t = ||sg(v_t) - sg(y_mem)||_2 / sqrt(d)
        if state.step_count == 0:
            y_epi = torch.zeros((B, H, C_act, d), dtype=torch.float32, device=q_c.device)
            w_sum = torch.zeros((B, H, C_act, 1), dtype=torch.float32, device=q_c.device)
            z_innov = torch.zeros((B, H, C_act), dtype=torch.float32, device=q_c.device)
            alpha_kb = torch.zeros((B, H, C_act), dtype=torch.float32, device=q_c.device)
        else:
            sim_q = torch.matmul(q_c, state.bank_k.transpose(-1, -2))
            kern_q = torch.exp((epi_beta * (sim_q - 1.0)).clamp(min=-30.0, max=0.0))
            att_q = kern_q * state.bank_w[:, :, None, :]
            w_sum = att_q.sum(dim=-1, keepdim=True)
            y_epi = torch.matmul(att_q, state.bank_v) / (w_sum + 1e-6)

            with torch.no_grad():
                sim_kb = torch.matmul(k_c.detach(), state.bank_k.detach().transpose(-1, -2))
                kern_kb = torch.exp((epi_beta.detach() * (sim_kb - 1.0)).clamp(min=-30.0, max=0.0))
                att_kb = kern_kb * state.bank_w.detach()[:, :, None, :]
                m_sum = att_kb.sum(dim=-1, keepdim=True)
                alpha_kb = (m_sum / (epi_ridge.detach() + m_sum)).squeeze(-1)  # [B, H, C_act] in [0, 1]
                y_mem_prev = torch.matmul(att_kb, state.bank_v.detach()) / (m_sum + 1e-6)
                diff_v = v_c.detach() - y_mem_prev
                # Scale-invariant standardized innovation (alive from Step 0 regardless of ||W_v||!):
                # confirmation -> 0.0, 10% jitter -> 0.20 < kappa_h, orthogonal conflict -> 2.83!
                rms_scale = torch.sqrt(
                    0.5 * (v_c.detach().pow(2).mean(dim=-1) + y_mem_prev.pow(2).mean(dim=-1)) + 1e-6
                )
                z_innov = 2.0 * torch.sqrt(diff_v.pow(2).mean(dim=-1) + 1e-8) / (rms_scale + 1e-4)

        # 3. Causal Event-Weighted Huber-CUSUM (zero passive dilution on alpha~=0, zero instantaneous bypass!)
        S_seq, new_cusum_S, ow_cusum_gate = self.step_huber_cusum(z_innov, alpha_kb, state.cusum_S)

        if not update_bank:
            new_st = SurpriseEpisodicState(
                bank_k=state.bank_k,
                bank_v=state.bank_v,
                bank_w=state.bank_w,
                last_u=u_last_c,
                ctx_trace=c_last_c,
                ema_loc_pers=new_ema_loc,
                cusum_S=new_cusum_S,
                step_count=state.step_count + C_act,
            )
            return y_epi, w_sum, S_seq, new_st

        # 4. Surprise-Prior write gate (heteroscedastic local surprise + CUSUM state S_t; no raw e_mem leak)
        w_logit = (
            w_base_c
            + self.alpha_loc.float() * torch.tanh(e_loc_h)
            + self.alpha_pers.float() * torch.tanh(s_pers)
            + self.alpha_cusum.float() * torch.tanh(S_seq)
        )
        w_raw = torch.sigmoid(w_logit)
        w_c = torch.where(w_raw > self.epi_write_thresh, w_raw, torch.zeros_like(w_raw)) if self.epi_write_thresh > 0.0 else w_raw

        # 5. Strictly Multiplicative Huber-CUSUM Overwrite Hazard + Anchored Multi-Timescale Chunk Decay
        if state.step_count == 0:
            w_dec = state.bank_w
        else:
            ow_scale = 3.0 / (1.0 - tau_ow).clamp_min(0.05)
            s_ow = F.relu((torch.matmul(k_c, state.bank_k.transpose(-1, -2)) - tau_ow) * ow_scale)
            haz_sum = (eta_ow * (w_c * ow_cusum_gate)[:, :, :, None] * s_ow).sum(dim=2)
            haz_sum = torch.where(state.bank_w > 0.0, haz_sum, torch.zeros_like(haz_sum))
            w_dec = state.bank_w * torch.exp(-haz_sum.clamp(max=20.0))
            if chunk_decay is not None:
                gamma_step = chunk_decay.reshape(1, H, 1) ** (float(C_act) / float(self.chunk_size))
                w_dec = w_dec * gamma_step

        # 6. Exact Top-M compact bank merge (differentiable w/ detached ranking indices)
        cand_w = torch.cat([w_dec, w_c], dim=-1)       # [B, H, M + C_act]
        cand_k = torch.cat([state.bank_k, k_c], dim=2) # [B, H, M + C_act, d]
        cand_v = torch.cat([state.bank_v, v_c], dim=2)
        with torch.no_grad():
            if noise_c is not None:
                score = torch.where(
                    cand_w > 0.0,
                    (cand_w + noise_c).clamp_min(1e-12),
                    torch.full_like(cand_w, -1.0),
                )
            else:
                score = torch.where(cand_w > 0.0, cand_w, torch.full_like(cand_w, -1.0))
            _, top_src = torch.topk(score, k=M_epi, dim=-1, largest=True, sorted=True)

        top_src_d = top_src.unsqueeze(-1).expand(-1, -1, -1, d)
        next_w = torch.gather(cand_w, -1, top_src)
        keep = next_w.detach() > 0.0
        if m_eff_bh is not None:
            rank_m = torch.arange(M_epi, device=q_c.device).view(1, 1, M_epi)
            keep = keep & (rank_m < m_eff_bh[:, :, None])
        keep_d = keep.unsqueeze(-1)
        new_bank_w = torch.where(keep, next_w, torch.zeros_like(next_w))
        new_bank_k = torch.where(keep_d, torch.gather(cand_k, 2, top_src_d), torch.zeros_like(state.bank_k))
        new_bank_v = torch.where(keep_d, torch.gather(cand_v, 2, top_src_d), torch.zeros_like(state.bank_v))

        new_st = SurpriseEpisodicState(
            bank_k=new_bank_k,
            bank_v=new_bank_v,
            bank_w=new_bank_w,
            last_u=u_last_c,
            ctx_trace=c_last_c,
            ema_loc_pers=new_ema_loc,
            cusum_S=new_cusum_S,
            step_count=state.step_count + C_act,
        )
        return y_epi, w_sum, S_seq, new_st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        H = self.n_heads
        C = self.chunk_size
        M = self.epi_bank_size
        N_c = math.ceil(T / C)

        # 1. Strictly detached heteroscedastic local predictive-coding surprise over full sequence
        zero_prev = torch.zeros((B, 1, self.d_in), dtype=u.dtype, device=u.device)
        e_loc_all = self._compute_local_surprise(u, zero_prev, is_stream_start=True, record_loss=True)

        # 2. Causal O(D) running context trace c_t = rho_c c_{t-1} + (1 - rho_c) u_t
        state = self.init_state(B, u.device, u.dtype)
        rho_c = torch.sigmoid(self.ctx_decay_logit.float()).squeeze(0)
        c_prev_all, c_curr_all, _ = _causal_vec_ema_scan(u, rho_c, state.ctx_trace)
        q_f, k_f, v_f, g_sig, w_base = self._project_with_ctx(u, c_prev_all)
        epi_ridge = F.softplus(self.epi_ridge_raw) + 0.01

        # Training-only tight-capacity & ranking jitter (matching CompactEpisodicV3Layer parity!)
        m_eff_bh: torch.Tensor | None = None
        eff_noise = 0.0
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

        ys: list[torch.Tensor] = []
        ws: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []

        for ci in range(N_c):
            t0 = ci * C
            t1 = min(T, t0 + C)
            c_act = t1 - t0
            is_last = ci == (N_c - 1)
            noise_c = (
                eff_noise * torch.rand(B, H, M + c_act, dtype=torch.float32, device=u.device)
                if (eff_noise > 0.0 and not is_last)
                else None
            )
            y_c, w_sum_c, S_c, state = self._step_chunk(
                q_f[:, :, t0:t1, :],
                k_f[:, :, t0:t1, :],
                v_f[:, :, t0:t1, :],
                w_base[:, :, t0:t1],
                e_loc_all[:, t0:t1],
                u[:, t1 - 1 : t1, :].detach().float(),
                c_curr_all[:, t1 - 1, :].detach(),
                state,
                m_eff_bh=m_eff_bh if not is_last else None,
                noise_c=noise_c,
                update_bank=not is_last,
            )
            ys.append(y_c)
            ws.append(w_sum_c)
            s_list.append(S_c)

        self._last_e_loc = e_loc_all.detach()
        self._last_cusum_S = torch.cat(s_list, dim=-1).detach()
        self._last_ctx_trace = c_curr_all.detach()
        self._last_keys = k_f.detach()

        y_epi = torch.cat(ys, dim=2)
        w_sum = torch.cat(ws, dim=2)
        alpha = w_sum / (epi_ridge + w_sum)
        y = (alpha * y_epi).to(u.dtype).transpose(1, 2).reshape(B, T, self.d_out)
        gated = y * g_sig
        return self.o_proj(gated) if self.o_proj is not None else gated

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: SurpriseEpisodicState
    ) -> tuple[torch.Tensor, SurpriseEpisodicState]:
        B, C_act, _ = u_chunk.shape
        e_loc_c = self._compute_local_surprise(
            u_chunk, state.last_u, is_stream_start=(state.step_count == 0), record_loss=False
        )
        rho_c = torch.sigmoid(self.ctx_decay_logit.float()).squeeze(0)
        c_prev_c, c_curr_c, c_last_c = _causal_vec_ema_scan(u_chunk, rho_c, state.ctx_trace)
        q_f, k_f, v_f, g_sig, w_base = self._project_with_ctx(u_chunk, c_prev_c)
        y_epi, w_sum, S_c, new_st = self._step_chunk(
            q_f,
            k_f,
            v_f,
            w_base,
            e_loc_c,
            u_chunk[:, -1:, :].detach().float(),
            c_last_c.detach(),
            state,
            m_eff_bh=None,
            noise_c=None,
            update_bank=True,
        )
        self._last_e_loc = e_loc_c.detach()
        self._last_cusum_S = S_c.detach()
        self._last_ctx_trace = c_curr_c.detach()
        self._last_keys = k_f.detach()
        epi_ridge = F.softplus(self.epi_ridge_raw) + 0.01
        alpha = w_sum / (epi_ridge + w_sum)
        y = (alpha * y_epi).to(u_chunk.dtype).transpose(1, 2).reshape(B, C_act, self.d_out)
        gated = y * g_sig
        out = self.o_proj(gated) if self.o_proj is not None else gated
        return out, new_st


# ---------------------------------------------------------------------------
# Arm 6: SurpriseFastSlowHybridLayer (50% Dense GDN + 50% Archival Surprise Epi)
# ---------------------------------------------------------------------------

@dataclass
class SurpriseFastSlowState:
    fast_state: dict[str, Any]
    slow_state: SurpriseEpisodicState


class SurpriseFastSlowHybridLayer(nn.Module):
    """50% Dense `ExactGatedDeltaNet` Fast Heads + 50% `SurpriseCompactEpisodic` Archival (`gamma===1.0`) Slow Heads.

    Combines:
      - Fast System (`n_heads // 2` heads): Exact per-token WY Gated DeltaNet with `CausalShortConv1d(k=4)`
        for smooth online linear/algebraic rule induction & fast updates.
      - Slow System (`n_heads - n_heads // 2` heads): `SurpriseCompactEpisodicLayer` with pinned archival
        retention (`gamma === 1.0`, zero passive temporal decay!) for infinite-horizon multi-world recall
        and high-surprise exception memory.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        chunk_size: int = 8,
        epi_bank_size: int = 64,
        epi_write_thresh: float = 0.05,
        short_conv_k: int = 4,
        p_tight: float = 0.35,
        noise_std: float = 0.05,
        m_lo_frac: float = 0.25,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and n_heads >= 2
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_fast_heads = self.n_heads // 2
        self.n_slow_heads = self.n_heads - self.n_fast_heads
        self.d_fast = self.n_fast_heads * self.head_dim
        self.d_slow = self.n_slow_heads * self.head_dim
        self.chunk_size = int(chunk_size)
        self.short_conv_k = int(short_conv_k)

        # ---- Fast Branch: Exact Per-Token WY Gated DeltaNet (`n_fast_heads`) ----
        self.q_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.k_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.v_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        self.g_fast_proj = nn.Linear(d_model, self.d_fast, bias=False)
        if self.short_conv_k > 1:
            self.q_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
            self.k_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
            self.v_conv: CausalShortConv1d | None = CausalShortConv1d(self.d_fast, self.short_conv_k)
        else:
            self.q_conv = self.k_conv = self.v_conv = None
        self.decay_fast_proj = nn.Linear(d_model, self.n_fast_heads, bias=True)
        nn.init.constant_(self.decay_fast_proj.bias, 3.0)
        self.beta_fast_proj = nn.Linear(d_model, self.n_fast_heads, bias=True)
        nn.init.constant_(self.beta_fast_proj.bias, -0.5)
        self.o_norm_fast = nn.RMSNorm(self.head_dim)

        # ---- Slow Branch: Archival (`gamma === 1.0`) Surprise Compact Episodic (`n_slow_heads`) ----
        self.slow_epi = SurpriseCompactEpisodicLayer(
            d_in=d_model,
            d_out=self.d_slow,
            n_heads=self.n_slow_heads,
            chunk_size=chunk_size,
            epi_bank_size=epi_bank_size,
            epi_write_thresh=epi_write_thresh,
            p_tight=p_tight,
            noise_std=noise_std,
            m_lo_frac=m_lo_frac,
            use_chunk_decay=False,  # Strict gamma === 1.0 archival heads!
            n_archive_heads=0,
            apply_o_proj=False,
        )

        # Unified output projection fusing fast + slow head streams
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    @property
    def epi_bank_size(self) -> int:
        return self.slow_epi.epi_bank_size

    @epi_bank_size.setter
    def epi_bank_size(self, value: int) -> None:
        self.slow_epi.epi_bank_size = int(value)

    def set_capacity_scale(self, scale: float) -> None:
        self.slow_epi.set_capacity_scale(scale)

    def aux_probe_loss(self) -> torch.Tensor:
        return self.slow_epi.aux_probe_loss()

    def get_last_surprise_signals(self) -> dict[str, torch.Tensor | None]:
        return self.slow_epi.get_last_surprise_signals()

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> SurpriseFastSlowState:
        fast_st: dict[str, Any] = {
            "M": torch.zeros(batch_size, self.n_fast_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device),
        }
        if self.q_conv is not None:
            fast_st["qc"] = self.q_conv.init_state(batch_size, device, dtype)
            fast_st["kc"] = self.k_conv.init_state(batch_size, device, dtype)
            fast_st["vc"] = self.v_conv.init_state(batch_size, device, dtype)
        slow_st = self.slow_epi.init_state(batch_size, device, dtype)
        return SurpriseFastSlowState(fast_state=fast_st, slow_state=slow_st)

    def state_floats(self, batch_size: int = 1) -> int:
        B = int(batch_size)
        fast_m = B * self.n_fast_heads * self.head_dim * self.head_dim
        fast_conv = B * 3 * self.d_fast * (self.short_conv_k - 1) if self.q_conv is not None else 0
        slow_floats = self.slow_epi.state_floats(B)
        return fast_m + fast_conv + slow_floats

    def _forward_fast(self, u: torch.Tensor) -> torch.Tensor:
        B, T_orig, _ = u.shape
        Hf, d = self.n_fast_heads, self.head_dim
        C = self.chunk_size

        q = self.q_fast_proj(u)
        k = self.k_fast_proj(u)
        v = self.v_fast_proj(u)
        if self.q_conv is not None:
            q = self.q_conv(q)
            k = self.k_conv(k)
            v = self.v_conv(v)
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_fast_proj(u))

        log_a = F.logsigmoid(self.decay_fast_proj(u).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_fast_proj(u).transpose(1, 2).float())

        pad = (C - (T_orig % C)) % C
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_a = F.pad(log_a, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)
        T = q.shape[1]
        N_c = T // C

        q_c = F.normalize(q.view(B, T, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, Hf, N_c, C, d)
        k_c = F.normalize(k.view(B, T, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5).view(B, Hf, N_c, C, d)
        v_c = v.view(B, T, Hf, d).transpose(1, 2).float().view(B, Hf, N_c, C, d)

        M = torch.zeros(B, Hf, d, d, dtype=torch.float32, device=u.device)
        y_all, _ = GatedDeltaNetFastLayer._wy_chunkwise(
            q_c, k_c, v_c, log_a.view(B, Hf, N_c, C), beta.view(B, Hf, N_c, C), M
        )
        y = y_all[:, :, :T_orig, :].to(u.dtype)
        y_out = self.o_norm_fast(y).transpose(1, 2).contiguous().view(B, T_orig, self.d_fast)
        return y_out * g

    @torch.no_grad()
    def _forward_fast_streaming(
        self, u_chunk: torch.Tensor, fast_state: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, C_act, _ = u_chunk.shape
        Hf, d = self.n_fast_heads, self.head_dim

        q = self.q_fast_proj(u_chunk)
        k = self.k_fast_proj(u_chunk)
        v = self.v_fast_proj(u_chunk)
        new_st = dict(fast_state)
        if self.q_conv is not None:
            q, new_st["qc"] = self.q_conv.forward_streaming_chunk(q, fast_state["qc"])
            k, new_st["kc"] = self.k_conv.forward_streaming_chunk(k, fast_state["kc"])
            v, new_st["vc"] = self.v_conv.forward_streaming_chunk(v, fast_state["vc"])
        else:
            q, k, v = F.silu(q), F.silu(k), F.silu(v)
        g = F.silu(self.g_fast_proj(u_chunk))

        q_f = F.normalize(q.view(B, C_act, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k_f = F.normalize(k.view(B, C_act, Hf, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v_f = v.view(B, C_act, Hf, d).transpose(1, 2).float()
        log_a = F.logsigmoid(self.decay_fast_proj(u_chunk).transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(self.beta_fast_proj(u_chunk).transpose(1, 2).float())

        y, new_M = GatedDeltaNetFastLayer._wy_chunkwise(
            q_f.unsqueeze(2), k_f.unsqueeze(2), v_f.unsqueeze(2),
            log_a.unsqueeze(2), beta.unsqueeze(2), fast_state["M"],
        )
        new_st["M"] = new_M
        y_out = self.o_norm_fast(y.to(u_chunk.dtype)).transpose(1, 2).contiguous().view(B, C_act, self.d_fast)
        return y_out * g, new_st

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        y_fast = self._forward_fast(u)
        y_slow = self.slow_epi(u)
        return self.o_proj(torch.cat([y_fast, y_slow], dim=-1))

    @torch.no_grad()
    def forward_streaming_chunk(
        self, u_chunk: torch.Tensor, state: SurpriseFastSlowState
    ) -> tuple[torch.Tensor, SurpriseFastSlowState]:
        y_fast, new_fast = self._forward_fast_streaming(u_chunk, state.fast_state)
        y_slow, new_slow = self.slow_epi.forward_streaming_chunk(u_chunk, state.slow_state)
        out = self.o_proj(torch.cat([y_fast, y_slow], dim=-1))
        return out, SurpriseFastSlowState(fast_state=new_fast, slow_state=new_slow)


# ---------------------------------------------------------------------------
# Unified Track A Block & Causal Sequence LM
# ---------------------------------------------------------------------------

class TrackABlock(nn.Module):
    def __init__(self, mixer_type: str, cfg: TrackAModelConfig, *, d_ff: int) -> None:
        super().__init__()
        self.mixer_type = mixer_type
        self.cfg = cfg
        self.norm1 = nn.RMSNorm(cfg.d_model)
        eff_m = cfg.effective_epi_bank_size
        n_arch = max(1, cfg.n_heads // 4) if cfg.n_heads > 1 else 0

        if mixer_type == "full_rope":
            self.mixer: nn.Module = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=None, rope_theta=cfg.rope_theta, use_rope=True
            )
        elif mixer_type == "swa":
            self.mixer = GatedCausalAttention(
                cfg.d_model, cfg.n_heads, window_size=cfg.window_size, rope_theta=cfg.rope_theta, use_rope=True
            )
        elif mixer_type == "gdn_exact":
            self.mixer = ExactGatedDeltaNetLayer(
                cfg.d_model, cfg.n_heads, chunk_size=cfg.chunk_size, short_conv_k=cfg.short_conv_k
            )
        elif mixer_type == "ttt_linear":
            self.mixer = TTTLinearLayer(cfg.d_model, cfg.n_heads, chunk_size=cfg.chunk_size)
        elif mixer_type == "static_epi":
            self.mixer = CompactEpisodicV3Layer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=eff_m,
                epi_write_thresh=cfg.epi_write_thresh,
                p_tight=cfg.p_tight,
                noise_std=cfg.noise_std,
                m_lo_frac=cfg.m_lo_frac,
                use_chunk_decay=True,
                n_archive_heads=n_arch,
            )
        elif mixer_type == "surprise_epi":
            self.mixer = SurpriseCompactEpisodicLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=eff_m,
                epi_write_thresh=cfg.epi_write_thresh,
                p_tight=cfg.p_tight,
                noise_std=cfg.noise_std,
                m_lo_frac=cfg.m_lo_frac,
                use_chunk_decay=True,
                n_archive_heads=n_arch,
                apply_o_proj=True,
            )
        elif mixer_type == "surprise_fast_slow":
            self.mixer = SurpriseFastSlowHybridLayer(
                cfg.d_model,
                cfg.n_heads,
                chunk_size=cfg.chunk_size,
                epi_bank_size=eff_m,
                epi_write_thresh=cfg.epi_write_thresh,
                short_conv_k=cfg.short_conv_k,
                p_tight=cfg.p_tight,
                noise_std=cfg.noise_std,
                m_lo_frac=cfg.m_lo_frac,
            )
        else:
            raise ValueError(f"Unknown mixer_type {mixer_type!r}")

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, d_ff)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        max_seq_len: int | None = None,
    ) -> Any:
        if self.mixer_type == "full_rope":
            assert max_seq_len is not None and max_seq_len > 0
            return StaticKVCache.allocate(
                batch_size, self.cfg.n_heads, int(max_seq_len), self.cfg.head_dim, device=device, dtype=dtype
            )
        if self.mixer_type == "swa":
            return None
        return self.mixer.init_state(batch_size, device, dtype)

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 192) -> int:
        B = int(batch_size)
        H, d = self.cfg.n_heads, self.cfg.head_dim
        if self.mixer_type == "full_rope":
            return 2 * B * H * int(seq_len) * d
        if self.mixer_type == "swa":
            keep = min(int(seq_len), max(0, self.cfg.window_size - 1))
            return 2 * B * H * keep * d
        if self.mixer_type == "gdn_exact":
            m_floats = B * H * d * d
            conv_floats = B * 3 * self.cfg.d_model * (self.cfg.short_conv_k - 1) if self.cfg.short_conv_k > 1 else 0
            return m_floats + conv_floats
        if self.mixer_type == "static_epi":
            M_epi = int(self.mixer.epi_bank_size)
            # Matches CompactEpisodicV3Layer.init_state() exact TriMemoryState tensors (M: [B,H,1,1] + bank_k/v/w)
            return B * H * (1 + M_epi * (2 * d + 1))
        return self.mixer.state_floats(B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm1(x)
        if self.mixer_type in ("full_rope", "swa"):
            m_out, _ = self.mixer(u)
        else:
            m_out = self.mixer(u)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x

    @torch.no_grad()
    def forward_streaming_chunk(self, x_chunk: torch.Tensor, state: Any) -> tuple[torch.Tensor, Any]:
        u = self.norm1(x_chunk)
        if self.mixer_type in ("full_rope", "swa"):
            m_out, new_state = self.mixer(u, kv_cache=state, use_cache=True)
        else:
            m_out, new_state = self.mixer.forward_streaming_chunk(u, state)
        x = x_chunk + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state


def _track_a_layer_schedule(arch: str, n_layers: int) -> list[str]:
    if arch == "transformer_rope":
        return ["full_rope"] * n_layers
    if arch == "gdn_hybrid":
        return ["swa" if (i % 2 == 0) else "gdn_exact" for i in range(n_layers)]
    if arch == "ttt_linear_hybrid":
        return ["swa" if (i % 2 == 0) else "ttt_linear" for i in range(n_layers)]
    if arch == "static_dual_memory":
        return ["swa" if (i % 2 == 0) else "static_epi" for i in range(n_layers)]
    if arch == "surprise_dual_memory":
        return ["swa" if (i % 2 == 0) else "surprise_epi" for i in range(n_layers)]
    if arch == "surprise_fast_slow_hybrid":
        return ["swa" if (i % 2 == 0) else "surprise_fast_slow" for i in range(n_layers)]
    raise ValueError(f"Unknown Track A arch {arch!r}; choose from {TRACK_A_ARCHS}")


class TrackASequenceLM(nn.Module):
    """Unified 1-Mixer-Per-Block Causal Sequence LM for Phase 8 Track A Stage A1."""

    def __init__(self, arch: str, cfg: TrackAModelConfig) -> None:
        super().__init__()
        self.arch = arch
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        d_ff = int(round(cfg.d_model * cfg.ffn_mult / 16.0)) * 16
        schedule = _track_a_layer_schedule(arch, cfg.n_layers)
        self.blocks = nn.ModuleList([TrackABlock(mt, cfg, d_ff=d_ff) for mt in schedule])
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Uniform GPT-2 / LLaMA init across ALL 6 architectures: N(0, 0.02) + 1/sqrt(2L) residual scaling!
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
            if o_proj is not None:
                nn.init.normal_(o_proj.weight, mean=0.0, std=0.02 * res_scale)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def num_parameters(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight), id(self.lm_head.weight)}
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_floats_breakdown(self, batch_size: int = 1, *, seq_len: int = 128) -> dict[str, int]:
        attn_kv = 0
        mem_layers = 0
        for blk in self.blocks:
            sf = blk.state_floats(batch_size=batch_size, seq_len=seq_len)
            if blk.mixer_type in ("full_rope", "swa"):
                attn_kv += sf
            else:
                mem_layers += sf
        return {
            "total": attn_kv + mem_layers,
            "memory_layers": mem_layers,
            "attn_kv_cache": attn_kv,
        }

    def state_floats(self, batch_size: int = 1, *, seq_len: int = 128) -> int:
        return self.state_floats_breakdown(batch_size=batch_size, seq_len=seq_len)["total"]

    def set_capacity_scale(self, scale: float) -> None:
        for blk in self.blocks:
            if hasattr(blk.mixer, "set_capacity_scale"):
                blk.mixer.set_capacity_scale(scale)

    def aux_probe_loss(self) -> torch.Tensor:
        """Return strictly detached internal predictive-coding probe loss (0.0 for baselines without a probe)."""
        losses: list[torch.Tensor] = []
        for blk in self.blocks:
            if hasattr(blk.mixer, "aux_probe_loss"):
                losses.append(blk.mixer.aux_probe_loss())
        if not losses:
            return self.tok_emb.weight.new_zeros(())
        return sum(losses) / float(len(losses))

    def get_last_surprise_signals(self) -> dict[int, dict[str, torch.Tensor | None]]:
        """Return latest causal surprise diagnostics (`e_loc`, `cusum_S`, `ctx_trace`, `keys`) per Surprise layer."""
        out: dict[int, dict[str, torch.Tensor | None]] = {}
        for li, blk in enumerate(self.blocks):
            if hasattr(blk.mixer, "get_last_surprise_signals"):
                out[li] = blk.mixer.get_last_surprise_signals()
        return out

    def probe_parameter_names(self) -> set[str]:
        """Return exact parameter names belonging to detached predictive-coding probes."""
        return {name for name, _ in self.named_parameters() if "local_probe." in name}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))

    def init_streaming_state(
        self,
        batch_size: int,
        *,
        max_seq_len: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> list[Any]:
        dev = self.tok_emb.weight.device if device is None else device
        dt = self.tok_emb.weight.dtype if dtype is None else dtype
        return [blk.init_state(batch_size, dev, dt, max_seq_len=max_seq_len) for blk in self.blocks]

    @staticmethod
    def clone_streaming_state(state: list[Any]) -> list[Any]:
        return clone_state_tree(state)

    @torch.no_grad()
    def forward_streaming_step(
        self,
        tokens_chunk: torch.Tensor,
        state: list[Any],
        *,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, list[Any]]:
        """Advance an existing streaming state by `tokens_chunk` (sub-chunked at `chunk_size` for exact parity)."""
        T = tokens_chunk.shape[1]
        C = self.cfg.chunk_size if chunk_size is None else int(chunk_size)
        cur_state = list(state)
        logits_chunks: list[torch.Tensor] = []
        for start in range(0, T, C):
            end = min(T, start + C)
            x = self.tok_emb(tokens_chunk[:, start:end])
            for li, blk in enumerate(self.blocks):
                x, cur_state[li] = blk.forward_streaming_chunk(x, cur_state[li])
            logits_chunks.append(self.lm_head(self.final_norm(x)))
        return torch.cat(logits_chunks, dim=1), cur_state

    @torch.no_grad()
    def forward_streaming(
        self,
        tokens: torch.Tensor,
        *,
        chunk_size: int | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[Any]]:
        """O(1)-state chunk-streaming inference (O(T) StaticKVCache for `transformer_rope`)."""
        B, T = tokens.shape
        state = self.init_streaming_state(B, max_seq_len=T, device=tokens.device, dtype=self.tok_emb.weight.dtype)
        logits, final_state = self.forward_streaming_step(tokens, state, chunk_size=chunk_size)
        if return_state:
            return logits, final_state
        return logits


def build_track_a_model(
    arch: str,
    cfg: TrackAModelConfig | None = None,
    **overrides: Any,
) -> TrackASequenceLM:
    if cfg is None:
        cfg = TrackAModelConfig(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = TrackAModelConfig(**base)
    return TrackASequenceLM(arch, cfg)


def split_track_a_weight_decay_params(model: nn.Module, *, weight_decay: float) -> list[dict[str, Any]]:
    """Split trainable parameters into AdamW decay / no-decay groups with full Track A baseline parity.

    Excludes from weight decay:
      - embeddings (`tok_emb`, `lm_head`),
      - all 1D biases, norms, and reshaped per-head scalar parameters (`sum(s > 1 for s in p.shape) < 2`),
      - multi-head inner-LayerNorm & fast-weight bias parameters (`ln_weight`, `ln_bias`, `b_0`, `*norm*`, `*bias*`).
    """
    no_decay_tokens = ("tok_emb", "lm_head", "ln_weight", "ln_bias", ".b_0", "norm", "bias")
    decay_p: list[nn.Parameter] = []
    nodecay_p: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = sum(s > 1 for s in p.shape) >= 2
        is_excluded = any(tok in name for tok in no_decay_tokens) or name == "b_0"
        if is_matrix and not is_excluded:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    return [
        {"params": decay_p, "weight_decay": float(weight_decay)},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]


def clip_track_a_gradients(model: TrackASequenceLM, *, max_norm: float = 1.0) -> tuple[float, float]:
    """Clip backbone and detached predictive-coding probe gradients INDEPENDENTLY.

    Guarantees that probe gradient norm NEVER perturbs the global norm scaling applied to shared trunk parameters.
    """
    probe_names = model.probe_parameter_names()
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n not in probe_names]
    probe_params = [p for n, p in model.named_parameters() if p.requires_grad and n in probe_names]
    bb_norm = float(torch.nn.utils.clip_grad_norm_(backbone_params, float(max_norm)).item()) if backbone_params else 0.0
    pr_norm = float(torch.nn.utils.clip_grad_norm_(probe_params, float(max_norm)).item()) if probe_params else 0.0
    return bb_norm, pr_norm


__all__ = [
    "TRACK_A_ARCHS",
    "TrackAModelConfig",
    "TTTLinearState",
    "TTTLinearLayer",
    "DetachedLocalPredictor",
    "SurpriseEpisodicState",
    "SurpriseCompactEpisodicLayer",
    "SurpriseFastSlowState",
    "SurpriseFastSlowHybridLayer",
    "TrackABlock",
    "TrackASequenceLM",
    "build_track_a_model",
    "clip_track_a_gradients",
    "clone_state_tree",
    "count_live_state_floats",
    "split_track_a_weight_decay_params",
    "split_weight_decay_params",
]
