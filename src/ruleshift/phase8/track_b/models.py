"""Track B Round 2 (`B-Pivot`) Models: Translation-Equivariant Local 3×3 2D Attention & Norm-Bounded ContractiveLoopV2.

Pure, clean, readable PyTorch implementations (zero Triton kernels) adhering strictly to
`docs/22_phase8_preregistration.md` §6.1 & `docs/23_phase8_math_blackboard.md` §2.2:
  - Pointwise unary `energy_tcr` is permanently retired (Occam's razor kill from Round 1).
  - ALL 4 arms share the IDENTICAL translation-equivariant **Local 3×3 2D Neighborhood Attention**
    backbone (`d_model=96, n_heads=4, d_ff=256`, QK-RMSNorm, shared per-head 9-offset relative bias,
    SwiGLU FFN, ZERO absolute row/col embeddings, exact receptive radius `2*R` for a 2L core):
      1. `static_iso_param`   : Fixed 2-layer local 3×3 Transformer (iso-param control; R=1 one-loop tax baseline).
      2. `static_iso_flops`   : Fixed 8-layer local 3×3 Transformer (matches R=4 forward FLOPs ceiling).
      3. `rcot_unconstrained` : Unconstrained weight-shared 2-layer loop (`h <- f_core(h)`), terminal loss at
                                `R_train=4`, no input anchor, no contraction gate (reproduces drift at R > 4).
      4. `contractive_loop_v2`: Norm-bounded input-anchored convex-update loop (ZERO iteration-index embeddings):
                                  h^(0)   = RMSNorm(x0)
                                  x_in    = core_in_norm(RMSNorm(h) + sigmoid(anchor_alpha) * RMSNorm(x0))
                                  h_cand  = cand_norm(f_core(x_in))
                                  g       = sigmoid(contract_gate([RMSNorm(h), h_cand - h]))
                                  h_next  = (1 - g) * h + g * h_cand
                                Trained with pure progressive random depth (`R_total ~ UniformInt[2, 6]`,
                                mean `4.0`, `k_sup ~ UniformInt[2, min(4, R_total)]`, `n_warm = R_total - k_sup`,
                                linear step weights `[1..k_sup]/sum`, ZERO premature `0.85` contraction choking).
  - Supports zero-parameter intrinsic convergence selection modes (`"final"`, `"min_delta"`, `"min_kl"`)
    with strictly ZERO test-time oracle peeking (`forward()` never accepts labels or masks).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_b.benchmarks import MAZE_VOCAB_SIZE
from ruleshift.public_bench.models import split_weight_decay_params
from ruleshift.stream.models import SwiGLU

TRACK_B_MODELS: tuple[str, ...] = (
    "static_iso_param",
    "static_iso_flops",
    "rcot_unconstrained",
    "contractive_loop_v2",
)

SELECTION_MODES: tuple[str, ...] = ("final", "min_delta", "min_kl")
LOCAL_NEIGHBORHOOD_SIZE: int = 9  # 3x3 offsets: dr, dc in {-1, 0, +1}


@dataclass(frozen=True)
class TrackBModelConfig:
    """Unified hyperparameter configuration shared across all 4 Track B Round 2 model arms."""

    grid_size: int = 9
    vocab_size: int = MAZE_VOCAB_SIZE
    d_model: int = 96
    n_heads: int = 4
    core_layers: int = 2
    iso_flops_mult: int = 4
    ffn_mult: float = 2.667
    # Unconstrained RCOT fixed training depth
    rcot_train_steps: int = 4
    # Progressive random depth (R_train = n_warm + k_sup ~ UniformInt[2, 6], mean 4.0)
    prog_total_min: int = 2
    prog_total_max: int = 6
    prog_sup_min: int = 2
    prog_sup_max: int = 4
    # Low-rank convex-update gate rank (< 2.5% parameter overhead vs static_iso_param)
    contract_gate_rank: int = 16

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        return int(round(self.d_model * self.ffn_mult / 16.0)) * 16

    @property
    def num_tokens(self) -> int:
        return self.grid_size * self.grid_size


@dataclass
class MazeForwardOutput:
    """Structured forward output supporting step-level evaluation and zero-parameter convergence selection."""

    logits: torch.Tensor                  # [B, H, W] selected output logits
    final_logits: torch.Tensor            # [B, H, W] step-R final logits
    all_logits: torch.Tensor              # [B, R_eff, H, W] logits across all executed steps
    selected_steps: torch.Tensor          # [B] 1-indexed selected steps r*
    step_deltas: torch.Tensor | None      # [B, R_eff] per-maze ||h^(r) - h^(r-1)||_rms (recurrent only)
    draft_kls: torch.Tensor | None        # [B, R_eff] per-maze mean KL(p^(r) || p^(r-1)) (col 0 = 0.0; valid r >= 2)
    h_norms: torch.Tensor | None          # [B, R_eff] per-maze ||h^(r)||_rms (recurrent only)


def _build_local_3x3_mask_and_rel_index(grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(local_mask [N, N], rel_offset_idx [N, N])` for exact 2D 3×3 neighborhood attention.

    `local_mask[i, j] = 0.0` iff cell `j` lies in cell `i`'s 3×3 neighborhood (`|dr| <= 1, |dc| <= 1`),
    else `-inf`. `rel_offset_idx[i, j] in [0..8]` indexes the shared 9-offset relative position bias.
    """
    h = int(grid_size)
    w = int(grid_size)
    n_tok = h * w
    local_mask = torch.full((n_tok, n_tok), float("-inf"), dtype=torch.float32)
    rel_offset_idx = torch.zeros((n_tok, n_tok), dtype=torch.long)

    offsets = [
        (dr, dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
    ]
    for r in range(h):
        for c in range(w):
            i = r * w + c
            for k, (dr, dc) in enumerate(offsets):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    j = nr * w + nc
                    local_mask[i, j] = 0.0
                    rel_offset_idx[i, j] = k
    return local_mask, rel_offset_idx


def compute_consecutive_draft_kl(logits_cur: torch.Tensor, logits_prev: torch.Tensor) -> torch.Tensor:
    """Compute per-maze mean Bernoulli `KL(p^(r) || p^(r-1))` over spatial cells (shape `[B]`, >= 0)."""
    p_cur = torch.sigmoid(logits_cur).clamp(1e-6, 1.0 - 1e-6)
    p_prev = torch.sigmoid(logits_prev).clamp(1e-6, 1.0 - 1e-6)
    kl_cell = (
        p_cur * (torch.log(p_cur) - torch.log(p_prev))
        + (1.0 - p_cur) * (torch.log(1.0 - p_cur) - torch.log(1.0 - p_prev))
    )
    return kl_cell.clamp(min=0.0).mean(dim=(1, 2))


def select_intrinsic_step(
    all_logits: torch.Tensor,
    *,
    selection_mode: str,
    step_deltas: torch.Tensor | None = None,
    draft_kls: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select per-maze output logits using zero-parameter intrinsic convergence criteria.

    Modes:
      - `"final"`    : always returns step `R`.
      - `"min_delta"`: for `R >= 2`, picks `r* = argmin_{2 <= r <= R} ||h^(r) - h^(r-1)||_rms`.
      - `"min_kl"`   : for `R >= 2`, picks `r* = argmin_{2 <= r <= R} KL(p^(r) || p^(r-1))`.
    """
    if selection_mode not in SELECTION_MODES:
        raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")

    bsz, r_steps = all_logits.shape[0], all_logits.shape[1]
    device = all_logits.device
    if selection_mode == "final" or r_steps < 2:
        selected_steps = torch.full((bsz,), r_steps, device=device, dtype=torch.long)
        return all_logits[:, -1], selected_steps

    if selection_mode == "min_delta":
        if step_deltas is None:
            raise ValueError("selection_mode='min_delta' requires step_deltas")
        # Candidate steps 2..R correspond to 0-based indices 1..R-1
        rel_idx = step_deltas[:, 1:r_steps].argmin(dim=1)
        best_idx = rel_idx + 1
    else:
        if draft_kls is None:
            raise ValueError("selection_mode='min_kl' requires draft_kls")
        rel_idx = draft_kls[:, 1:r_steps].argmin(dim=1)
        best_idx = rel_idx + 1

    batch_arange = torch.arange(bsz, device=device)
    return all_logits[batch_arange, best_idx], best_idx + 1


class Local3x32DAttention(nn.Module):
    """Strictly translation-equivariant local 3×3 2D neighborhood multi-head attention.

    Each grid cell attends strictly to valid cells in its 3×3 neighborhood (`dr, dc in {-1, 0, +1}`)
    with QK-RMSNorm and shared per-head 9-offset relative position bias (zero absolute coordinates).
    Executed via PyTorch SDPA with exact `-inf` outside the 3×3 neighborhood (mathematically identical
    to explicit 9-neighbor gather while running ~6× faster on CPU BLAS).
    """

    def __init__(self, cfg: TrackBModelConfig) -> None:
        super().__init__()
        self.grid_size = cfg.grid_size
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim)
        self.k_norm = nn.RMSNorm(cfg.head_dim)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Shared per-head 9-offset relative position bias (strictly translation-equivariant!)
        self.rel_pos_bias = nn.Parameter(torch.zeros(cfg.n_heads, LOCAL_NEIGHBORHOOD_SIZE))

        local_mask, rel_offset_idx = _build_local_3x3_mask_and_rel_index(cfg.grid_size)
        self.register_buffer("local_mask", local_mask, persistent=False)
        self.register_buffer("rel_offset_idx", rel_offset_idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        qkv = self.qkv_proj(x).view(bsz, n_tok, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, N, dh]
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # Exact 3x3 local attention mask (-inf outside 3x3) + shared 9-offset relative position bias
        attn_bias = self.rel_pos_bias[:, self.rel_offset_idx] + self.local_mask.unsqueeze(0)
        attn_bias = attn_bias.unsqueeze(0).to(dtype=q.dtype)  # [1, H, N, N]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, n_tok, dim)
        return self.o_proj(out)


class Local3x32DBlock(nn.Module):
    """Pre-RMSNorm translation-equivariant local 3×3 2D Transformer block with SwiGLU FFN."""

    def __init__(self, cfg: TrackBModelConfig) -> None:
        super().__init__()
        self.norm_attn = nn.RMSNorm(cfg.d_model)
        self.attn = Local3x32DAttention(cfg)
        self.norm_ffn = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        x = x + self.ffn(self.norm_ffn(x))
        return x


def _block_forward_flops(cfg: TrackBModelConfig, batch_size: int = 1) -> int:
    """Exact linear + local 3×3 attention matmul FLOPs (2 * MACs) for one `Local3x32DBlock`."""
    n = cfg.num_tokens
    d = cfg.d_model
    f = cfg.d_ff
    k = LOCAL_NEIGHBORHOOD_SIZE
    qkv = 2 * n * d * (3 * d)
    # Local 3x3 attention: QK^T (2*N*K*D) + Attn*V (2*N*K*D) = 4*N*K*D
    local_attn = 4 * n * k * d
    o_proj = 2 * n * d * d
    swiglu = 2 * n * (d * (2 * f) + f * d)
    return int(batch_size) * (qkv + local_attn + o_proj + swiglu)


def _out_head_flops(cfg: TrackBModelConfig, batch_size: int = 1) -> int:
    return int(batch_size) * (2 * cfg.num_tokens * cfg.d_model * 1)


class BaseMazeSolver(nn.Module):
    """Base class providing translation-equivariant token encoding, uniform N(0, 0.02) init, and parity audits."""

    model_name: str = "base"
    is_recurrent: bool = False

    def __init__(self, cfg: TrackBModelConfig, *, n_blocks: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_blocks = int(n_blocks)

        # Strictly translation-equivariant cell-type embedding ONLY (ZERO absolute row/col embeddings!)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.blocks = nn.ModuleList([Local3x32DBlock(cfg) for _ in range(self.n_blocks)])
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.out_head = nn.Linear(cfg.d_model, 1, bias=True)

    def _apply_uniform_init(self) -> None:
        """Apply uniform N(0, 0.02) init + 1/sqrt(2 * n_blocks) residual projection scaling."""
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

    def _encode_grid(self, grid: torch.Tensor) -> torch.Tensor:
        if grid.ndim != 3 or grid.shape[1] != self.cfg.grid_size or grid.shape[2] != self.cfg.grid_size:
            raise ValueError(
                f"Expected grid of shape [B, {self.cfg.grid_size}, {self.cfg.grid_size}], got {tuple(grid.shape)}"
            )
        bsz = grid.shape[0]
        flat = grid.reshape(bsz, self.cfg.num_tokens).long()
        return self.tok_emb(flat)

    def _run_blocks(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x

    def _decode_logits(self, h: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        return self.out_head(self.final_norm(h)).view(bsz, self.cfg.grid_size, self.cfg.grid_size)

    def count_params(self, *, exclude_embeddings: bool = False) -> int:
        if exclude_embeddings:
            emb_ids = {id(self.tok_emb.weight)}
            return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in emb_ids)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_summary(self) -> dict[str, int]:
        total = self.count_params(exclude_embeddings=False)
        non_emb = self.count_params(exclude_embeddings=True)
        core = sum(p.numel() for p in self.blocks.parameters() if p.requires_grad)
        return {
            "total": total,
            "non_emb": non_emb,
            "embeddings": total - non_emb,
            "core_blocks": core,
            "non_core_non_emb": non_emb - core,
        }

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        batch_size: int = 1,
        selection_mode: str = "final",
    ) -> int:
        raise NotImplementedError

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 4,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | MazeForwardOutput:
        raise NotImplementedError

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError


class StaticMazeTransformer(BaseMazeSolver):
    """Fixed-depth local 3×3 2D Transformer (`static_iso_param` at 2L or `static_iso_flops` at 8L)."""

    is_recurrent: bool = False

    def __init__(self, cfg: TrackBModelConfig, *, variant: str = "static_iso_param") -> None:
        if variant == "static_iso_param":
            n_blocks = cfg.core_layers
        elif variant == "static_iso_flops":
            n_blocks = cfg.core_layers * cfg.iso_flops_mult
        else:
            raise ValueError(f"Unknown static variant: {variant!r}")
        super().__init__(cfg, n_blocks=n_blocks)
        self.model_name = variant
        self._apply_uniform_init()

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        batch_size: int = 1,
        selection_mode: str = "final",
    ) -> int:
        return self.n_blocks * _block_forward_flops(self.cfg, batch_size) + _out_head_flops(self.cfg, batch_size)

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 4,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | MazeForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        h = self._run_blocks(self._encode_grid(grid))
        logits = self._decode_logits(h)
        if not return_trace:
            return logits
        return MazeForwardOutput(
            logits=logits,
            final_logits=logits,
            all_logits=logits.unsqueeze(1),
            selected_steps=torch.ones((grid.shape[0],), device=grid.device, dtype=torch.long),
            step_deltas=None,
            draft_kls=None,
            h_norms=h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt().unsqueeze(1),
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = self.forward(grid, return_trace=False)
        assert isinstance(logits, torch.Tensor)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {"task_bce": float(loss.detach().item())}


class UnconstrainedRCOTMazeModel(BaseMazeSolver):
    """Unconstrained weight-shared 2-layer local 3×3 loop (`h <- f_core(h)`) trained with terminal loss at `R_train=4`."""

    model_name: str = "rcot_unconstrained"
    is_recurrent: bool = True

    def __init__(self, cfg: TrackBModelConfig) -> None:
        super().__init__(cfg, n_blocks=cfg.core_layers)
        self._apply_uniform_init()

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        batch_size: int = 1,
        selection_mode: str = "final",
    ) -> int:
        r = max(1, int(num_steps))
        n_readouts = r if selection_mode == "min_kl" else 1
        return r * self.n_blocks * _block_forward_flops(self.cfg, batch_size) + n_readouts * _out_head_flops(
            self.cfg, batch_size
        )

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 4,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | MazeForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        need_all_logits = return_trace or (selection_mode in ("min_delta", "min_kl"))
        h = self._encode_grid(grid)

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            h_next = self._run_blocks(h)
            delta_rms = (h_next - h).pow(2).mean(dim=(1, 2)).add(1e-8).sqrt()
            h = h_next
            if need_all_logits:
                logits_r = self._decode_logits(h)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt())
                if prev_logits is None:
                    kls_list.append(torch.zeros((grid.shape[0],), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r

        if not need_all_logits:
            return self._decode_logits(h)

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
        return MazeForwardOutput(
            logits=selected_logits,
            final_logits=all_logits[:, -1],
            all_logits=all_logits,
            selected_steps=selected_steps,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
            h_norms=h_norms,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Terminal supervision only at fixed R_train=4 (reproduces R > R_train drift)
        h = self._encode_grid(grid)
        for _ in range(self.cfg.rcot_train_steps):
            h = self._run_blocks(h)
        logits = self._decode_logits(h)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {"task_bce": float(loss.detach().item()), "train_steps": float(self.cfg.rcot_train_steps)}


class ContractiveLoopV2MazeModel(BaseMazeSolver):
    """Norm-Bounded Input-Anchored Convex-Update Loop trained with pure progressive random depth.

    Autonomous recurrent operator (ZERO iteration-index embeddings, ZERO absolute coordinates):
        h^(0)   = x0_norm(x0)
        x_in    = core_in_norm(h_norm(h) + sigmoid(anchor_alpha) * x0_norm(x0))
        h_cand  = cand_norm(f_core(x_in))
        g       = sigmoid(contract_gate([h_norm(h), h_cand - h]))
        h_next  = (1 - g) * h + g * h_cand
    """

    model_name: str = "contractive_loop_v2"
    is_recurrent: bool = True

    def __init__(self, cfg: TrackBModelConfig) -> None:
        super().__init__(cfg, n_blocks=cfg.core_layers)
        self.x0_norm = nn.RMSNorm(cfg.d_model)
        self.h_norm = nn.RMSNorm(cfg.d_model)
        self.core_in_norm = nn.RMSNorm(cfg.d_model)
        self.cand_norm = nn.RMSNorm(cfg.d_model)
        self.anchor_alpha = nn.Parameter(torch.zeros(cfg.d_model))

        # Low-rank convex-update gate (bias initialized to 0.0 -> gate starts open at 0.5)
        self.contract_gate_down = nn.Linear(2 * cfg.d_model, cfg.contract_gate_rank, bias=False)
        self.contract_gate_up = nn.Linear(cfg.contract_gate_rank, cfg.d_model, bias=True)

        self._apply_uniform_init()
        nn.init.zeros_(self.anchor_alpha)
        nn.init.zeros_(self.contract_gate_up.bias)

    def _gate_step_flops(self, batch_size: int = 1) -> int:
        n = self.cfg.num_tokens
        d = self.cfg.d_model
        r = self.cfg.contract_gate_rank
        return int(batch_size) * (2 * n * ((2 * d) * r + r * d))

    def estimate_forward_flops(
        self,
        num_steps: int = 1,
        *,
        batch_size: int = 1,
        selection_mode: str = "final",
    ) -> int:
        r = max(1, int(num_steps))
        n_readouts = r if selection_mode == "min_kl" else 1
        per_step = self.n_blocks * _block_forward_flops(self.cfg, batch_size) + self._gate_step_flops(batch_size)
        return r * per_step + n_readouts * _out_head_flops(self.cfg, batch_size)

    def _convex_step(self, h: torch.Tensor, x0_normed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_n = self.h_norm(h)
        anchor = torch.sigmoid(self.anchor_alpha).view(1, 1, -1)
        x_in = self.core_in_norm(h_n + anchor * x0_normed)
        h_cand = self.cand_norm(self._run_blocks(x_in))
        gate_in = torch.cat([h_n, h_cand - h], dim=-1)
        g = torch.sigmoid(self.contract_gate_up(F.silu(self.contract_gate_down(gate_in))))
        h_next = (1.0 - g) * h + g * h_cand
        delta_rms = (h_next - h).pow(2).mean(dim=(1, 2)).add(1e-8).sqrt()
        return h_next, delta_rms

    def _sample_progressive_depth(self, rng: torch.Generator | None) -> tuple[int, int]:
        """Sample `R_total ~ UniformInt[2, 6]` (mean 4.0), `k_sup ~ UniformInt[2, min(4, R_total)]`, `n_warm = R_total - k_sup`."""
        r_total = int(
            torch.randint(
                self.cfg.prog_total_min,
                self.cfg.prog_total_max + 1,
                (1,),
                generator=rng,
            ).item()
        )
        sup_hi = min(self.cfg.prog_sup_max, r_total)
        sup_lo = min(self.cfg.prog_sup_min, sup_hi)
        k_sup = int(
            torch.randint(
                sup_lo,
                sup_hi + 1,
                (1,),
                generator=rng,
            ).item()
        )
        n_warm = r_total - k_sup
        return n_warm, k_sup

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 4,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | MazeForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        need_all_logits = return_trace or (selection_mode in ("min_delta", "min_kl"))
        x0_normed = self.x0_norm(self._encode_grid(grid))
        h = x0_normed

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            h, delta_rms = self._convex_step(h, x0_normed)
            if need_all_logits:
                logits_r = self._decode_logits(h)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt())
                if prev_logits is None:
                    kls_list.append(torch.zeros((grid.shape[0],), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r

        if not need_all_logits:
            return self._decode_logits(h)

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
        return MazeForwardOutput(
            logits=selected_logits,
            final_logits=all_logits[:, -1],
            all_logits=all_logits,
            selected_steps=selected_steps,
            step_deltas=step_deltas,
            draft_kls=draft_kls,
            h_norms=h_norms,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Pure progressive random-depth loss with linear step weights `[1..k_sup]/sum` and ZERO `0.85` choking."""
        n_warm, k_sup = self._sample_progressive_depth(rng)
        x0_normed = self.x0_norm(self._encode_grid(grid))
        target_f = target_mask.to(dtype=x0_normed.dtype)

        if n_warm > 0:
            with torch.no_grad():
                h_w = x0_normed.detach()
                x0_det = x0_normed.detach()
                for _ in range(n_warm):
                    h_w, _ = self._convex_step(h_w, x0_det)
            h = h_w.detach()
        else:
            h = x0_normed

        step_losses: list[torch.Tensor] = []
        for _ in range(k_sup):
            h, _ = self._convex_step(h, x0_normed)
            logits = self._decode_logits(h)
            step_losses.append(F.binary_cross_entropy_with_logits(logits, target_f))

        weights = torch.arange(1, k_sup + 1, device=grid.device, dtype=x0_normed.dtype)
        weights = weights / weights.sum()
        total_loss = torch.sum(torch.stack(step_losses) * weights)
        return total_loss, {
            "task_bce": float(total_loss.detach().item()),
            "final_step_bce": float(step_losses[-1].detach().item()),
            "warmup_steps": float(n_warm),
            "sup_steps": float(k_sup),
            "total_steps": float(n_warm + k_sup),
        }


def build_track_b_model(model_name: str, cfg: TrackBModelConfig | None = None, **overrides: Any) -> BaseMazeSolver:
    """Factory constructing any of the 4 Track B Round 2 models."""
    if cfg is None:
        cfg = TrackBModelConfig(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = TrackBModelConfig(**base)

    if model_name in ("static_iso_param", "static_iso_flops"):
        return StaticMazeTransformer(cfg, variant=model_name)
    if model_name == "rcot_unconstrained":
        return UnconstrainedRCOTMazeModel(cfg)
    if model_name == "contractive_loop_v2":
        return ContractiveLoopV2MazeModel(cfg)
    raise ValueError(f"Unknown Track B model {model_name!r}; choose from {TRACK_B_MODELS}")


def audit_track_b_parity(
    cfg: TrackBModelConfig | None = None,
    *,
    eval_depths: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24),
) -> dict[str, Any]:
    """Compute exact parameter counts and forward FLOPs across all 4 Round 2 arms."""
    cfg = TrackBModelConfig() if cfg is None else cfg
    models = {name: build_track_b_model(name, cfg) for name in TRACK_B_MODELS}
    ref_param = models["static_iso_param"].count_params()
    ref_param_non_emb = models["static_iso_param"].count_params(exclude_embeddings=True)
    ref_flops_r4 = models["static_iso_flops"].estimate_forward_flops(num_steps=4)

    summary: dict[str, Any] = {}
    for name, m in models.items():
        p = m.param_summary()
        flops_map = {str(r): m.estimate_forward_flops(num_steps=r) for r in eval_depths}
        r4_flops = m.estimate_forward_flops(num_steps=4)
        summary[name] = {
            "is_recurrent": m.is_recurrent,
            "params": p,
            "param_ratio_vs_static_iso_param": round(p["total"] / float(ref_param), 4),
            "non_emb_param_ratio_vs_static_iso_param": round(p["non_emb"] / float(ref_param_non_emb), 4),
            "flops_by_depth": flops_map,
            "flops_r4": r4_flops,
            "flops_r4_ratio_vs_static_iso_flops": round(r4_flops / float(ref_flops_r4), 4),
        }
    return summary


__all__ = [
    "TRACK_B_MODELS",
    "SELECTION_MODES",
    "LOCAL_NEIGHBORHOOD_SIZE",
    "TrackBModelConfig",
    "MazeForwardOutput",
    "compute_consecutive_draft_kl",
    "select_intrinsic_step",
    "Local3x32DAttention",
    "Local3x32DBlock",
    "BaseMazeSolver",
    "StaticMazeTransformer",
    "UnconstrainedRCOTMazeModel",
    "ContractiveLoopV2MazeModel",
    "build_track_b_model",
    "audit_track_b_parity",
    "split_weight_decay_params",
]
