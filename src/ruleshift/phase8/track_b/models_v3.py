"""Track B Math v3 (`B3-MathShowdown`) Models: Semiring Recall Loops, ASCPF Potential Flow, and Local Relational Energy Verifier / PD-RelE.

Pure, clean, readable PyTorch implementations adhering strictly to `docs/22_phase8_preregistration.md` (§7.1)
and `docs/25_track_b_math_deep_dive.md`:
  - ZERO hardcoded maze rules, ZERO absolute row/col embeddings, ZERO test-time oracle access.
  - All 3 solver arms share strict non-embedding parameter parity (`~222K`, `< 5%` spread; exact `0` diff
    between `softmax_recall_loop` and `dual_semiring_recall_loop`), uniform `N(0, 0.02)` init, and
    `split_weight_decay_params`.

Solver Arms (`TRACK_B_V3_SOLVERS`):
  1. `softmax_recall_loop` (B2 Control):
     1-layer (`core_layers=1`) `Local3x3SemiringAttention(semiring_mode="softmax")` + constant-SNR
     input recall (`u = W_in[h, RMSNorm(x0)]`) + coordinate-bounded absorbing state (`h_cand = tanh(f(u))`,
     NO spherical `cand_norm`) + Full-BPTT terminal-only randomized-horizon training (`R ~ Unif{6..14}`).
  2. `dual_semiring_recall_loop` (B2 Protagonist):
     Bit-for-bit identical to `softmax_recall_loop` with EXACT `0` parameter difference, splitting the
     4 heads `2 + 2` into Tropical `(max, +)` and Unnormalized Sigmoid-Sum with strict boundary masking.
  3. `ascpf_potential_flow` (B1 Protagonist):
     Accelerated Strongly-Convex Potential Flow with exact 2D spatial spectral norm `||K_eff||_2 <= 1`
     (via exact 2D `rfft2` frequency-domain max singular value over `s=(H+2, W+2)`), exact adjoint
     `conv_transpose2d`, Nesterov acceleration (`use_nesterov=True` default; exact Lyapunov descent when
     `use_nesterov=False`), Fenchel dual readout `[h, s0 * tanh(K_eff(h) + b0)]`, and `50/50` warmup
     terminal-only BCE training (`n_warm=0` vs `n_warm ~ U[2..8]`, `k_sup=4`).

Orthogonal Verification & Closed-Loop Escape (B3):
  4. `LocalRelationalEnergyVerifier` (`local_rel_energy_verifier`):
     Strictly output-space `(y_hat, x0)` 1-layer local 3×3 relational energy with zero-anchoring,
     parsimony `+ mu * sum(y_hat)`, and domain-agnostic crisp negative generation (`k`-bit flips,
     1-cell shifts, all-zeros, optional binarized solver drafts).
  5. `PDRelEClosedLoopWrapper` (`pd_rele`):
     Detached 4-channel Augmented Lagrangian primal-dual integral feedback via zero-init `W_fb` (exact
     `0.0` gradient into verifier parameters during solver backward pass) + Best-of-K verifier selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ruleshift.phase8.track_b.benchmarks import MAZE_VOCAB_SIZE
from ruleshift.phase8.track_b.models import (
    LOCAL_NEIGHBORHOOD_SIZE,
    SELECTION_MODES,
    Local3x32DAttention,
    TrackBModelConfig,
    compute_consecutive_draft_kl,
    select_intrinsic_step,
)
from ruleshift.public_bench.models import split_weight_decay_params
from ruleshift.stream.models import SwiGLU

TRACK_B_V3_SOLVERS: tuple[str, ...] = (
    "softmax_recall_loop",
    "dual_semiring_recall_loop",
    "ascpf_potential_flow",
)

_OFFSETS_3X3: tuple[tuple[int, int], ...] = tuple(
    (dr, dc) for dr in (0, 1, 2) for dc in (0, 1, 2)
)


@dataclass(frozen=True)
class TrackBV3Config:
    """Unified hyperparameter configuration for Track B Math v3 (`~222K` non-emb parity across all 3 solvers)."""

    grid_size: int = 9
    vocab_size: int = MAZE_VOCAB_SIZE
    # Recall-loop arms (`softmax_recall_loop`, `dual_semiring_recall_loop`): 221,181 non-emb params
    recall_d_model: int = 112
    recall_n_heads: int = 4
    recall_d_ff: int = 320
    recall_train_min: int = 6
    recall_train_max: int = 14
    # ASCPF arm (`ascpf_potential_flow`): pointwise 1x1 encoder -> 220,465 non-emb params (-0.32% vs recall arms)
    ascpf_d_model: int = 64
    ascpf_d_enc: int = 112
    ascpf_d_ff: int = 256
    ascpf_m: float = 0.01
    ascpf_use_nesterov: bool = True
    ascpf_warm_min: int = 2
    ascpf_warm_max: int = 8
    ascpf_k_sup: int = 4
    # Verifier (`LocalRelationalEnergyVerifier`) & PD-RelE hyperparameters
    verifier_d_model: int = 24
    verifier_n_heads: int = 2
    verifier_d_ff: int = 64
    verifier_mu: float = 0.005
    verifier_margin_m0: float = 2.0
    verifier_order_m: float = 1.0
    pd_eta_lambda: float = 0.5
    pd_gamma_lambda: float = 0.9
    pd_lambda_max: float = 10.0

    @property
    def num_tokens(self) -> int:
        return self.grid_size * self.grid_size


@dataclass
class V3ForwardOutput:
    """Structured forward output supporting step-level evaluation, convergence halting, and Lyapunov auditing."""

    logits: torch.Tensor                  # [B, H, W] selected output logits
    final_logits: torch.Tensor            # [B, H, W] step-R final logits
    all_logits: torch.Tensor              # [B, R_eff, H, W] logits across all steps
    selected_steps: torch.Tensor          # [B] 1-indexed selected steps r*
    step_deltas: torch.Tensor             # [B, R_eff] ||h^(r) - h^(r-1)||_rms
    draft_kls: torch.Tensor               # [B, R_eff] mean KL(p^(r) || p^(r-1)) (col 0 = 0.0; valid r >= 2)
    h_norms: torch.Tensor                 # [B, R_eff] ||h^(r)||_rms
    potential_energies: torch.Tensor | None = None  # [B, R_eff] exact ASCPF potential E(h^(r); x0)
    verifier_energies: torch.Tensor | None = None   # [B, R_eff] optional PD-RelE verifier energies


@dataclass
class VerifierOutput:
    """Structured output of `LocalRelationalEnergyVerifier`."""

    energy: torch.Tensor  # [B] scalar total energy sum_i phi_i + mu * sum_i y_hat_i
    phi: torch.Tensor     # [B, H, W] non-negative per-cell violation factor softplus(.)^2


def _build_valid_3x3_grid(grid_size: int) -> torch.Tensor:
    """Build boolean mask `[1, 1, H, W, 9]` marking valid in-grid 3×3 offsets."""
    h = int(grid_size)
    w = int(grid_size)
    valid = torch.zeros((h, w, LOCAL_NEIGHBORHOOD_SIZE), dtype=torch.bool)
    for m, (dr, dc) in enumerate(_OFFSETS_3X3):
        off_r = dr - 1
        off_c = dc - 1
        for r in range(h):
            nr = r + off_r
            if not (0 <= nr < h):
                continue
            for c in range(w):
                nc = c + off_c
                if 0 <= nc < w:
                    valid[r, c, m] = True
    return valid.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W, 9]


# ---------------------------------------------------------------------------
# Component 1 & 2: SoftmaxRecallLoop & DualSemiringRecallLoop (Exact 0 param diff)
# ---------------------------------------------------------------------------


class Local3x3SemiringAttention(nn.Module):
    """Translation-equivariant 1-hop local 3×3 attention switched purely by `semiring_mode`.

    - `semiring_mode="softmax"`      : Standard Softmax over valid 3×3 neighborhood on all `n_heads` heads.
    - `semiring_mode="dual_semiring"`: Splits `n_heads` evenly (`2 + 2` for `n_heads=4`):
        * Heads `0 .. H//2 - 1` : Tropical `(max, +)` semiring `max_{j in N(i)} (v_j + s_ij * 1)` in fp32
          with `-1e9` on invalid out-of-grid boundary offsets (zero ghost leakage).
        * Heads `H//2 .. H - 1` : Unnormalized Sigmoid-Sum `sum_{j in N(i)} I_valid(i,j) * sigmoid(s_ij) * v_j`.
    Both modes share the EXACT SAME parameters (`0` parameter difference).
    """

    def __init__(
        self,
        *,
        grid_size: int,
        d_model: int,
        n_heads: int,
        semiring_mode: str,
    ) -> None:
        super().__init__()
        if semiring_mode not in ("softmax", "dual_semiring"):
            raise ValueError(f"Unsupported semiring_mode={semiring_mode!r}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if semiring_mode == "dual_semiring" and n_heads % 2 != 0:
            raise ValueError(f"n_heads={n_heads} must be even for dual_semiring 2+2 split")

        self.grid_size = int(grid_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.semiring_mode = semiring_mode
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rel_pos_bias = nn.Parameter(torch.zeros(n_heads, LOCAL_NEIGHBORHOOD_SIZE))
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.register_buffer("valid_grid", _build_valid_3x3_grid(grid_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        h_sz = self.grid_size
        w_sz = self.grid_size
        if n_tok != h_sz * w_sz:
            raise ValueError(f"Expected n_tok={h_sz * w_sz}, got {n_tok}")

        qkv = self.qkv_proj(x).view(bsz, h_sz, w_sz, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        q = self.q_norm(q).permute(0, 3, 1, 2, 4).contiguous()  # [B, H, gh, gw, dh]
        k = self.k_norm(k).permute(0, 3, 1, 2, 4).contiguous()
        v = v.permute(0, 3, 1, 2, 4).contiguous()

        # Pad spatial dimensions (gh, gw) by 1 on each side for zero-copy 3x3 offset slices
        k_pad = F.pad(k, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
        v_pad = F.pad(v, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)

        score_list: list[torch.Tensor] = []
        for dr, dc in _OFFSETS_3X3:
            k_slice = k_pad[:, :, dr : dr + h_sz, dc : dc + w_sz, :]
            score_list.append((q * k_slice).sum(dim=-1))
        scores = torch.stack(score_list, dim=-1) * self.scale  # [B, H, gh, gw, 9]
        scores = scores + self.rel_pos_bias.view(1, self.n_heads, 1, 1, LOCAL_NEIGHBORHOOD_SIZE)

        valid_grid = self.valid_grid  # [1, 1, gh, gw, 9]

        if self.semiring_mode == "softmax":
            scores_masked = scores.masked_fill(~valid_grid, float("-inf"))
            weights = F.softmax(scores_masked, dim=-1)  # [B, H, gh, gw, 9]
            out = torch.zeros_like(q)
            for m, (dr, dc) in enumerate(_OFFSETS_3X3):
                out = out + weights[..., m : m + 1] * v_pad[:, :, dr : dr + h_sz, dc : dc + w_sz, :]
        else:
            h_split = self.n_heads // 2
            # Heads 0..h_split-1: Tropical (max, +) in fp32 with strict -1e9 mask on out-of-grid offsets
            s_trop = scores[:, :h_split].float()
            v_trop_pad = v_pad[:, :h_split].float()
            trop_out: torch.Tensor | None = None
            for m, (dr, dc) in enumerate(_OFFSETS_3X3):
                v_slice = v_trop_pad[:, :, dr : dr + h_sz, dc : dc + w_sz, :]
                cand = v_slice + s_trop[..., m : m + 1]
                cand = cand.masked_fill(~valid_grid[..., m : m + 1], -1e9)
                trop_out = cand if trop_out is None else torch.maximum(trop_out, cand)
            assert trop_out is not None

            # Heads h_split..H-1: Unnormalized Sigmoid-Sum with strict 0.0 valid mask
            w_sig = torch.sigmoid(scores[:, h_split:]) * valid_grid.to(dtype=scores.dtype)
            sig_out = torch.zeros_like(q[:, h_split:])
            v_sig_pad = v_pad[:, h_split:]
            for m, (dr, dc) in enumerate(_OFFSETS_3X3):
                sig_out = sig_out + w_sig[..., m : m + 1] * v_sig_pad[:, :, dr : dr + h_sz, dc : dc + w_sz, :]

            out = torch.cat([trop_out.to(dtype=q.dtype), sig_out], dim=1)

        out = out.permute(0, 2, 3, 1, 4).reshape(bsz, n_tok, dim)
        return self.o_proj(out)


class Local3x3SemiringBlock(nn.Module):
    """Single 1-hop translation-equivariant local 3×3 block (Pre-RMSNorm + Semiring Attention + SwiGLU)."""

    def __init__(
        self,
        *,
        grid_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        semiring_mode: str,
    ) -> None:
        super().__init__()
        self.norm_attn = nn.RMSNorm(d_model)
        self.attn = Local3x3SemiringAttention(
            grid_size=grid_size,
            d_model=d_model,
            n_heads=n_heads,
            semiring_mode=semiring_mode,
        )
        self.norm_ffn = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x))
        x = x + self.ffn(self.norm_ffn(x))
        return x


class BaseV3MazeSolver(nn.Module):
    """Shared base class for all Track B Math v3 solvers providing param counting & strict forward contract."""

    model_name: str = "base_v3"
    is_recurrent: bool = True

    def __init__(self, cfg: TrackBV3Config) -> None:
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

    def estimate_forward_flops(self, num_steps: int = 1, *, batch_size: int = 1) -> int:
        raise NotImplementedError

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 8,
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError


class _RecallLoopBase(BaseV3MazeSolver):
    """1-layer Constant-SNR Input Recall + Coordinate-Bounded Absorbing State (`tanh`) Loop.

    Dynamics (ZERO iteration-index embeddings, ZERO absolute row/col embeddings, NO spherical `cand_norm`):
        h^(0)   = 0
        x0_norm = RMSNorm(tok_emb(grid))
        u^(r)   = W_in([h^(r), x0_norm])
        h_cand  = tanh(f_block(u^(r)))
        g^(r)   = sigmoid(W_g([h^(r), h_cand - h^(r), x0_norm]))
        h^(r+1) = (1 - g^(r)) * h^(r) + g^(r) * h_cand
    """

    def __init__(self, cfg: TrackBV3Config, *, semiring_mode: str) -> None:
        super().__init__(cfg)
        self.semiring_mode = semiring_mode
        d = cfg.recall_d_model
        self.d_model = d

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.x0_norm = nn.RMSNorm(d)
        self.in_proj = nn.Linear(2 * d, d, bias=False)
        self.block = Local3x3SemiringBlock(
            grid_size=cfg.grid_size,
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
        # Residual scaling for 1-layer core block (`1 / sqrt(2 * 1)`) + zero relative bias & open gate bias
        res_scale = 1.0 / math.sqrt(2.0)
        nn.init.zeros_(self.block.attn.rel_pos_bias)
        nn.init.normal_(self.block.attn.o_proj.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.normal_(self.block.ffn.w_down.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.zeros_(self.gate_proj.bias)

    def estimate_forward_flops(self, num_steps: int = 1, *, batch_size: int = 1) -> int:
        r = max(1, int(num_steps))
        n = self.cfg.num_tokens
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
        if grid.ndim != 3 or grid.shape[1] != self.cfg.grid_size or grid.shape[2] != self.cfg.grid_size:
            raise ValueError(
                f"Expected grid of shape [B, {self.cfg.grid_size}, {self.cfg.grid_size}], got {tuple(grid.shape)}"
            )
        flat = grid.reshape(grid.shape[0], self.cfg.num_tokens).long()
        return self.x0_norm(self.tok_emb(flat))

    def _step(
        self,
        h: torch.Tensor,
        x0_norm: torch.Tensor,
        *,
        feedback: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.in_proj(torch.cat([h, x0_norm], dim=-1))
        if feedback is not None:
            u = u + feedback
        h_cand = torch.tanh(self.block(u))
        g = torch.sigmoid(self.gate_proj(torch.cat([h, h_cand - h, x0_norm], dim=-1)))
        h_next = (1.0 - g) * h + g * h_cand
        delta_rms = (h_next - h).pow(2).mean(dim=(1, 2)).add(1e-8).sqrt()
        return h_next, delta_rms

    def _decode_logits(self, h: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        return self.out_head(self.final_norm(h)).view(bsz, self.cfg.grid_size, self.cfg.grid_size)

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
        num_steps: int = 8,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        need_trace = return_trace or (selection_mode in ("min_delta", "min_kl"))
        x0_norm = self._encode_x0(grid)
        h = torch.zeros_like(x0_norm)

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            h, delta_rms = self._step(h, x0_norm)
            if need_trace:
                logits_r = self._decode_logits(h)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt())
                if prev_logits is None:
                    kls_list.append(torch.zeros((grid.shape[0],), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r

        if not need_trace:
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Full-BPTT terminal-only randomized-horizon training (`R ~ Unif{6..14}`, ZERO `no_grad` warmup)."""
        r_total = self._sample_train_horizon(rng)
        x0_norm = self._encode_x0(grid)
        h = torch.zeros_like(x0_norm)
        for _ in range(r_total):
            h, _ = self._step(h, x0_norm)
        logits = self._decode_logits(h)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {
            "task_bce": float(loss.detach().item()),
            "total_steps": float(r_total),
        }


class SoftmaxRecallLoopMazeModel(_RecallLoopBase):
    """B2 Clean Control: 1-layer Local 3×3 Softmax + Constant-SNR Input Recall + Full-BPTT Randomized Horizon."""

    model_name: str = "softmax_recall_loop"

    def __init__(self, cfg: TrackBV3Config) -> None:
        super().__init__(cfg, semiring_mode="softmax")


class DualSemiringRecallLoopMazeModel(_RecallLoopBase):
    """B2 Protagonist: 1-layer Local 3×3 Dual-Semiring (2 Tropical + 2 Sigmoid-Sum) + Recall + Full-BPTT."""

    model_name: str = "dual_semiring_recall_loop"

    def __init__(self, cfg: TrackBV3Config) -> None:
        super().__init__(cfg, semiring_mode="dual_semiring")


# ---------------------------------------------------------------------------
# Component 3: ASCPFPotentialFlowMazeModel (Accelerated Strongly-Convex Potential Flow)
# ---------------------------------------------------------------------------


def _exact_2d_conv_spectral_norm(
    k_weight: torch.Tensor,
    grid_h: int,
    grid_w: int | None = None,
) -> torch.Tensor:
    """Exact global 2D spatial upper bound `max_omega sigma_max(K_hat(omega))` via 2D `rfft2`.

    Because zero-padded 3×3 linear convolution on an `H × W` grid embeds identically without
    wraparound into circular convolution on `(H + 2) × (W + 2)`, Parseval's Theorem guarantees
    `||K_eff * x||_2 <= ||x||_2` strictly for EVERY `x` of shape `(C_in, H, W)` when
    `K_eff = K / clamp(sigma, min=1.0)`. Adds tiny Hermitian jitter (`1e-6 * I`) to guarantee
    finite gradients even under degenerate repeated eigenvalues.
    """
    c_out, c_in, _, _ = k_weight.shape
    gh = int(grid_h)
    gw = gh if grid_w is None else int(grid_w)
    fft_h, fft_w = gh + 2, gw + 2
    kf = torch.fft.rfft2(k_weight.float(), s=(fft_h, fft_w))   # [C_out, C_in, fft_h, fft_w//2+1]
    kf = kf.permute(2, 3, 0, 1).reshape(-1, c_out, c_in)       # [F, C_out, C_in]
    if c_out >= c_in:
        gram = torch.matmul(kf.conj().transpose(-1, -2), kf)   # [F, C_in, C_in] Hermitian
        dim = c_in
    else:
        gram = torch.matmul(kf, kf.conj().transpose(-1, -2))   # [F, C_out, C_out] Hermitian
        dim = c_out
    eye = torch.eye(dim, device=gram.device, dtype=gram.dtype).unsqueeze(0)
    eigvals = torch.linalg.eigvalsh(gram + 1e-6 * eye)         # strictly positive real eigenvalues
    sigma_max = eigvals[:, -1].clamp(min=1e-12).sqrt().max()
    return sigma_max.to(dtype=k_weight.dtype)


def _stable_logcosh(x: torch.Tensor) -> torch.Tensor:
    """Overflow-free exact `log(cosh(x)) = |x| + softplus(-2|x|) - log(2)`."""
    abs_x = torch.abs(x)
    return abs_x + F.softplus(-2.0 * abs_x) - math.log(2.0)


class ASCPFPotentialFlowMazeModel(BaseV3MazeSolver):
    """B1 Protagonist: Accelerated Strongly-Convex Potential Flow (`ASCPF`).

    Potential:
        E_theta(h; x0) = (m / 2) ||h - u0||_2^2 + sum_{i,c} s0_{i,c} log(cosh((K_eff h + b0)_{i,c}))
    with exact 2D spatial operator norm `||K_eff||_2 <= 1`, `s0 in (0, 1)`, `m = 0.01`,
    step size `eta = 1 / (1 + m)`, and Nesterov momentum `beta = (sqrt(1+m) - sqrt(m)) / (sqrt(1+m) + sqrt(m))`.
    When `use_nesterov=False`, every step strictly satisfies Lyapunov descent `E(h^(r+1)) <= E(h^(r))`.
    """

    model_name: str = "ascpf_potential_flow"

    def __init__(self, cfg: TrackBV3Config, *, use_nesterov: bool | None = None) -> None:
        super().__init__(cfg)
        self.d_model = cfg.ascpf_d_model
        self.d_enc = cfg.ascpf_d_enc
        self.d_ff = cfg.ascpf_d_ff
        self.m = float(cfg.ascpf_m)
        self.eta = 1.0 / (1.0 + self.m)
        sq1m = math.sqrt(1.0 + self.m)
        sqm = math.sqrt(self.m)
        self.beta = (sq1m - sqm) / (sq1m + sqm)
        self.use_nesterov = cfg.ascpf_use_nesterov if use_nesterov is None else bool(use_nesterov)

        # Strictly pointwise 1x1 input-only translation-equivariant encoder E_theta(x0) -> (u0, b0, s0)
        # (0 pre-step hops, matching theoretical per-cell u0 = delta_S - delta_G, s0 = I_open)
        self.tok_emb = nn.Embedding(cfg.vocab_size, self.d_model)
        self.enc_proj = nn.Conv2d(self.d_model, self.d_enc, kernel_size=1, bias=True)
        self.u0_head = nn.Conv2d(self.d_enc, self.d_model, kernel_size=1, bias=True)
        self.b0_head = nn.Conv2d(self.d_enc, self.d_ff, kernel_size=1, bias=True)
        self.s0_head = nn.Conv2d(self.d_enc, self.d_ff, kernel_size=1, bias=True)

        # Local linear operator K_theta (Conv2d 3x3 without bias) & exact adjoint conv_transpose2d
        self.k_weight = nn.Parameter(torch.empty(self.d_ff, self.d_model, 3, 3))

        # Fenchel dual readout: [h^(R), s0 * tanh(K_eff(h^(R)) + b0)]
        self.readout_norm = nn.RMSNorm(self.d_model + self.d_ff)
        self.out_head = nn.Linear(self.d_model + self.d_ff, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear, nn.Conv2d)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        nn.init.normal_(self.k_weight, mean=0.0, std=0.02)

    def get_effective_kernel(
        self,
        grid_h: int | None = None,
        grid_w: int | None = None,
    ) -> torch.Tensor:
        """Return spectrally normalized 2D conv kernel `K_eff` guaranteed to satisfy `||K_eff||_2 <= 1`."""
        gh = self.cfg.grid_size if grid_h is None else int(grid_h)
        gw = gh if grid_w is None else int(grid_w)
        sigma = _exact_2d_conv_spectral_norm(self.k_weight, gh, gw)
        return self.k_weight / sigma.clamp(min=1.0)

    def apply_K(self, h: torch.Tensor, k_eff: torch.Tensor) -> torch.Tensor:
        return F.conv2d(h, k_eff, bias=None, padding=1)

    def apply_K_adjoint(self, z: torch.Tensor, k_eff: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose2d(z, k_eff, bias=None, padding=1)

    def encode_potential_params(
        self,
        grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly pointwise input-only translation-equivariant `(u0, b0, s0)` with `s0 in (0, 1)`."""
        if grid.ndim != 3:
            raise ValueError(f"Expected 3D grid [B, H, W], got {tuple(grid.shape)}")
        x0 = self.tok_emb(grid.long()).permute(0, 3, 1, 2).contiguous()  # [B, d, H, W]
        feat = F.silu(self.enc_proj(x0))
        u0 = self.u0_head(feat)
        b0 = self.b0_head(feat)
        s0 = torch.sigmoid(self.s0_head(feat))
        return u0, b0, s0

    def compute_potential_energy(
        self,
        h: torch.Tensor,
        u0: torch.Tensor,
        b0: torch.Tensor,
        s0: torch.Tensor,
        *,
        k_eff: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact strongly convex potential `E_theta(h; x0)` per maze (shape `[B]`)."""
        ke = self.get_effective_kernel(h.shape[2], h.shape[3]) if k_eff is None else k_eff
        quad = 0.5 * self.m * (h - u0).pow(2).sum(dim=(1, 2, 3))
        kh_b = self.apply_K(h, ke) + b0
        pot = (s0 * _stable_logcosh(kh_b)).sum(dim=(1, 2, 3))
        return quad + pot

    def _potential_step(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        u0: torch.Tensor,
        b0: torch.Tensor,
        s0: torch.Tensor,
        k_eff: torch.Tensor,
        *,
        feedback: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = h + self.beta * (h - h_prev) if self.use_nesterov else h
        z = s0 * torch.tanh(self.apply_K(y, k_eff) + b0)
        grad = self.m * (y - u0) + self.apply_K_adjoint(z, k_eff)
        if feedback is not None:
            grad = grad + feedback
        h_next = y - self.eta * grad
        delta_rms = (h_next - h).pow(2).mean(dim=(1, 2, 3)).add(1e-8).sqrt()
        return h_next, h, delta_rms

    def _fenchel_readout(
        self,
        h: torch.Tensor,
        b0: torch.Tensor,
        s0: torch.Tensor,
        k_eff: torch.Tensor,
    ) -> torch.Tensor:
        z_dual = s0 * torch.tanh(self.apply_K(h, k_eff) + b0)
        dual_feat = torch.cat([h, z_dual], dim=1).permute(0, 2, 3, 1).contiguous()  # [B, H, W, d + d_ff]
        return self.out_head(self.readout_norm(dual_feat)).squeeze(-1)  # [B, H, W]

    def estimate_forward_flops(self, num_steps: int = 1, *, batch_size: int = 1) -> int:
        r = max(1, int(num_steps))
        n = self.cfg.num_tokens
        d = self.d_model
        de = self.d_enc
        f = self.d_ff
        # Strictly pointwise 1x1 encoder: enc_proj + u0 + b0 + s0
        enc_flops = 2 * n * (d * de + de * (d + 2 * f))
        # Per potential step: K(y) (3x3) + K^T(z) (3x3)
        step_flops = 2 * n * (2 * 9 * d * f)
        # Fenchel dual readout: K(h) (3x3) + Linear(d+f, 1)
        readout_flops = 2 * n * (9 * d * f + (d + f))
        return int(batch_size) * (enc_flops + r * step_flops + readout_flops)

    def _sample_ascpf_schedule(self, rng: torch.Generator | None) -> tuple[int, int]:
        """50% full `(n_warm=0, k_sup=4)` + 50% `(n_warm ~ Unif{2..8}, k_sup=4)`."""
        coin = int(torch.randint(0, 2, (1,), generator=rng).item())
        if coin == 0:
            return 0, self.cfg.ascpf_k_sup
        n_warm = int(
            torch.randint(
                self.cfg.ascpf_warm_min,
                self.cfg.ascpf_warm_max + 1,
                (1,),
                generator=rng,
            ).item()
        )
        return n_warm, self.cfg.ascpf_k_sup

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 8,
        selection_mode: str = "final",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}; choose from {SELECTION_MODES}")
        r_steps = int(num_steps)
        if r_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {r_steps}")

        need_trace = return_trace or (selection_mode in ("min_delta", "min_kl"))
        u0, b0, s0 = self.encode_potential_params(grid)
        k_eff = self.get_effective_kernel(grid.shape[1], grid.shape[2])
        h = u0
        h_prev = u0

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        energies_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        for _ in range(r_steps):
            h, h_prev, delta_rms = self._potential_step(h, h_prev, u0, b0, s0, k_eff)
            if need_trace:
                logits_r = self._fenchel_readout(h, b0, s0, k_eff)
                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2, 3)).add(1e-8).sqrt())
                energies_list.append(self.compute_potential_energy(h, u0, b0, s0, k_eff=k_eff))
                if prev_logits is None:
                    kls_list.append(torch.zeros((grid.shape[0],), device=grid.device, dtype=logits_r.dtype))
                else:
                    kls_list.append(compute_consecutive_draft_kl(logits_r, prev_logits))
                prev_logits = logits_r

        if not need_trace:
            return self._fenchel_readout(h, b0, s0, k_eff)

        all_logits = torch.stack(all_logits_list, dim=1)
        step_deltas = torch.stack(deltas_list, dim=1)
        draft_kls = torch.stack(kls_list, dim=1)
        h_norms = torch.stack(h_norms_list, dim=1)
        pot_energies = torch.stack(energies_list, dim=1)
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
            potential_energies=pot_energies,
        )

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """50% full `(n_warm=0, k_sup=4)` + 50% `(n_warm ~ U[2..8], k_sup=4)`, terminal-only BCE."""
        n_warm, k_sup = self._sample_ascpf_schedule(rng)
        u0, b0, s0 = self.encode_potential_params(grid)
        k_eff = self.get_effective_kernel(grid.shape[1], grid.shape[2])

        if n_warm > 0:
            with torch.no_grad():
                h_w = u0.detach()
                h_prev_w = u0.detach()
                u0_d, b0_d, s0_d, ke_d = u0.detach(), b0.detach(), s0.detach(), k_eff.detach()
                for _ in range(n_warm):
                    h_w, h_prev_w, _ = self._potential_step(h_w, h_prev_w, u0_d, b0_d, s0_d, ke_d)
            h = h_w.detach()
            h_prev = h_prev_w.detach()
        else:
            h = u0
            h_prev = u0

        for _ in range(k_sup):
            h, h_prev, _ = self._potential_step(h, h_prev, u0, b0, s0, k_eff)

        logits = self._fenchel_readout(h, b0, s0, k_eff)
        loss = F.binary_cross_entropy_with_logits(logits, target_mask.to(dtype=logits.dtype))
        return loss, {
            "task_bce": float(loss.detach().item()),
            "warmup_steps": float(n_warm),
            "sup_steps": float(k_sup),
            "total_steps": float(n_warm + k_sup),
        }


# ---------------------------------------------------------------------------
# Component 4: LocalRelationalEnergyVerifier & PD-RelE Closed-Loop Wrapper
# ---------------------------------------------------------------------------


def generate_crisp_negatives(
    y_true: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
    flip_ks: tuple[int, ...] = (1, 2, 4, 8),
    online_drafts: torch.Tensor | None = None,
    use_crisp_flips: bool = True,
) -> dict[str, Any]:
    """Domain-agnostic crisp negative generator operating strictly on binary masks `y_true: [B, H, W]`.

    ZERO hardcoded maze logic (never inspects walls, start, goal, or connectivity):
      - Nested cumulative `k`-bit flips (`k in {1, 2, 4, 8}`, strictly ordered Hamming defects `1 < 2 < 4 < 8`);
      - Random 1-cell cardinal spatial shift of `y_true`;
      - All-zeros mask;
      - Optional detached binarized online solver drafts `(probs > 0.5).float()`.

    When `use_crisp_flips=False` (Stage 3a ablation), omits crisp `k`-bit flips & 1-cell shifts and
    generates soft blurred corruptions instead to directly test the entropy-deconfounding claim.
    """
    bsz, h_sz, w_sz = y_true.shape
    n_tok = h_sz * w_sz
    device = y_true.device
    dtype = y_true.dtype
    y_f = y_true.to(dtype=dtype)

    negatives: list[torch.Tensor] = []
    nested_flips: list[tuple[int, torch.Tensor]] = []

    if use_crisp_flips:
        # 1) Nested cumulative random k-bit flips (exact crisp binary, strictly ordered Hamming distance)
        rand_scores = torch.rand((bsz, n_tok), generator=rng, device="cpu").to(device=device)
        perm_idx = rand_scores.argsort(dim=1)  # [B, N] distinct indices per instance
        y_flat = y_f.reshape(bsz, n_tok)
        for k in sorted(flip_ks):
            k_eff = min(int(k), n_tok)
            flip_mask = torch.zeros((bsz, n_tok), device=device, dtype=dtype)
            flip_mask.scatter_(1, perm_idx[:, :k_eff], 1.0)
            y_flip = torch.abs(y_flat - flip_mask).view(bsz, h_sz, w_sz)
            negatives.append(y_flip)
            nested_flips.append((k_eff, y_flip))

        # 2) Random 1-cell cardinal spatial shift (zero-padded)
        shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dir_choices = torch.randint(0, 4, (bsz,), generator=rng, device="cpu").tolist()
        y_shifted = torch.zeros_like(y_f)
        for b, d_idx in enumerate(dir_choices):
            dr, dc = shifts[int(d_idx)]
            src_r = slice(max(0, -dr), h_sz - max(0, dr))
            dst_r = slice(max(0, dr), h_sz - max(0, -dr))
            src_c = slice(max(0, -dc), w_sz - max(0, dc))
            dst_c = slice(max(0, dc), w_sz - max(0, -dc))
            y_shifted[b, dst_r, dst_c] = y_f[b, src_r, src_c]
        negatives.append(y_shifted)

        # 3) All-zeros crisp mask
        negatives.append(torch.zeros_like(y_f))
    else:
        # Ablation: soft blurred / noisy non-crisp negatives only (no crisp k-bit flips or shifts)
        for alpha in (0.15, 0.35, 0.55, 0.75):
            noise = torch.rand((bsz, h_sz, w_sz), generator=rng, device="cpu").to(device=device, dtype=dtype)
            y_soft = (1.0 - alpha) * y_f + alpha * noise
            negatives.append(y_soft)

    if online_drafts is not None:
        draft_in = (online_drafts.detach() > 0.5).to(dtype=dtype) if use_crisp_flips else online_drafts.detach().to(dtype=dtype)
        negatives.append(draft_in)

    return {
        "negatives": negatives,
        "nested_flips": nested_flips,
    }


class LocalRelationalEnergyVerifier(nn.Module):
    """Domain-agnostic 1-hop output-space relational energy verifier `E_theta(y_hat, x0)`.

    Strict invariants:
      - Takes ONLY `(y_hat in [0, 1]^{B x H x W}, grid in {0..V-1}^{B x H x W})`.
      - ZERO hidden state `h^(r)`, ZERO absolute row/col coordinates, ZERO step index `r`, ZERO maze rules!
      - 1 translation-equivariant `Local3x32DAttention` block + 2-layer SwiGLU -> `phi(i) = softplus(.)^2 >= 0`.
      - Total energy `E(y_hat, x0) = sum_i phi(i) + mu * sum_i y_hat_i` (`mu = 0.005` parsimony term).
    """

    def __init__(self, cfg: TrackBV3Config, *, mu: float | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.mu = cfg.verifier_mu if mu is None else float(mu)
        de = cfg.verifier_d_model

        self.in_proj = nn.Linear(1 + cfg.vocab_size, de, bias=True)
        attn_cfg = TrackBModelConfig(
            grid_size=cfg.grid_size,
            vocab_size=cfg.vocab_size,
            d_model=de,
            n_heads=cfg.verifier_n_heads,
            core_layers=1,
        )
        self.norm_attn = nn.RMSNorm(de)
        self.local_attn = Local3x32DAttention(attn_cfg)
        self.norm_ffn1 = nn.RMSNorm(de)
        self.ffn1 = SwiGLU(de, cfg.verifier_d_ff)
        self.norm_ffn2 = nn.RMSNorm(de)
        self.ffn2 = SwiGLU(de, cfg.verifier_d_ff)
        self.final_norm = nn.RMSNorm(de)
        self.phi_head = nn.Linear(de, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        nn.init.zeros_(self.local_attn.rel_pos_bias)
        res_scale = 1.0 / math.sqrt(6.0)
        nn.init.normal_(self.local_attn.o_proj.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.normal_(self.ffn1.w_down.weight, mean=0.0, std=0.02 * res_scale)
        nn.init.normal_(self.ffn2.w_down.weight, mean=0.0, std=0.02 * res_scale)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, y_hat: torch.Tensor, grid: torch.Tensor) -> VerifierOutput:
        if y_hat.shape != grid.shape or y_hat.ndim != 3:
            raise ValueError(f"Expected matching [B, H, W] tensors; got y_hat={tuple(y_hat.shape)}, grid={tuple(grid.shape)}")
        bsz, h_sz, w_sz = y_hat.shape
        n_tok = h_sz * w_sz
        y_f = y_hat.to(dtype=self.in_proj.weight.dtype)
        x0_oh = F.one_hot(grid.long(), num_classes=self.cfg.vocab_size).to(dtype=y_f.dtype)  # [B, H, W, V]
        inp = torch.cat([y_f.unsqueeze(-1), x0_oh], dim=-1).view(bsz, n_tok, 1 + self.cfg.vocab_size)

        x = self.in_proj(inp)
        x = x + self.local_attn(self.norm_attn(x))
        x = x + self.ffn1(self.norm_ffn1(x))
        x = x + self.ffn2(self.norm_ffn2(x))
        phi_raw = self.phi_head(self.final_norm(x)).view(bsz, h_sz, w_sz)
        phi = F.softplus(phi_raw).pow(2)  # strictly >= 0

        energy = phi.sum(dim=(1, 2)) + self.mu * y_f.sum(dim=(1, 2))
        return VerifierOutput(energy=energy, phi=phi)

    def compute_verifier_loss(
        self,
        y_true: torch.Tensor,
        grid: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        online_drafts: torch.Tensor | None = None,
        use_crisp_flips: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Zero-anchoring + defect-calibrated margin + pairwise nested k-flip ordering loss."""
        y_f = y_true.to(dtype=self.in_proj.weight.dtype)
        pos_out = self.forward(y_f, grid)
        # 1) Zero-anchoring on ground-truth y*
        anchor_loss = pos_out.phi.pow(2).mean()

        gen = generate_crisp_negatives(
            y_f,
            rng=rng,
            online_drafts=online_drafts,
            use_crisp_flips=use_crisp_flips,
        )
        neg_list: list[torch.Tensor] = gen["negatives"]
        nested_flips: list[tuple[int, torch.Tensor]] = gen["nested_flips"]

        # 2) Defect-calibrated margin loss for each negative
        margin_losses: list[torch.Tensor] = []
        nested_energies: list[tuple[int, torch.Tensor]] = []
        nested_ids = {id(t): k for k, t in nested_flips}

        for y_neg in neg_list:
            neg_out = self.forward(y_neg, grid)
            defect = torch.abs(y_neg - y_f).sum(dim=(1, 2))  # [B] L1 / Hamming defect
            valid_neg = (defect > 1e-6).to(dtype=y_f.dtype)
            target_margin = self.cfg.verifier_margin_m0 * torch.log1p(defect)
            gap = neg_out.energy - pos_out.energy
            m_loss = F.relu(target_margin - gap).pow(2) * valid_neg
            margin_losses.append(m_loss.sum() / valid_neg.sum().clamp(min=1.0))
            if id(y_neg) in nested_ids:
                nested_energies.append((nested_ids[id(y_neg)], neg_out.energy))

        margin_loss = (
            torch.stack(margin_losses).mean()
            if margin_losses
            else torch.zeros((), device=grid.device, dtype=y_f.dtype)
        )

        # 3) Pairwise nested k-flip ordering loss (`k_a < k_b => E(y^(k_b)) > E(y^(k_a))`)
        order_losses: list[torch.Tensor] = []
        for a in range(len(nested_energies)):
            ka, ea = nested_energies[a]
            for b in range(a + 1, len(nested_energies)):
                kb, eb = nested_energies[b]
                req_gap = self.cfg.verifier_order_m * (math.log1p(kb) - math.log1p(ka))
                order_losses.append(F.relu(req_gap - (eb - ea)).pow(2).mean())

        order_loss = (
            torch.stack(order_losses).mean()
            if order_losses
            else torch.zeros((), device=grid.device, dtype=y_f.dtype)
        )

        total_loss = anchor_loss + margin_loss + order_loss
        return total_loss, {
            "anchor_loss": float(anchor_loss.detach().item()),
            "margin_loss": float(margin_loss.detach().item()),
            "order_loss": float(order_loss.detach().item()),
            "pos_energy_mean": float(pos_out.energy.detach().mean().item()),
        }


class PDRelEClosedLoopWrapper(nn.Module):
    """Augmented Lagrangian Primal-Dual Closed-Loop Escape (`PD-RelE`) + Best-of-K Verifier Selection.

    Strictly detaches verifier parameters `theta_E` from solver task loss:
      - Computes exact `g_PD = d/d(y_hat) [sum_i (1 + lambda_i) phi_i(y_hat, x0) + mu sum_i y_hat_i]`
        using `torch.autograd.grad(..., inputs=(y_var,), only_inputs=True)` so ZERO gradient ever
        accumulates on `verifier.parameters()`.
      - Projects detached 4-channel feedback `[y_hat, log(1+v), log(1+lambda), tanh(g_PD)]` via
        zero-initialized `W_fb` into step `r + 1`.
    """

    def __init__(
        self,
        solver: BaseV3MazeSolver,
        verifier: LocalRelationalEnergyVerifier,
        cfg: TrackBV3Config,
        *,
        eta_lambda: float | None = None,
    ) -> None:
        super().__init__()
        self.solver = solver
        self.verifier = verifier
        self.cfg = cfg
        self.eta_lambda = cfg.pd_eta_lambda if eta_lambda is None else float(eta_lambda)
        self.gamma_lambda = float(cfg.pd_gamma_lambda)
        self.lambda_max = float(cfg.pd_lambda_max)

        # Freeze verifier parameters strictly so solver optimization can NEVER mutate or hack theta_E
        for p in self.verifier.parameters():
            p.requires_grad_(False)

        fb_dim = solver.d_model  # type: ignore[attr-defined]
        self.W_fb = nn.Linear(4, fb_dim, bias=False)
        nn.init.zeros_(self.W_fb.weight)

    def _compute_primal_dual_feedback(
        self,
        logits_r: torch.Tensor,
        grid: torch.Tensor,
        lam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute detached `(c_4ch [B, H, W, 4], lam_next [B, H, W], binary_energy [B])` with 0 grad into verifier.

        Smooth differentiable gradient `g_pd` is evaluated on soft `probs_r = sigmoid(logits_r)`, while
        step/restart selection energy `binary_energy` is scored strictly on crisp binarized drafts
        `(logits_r > 0.0).float()` so fuzzy early drafts cannot exploit low-energy pockets.
        """
        probs_r = torch.sigmoid(logits_r.detach())
        with torch.enable_grad():
            y_var = probs_r.requires_grad_(True)
            v_out = self.verifier(y_var, grid)
            v_cell = v_out.phi.detach()
            lam_next = (self.gamma_lambda * lam + self.eta_lambda * v_cell).clamp(0.0, self.lambda_max)
            aug_obj = ((1.0 + lam_next) * v_out.phi).sum() + self.verifier.mu * y_var.sum()
            (g_pd,) = torch.autograd.grad(
                aug_obj,
                (y_var,),
                create_graph=False,
                retain_graph=False,
                only_inputs=True,
            )

        with torch.no_grad():
            bin_r = (logits_r.detach() > 0.0).to(dtype=probs_r.dtype)
            e_ver_bin = self.verifier(bin_r, grid).energy.detach()

        c_4ch = torch.stack(
            [
                probs_r.detach(),
                torch.log1p(v_cell),
                torch.log1p(lam_next),
                torch.tanh(g_pd.detach()),
            ],
            dim=-1,
        ).detach()
        return c_4ch, lam_next.detach(), e_ver_bin

    def _project_feedback(self, c_4ch: torch.Tensor) -> torch.Tensor:
        fb = self.W_fb(c_4ch)  # [B, H, W, D]
        if isinstance(self.solver, ASCPFPotentialFlowMazeModel):
            return fb.permute(0, 3, 1, 2).contiguous()  # [B, D, H, W]
        return fb.reshape(c_4ch.shape[0], self.cfg.num_tokens, -1)  # [B, N, D]

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 8,
        selection_mode: str = "verifier_best",
        return_trace: bool = False,
    ) -> torch.Tensor | V3ForwardOutput:
        if selection_mode not in ("final", "verifier_best", "min_delta", "min_kl"):
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}")
        r_steps = int(num_steps)
        bsz, h_sz, w_sz = grid.shape
        device = grid.device

        lam = torch.zeros((bsz, h_sz, w_sz), device=device, dtype=self.W_fb.weight.dtype)
        fb: torch.Tensor | None = None

        all_logits_list: list[torch.Tensor] = []
        deltas_list: list[torch.Tensor] = []
        kls_list: list[torch.Tensor] = []
        h_norms_list: list[torch.Tensor] = []
        v_energies_list: list[torch.Tensor] = []
        pot_energies_list: list[torch.Tensor] = []
        prev_logits: torch.Tensor | None = None

        if isinstance(self.solver, _RecallLoopBase):
            x0_norm = self.solver._encode_x0(grid)
            h = torch.zeros_like(x0_norm)
            for step_i in range(r_steps):
                h, delta_rms = self.solver._step(h, x0_norm, feedback=fb)
                logits_r = self.solver._decode_logits(h)
                c_4ch, lam, e_ver_bin = self._compute_primal_dual_feedback(logits_r, grid, lam)
                if step_i + 1 < r_steps:
                    fb = self._project_feedback(c_4ch)

                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2)).add(1e-8).sqrt())
                v_energies_list.append(e_ver_bin)
                kls_list.append(
                    torch.zeros((bsz,), device=device, dtype=logits_r.dtype)
                    if prev_logits is None
                    else compute_consecutive_draft_kl(logits_r, prev_logits)
                )
                prev_logits = logits_r
        elif isinstance(self.solver, ASCPFPotentialFlowMazeModel):
            u0, b0, s0 = self.solver.encode_potential_params(grid)
            k_eff = self.solver.get_effective_kernel(h_sz, w_sz)
            h = u0
            h_prev = u0
            for step_i in range(r_steps):
                h, h_prev, delta_rms = self.solver._potential_step(h, h_prev, u0, b0, s0, k_eff, feedback=fb)
                logits_r = self.solver._fenchel_readout(h, b0, s0, k_eff)
                c_4ch, lam, e_ver_bin = self._compute_primal_dual_feedback(logits_r, grid, lam)
                if step_i + 1 < r_steps:
                    fb = self._project_feedback(c_4ch)

                all_logits_list.append(logits_r)
                deltas_list.append(delta_rms)
                h_norms_list.append(h.pow(2).mean(dim=(1, 2, 3)).add(1e-8).sqrt())
                v_energies_list.append(e_ver_bin)
                pot_energies_list.append(self.solver.compute_potential_energy(h, u0, b0, s0, k_eff=k_eff))
                kls_list.append(
                    torch.zeros((bsz,), device=device, dtype=logits_r.dtype)
                    if prev_logits is None
                    else compute_consecutive_draft_kl(logits_r, prev_logits)
                )
                prev_logits = logits_r
        else:
            raise TypeError(f"Unsupported solver type for PDRelEClosedLoopWrapper: {type(self.solver)}")

        all_logits = torch.stack(all_logits_list, dim=1)
        step_deltas = torch.stack(deltas_list, dim=1)
        draft_kls = torch.stack(kls_list, dim=1)
        h_norms = torch.stack(h_norms_list, dim=1)
        v_energies = torch.stack(v_energies_list, dim=1)
        pot_energies = torch.stack(pot_energies_list, dim=1) if pot_energies_list else None

        if selection_mode == "verifier_best":
            best_idx = v_energies.argmin(dim=1)
            selected_logits = all_logits[torch.arange(bsz, device=device), best_idx]
            selected_steps = best_idx + 1
        else:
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
            potential_energies=pot_energies,
            verifier_energies=v_energies,
        )

    @torch.no_grad()
    def forward_best_of_k(
        self,
        grid: torch.Tensor,
        *,
        num_steps: int = 16,
        num_restarts: int = 4,
        eta_scales: tuple[float, ...] | None = None,
    ) -> V3ForwardOutput:
        """Best-of-K deterministic binarized-verifier restart selection with full trace consistency."""
        k_restarts = max(1, int(num_restarts))
        if eta_scales is not None and len(eta_scales) >= k_restarts:
            scales = tuple(float(s) for s in eta_scales[:k_restarts])
        elif k_restarts == 1:
            scales = (0.0,)
        elif k_restarts == 4 and eta_scales is None:
            scales = (0.0, 0.5, 1.0, 2.0)
        else:
            # Arbitrary K >= 2: 0.0 (passive baseline) + evenly spaced positive scales up to 2.0
            pos_scales = [0.5 + 1.5 * i / float(max(1, k_restarts - 2)) for i in range(k_restarts - 1)]
            scales = (0.0, *pos_scales)

        orig_eta = self.eta_lambda
        best_out: V3ForwardOutput | None = None
        best_e: torch.Tensor | None = None
        bsz = grid.shape[0]
        device = grid.device

        try:
            for sc in scales:
                self.eta_lambda = orig_eta * float(sc)
                out_k = self.forward(grid, num_steps=num_steps, selection_mode="verifier_best", return_trace=True)
                assert isinstance(out_k, V3ForwardOutput) and out_k.verifier_energies is not None
                idx_k = out_k.selected_steps - 1
                e_k = out_k.verifier_energies[torch.arange(bsz, device=device), idx_k]
                if best_out is None or best_e is None:
                    best_out = V3ForwardOutput(
                        logits=out_k.logits.clone(),
                        final_logits=out_k.final_logits.clone(),
                        all_logits=out_k.all_logits.clone(),
                        selected_steps=out_k.selected_steps.clone(),
                        step_deltas=out_k.step_deltas.clone(),
                        draft_kls=out_k.draft_kls.clone(),
                        h_norms=out_k.h_norms.clone(),
                        potential_energies=out_k.potential_energies.clone() if out_k.potential_energies is not None else None,
                        verifier_energies=out_k.verifier_energies.clone(),
                    )
                    best_e = e_k.clone()
                else:
                    improve = e_k < best_e
                    imp_2d = improve.view(bsz, 1)
                    imp_3d = improve.view(bsz, 1, 1)
                    imp_4d = improve.view(bsz, 1, 1, 1)
                    best_e = torch.where(improve, e_k, best_e)
                    best_out.logits = torch.where(imp_3d, out_k.logits, best_out.logits)
                    best_out.final_logits = torch.where(imp_3d, out_k.final_logits, best_out.final_logits)
                    best_out.all_logits = torch.where(imp_4d, out_k.all_logits, best_out.all_logits)
                    best_out.selected_steps = torch.where(improve, out_k.selected_steps, best_out.selected_steps)
                    best_out.step_deltas = torch.where(imp_2d, out_k.step_deltas, best_out.step_deltas)
                    best_out.draft_kls = torch.where(imp_2d, out_k.draft_kls, best_out.draft_kls)
                    best_out.h_norms = torch.where(imp_2d, out_k.h_norms, best_out.h_norms)
                    assert best_out.verifier_energies is not None
                    best_out.verifier_energies = torch.where(imp_2d, out_k.verifier_energies, best_out.verifier_energies)
                    if best_out.potential_energies is not None and out_k.potential_energies is not None:
                        best_out.potential_energies = torch.where(
                            imp_2d, out_k.potential_energies, best_out.potential_energies
                        )
        finally:
            self.eta_lambda = orig_eta
        assert best_out is not None
        return best_out

    def compute_loss(
        self,
        grid: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train solver + `W_fb` with detached primal-dual feedback (ZERO gradient into `verifier`).

        Respects exact `n_warm` detach parity when wrapping `ASCPFPotentialFlowMazeModel`.
        """
        bsz, h_sz, w_sz = grid.shape
        device = grid.device

        if isinstance(self.solver, _RecallLoopBase):
            r_total = self.solver._sample_train_horizon(rng)
            out = self.forward(grid, num_steps=r_total, selection_mode="final", return_trace=True)
            assert isinstance(out, V3ForwardOutput)
            loss = F.binary_cross_entropy_with_logits(out.final_logits, target_mask.to(dtype=out.final_logits.dtype))
            return loss, {
                "task_bce": float(loss.detach().item()),
                "total_steps": float(r_total),
            }

        if isinstance(self.solver, ASCPFPotentialFlowMazeModel):
            n_warm, k_sup = self.solver._sample_ascpf_schedule(rng)
            u0, b0, s0 = self.solver.encode_potential_params(grid)
            k_eff = self.solver.get_effective_kernel(h_sz, w_sz)
            lam = torch.zeros((bsz, h_sz, w_sz), device=device, dtype=self.W_fb.weight.dtype)
            fb: torch.Tensor | None = None

            if n_warm > 0:
                with torch.no_grad():
                    h_w = u0.detach()
                    h_prev_w = u0.detach()
                    u0_d, b0_d, s0_d, ke_d = u0.detach(), b0.detach(), s0.detach(), k_eff.detach()
                    for _ in range(n_warm):
                        h_w, h_prev_w, _ = self.solver._potential_step(h_w, h_prev_w, u0_d, b0_d, s0_d, ke_d, feedback=fb)
                        logits_w = self.solver._fenchel_readout(h_w, b0_d, s0_d, ke_d)
                        c_w, lam, _ = self._compute_primal_dual_feedback(logits_w, grid, lam)
                        fb = self._project_feedback(c_w).detach()
                h = h_w.detach()
                h_prev = h_prev_w.detach()
                lam = lam.detach()
                fb = fb.detach() if fb is not None else None
            else:
                h = u0
                h_prev = u0

            for step_j in range(k_sup):
                h, h_prev, _ = self.solver._potential_step(h, h_prev, u0, b0, s0, k_eff, feedback=fb)
                logits_j = self.solver._fenchel_readout(h, b0, s0, k_eff)
                if step_j + 1 < k_sup:
                    c_j, lam, _ = self._compute_primal_dual_feedback(logits_j, grid, lam)
                    fb = self._project_feedback(c_j)

            loss = F.binary_cross_entropy_with_logits(logits_j, target_mask.to(dtype=logits_j.dtype))
            return loss, {
                "task_bce": float(loss.detach().item()),
                "warmup_steps": float(n_warm),
                "sup_steps": float(k_sup),
                "total_steps": float(n_warm + k_sup),
            }

        raise TypeError(f"Unsupported solver type for PDRelEClosedLoopWrapper: {type(self.solver)}")


def build_v3_solver(model_name: str, cfg: TrackBV3Config | None = None, **overrides: Any) -> BaseV3MazeSolver:
    """Factory constructing any of the 3 Track B Math v3 solver arms."""
    if cfg is None:
        cfg = TrackBV3Config(**overrides)
    elif overrides:
        base = {f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()}
        base.update(overrides)
        cfg = TrackBV3Config(**base)

    if model_name == "softmax_recall_loop":
        return SoftmaxRecallLoopMazeModel(cfg)
    if model_name == "dual_semiring_recall_loop":
        return DualSemiringRecallLoopMazeModel(cfg)
    if model_name == "ascpf_potential_flow":
        return ASCPFPotentialFlowMazeModel(cfg)
    raise ValueError(f"Unknown Track B v3 solver {model_name!r}; choose from {TRACK_B_V3_SOLVERS}")


def audit_v3_parity(
    cfg: TrackBV3Config | None = None,
    *,
    eval_depths: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 64),
) -> dict[str, Any]:
    """Audit exact parameter parity (< 5% spread; 0 diff between recall arms), FLOPs, and receptive radius."""
    cfg = TrackBV3Config() if cfg is None else cfg
    solvers = {name: build_v3_solver(name, cfg) for name in TRACK_B_V3_SOLVERS}
    ref_non_emb = solvers["softmax_recall_loop"].count_params(exclude_embeddings=True)
    ref_total = solvers["softmax_recall_loop"].count_params(exclude_embeddings=False)

    summary: dict[str, Any] = {}
    for name, m in solvers.items():
        p = m.param_summary()
        # Recall arms: 1-layer 3x3 per step => radius R; ASCPF: pointwise enc + (K, K^T) per step + K readout => 2R + 1
        radius_map = {
            str(r): (2 * int(r) + 1 if name == "ascpf_potential_flow" else int(r))
            for r in eval_depths
        }
        summary[name] = {
            "params": p,
            "total_param_ratio_vs_softmax": round(p["total"] / float(ref_total), 4),
            "non_emb_param_ratio_vs_softmax": round(p["non_emb"] / float(ref_non_emb), 4),
            "flops_by_depth": {str(r): m.estimate_forward_flops(num_steps=r) for r in eval_depths},
            "receptive_radius_by_depth": radius_map,
        }
    verifier = LocalRelationalEnergyVerifier(cfg)
    summary["local_rel_energy_verifier"] = {
        "params": {"total": verifier.count_params()},
    }
    return summary


__all__ = [
    "TRACK_B_V3_SOLVERS",
    "TrackBV3Config",
    "V3ForwardOutput",
    "VerifierOutput",
    "Local3x3SemiringAttention",
    "Local3x3SemiringBlock",
    "BaseV3MazeSolver",
    "SoftmaxRecallLoopMazeModel",
    "DualSemiringRecallLoopMazeModel",
    "ASCPFPotentialFlowMazeModel",
    "generate_crisp_negatives",
    "LocalRelationalEnergyVerifier",
    "PDRelEClosedLoopWrapper",
    "build_v3_solver",
    "audit_v3_parity",
    "split_weight_decay_params",
]
