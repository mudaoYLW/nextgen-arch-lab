"""Strictly `no-SL` 23-dim Observable Physical State Extractor for `A11` World Model.

Extracts a compact, domain-exact 23-dimensional observable physical state vector from either:
  - Pad-free GPU `SparsePackedBatch` (`extract_phys_packed(pb) -> [B, 23]`), or
  - Dense padded `ppo.e2e.net.TokenBatch` (`extract_phys_dense(b) -> [N, 23]`).

Strict `no-SL` guarantee:
  Neither extractor EVER reads any privileged (`PRIV`) tensor (`pcat`, `pcont`, `psec`, `ppad`,
  `ppool_*`, `vcu`, `h_dst`, `p_dst`). Every feature is purely student-observable and sourced
  directly from `ppo.e2e.contracts`'s frozen column tables:
    - [0..9]   RUNCTX token (position 0 of every row):
                 R_HP_FRAC, R_HP, R_MAXHP, R_GOLD, R_DECK,
                 R_DECK_UPG, R_RELICS, R_POTIONS, R_FLOOR, R_IN_COMBAT
    - [10..18] STATE section token (combat rows; exact 0 on OOC rows):
                 BLOCK, ENERGY, ROUND, N_HAND, N_DRAW,
                 N_DISC, N_EXH, INCOMING, UNBLOCKED
    - [19..22] Summed across ENEMY section tokens per row:
                 sum(E_HP), sum(E_BLOCK), sum(E_ALIVE) / 4.0, sum(E_TOT)

Also provides `compute_phys_deltas` for trajectory transition targets with strict episode-done
boundary masking so cross-episode jumps never leak into world-model supervision.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

import torch
from torch._subclasses.fake_tensor import is_fake

from ppo.e2e import contracts as C
from ppo.e2e import net as e2e_net

from .packed_types import SparsePackedBatch


# =============================================================================
# Frozen Contract Indices (Strictly Observable — Zero PRIV Columns!)
# =============================================================================

SEC_RUNCTX: Final[int] = int(C.SEC["RUNCTX"])
SEC_STATE: Final[int] = int(C.SEC["STATE"])
SEC_ENEMY: Final[int] = int(C.SEC["ENEMY"])

PHYS_RUNCTX_NAMES: Final[tuple[str, ...]] = (
    "R_HP_FRAC",
    "R_HP",
    "R_MAXHP",
    "R_GOLD",
    "R_DECK",
    "R_DECK_UPG",
    "R_RELICS",
    "R_POTIONS",
    "R_FLOOR",
    "R_IN_COMBAT",
)

PHYS_STATE_NAMES: Final[tuple[str, ...]] = (
    "BLOCK",
    "ENERGY",
    "ROUND",
    "N_HAND",
    "N_DRAW",
    "N_DISC",
    "N_EXH",
    "INCOMING",
    "UNBLOCKED",
)

PHYS_ENEMY_RAW_NAMES: Final[tuple[str, ...]] = (
    "E_HP",
    "E_BLOCK",
    "E_ALIVE",
    "E_TOT",
)

PHYS_ENEMY_NAMES: Final[tuple[str, ...]] = (
    "SUM_E_HP",
    "SUM_E_BLOCK",
    "SUM_E_ALIVE_NORM",
    "SUM_E_TOT",
)

PHYS_NAMES: Final[tuple[str, ...]] = (
    PHYS_RUNCTX_NAMES + PHYS_STATE_NAMES + PHYS_ENEMY_NAMES
)
PHYS_DIM: Final[int] = len(PHYS_NAMES)  # 23
assert PHYS_DIM == 23

PHYS_IDX: Final[dict[str, int]] = {name: i for i, name in enumerate(PHYS_NAMES)}

RUNCTX_CONT_COLS: Final[tuple[int, ...]] = tuple(int(C.XF[n]) for n in PHYS_RUNCTX_NAMES)
STATE_CONT_COLS: Final[tuple[int, ...]] = tuple(int(C.SCTX_C[n]) for n in PHYS_STATE_NAMES)
ENEMY_CONT_COLS: Final[tuple[int, ...]] = tuple(int(C.SCTX_C[n]) for n in PHYS_ENEMY_RAW_NAMES)
ENEMY_SCALE: Final[tuple[float, ...]] = (1.0, 1.0, 0.25, 1.0)  # sum(E_ALIVE) / 4.0


@lru_cache(maxsize=16)
def _cached_col_tensors(
    device_str: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-device cached index & scale tensors (avoids per-step H2D copies in CUDA Graphs)."""
    dev = torch.device(device_str)
    return (
        torch.tensor(RUNCTX_CONT_COLS, dtype=torch.long, device=dev),
        torch.tensor(STATE_CONT_COLS, dtype=torch.long, device=dev),
        torch.tensor(ENEMY_CONT_COLS, dtype=torch.long, device=dev),
        torch.tensor(ENEMY_SCALE, dtype=torch.float32, device=dev),
    )


def _get_col_tensors(
    ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if torch.compiler.is_compiling() or is_fake(ref):
        dev = ref.device
        return (
            torch.tensor(RUNCTX_CONT_COLS, dtype=torch.long, device=dev),
            torch.tensor(STATE_CONT_COLS, dtype=torch.long, device=dev),
            torch.tensor(ENEMY_CONT_COLS, dtype=torch.long, device=dev),
            torch.tensor(ENEMY_SCALE, dtype=torch.float32, device=dev),
        )
    return _cached_col_tensors(str(ref.device))


# =============================================================================
# Packed & Dense Observable Physical State Extractors
# =============================================================================


# Safe finite clamp neutralizing sts2_rs invincible-enemy sentinels (SetMaxAndCurrentHp(999999999)
# -> E_HP = 5,000,000) while leaving all normal STS2 fights (<= 1,000 HP/enemy, <= 1,500 Gold) untouched!
PHYS_CLIP: Final[float] = 5.0


def extract_phys_packed(pb: SparsePackedBatch) -> torch.Tensor:
    """Extract `[B, 23]` fp32 observable physical state from `SparsePackedBatch`.

    Zero CPU-GPU sync, zero dynamic `.nonzero()`, and CUDA-Graph / `torch.compile` friendly.
    Also safely ignores any trailing dummy tokens if given a dummy-tail bucketed batch whose
    `cu` has length `>= pb.n_real + 1`. Never touches any `PRIV` field.
    """
    B = int(pb.n_real)
    dev = pb.cont.device
    if B == 0:
        return pb.cont.new_zeros((0, PHYS_DIM), dtype=torch.float32)

    runctx_cols, state_cols, enemy_cols, enemy_scale = _get_col_tensors(pb.cont)
    with torch.autocast(dev.type, enabled=False):
        cont = torch.nan_to_num(pb.cont.float(), nan=0.0, posinf=PHYS_CLIP, neginf=-PHYS_CLIP)
        sec = pb.sec            # [N_tok]
        cu = pb.cu[: B + 1]     # [B + 1] int32
        n_tok = cont.shape[0]

        # 1. RUNCTX (token 0 of each row, at packed index cu[0..B-1]) — 10 dims
        runctx_idx = cu[:B].long()
        runctx_valid = (sec.index_select(0, runctx_idx) == SEC_RUNCTX).float().unsqueeze(-1)
        runctx_feat = (
            cont.index_select(0, runctx_idx).index_select(1, runctx_cols).clamp(-PHYS_CLIP, PHYS_CLIP)
            * runctx_valid
        )

        # Map every packed token to its owning row in [0..B-1] via pure-GPU searchsorted.
        # Any trailing dummy tokens (tok_idx >= cu[B]) map to sentinel row B and are sliced off!
        tok_idx = torch.arange(n_tok, device=dev, dtype=cu.dtype)
        row_of_tok = torch.searchsorted(cu[1:], tok_idx, right=True).clamp_(max=B).long()
        valid_tok = tok_idx < cu[B]

        # 2. STATE section token (1 on combat rows, 0 on OOC rows) — 9 dims
        state_mask = ((sec == SEC_STATE) & valid_tok).float().unsqueeze(-1)
        state_buf = cont.new_zeros((B + 1, len(STATE_CONT_COLS)), dtype=torch.float32)
        state_buf.index_add_(
            0, row_of_tok, cont.index_select(1, state_cols).clamp(-PHYS_CLIP, PHYS_CLIP) * state_mask
        )
        state_feat = state_buf[:B].clamp(-PHYS_CLIP, PHYS_CLIP)

        # 3. ENEMY section tokens (per-token clamped before sum; E_ALIVE scaled by 1/4) — 4 dims
        enemy_mask = ((sec == SEC_ENEMY) & valid_tok).float().unsqueeze(-1)
        enemy_buf = cont.new_zeros((B + 1, len(ENEMY_CONT_COLS)), dtype=torch.float32)
        enemy_buf.index_add_(
            0, row_of_tok, cont.index_select(1, enemy_cols).clamp(-PHYS_CLIP, PHYS_CLIP) * enemy_mask
        )
        enemy_feat = (enemy_buf[:B] * enemy_scale).clamp(-PHYS_CLIP, PHYS_CLIP)

        return torch.cat([runctx_feat, state_feat, enemy_feat], dim=-1)


def extract_phys_dense(b: e2e_net.TokenBatch) -> torch.Tensor:
    """Extract `[N, 23]` fp32 observable physical state from dense `e2e_net.TokenBatch`.

    Produces exact parity (`< 1e-6`) with `extract_phys_packed` on all real rows and exact
    zeros on any padded trailing rows (`row >= b.n_real`). Never touches any `PRIV` field.
    """
    N = int(b.cont.shape[0])
    dev = b.cont.device
    if N == 0:
        return b.cont.new_zeros((0, PHYS_DIM), dtype=torch.float32)

    runctx_cols, state_cols, enemy_cols, enemy_scale = _get_col_tensors(b.cont)
    with torch.autocast(dev.type, enabled=False):
        cont = torch.nan_to_num(b.cont.float(), nan=0.0, posinf=PHYS_CLIP, neginf=-PHYS_CLIP)
        sec = b.sec            # [N, T]
        valid = ~b.pad         # [N, T]

        # 1. RUNCTX (token 0 of each row) — 10 dims
        runctx_valid = (valid[:, 0] & (sec[:, 0] == SEC_RUNCTX)).float().unsqueeze(-1)
        runctx_feat = (
            cont[:, 0, :].index_select(1, runctx_cols).clamp(-PHYS_CLIP, PHYS_CLIP) * runctx_valid
        )

        # 2. STATE section token (combat rows; note SEC_STATE == 0 so ~b.pad mask is mandatory!)
        state_mask = (valid & (sec == SEC_STATE)).float().unsqueeze(-1)
        state_feat = (
            cont.index_select(2, state_cols).clamp(-PHYS_CLIP, PHYS_CLIP) * state_mask
        ).sum(dim=1).clamp(-PHYS_CLIP, PHYS_CLIP)

        # 3. ENEMY section tokens (per-token clamped before sum; E_ALIVE scaled by 1/4) — 4 dims
        enemy_mask = (valid & (sec == SEC_ENEMY)).float().unsqueeze(-1)
        enemy_feat = (
            (cont.index_select(2, enemy_cols).clamp(-PHYS_CLIP, PHYS_CLIP) * enemy_mask).sum(dim=1)
            * enemy_scale
        ).clamp(-PHYS_CLIP, PHYS_CLIP)

        return torch.cat([runctx_feat, state_feat, enemy_feat], dim=-1)


# =============================================================================
# Episode-Boundary-Safe Physical Transition Deltas
# =============================================================================


def compute_phys_deltas(
    phys_t: torch.Tensor,     # [B, L, 23]
    next_phys: torch.Tensor,  # [B, 23]
    dones: torch.Tensor,      # [B, L] bool (True when transition t -> t+1 ended the episode)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(delta_phys [B, L, 23], valid_mask [B, L])` with strict done-boundary masking.

    For step `t` (`0 <= t < L`):
      - `phys_next[b, t]` is `phys_t[b, t + 1]` if `t < L - 1` else `next_phys[b]`.
      - `valid_mask[b, t] = ~dones[b, t]`.
      - Wherever `dones[b, t]` is True, `delta_phys[b, t]` is zeroed out cleanly so the reset
        jump into the next episode never leaks into world-model training.
    """
    if phys_t.ndim != 3 or phys_t.shape[-1] != PHYS_DIM:
        raise ValueError(f"Expected phys_t shape [B, L, {PHYS_DIM}], got {tuple(phys_t.shape)}")
    B, L, _ = phys_t.shape
    if next_phys.shape != (B, PHYS_DIM):
        raise ValueError(
            f"Expected next_phys shape ({B}, {PHYS_DIM}), got {tuple(next_phys.shape)}"
        )
    if dones.shape != (B, L):
        raise ValueError(f"Expected dones shape ({B}, {L}), got {tuple(dones.shape)}")

    valid_mask = ~dones.bool()
    if L == 0:
        return phys_t.new_zeros((B, 0, PHYS_DIM), dtype=torch.float32), valid_mask

    phys_f = phys_t.float()
    next_f = next_phys.float().unsqueeze(1)  # [B, 1, 23]
    phys_next = torch.cat([phys_f[:, 1:, :], next_f], dim=1) if L > 1 else next_f
    raw_delta = phys_next - phys_f
    delta_phys = torch.where(valid_mask.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))
    return delta_phys, valid_mask
