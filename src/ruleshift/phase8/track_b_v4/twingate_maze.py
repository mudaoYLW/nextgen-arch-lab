"""Track B v4 Benchmark (`B2-Identifiable`): TwinGateDetourMaze.

Exact production implementation of the identifiable 2D shortest-path depth-extrapolation
benchmark specified in:
  `docs/phase8_math_research/dir3_identifiable_benchmark_design.md` (Sections 1-4)
and prototyped in:
  `scripts/phase8/math_verify/verify_dir3_identifiability.py`.

Core mathematical invariants:
  1. Strict 4-token vocabulary compatibility with `MAZE_VOCAB_SIZE = 4`
     (`0=WALL, 1=OPEN, 2=START, 3=GOAL`; zero extra shortcut tokens).
  2. Coupled Twin-Gate Topology Construction (Le Cam two-point indistinguishability):
     Every maze belongs to an exact twin pair `(X, X')` generated from a shared base
     skeleton `B_0` with a distant decision gate at Chebyshev distance `>= r_req + 1`
     (`r_req = 8` on `15x15`, `r_req = 12` on `21x21`) from `{S, v_A*, v_B*}`.
     Consequently, for EVERY twin pair:
       - `X|_{B_inf(v*, r_req)} == X'|_{B_inf(v*, r_req)}` bit-for-bit for all `v* in {S, v_A*, v_B*}`,
       - `Y*_{v_A*}(X) + Y*_{v_A*}(X') == 1` and `Y*_{v_B*}(X) + Y*_{v_B*}(X') == 1`,
       - `walls(X) == walls(X')` (exact wall-count parity),
       - ANY `r_req`-local predictor (even infinite-width, coordinate-aware, Bayes-optimal)
         incurs exact error `>= 50.0%` (`oracle_r_err == 0.50` exact) even on TRAIN.
  3. 50/50 Twin Gate Mixture eliminating all shortcut families simultaneously:
     - Type I (`type1_deadend`, 50%): distant 1-cell gate turns the losing branch into a deep
       dead-end trap (depth >= 12) while keeping the winning branch unique shortest path `L`.
     - Type II (`type2_cycle`, 50%): distant zero-stub girth-6 bump switch swaps branch lengths
       `(L, L + 2) <-> (L + 2, L)` at exact wall-count parity with `deg(v) >= 2` on every cell
       of `P_A U P_B`, defeating infinite-round dead-end peeling (`type2_err == 100.0%`).
     - Central Manhattan greedy lure stopping >= 2 cells short of `G`, forcing `greedy_err >= 80%`.
  4. Five depth- and size-extrapolation splits with matched detour ratio `rho = L / d_1(S, G)`:
     - `train`:       `15x15`, `L in [16, 22]`, `r_req=8`,  `rho in [2.4, 3.8]` (`6,000` mazes)
     - `val_id`:      `15x15`, `L in [16, 22]`, `r_req=8`,  `rho in [2.4, 3.8]` (`500` mazes)
     - `ood_med`:     `15x15`, `L in [24, 32]`, `r_req=8`,  `rho in [2.4, 4.0]` (`500` mazes)
     - `ood_deep_15`: `15x15`, `L in [34, 42]`, `r_req=8`,  `rho in [2.6, 4.4]` (`500` mazes)
     - `ood_deep_21`: `21x21`, `L in [42, 56]`, `r_req=12`, `rho in [2.4, 3.8]` (`500` mazes)
  5. Strict zero-leakage D4 deduplication & twin cohesion:
     Both twins `(X, X')` always reside in the same split, are D4-distinct from each other,
     and all splits have strictly `0` overlap across D4-canonical base-skeleton wall hashes,
     base-skeleton grid hashes, maze wall hashes, and maze grid hashes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ruleshift.phase8.track_b.benchmarks import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
    MAZE_VOCAB_SIZE,
    canonical_grid_hash,
    canonical_wall_hash,
    exact_bfs_shortest_path,
    exact_grid_hash,
    verify_maze_prediction,
)

# Twin-type integer codes & canonical string names
TWIN_TYPE_DEADEND: int = 0
TWIN_TYPE_CYCLE: int = 1
TWIN_TYPE_NAMES: tuple[str, str] = ("type1_deadend", "type2_cycle")
_TWIN_NAME_TO_ID: dict[str, int] = {
    "type1_deadend": TWIN_TYPE_DEADEND,
    "type2_cycle": TWIN_TYPE_CYCLE,
}

TWINGATE_CACHE_VERSION: int = 1
DEFAULT_TWINGATE_CACHE_DIR: Path = Path("data/phase8/twingate_cache")

_DIRS_4: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class TwinGateSplitSpec:
    """Immutable geometric & horizon specification for one `TwinGateDetourMaze` split."""

    name: str
    grid_size: int
    min_len: int
    max_len: int
    r_req: int
    rho_range: tuple[float, float]
    default_pairs: int
    fast_smoke_pairs: int

    @property
    def default_size(self) -> int:
        return 2 * self.default_pairs

    @property
    def fast_smoke_size(self) -> int:
        return 2 * self.fast_smoke_pairs


DEFAULT_TWINGATE_SPECS: dict[str, TwinGateSplitSpec] = {
    "train": TwinGateSplitSpec(
        name="train",
        grid_size=15,
        min_len=16,
        max_len=22,
        r_req=8,
        rho_range=(2.4, 3.8),
        default_pairs=3000,
        fast_smoke_pairs=60,
    ),
    "val_id": TwinGateSplitSpec(
        name="val_id",
        grid_size=15,
        min_len=16,
        max_len=22,
        r_req=8,
        rho_range=(2.4, 3.8),
        default_pairs=250,
        fast_smoke_pairs=40,
    ),
    "ood_med": TwinGateSplitSpec(
        name="ood_med",
        grid_size=15,
        min_len=24,
        max_len=32,
        r_req=8,
        rho_range=(2.4, 4.0),
        default_pairs=250,
        fast_smoke_pairs=40,
    ),
    "ood_deep_15": TwinGateSplitSpec(
        name="ood_deep_15",
        grid_size=15,
        min_len=34,
        max_len=42,
        r_req=8,
        rho_range=(2.6, 4.4),
        default_pairs=250,
        fast_smoke_pairs=40,
    ),
    "ood_deep_21": TwinGateSplitSpec(
        name="ood_deep_21",
        grid_size=21,
        min_len=42,
        max_len=56,
        r_req=12,
        rho_range=(2.4, 3.8),
        default_pairs=250,
        fast_smoke_pairs=40,
    ),
}

DEFAULT_TWINGATE_SPLIT_SIZES: dict[str, int] = {
    name: spec.default_size for name, spec in DEFAULT_TWINGATE_SPECS.items()
}

FAST_SMOKE_TWINGATE_SPLIT_SIZES: dict[str, int] = {
    name: spec.fast_smoke_size for name, spec in DEFAULT_TWINGATE_SPECS.items()
}

_MEMORY_CACHE: dict[tuple[Any, ...], "TwinGateDetourMaze"] = {}


# =============================================================================
# Shortcut Solvers & Local Bayes Oracle for Empirical Identifiability Auditing
# =============================================================================


def greedy_manhattan_solver(grid: np.ndarray) -> np.ndarray:
    """No-backtracking local greedy heuristic picking unvisited open neighbor minimizing d_1(., G)."""
    h, w = grid.shape
    sr, sc = map(int, np.argwhere(grid == CELL_START)[0])
    gr, gc = map(int, np.argwhere(grid == CELL_GOAL)[0])
    mask = np.zeros((h, w), dtype=np.uint8)
    r, c = sr, sc
    mask[r, c] = 1
    for _ in range(h * w):
        if (r, c) == (gr, gc):
            return mask
        cands: list[tuple[int, int, int]] = []
        for dr, dc in _DIRS_4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] != CELL_WALL and mask[nr, nc] == 0:
                cands.append((abs(nr - gr) + abs(nc - gc), nr, nc))
        if not cands:
            return mask
        cands.sort()
        _, r, c = cands[0]
        mask[r, c] = 1
    return mask


def infinite_deadend_peeling_solver(grid: np.ndarray) -> np.ndarray:
    """Iteratively peel ALL degree<=1 open cells (excluding S, G) until convergence (R = infinity)."""
    h, w = grid.shape
    alive = (grid != CELL_WALL).copy()
    is_sg = (grid == CELL_START) | (grid == CELL_GOAL)
    while True:
        deg = np.zeros((h, w), dtype=np.int32)
        deg[1:, :] += alive[:-1, :]
        deg[:-1, :] += alive[1:, :]
        deg[:, 1:] += alive[:, :-1]
        deg[:, :-1] += alive[:, 1:]
        nxt = alive & ((deg >= 2) | is_sg)
        if np.array_equal(nxt, alive):
            break
        alive = nxt
    return alive.astype(np.uint8)


def bounded_bidirectional_bfs_solver(grid: np.ndarray, max_half_hops: int = 6) -> np.ndarray:
    """Exact bidirectional BFS truncated strictly at `max_half_hops` from Start and Goal."""
    h, w = grid.shape
    sr, sc = map(int, np.argwhere(grid == CELL_START)[0])
    gr, gc = map(int, np.argwhere(grid == CELL_GOAL)[0])

    def _trunc_bfs(r0: int, c0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dist = np.full((h, w), -1, dtype=np.int32)
        pr = np.full((h, w), -1, dtype=np.int32)
        pc = np.full((h, w), -1, dtype=np.int32)
        dist[r0, c0] = 0
        q: deque[tuple[int, int]] = deque([(r0, c0)])
        while q:
            r, c = q.popleft()
            d = int(dist[r, c])
            if d >= max_half_hops:
                continue
            for dr, dc in _DIRS_4:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] != CELL_WALL and dist[nr, nc] == -1:
                    dist[nr, nc] = d + 1
                    pr[nr, nc] = r
                    pc[nr, nc] = c
                    q.append((nr, nc))
        return dist, pr, pc

    ds, prs, pcs = _trunc_bfs(sr, sc)
    dg, prg, pcg = _trunc_bfs(gr, gc)
    both = (ds >= 0) & (dg >= 0)
    mask = np.zeros((h, w), dtype=np.uint8)
    if not np.any(both):
        mask[sr, sc] = 1
        mask[gr, gc] = 1
        return mask
    tot = np.where(both, ds + dg, 10**9)
    mr, mc = np.unravel_index(int(np.argmin(tot)), (h, w))
    r, c = int(mr), int(mc)
    while r != -1:
        mask[r, c] = 1
        r, c = int(prs[r, c]), int(pcs[r, c])
    r, c = int(mr), int(mc)
    while r != -1:
        mask[r, c] = 1
        r, c = int(prg[r, c]), int(pcg[r, c])
    return mask


# =============================================================================
# Twin-Coupled Topology Construction Helpers
# =============================================================================


def _carve_pts(grid: np.ndarray, pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    path: list[tuple[int, int]] = []
    for (r0, c0), (r1, c1) in zip(pts[:-1], pts[1:]):
        r, c = r0, c0
        if not path:
            path.append((r, c))
        while (r, c) != (r1, c1):
            if r != r1:
                r += 1 if r1 > r else -1
            else:
                c += 1 if c1 > c else -1
            path.append((r, c))
    for r, c in path:
        grid[r, c] = CELL_OPEN
    return path


def _fill_background_maze(rng: np.random.Generator, grid: np.ndarray, forbidden: np.ndarray) -> None:
    """Fill non-forbidden wall regions with a parity-shifted growing-tree background maze."""
    h, w = grid.shape
    free_cells = [(r, c) for r in range(h) for c in range(w) if not forbidden[r, c]]
    rng.shuffle(free_cells)
    pr, pc = int(rng.integers(0, 2)), int(rng.integers(0, 2))
    rooms = {(r, c) for (r, c) in free_cells if r % 2 == pr and c % 2 == pc}
    visited: set[tuple[int, int]] = set()
    for start in free_cells:
        if start not in rooms or start in visited:
            continue
        visited.add(start)
        grid[start] = CELL_OPEN
        active = [start]
        while active:
            idx = len(active) - 1 if float(rng.random()) < 0.75 else int(rng.integers(0, len(active)))
            r, c = active[idx]
            nbrs: list[tuple[int, int, int, int]] = []
            for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                nr, nc = r + dr, c + dc
                mr, mc = r + dr // 2, c + dc // 2
                if (nr, nc) in rooms and (nr, nc) not in visited and not forbidden[mr, mc]:
                    nbrs.append((nr, nc, mr, mc))
            if nbrs:
                nr, nc, mr, mc = nbrs[int(rng.integers(0, len(nbrs)))]
                visited.add((nr, nc))
                grid[mr, mc] = CELL_OPEN
                grid[nr, nc] = CELL_OPEN
                active.append((nr, nc))
            else:
                active[idx] = active[-1]
                active.pop()


def _apply_d4(arr: np.ndarray, k_rot: int, flip: bool) -> np.ndarray:
    out = np.rot90(arr, k_rot)
    if flip:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


def _transform_coord(r: int, c: int, h: int, w: int, k_rot: int, flip: bool) -> tuple[int, int]:
    """Map `(r, c)` identically to `np.fliplr(np.rot90(arr, k_rot))` on a square `h == w` grid."""
    if h != w:
        raise ValueError(f"Expected square grid for D4 transform, got {(h, w)}")
    rr, cc = r, c
    for _ in range(k_rot % 4):
        rr, cc = w - 1 - cc, rr
    if flip:
        cc = w - 1 - cc
    return rr, cc


def _extract_chebyshev_patch(grid: np.ndarray, coord: tuple[int, int], radius: int) -> np.ndarray:
    """Return the exact `B_inf(coord, radius)` subgrid clipped to grid bounds."""
    h, w = grid.shape
    r, c = coord
    r0, r1 = max(0, r - radius), min(h, r + radius + 1)
    c0, c1 = max(0, c - radius), min(w, c + radius + 1)
    return grid[r0:r1, c0:c1]


def generate_twin_gate_pair(
    rng: np.random.Generator,
    grid_size: int,
    min_len: int,
    max_len: int,
    twin_type: str | int,
    r_req: int,
    rho_range: tuple[float, float],
    *,
    max_attempts: int = 160,
) -> dict[str, Any] | None:
    """Construct one exact D4-randomized twin pair `(X, X')` with radius-`r_req` Chebyshev patch identity.

    Args:
        rng: Seeded NumPy Generator.
        grid_size: Square grid size `H = W` (e.g. `15` or `21`).
        min_len: Minimum target shortest-path length `L`.
        max_len: Maximum target shortest-path length `L`.
        twin_type: `"type1_deadend"` (`0`) or `"type2_cycle"` (`1`).
        r_req: Required Chebyshev indistinguishability radius around `{S, v_A*, v_B*}`.
        rho_range: Allowed detour ratio interval `(rho_min, rho_max)` for `L / d_1(S, G)`.
        max_attempts: Internal rejection-sampling budget per call.

    Returns:
        Dictionary containing both twins (`x1, x2, m1, m2`), fork coordinates (`vA, vB`),
        path/detour metrics, twin type, and D4-canonical skeleton/wall/grid hashes,
        or `None` if `max_attempts` is exhausted.
    """
    if isinstance(twin_type, int):
        if twin_type not in (TWIN_TYPE_DEADEND, TWIN_TYPE_CYCLE):
            raise ValueError(f"Unknown twin_type id: {twin_type}")
        tt_id = twin_type
        tt_name = TWIN_TYPE_NAMES[tt_id]
    else:
        if twin_type not in _TWIN_NAME_TO_ID:
            raise ValueError(f"Unknown twin_type name: {twin_type!r}; expected one of {TWIN_TYPE_NAMES}")
        tt_name = twin_type
        tt_id = _TWIN_NAME_TO_ID[tt_name]

    h = w = int(grid_size)
    rho_lo, rho_hi = float(rho_range[0]), float(rho_range[1])

    for _ in range(int(max_attempts)):
        r_s = int(rng.integers(h // 2 - 1, h // 2 + 2))
        c_s = int(rng.integers(0, 2))
        c_gate_min = c_s + int(r_req) + 1
        c_gate_max = w - 2  # leaves column c_gate + 1 strictly in-bounds for Type II bump
        if c_gate_min > c_gate_max:
            return None
        c_gate = int(rng.integers(c_gate_min, c_gate_max + 1))

        target_l = int(rng.integers(int(min_len), int(max_len) + 1))
        c_g_lo = max(c_s + 4, int(math.ceil(c_s + target_l / rho_hi)))
        c_g_hi = min(c_gate - 2, int(math.floor(c_s + target_l / rho_lo)))
        if c_g_lo > c_g_hi:
            continue
        c_g = int(rng.integers(c_g_lo, c_g_hi + 1))

        # Symmetric binomial(2, 0.5) off-row offset in {-1, 0, +1} (50% on-row, 50% off-row):
        # keeps G off fixed midline while keeping Manhattan greedy error solidly >= 85% on all splits.
        off_row = int(rng.integers(0, 2)) + int(rng.integers(0, 2)) - 1
        r_g = min(max(4, r_s + off_row), h - 5)
        d1_sg = abs(r_s - r_g) + abs(c_g - c_s)
        if target_l / float(max(1, d1_sg)) < rho_lo or target_l / float(max(1, d1_sg)) > rho_hi:
            r_g = r_s
            d1_sg = c_g - c_s

        # Any 4-neighbor grid path between S and G satisfies L == d1(S, G) (mod 2)
        if target_l % 2 != d1_sg % 2:
            if target_l + 1 <= max_len:
                target_l += 1
            elif target_l - 1 >= min_len:
                target_l -= 1
            else:
                continue

        # Re-verify strict rho compliance after parity adjustment
        rho_val = float(target_l) / float(max(1, d1_sg))
        if rho_val < rho_lo or rho_val > rho_hi:
            continue

        def sample_half(is_upper: bool) -> tuple[list[tuple[int, int]], tuple[int, int, int]] | None:
            sgn = -1 if is_upper else 1
            r_mid_bound = min(r_s, r_g) if is_upper else max(r_s, r_g)
            for _t in range(20):
                if is_upper:
                    r_ret_lo = max(3, r_mid_bound - 2)
                    r_ret_hi = r_mid_bound - 1
                    if r_ret_lo > r_ret_hi:
                        return None
                    r_ret = int(rng.integers(r_ret_lo, r_ret_hi + 1))
                    if r_ret - 2 < 0:
                        continue
                    r_ext = int(rng.integers(0, r_ret - 1))
                else:
                    r_ret_lo = r_mid_bound + 1
                    r_ret_hi = min(h - 4, r_mid_bound + 2)
                    if r_ret_lo > r_ret_hi:
                        return None
                    r_ret = int(rng.integers(r_ret_lo, r_ret_hi + 1))
                    if r_ret + 2 >= h:
                        continue
                    r_ext = int(rng.integers(r_ret + 2, h))

                base_len = (
                    abs(r_s - r_ext)
                    + (c_gate - c_s)
                    + abs(r_ret - r_ext)
                    + (c_gate - c_g)
                    + abs(r_g - r_ret)
                )
                extra = target_l - base_len
                if extra < 0 or extra % 2 != 0:
                    continue

                # Wall-separated width-2 U-bends: cols [cc, cc+2] (wall at cc+1), stride 4
                r_lim = r_ret + 2 * sgn
                max_d = (r_lim - r_ext) * (-sgn)
                off = int(rng.integers(0, 2))
                cand_cols = [cc for cc in range(c_s + 2 + off, c_gate - 3, 4) if cc + 2 <= c_gate - 2]
                rng.shuffle(cand_cols)
                rem = extra
                bends: list[tuple[int, int]] = []
                if max_d >= 1:
                    for cc in cand_cols:
                        if rem <= 0:
                            break
                        d = min(max_d, rem // 2)
                        if d >= 2 and rem // 2 < max_d * len(cand_cols):
                            d = int(rng.integers(1, d + 1))
                        bends.append((cc, d))
                        rem -= 2 * d
                if rem > 0 and max_d >= 1:
                    for bi, (cc, dc) in enumerate(bends):
                        add = min(max_d - dc, rem // 2)
                        if add > 0:
                            bends[bi] = (cc, dc + add)
                            rem -= 2 * add
                if rem != 0:
                    continue

                bends.sort()
                pts: list[tuple[int, int]] = [(r_s, c_s), (r_ext, c_s)]
                for cc, d in bends:
                    r_in = r_ext - d * sgn
                    pts.extend([(r_ext, cc), (r_in, cc), (r_in, cc + 2), (r_ext, cc + 2)])
                pts.extend([(r_ext, c_gate), (r_ret, c_gate), (r_ret, c_g), (r_g, c_g)])
                return pts, (r_ret + 2 * sgn, r_ret + sgn, r_ret)
            return None

        ha = sample_half(True)
        hb = sample_half(False)
        if ha is None or hb is None:
            continue
        pts_a, (ra_far, ra_mid, ra_ret) = ha
        pts_b, (rb_far, rb_mid, rb_ret) = hb

        base = np.full((h, w), CELL_WALL, dtype=np.uint8)
        path_a = _carve_pts(base, pts_a)
        path_b = _carve_pts(base, pts_b)

        # Central greedy Manhattan lure stopping >= 2 cells short of G (strictly decreases d_1(., G))
        lure_cells: list[tuple[int, int]] = []
        if c_g - c_s >= 4:
            lure_end = int(rng.integers(c_s + 2, c_g - 1))
            for cc in range(c_s + 1, lure_end + 1):
                base[r_s, cc] = CELL_OPEN
                lure_cells.append((r_s, cc))

        forbidden = np.zeros((h, w), dtype=bool)
        key_cells = (
            set(path_a)
            | set(path_b)
            | set(lure_cells)
            | {
                (ra_far, c_gate + 1),
                (ra_mid, c_gate + 1),
                (ra_ret, c_gate + 1),
                (rb_far, c_gate + 1),
                (rb_mid, c_gate + 1),
                (rb_ret, c_gate + 1),
            }
        )
        for r, c in key_cells:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w:
                        forbidden[nr, nc] = True

        _fill_background_maze(rng, base, forbidden)
        base[r_s, c_s] = CELL_START
        base[r_g, c_g] = CELL_GOAL

        x1 = base.copy()
        x2 = base.copy()
        if tt_id == TWIN_TYPE_DEADEND:
            x1[rb_mid, c_gate] = CELL_WALL
            x2[ra_mid, c_gate] = CELL_WALL
        else:
            x1[rb_mid, c_gate] = CELL_WALL
            x1[rb_far, c_gate + 1] = CELL_OPEN
            x1[rb_mid, c_gate + 1] = CELL_OPEN
            x1[rb_ret, c_gate + 1] = CELL_OPEN

            x2[ra_mid, c_gate] = CELL_WALL
            x2[ra_far, c_gate + 1] = CELL_OPEN
            x2[ra_mid, c_gate + 1] = CELL_OPEN
            x2[ra_ret, c_gate + 1] = CELL_OPEN

        l1, u1, m1 = exact_bfs_shortest_path(x1)
        l2, u2, m2 = exact_bfs_shortest_path(x2)
        if not (u1 and u2 and l1 == target_l and l2 == target_l and m1 is not None and m2 is not None):
            continue
        va = (r_s - 1, c_s)
        vb = (r_s + 1, c_s)
        if not (m1[va] == 1 and m1[vb] == 0 and m2[va] == 0 and m2[vb] == 1):
            continue
        if int((x1 == CELL_WALL).sum()) != int((x2 == CELL_WALL).sum()):
            continue

        # Apply the SAME uniform random g in D4 to both twins and fork coordinates
        k_rot = int(rng.integers(0, 4))
        flip = bool(rng.integers(0, 2))
        x1_d4 = _apply_d4(x1, k_rot, flip)
        x2_d4 = _apply_d4(x2, k_rot, flip)
        m1_d4 = _apply_d4(m1, k_rot, flip)
        m2_d4 = _apply_d4(m2, k_rot, flip)
        va_d4 = _transform_coord(va[0], va[1], h, w, k_rot, flip)
        vb_d4 = _transform_coord(vb[0], vb[1], h, w, k_rot, flip)

        # Randomize pair ordering (50/50) so even/odd index carries zero signal about vA vs vB
        if bool(rng.integers(0, 2)):
            x1_d4, x2_d4 = x2_d4, x1_d4
            m1_d4, m2_d4 = m2_d4, m1_d4

        wall_hash_1 = canonical_wall_hash(x1_d4)
        wall_hash_2 = canonical_wall_hash(x2_d4)
        grid_hash_1 = canonical_grid_hash(x1_d4)
        grid_hash_2 = canonical_grid_hash(x2_d4)
        # Reject rare vertically self-symmetric skeletons where X and X' are D4 reflections of each other
        if wall_hash_1 == wall_hash_2 or grid_hash_1 == grid_hash_2:
            continue

        return {
            "x1": x1_d4,
            "x2": x2_d4,
            "m1": m1_d4,
            "m2": m2_d4,
            "vA": va_d4,
            "vB": vb_d4,
            "opt_len": int(l1),
            "manhattan": int(d1_sg),
            "detour_ratio": float(l1) / float(max(1, d1_sg)),
            "detour_excess": int(l1 - d1_sg),
            "twin_type": tt_name,
            "twin_type_id": tt_id,
            "skel_wall_hash": canonical_wall_hash(base),
            "skel_grid_hash": canonical_grid_hash(base),
            "wall_hash_1": wall_hash_1,
            "wall_hash_2": wall_hash_2,
            "grid_hash_1": grid_hash_1,
            "grid_hash_2": grid_hash_2,
        }
    return None


# =============================================================================
# Split Container & Main Benchmark Dataset Class
# =============================================================================


@dataclass(frozen=True)
class TwinGateSplit:
    """Immutable container for one split of `TwinGateDetourMaze`.

    API-compatible with `ruleshift.phase8.track_b.benchmarks.MazeSplit` (`name`, `grids`,
    `masks`, `opt_lens`, `grid_hashes`, `wall_hashes`, `__len__`, `wall_density_mean`,
    `winding_stats`, `depth_histogram`) while exposing exact twin-coupling metadata.
    """

    name: str
    grid_size: int
    r_req: int
    min_len: int
    max_len: int
    rho_range: tuple[float, float]
    grids: np.ndarray            # [N, H, W] uint8 in {0, 1, 2, 3}
    masks: np.ndarray            # [N, H, W] uint8 in {0, 1}
    opt_lens: np.ndarray         # [N] int32
    manhattan_dists: np.ndarray  # [N] int32
    detour_ratios: np.ndarray    # [N] float32
    twin_pair_ids: np.ndarray    # [N] int32 (each pair id occurs exactly twice in this split)
    twin_types: np.ndarray       # [N] uint8 (0=type1_deadend, 1=type2_cycle)
    fork_v_a: np.ndarray         # [N, 2] int32
    fork_v_b: np.ndarray         # [N, 2] int32
    skel_wall_hashes: tuple[str, ...]
    skel_grid_hashes: tuple[str, ...]
    wall_hashes: tuple[str, ...]
    grid_hashes: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.grids.shape[0])

    @property
    def n_pairs(self) -> int:
        return len(self) // 2

    @property
    def wall_density_mean(self) -> float:
        return float((self.grids == CELL_WALL).mean()) if len(self) > 0 else 0.0

    def winding_stats(self) -> tuple[float, float]:
        """Return `(manhattan_dist_mean, detour_ratio_mean)` where `detour_ratio = opt_len / manhattan_dist`."""
        if len(self) == 0:
            return 0.0, 0.0
        return float(self.manhattan_dists.astype(np.float64).mean()), float(
            self.detour_ratios.astype(np.float64).mean()
        )

    def depth_histogram(self) -> dict[int, int]:
        vals, counts = np.unique(self.opt_lens, return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, counts)}

    def type_counts(self) -> dict[str, int]:
        return {
            "type1_deadend": int((self.twin_types == TWIN_TYPE_DEADEND).sum()),
            "type2_cycle": int((self.twin_types == TWIN_TYPE_CYCLE).sum()),
        }

    def iter_twin_pairs(self) -> Iterator[tuple[int, int]]:
        """Yield `(idx1, idx2)` index pairs for every twin pair in this split."""
        groups: dict[int, list[int]] = {}
        for idx, pid in enumerate(self.twin_pair_ids.tolist()):
            groups.setdefault(int(pid), []).append(idx)
        for pid in sorted(groups.keys()):
            idxs = groups[pid]
            if len(idxs) != 2:
                raise ValueError(
                    f"Split {self.name!r} twin_pair_id={pid} has {len(idxs)} members (expected 2)."
                )
            yield idxs[0], idxs[1]


def default_twingate_cache_path(
    *,
    seed: int,
    split_sizes: dict[str, int],
    split_specs: dict[str, TwinGateSplitSpec],
    cache_dir: str | Path = DEFAULT_TWINGATE_CACHE_DIR,
) -> Path:
    """Return a deterministic `.npz` cache path uniquely keyed by seed, split sizes, and split specs."""
    sig_obj = {
        "v": TWINGATE_CACHE_VERSION,
        "seed": int(seed),
        "sizes": {k: int(split_sizes[k]) for k in sorted(split_sizes.keys())},
        "specs": {
            k: {
                "grid_size": int(split_specs[k].grid_size),
                "min_len": int(split_specs[k].min_len),
                "max_len": int(split_specs[k].max_len),
                "r_req": int(split_specs[k].r_req),
                "rho_range": [float(split_specs[k].rho_range[0]), float(split_specs[k].rho_range[1])],
            }
            for k in sorted(split_sizes.keys())
        },
    }
    digest = hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    total_mazes = sum(int(v) for v in split_sizes.values())
    return Path(cache_dir) / f"twingate_v{TWINGATE_CACHE_VERSION}_s{int(seed)}_n{total_mazes}_{digest}.npz"


class TwinGateDetourMaze:
    """Zero-leakage, twin-coupled identifiable 2D Maze Shortest-Path benchmark (`B2-Identifiable`).

    Splits:
      - `train`:       `15x15`, `L in [16, 22]`, `r_req=8`,  `rho in [2.4, 3.8]` (`6,000` mazes)
      - `val_id`:      `15x15`, `L in [16, 22]`, `r_req=8`,  `rho in [2.4, 3.8]` (`500` mazes)
      - `ood_med`:     `15x15`, `L in [24, 32]`, `r_req=8`,  `rho in [2.4, 4.0]` (`500` mazes)
      - `ood_deep_15`: `15x15`, `L in [34, 42]`, `r_req=8`,  `rho in [2.6, 4.4]` (`500` mazes)
      - `ood_deep_21`: `21x21`, `L in [42, 56]`, `r_req=12`, `rho in [2.4, 3.8]` (`500` mazes)
    """

    def __init__(
        self,
        *,
        seed: int = 202612,
        split_sizes: dict[str, int] | None = None,
        split_specs: dict[str, TwinGateSplitSpec] | None = None,
        fast_smoke: bool = False,
        cache_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        use_disk_cache: bool = False,
        splits: dict[str, TwinGateSplit] | None = None,
    ) -> None:
        self.seed = int(seed)
        self.fast_smoke = bool(fast_smoke)
        base_specs = DEFAULT_TWINGATE_SPECS if split_specs is None else split_specs
        self.split_specs: dict[str, TwinGateSplitSpec] = dict(base_specs)

        if split_sizes is None:
            self.split_sizes = {
                name: (spec.fast_smoke_size if self.fast_smoke else spec.default_size)
                for name, spec in self.split_specs.items()
            }
        else:
            self.split_sizes = {name: int(sz) for name, sz in split_sizes.items()}

        for name, sz in self.split_sizes.items():
            if name not in self.split_specs:
                raise ValueError(f"Unknown split {name!r}; expected subset of {tuple(self.split_specs.keys())}")
            if sz < 0 or sz % 2 != 0:
                raise ValueError(
                    f"Split {name!r} size must be a non-negative even integer (twin pairs), got {sz}."
                )

        resolved_cache_path: Path | None = None
        if cache_path is not None:
            resolved_cache_path = Path(cache_path)
        elif use_disk_cache or cache_dir is not None:
            resolved_cache_path = default_twingate_cache_path(
                seed=self.seed,
                split_sizes=self.split_sizes,
                split_specs=self.split_specs,
                cache_dir=DEFAULT_TWINGATE_CACHE_DIR if cache_dir is None else cache_dir,
            )
        self.cache_path: Path | None = resolved_cache_path

        if splits is not None:
            self.splits = splits
            return

        if resolved_cache_path is not None and resolved_cache_path.exists():
            loaded = self._try_load_npz(resolved_cache_path)
            if loaded is not None:
                self.splits = loaded
                return

        self.splits = self._generate_all_splits()
        if resolved_cache_path is not None:
            self._save_npz(resolved_cache_path)

    @classmethod
    def build_cached(
        cls,
        *,
        seed: int = 202612,
        split_sizes: dict[str, int] | None = None,
        split_specs: dict[str, TwinGateSplitSpec] | None = None,
        fast_smoke: bool = False,
        cache_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        use_disk_cache: bool = True,
    ) -> "TwinGateDetourMaze":
        """Build or retrieve an in-memory and disk-cached `TwinGateDetourMaze` instance."""
        specs_dict = dict(DEFAULT_TWINGATE_SPECS if split_specs is None else split_specs)
        if split_sizes is None:
            sizes_dict = {
                name: (spec.fast_smoke_size if fast_smoke else spec.default_size)
                for name, spec in specs_dict.items()
            }
        else:
            sizes_dict = {name: int(sz) for name, sz in split_sizes.items()}

        sizes_key = tuple(sorted(sizes_dict.items()))
        specs_key = tuple(
            (
                k,
                specs_dict[k].grid_size,
                specs_dict[k].min_len,
                specs_dict[k].max_len,
                specs_dict[k].r_req,
                specs_dict[k].rho_range,
            )
            for k in sorted(sizes_dict.keys())
        )
        resolved_cp = (
            str(Path(cache_path).resolve())
            if cache_path is not None
            else (
                str(
                    default_twingate_cache_path(
                        seed=seed,
                        split_sizes=sizes_dict,
                        split_specs=specs_dict,
                        cache_dir=DEFAULT_TWINGATE_CACHE_DIR if cache_dir is None else cache_dir,
                    ).resolve()
                )
                if use_disk_cache or cache_dir is not None
                else None
            )
        )
        mem_key = (int(seed), sizes_key, specs_key, resolved_cp)
        if mem_key not in _MEMORY_CACHE:
            _MEMORY_CACHE[mem_key] = cls(
                seed=seed,
                split_sizes=sizes_dict,
                split_specs=specs_dict,
                fast_smoke=fast_smoke,
                cache_path=cache_path,
                cache_dir=cache_dir,
                use_disk_cache=use_disk_cache,
            )
        return _MEMORY_CACHE[mem_key]

    def _generate_all_splits(self) -> dict[str, TwinGateSplit]:
        rng = np.random.default_rng(self.seed)
        split_order = list(self.split_sizes.keys())

        # Proportionally interleave split generation across all active splits so splits sharing
        # identical geometry (train & val_id) draw i.i.d. from the same generator stream.
        scheduled: list[tuple[float, int, str, int, int]] = []
        for s_idx, name in enumerate(split_order):
            n_pairs = self.split_sizes[name] // 2
            for p_idx in range(n_pairs):
                tt_id = TWIN_TYPE_DEADEND if (p_idx % 2 == 0) else TWIN_TYPE_CYCLE
                progress = (p_idx + 0.5) / float(n_pairs)
                scheduled.append((progress, s_idx, name, p_idx, tt_id))
        scheduled.sort(key=lambda item: (item[0], item[1]))

        used_skel_wall: set[str] = set()
        used_skel_grid: set[str] = set()
        used_wall: set[str] = set()
        used_grid: set[str] = set()

        collected: dict[str, list[dict[str, Any]]] = {name: [] for name in split_order}
        total_pairs = len(scheduled)
        max_outer_attempts = max(20_000, total_pairs * 40)
        outer_attempts = 0

        for _, _, split_name, _, tt_id in scheduled:
            spec = self.split_specs[split_name]
            found = False
            while outer_attempts < max_outer_attempts:
                outer_attempts += 1
                pair = generate_twin_gate_pair(
                    rng,
                    grid_size=spec.grid_size,
                    min_len=spec.min_len,
                    max_len=spec.max_len,
                    twin_type=tt_id,
                    r_req=spec.r_req,
                    rho_range=spec.rho_range,
                )
                if pair is None:
                    continue
                swh = pair["skel_wall_hash"]
                sgh = pair["skel_grid_hash"]
                w1, w2 = pair["wall_hash_1"], pair["wall_hash_2"]
                g1, g2 = pair["grid_hash_1"], pair["grid_hash_2"]
                if (
                    swh in used_skel_wall
                    or sgh in used_skel_grid
                    or w1 in used_wall
                    or w2 in used_wall
                    or g1 in used_grid
                    or g2 in used_grid
                    or w1 in used_skel_wall
                    or w2 in used_skel_wall
                    or swh in used_wall
                ):
                    continue
                used_skel_wall.add(swh)
                used_skel_grid.add(sgh)
                used_wall.add(w1)
                used_wall.add(w2)
                used_grid.add(g1)
                used_grid.add(g2)
                collected[split_name].append(pair)
                found = True
                break

            if not found:
                raise RuntimeError(
                    f"Exceeded {max_outer_attempts} attempts generating TwinGate pair for "
                    f"split={split_name!r}, twin_type={TWIN_TYPE_NAMES[tt_id]!r}, spec={spec}."
                )

        out: dict[str, TwinGateSplit] = {}
        for name in split_order:
            spec = self.split_specs[name]
            pairs = collected[name]
            n_mazes = 2 * len(pairs)
            h = spec.grid_size
            if n_mazes == 0:
                out[name] = TwinGateSplit(
                    name=name,
                    grid_size=h,
                    r_req=spec.r_req,
                    min_len=spec.min_len,
                    max_len=spec.max_len,
                    rho_range=spec.rho_range,
                    grids=np.zeros((0, h, h), dtype=np.uint8),
                    masks=np.zeros((0, h, h), dtype=np.uint8),
                    opt_lens=np.zeros((0,), dtype=np.int32),
                    manhattan_dists=np.zeros((0,), dtype=np.int32),
                    detour_ratios=np.zeros((0,), dtype=np.float32),
                    twin_pair_ids=np.zeros((0,), dtype=np.int32),
                    twin_types=np.zeros((0,), dtype=np.uint8),
                    fork_v_a=np.zeros((0, 2), dtype=np.int32),
                    fork_v_b=np.zeros((0, 2), dtype=np.int32),
                    skel_wall_hashes=(),
                    skel_grid_hashes=(),
                    wall_hashes=(),
                    grid_hashes=(),
                )
                continue

            grids = np.empty((n_mazes, h, h), dtype=np.uint8)
            masks = np.empty((n_mazes, h, h), dtype=np.uint8)
            opt_lens = np.empty((n_mazes,), dtype=np.int32)
            manh = np.empty((n_mazes,), dtype=np.int32)
            detour = np.empty((n_mazes,), dtype=np.float32)
            pair_ids = np.empty((n_mazes,), dtype=np.int32)
            ttypes = np.empty((n_mazes,), dtype=np.uint8)
            fork_a = np.empty((n_mazes, 2), dtype=np.int32)
            fork_b = np.empty((n_mazes, 2), dtype=np.int32)
            swh_list: list[str] = []
            sgh_list: list[str] = []
            wh_list: list[str] = []
            gh_list: list[str] = []

            for pid, p in enumerate(pairs):
                i1, i2 = 2 * pid, 2 * pid + 1
                grids[i1] = p["x1"]
                grids[i2] = p["x2"]
                masks[i1] = p["m1"]
                masks[i2] = p["m2"]
                opt_lens[i1] = opt_lens[i2] = int(p["opt_len"])
                manh[i1] = manh[i2] = int(p["manhattan"])
                detour[i1] = detour[i2] = np.float32(p["detour_ratio"])
                pair_ids[i1] = pair_ids[i2] = pid
                ttypes[i1] = ttypes[i2] = int(p["twin_type_id"])
                fork_a[i1] = fork_a[i2] = p["vA"]
                fork_b[i1] = fork_b[i2] = p["vB"]
                swh_list.extend((p["skel_wall_hash"], p["skel_wall_hash"]))
                sgh_list.extend((p["skel_grid_hash"], p["skel_grid_hash"]))
                wh_list.extend((p["wall_hash_1"], p["wall_hash_2"]))
                gh_list.extend((p["grid_hash_1"], p["grid_hash_2"]))

            out[name] = TwinGateSplit(
                name=name,
                grid_size=h,
                r_req=spec.r_req,
                min_len=spec.min_len,
                max_len=spec.max_len,
                rho_range=spec.rho_range,
                grids=grids,
                masks=masks,
                opt_lens=opt_lens,
                manhattan_dists=manh,
                detour_ratios=detour,
                twin_pair_ids=pair_ids,
                twin_types=ttypes,
                fork_v_a=fork_a,
                fork_v_b=fork_b,
                skel_wall_hashes=tuple(swh_list),
                skel_grid_hashes=tuple(sgh_list),
                wall_hashes=tuple(wh_list),
                grid_hashes=tuple(gh_list),
            )
        return out

    def _save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        split_names = list(self.splits.keys())
        meta_specs = np.asarray(
            [
                [
                    int(self.split_specs[name].grid_size),
                    int(self.split_specs[name].min_len),
                    int(self.split_specs[name].max_len),
                    int(self.split_specs[name].r_req),
                    int(self.split_sizes[name]),
                ]
                for name in split_names
            ],
            dtype=np.int32,
        )
        meta_rhos = np.asarray(
            [[float(self.split_specs[name].rho_range[0]), float(self.split_specs[name].rho_range[1])] for name in split_names],
            dtype=np.float64,
        )
        payload: dict[str, Any] = {
            "meta_cache_version": np.asarray([TWINGATE_CACHE_VERSION], dtype=np.int32),
            "meta_seed": np.asarray([self.seed], dtype=np.int64),
            "meta_split_names": np.asarray(split_names, dtype=str),
            "meta_split_specs": meta_specs,
            "meta_split_rhos": meta_rhos,
        }
        for name, sp in self.splits.items():
            payload[f"{name}_grids"] = sp.grids
            payload[f"{name}_masks"] = sp.masks
            payload[f"{name}_opt_lens"] = sp.opt_lens
            payload[f"{name}_manhattan_dists"] = sp.manhattan_dists
            payload[f"{name}_detour_ratios"] = sp.detour_ratios
            payload[f"{name}_twin_pair_ids"] = sp.twin_pair_ids
            payload[f"{name}_twin_types"] = sp.twin_types
            payload[f"{name}_fork_v_a"] = sp.fork_v_a
            payload[f"{name}_fork_v_b"] = sp.fork_v_b
            payload[f"{name}_skel_wall_hashes"] = np.asarray(sp.skel_wall_hashes, dtype="<U64")
            payload[f"{name}_skel_grid_hashes"] = np.asarray(sp.skel_grid_hashes, dtype="<U64")
            payload[f"{name}_wall_hashes"] = np.asarray(sp.wall_hashes, dtype="<U64")
            payload[f"{name}_grid_hashes"] = np.asarray(sp.grid_hashes, dtype="<U64")

        tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        try:
            np.savez_compressed(tmp_path, **payload)
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _try_load_npz(self, path: Path) -> dict[str, TwinGateSplit] | None:
        try:
            with np.load(path, allow_pickle=False) as data:
                if "meta_cache_version" not in data.files or "meta_split_specs" not in data.files:
                    return None
                if int(data["meta_cache_version"][0]) != TWINGATE_CACHE_VERSION:
                    return None
                if int(data["meta_seed"][0]) != self.seed:
                    return None
                names = [str(x) for x in data["meta_split_names"].tolist()]
                if names != list(self.split_sizes.keys()):
                    return None
                saved_specs = np.asarray(data["meta_split_specs"], dtype=np.int32)
                saved_rhos = np.asarray(data["meta_split_rhos"], dtype=np.float64)
                if saved_specs.shape != (len(names), 5) or saved_rhos.shape != (len(names), 2):
                    return None

                out: dict[str, TwinGateSplit] = {}
                for idx, name in enumerate(names):
                    spec = self.split_specs[name]
                    req_sz = int(self.split_sizes[name])
                    if (
                        int(saved_specs[idx, 0]) != int(spec.grid_size)
                        or int(saved_specs[idx, 1]) != int(spec.min_len)
                        or int(saved_specs[idx, 2]) != int(spec.max_len)
                        or int(saved_specs[idx, 3]) != int(spec.r_req)
                        or int(saved_specs[idx, 4]) != req_sz
                    ):
                        return None
                    if (
                        abs(float(saved_rhos[idx, 0]) - float(spec.rho_range[0])) > 1e-9
                        or abs(float(saved_rhos[idx, 1]) - float(spec.rho_range[1])) > 1e-9
                    ):
                        return None

                    grids = np.asarray(data[f"{name}_grids"], dtype=np.uint8)
                    masks = np.asarray(data[f"{name}_masks"], dtype=np.uint8)
                    opt_lens = np.asarray(data[f"{name}_opt_lens"], dtype=np.int32)
                    manh = np.asarray(data[f"{name}_manhattan_dists"], dtype=np.int32)
                    detour = np.asarray(data[f"{name}_detour_ratios"], dtype=np.float32)
                    pair_ids = np.asarray(data[f"{name}_twin_pair_ids"], dtype=np.int32)
                    ttypes = np.asarray(data[f"{name}_twin_types"], dtype=np.uint8)
                    fork_a = np.asarray(data[f"{name}_fork_v_a"], dtype=np.int32)
                    fork_b = np.asarray(data[f"{name}_fork_v_b"], dtype=np.int32)
                    swh = tuple(str(x) for x in data[f"{name}_skel_wall_hashes"].tolist())
                    sgh = tuple(str(x) for x in data[f"{name}_skel_grid_hashes"].tolist())
                    wh = tuple(str(x) for x in data[f"{name}_wall_hashes"].tolist())
                    gh = tuple(str(x) for x in data[f"{name}_grid_hashes"].tolist())

                    if (
                        grids.shape != (req_sz, spec.grid_size, spec.grid_size)
                        or masks.shape != (req_sz, spec.grid_size, spec.grid_size)
                        or opt_lens.shape != (req_sz,)
                        or len(swh) != req_sz
                        or len(wh) != req_sz
                    ):
                        return None

                    out[name] = TwinGateSplit(
                        name=name,
                        grid_size=spec.grid_size,
                        r_req=spec.r_req,
                        min_len=spec.min_len,
                        max_len=spec.max_len,
                        rho_range=spec.rho_range,
                        grids=grids,
                        masks=masks,
                        opt_lens=opt_lens,
                        manhattan_dists=manh,
                        detour_ratios=detour,
                        twin_pair_ids=pair_ids,
                        twin_types=ttypes,
                        fork_v_a=fork_a,
                        fork_v_b=fork_b,
                        skel_wall_hashes=swh,
                        skel_grid_hashes=sgh,
                        wall_hashes=wh,
                        grid_hashes=gh,
                    )
                return out
        except (OSError, KeyError, ValueError):
            return None

    def audit(
        self,
        *,
        max_solver_audit_pairs: int | None = None,
        greedy_err_min: float = 0.80,
        inf_peel_err_min: float = 0.45,
    ) -> dict[str, Any]:
        """Run the full `audit_twingate_dataset` verification suite on this dataset."""
        return audit_twingate_dataset(
            self,
            max_solver_audit_pairs=max_solver_audit_pairs,
            greedy_err_min=greedy_err_min,
            inf_peel_err_min=inf_peel_err_min,
        )

    def audit_summary(self, *, max_solver_audit_pairs: int | None = None) -> dict[str, Any]:
        """Alias matching `DepthStratifiedMaze.audit_summary()`."""
        return self.audit(max_solver_audit_pairs=max_solver_audit_pairs)


# =============================================================================
# Full Identifiability & Zero-Leakage Audit Suite
# =============================================================================


def compute_local_oracle_error(
    split: TwinGateSplit,
    *,
    radius: int | None = None,
) -> tuple[float, float]:
    """Compute exact Bayes-optimal error of an omniscient `radius`-local lookup oracle.

    The oracle memorizes the exact map `(X|_{B_inf(v*, radius)}, v*) -> majority(Y*_{v*})`
    over the entire split (infinite width, arbitrary coordinate-dependent weights).
    Returns `(oracle_err_vA, oracle_err_vB)`. Under Theorem 1, both equal `0.50` identically.
    """
    n = len(split)
    if n == 0:
        return 0.0, 0.0
    r_eff = int(split.r_req if radius is None else radius)

    def _eval_fork(coords: np.ndarray) -> float:
        votes: dict[tuple[bytes, int, int], list[int]] = {}
        for i in range(n):
            vr, vc = int(coords[i, 0]), int(coords[i, 1])
            patch = _extract_chebyshev_patch(split.grids[i], (vr, vc), r_eff)
            key = (patch.tobytes(), vr, vc)
            votes.setdefault(key, []).append(int(split.masks[i, vr, vc]))
        errs = 0
        for ys in votes.values():
            ones = sum(ys)
            zeros = len(ys) - ones
            errs += min(ones, zeros)
        return float(errs) / float(n)

    return _eval_fork(split.fork_v_a), _eval_fork(split.fork_v_b)


def audit_twingate_dataset(
    dataset: TwinGateDetourMaze,
    *,
    max_solver_audit_pairs: int | None = None,
    greedy_err_min: float = 0.80,
    inf_peel_err_min: float = 0.45,
) -> dict[str, Any]:
    """Audit EVERY mathematical & leakage invariant of a `TwinGateDetourMaze` dataset.

    Verifies:
      1. Zero cross-split D4 overlap on skeleton wall hashes, skeleton grid hashes,
         maze wall hashes, and maze grid hashes (re-hashing raw grids to prevent metadata drift),
         plus strict within-split D4 uniqueness.
      2. Strict `MAZE_VOCAB_SIZE = 4` token range, 1 start & 1 goal per maze, binary masks.
      3. 50/50 Type I / Type II balance and exact twin wall-count parity on 100% of twin pairs.
      4. Exact Theorem 1 `B_inf(v*, r_req)` patch equality (`r=8` on `15x15`, `r=12` on `21x21`)
         for `v* in {S, v_A*, v_B*}`, exact `Y*_{v*}` inversion, and `oracle_r_err == 0.50` exact.
      5. Shortcut solver lower bounds (`greedy_err >= greedy_err_min`, `inf_peel_err >= inf_peel_err_min`,
         `inf_peel_type2_err == 1.0`, `bidir_bfs6_err >= 0.95`) and `exact_bfs_err == 0.0`.
      6. Detour ratio `rho` stats and regime-shift stability across splits.
    """
    split_names = list(dataset.splits.keys())

    # 1. Global D4 hash verification & zero-leakage check (recomputing raw grid hashes!)
    skel_wall_sets: dict[str, set[str]] = {}
    skel_grid_sets: dict[str, set[str]] = {}
    wall_sets: dict[str, set[str]] = {}
    grid_sets: dict[str, set[str]] = {}
    within_split_unique_ok = True
    hash_integrity_ok = True

    for name in split_names:
        sp = dataset.splits[name]
        recomputed_wh = [canonical_wall_hash(sp.grids[i]) for i in range(len(sp))]
        recomputed_gh = [canonical_grid_hash(sp.grids[i]) for i in range(len(sp))]
        if tuple(recomputed_wh) != sp.wall_hashes or tuple(recomputed_gh) != sp.grid_hashes:
            hash_integrity_ok = False

        sw_set = set(sp.skel_wall_hashes)
        sg_set = set(sp.skel_grid_hashes)
        w_set = set(recomputed_wh)
        g_set = set(recomputed_gh)
        if len(w_set) != len(sp) or len(g_set) != len(sp) or len(sw_set) != sp.n_pairs or len(sg_set) != sp.n_pairs:
            within_split_unique_ok = False

        skel_wall_sets[name] = sw_set
        skel_grid_sets[name] = sg_set
        wall_sets[name] = w_set
        grid_sets[name] = g_set

    cross_skel_wall = 0
    cross_skel_grid = 0
    cross_wall = 0
    cross_grid = 0
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            cross_skel_wall += len(skel_wall_sets[a] & skel_wall_sets[b])
            cross_skel_grid += len(skel_grid_sets[a] & skel_grid_sets[b])
            cross_wall += len(wall_sets[a] & wall_sets[b])
            cross_grid += len(grid_sets[a] & grid_sets[b])

    zero_leakage_ok = bool(
        hash_integrity_ok
        and within_split_unique_ok
        and cross_skel_wall == 0
        and cross_skel_grid == 0
        and cross_wall == 0
        and cross_grid == 0
    )

    per_split_audit: dict[str, Any] = {}
    all_vocab_ok = True
    all_wall_parity_ok = True
    all_type_balance_ok = True
    all_patch_ident_ok = True
    all_oracle_ok = True
    all_solver_bounds_ok = True
    all_rho_ok = True

    total_audited_mazes = 0
    total_greedy_errs = 0
    total_bfs6_errs = 0
    total_peel_errs = 0
    total_peel_t2_errs = 0
    total_t2_audited = 0
    total_exact_bfs_errs = 0

    for name in split_names:
        sp = dataset.splits[name]
        n = len(sp)
        if n == 0:
            per_split_audit[name] = {"count": 0, "n_pairs": 0}
            continue

        # 2. Vocab & mask sanity on 100% of split
        vocab_ok = bool(
            sp.grids.dtype == np.uint8
            and int(sp.grids.min()) >= 0
            and int(sp.grids.max()) < MAZE_VOCAB_SIZE
            and np.all((sp.masks == 0) | (sp.masks == 1))
            and np.all((sp.grids == CELL_START).sum(axis=(1, 2)) == 1)
            and np.all((sp.grids == CELL_GOAL).sum(axis=(1, 2)) == 1)
        )
        all_vocab_ok = all_vocab_ok and vocab_ok

        # 3 & 4. Twin wall-count parity, type balance, exact B_inf(v*, r_req) equality, & Y* inversion
        tcounts = sp.type_counts()
        expected_diff = 0 if (sp.n_pairs % 2 == 0) else 2
        type_balance_ok = abs(tcounts["type1_deadend"] - tcounts["type2_cycle"]) <= expected_diff
        all_type_balance_ok = all_type_balance_ok and type_balance_ok

        wall_parity_ok = True
        patch_ident_ok = True
        label_invert_ok = True
        opt_len_in_bounds = bool(
            int(sp.opt_lens.min()) >= sp.min_len and int(sp.opt_lens.max()) <= sp.max_len
        )
        min_gate_cheb = 10**9

        pair_indices = list(sp.iter_twin_pairs())
        for i1, i2 in pair_indices:
            x1, x2 = sp.grids[i1], sp.grids[i2]
            m1, m2 = sp.masks[i1], sp.masks[i2]
            if int((x1 == CELL_WALL).sum()) != int((x2 == CELL_WALL).sum()):
                wall_parity_ok = False
            if (
                int(sp.opt_lens[i1]) != int(sp.opt_lens[i2])
                or int(sp.twin_types[i1]) != int(sp.twin_types[i2])
                or sp.skel_wall_hashes[i1] != sp.skel_wall_hashes[i2]
                or not np.array_equal(sp.fork_v_a[i1], sp.fork_v_a[i2])
                or not np.array_equal(sp.fork_v_b[i1], sp.fork_v_b[i2])
            ):
                patch_ident_ok = False

            s1 = tuple(int(z) for z in np.argwhere(x1 == CELL_START)[0])
            s2 = tuple(int(z) for z in np.argwhere(x2 == CELL_START)[0])
            va = (int(sp.fork_v_a[i1, 0]), int(sp.fork_v_a[i1, 1]))
            vb = (int(sp.fork_v_b[i1, 0]), int(sp.fork_v_b[i1, 1]))
            if s1 != s2:
                patch_ident_ok = False

            for v_star in (s1, va, vb):
                p1 = _extract_chebyshev_patch(x1, v_star, sp.r_req)
                p2 = _extract_chebyshev_patch(x2, v_star, sp.r_req)
                if not np.array_equal(p1, p2):
                    patch_ident_ok = False

            diff_coords = np.argwhere(x1 != x2)
            if len(diff_coords) < 2:
                patch_ident_ok = False
            else:
                for v_star in (s1, va, vb):
                    cheb = np.maximum(
                        np.abs(diff_coords[:, 0] - v_star[0]),
                        np.abs(diff_coords[:, 1] - v_star[1]),
                    )
                    min_gate_cheb = min(min_gate_cheb, int(cheb.min()))

            if not (
                int(m1[va]) + int(m2[va]) == 1
                and int(m1[vb]) + int(m2[vb]) == 1
                and int(m1[va]) + int(m1[vb]) == 1
                and int(m2[va]) + int(m2[vb]) == 1
            ):
                label_invert_ok = False

        if min_gate_cheb < sp.r_req + 1:
            patch_ident_ok = False
        all_wall_parity_ok = all_wall_parity_ok and wall_parity_ok
        all_patch_ident_ok = all_patch_ident_ok and patch_ident_ok and label_invert_ok

        # Exact omniscient r-local lookup oracle on 100% of split
        oracle_va_err, oracle_vb_err = compute_local_oracle_error(sp, radius=sp.r_req)
        oracle_ok = abs(oracle_va_err - 0.50) < 1e-12 and abs(oracle_vb_err - 0.50) < 1e-12
        all_oracle_ok = all_oracle_ok and oracle_ok

        # 5. Empirical shortcut & exact BFS solver audit
        audit_pairs = pair_indices if max_solver_audit_pairs is None else pair_indices[: int(max_solver_audit_pairs)]
        n_audited_mazes = 2 * len(audit_pairs)
        greedy_errs = 0
        bfs6_errs = 0
        peel_errs = 0
        peel_t2_errs = 0
        n_t2_audited = 0
        exact_bfs_errs = 0

        for i1, i2 in audit_pairs:
            for idx in (i1, i2):
                gx = sp.grids[idx]
                mx = sp.masks[idx]
                tt = int(sp.twin_types[idx])

                ex_g, _, _ = verify_maze_prediction(gx, greedy_manhattan_solver(gx), mx)
                greedy_errs += int(not ex_g)

                ex_b, _, _ = verify_maze_prediction(gx, bounded_bidirectional_bfs_solver(gx, max_half_hops=6), mx)
                bfs6_errs += int(not ex_b)

                ex_p, _, _ = verify_maze_prediction(gx, infinite_deadend_peeling_solver(gx), mx)
                peel_errs += int(not ex_p)
                if tt == TWIN_TYPE_CYCLE:
                    n_t2_audited += 1
                    peel_t2_errs += int(not ex_p)

                bfs_len, bfs_uniq, bfs_mask = exact_bfs_shortest_path(gx)
                bfs_ok = (
                    bfs_uniq
                    and bfs_len == int(sp.opt_lens[idx])
                    and bfs_mask is not None
                    and np.array_equal(bfs_mask, mx)
                    and verify_maze_prediction(gx, mx, mx) == (True, True, True)
                )
                exact_bfs_errs += int(not bfs_ok)

        total_audited_mazes += n_audited_mazes
        total_greedy_errs += greedy_errs
        total_bfs6_errs += bfs6_errs
        total_peel_errs += peel_errs
        total_peel_t2_errs += peel_t2_errs
        total_t2_audited += n_t2_audited
        total_exact_bfs_errs += exact_bfs_errs

        greedy_err = float(greedy_errs) / float(max(1, n_audited_mazes))
        bfs6_err = float(bfs6_errs) / float(max(1, n_audited_mazes))
        inf_peel_err = float(peel_errs) / float(max(1, n_audited_mazes))
        inf_peel_t2_err = float(peel_t2_errs) / float(max(1, n_t2_audited)) if n_t2_audited > 0 else 1.0
        exact_bfs_err = float(exact_bfs_errs) / float(max(1, n_audited_mazes))

        split_solver_ok = bool(
            oracle_ok
            and greedy_err >= greedy_err_min
            and inf_peel_err >= inf_peel_err_min
            and (n_t2_audited == 0 or abs(inf_peel_t2_err - 1.0) < 1e-12)
            and bfs6_err >= 0.95
            and exact_bfs_err == 0.0
            and opt_len_in_bounds
        )
        all_solver_bounds_ok = all_solver_bounds_ok and split_solver_ok

        # 6. Detour ratio & regime stats
        manh_mean, rho_mean = sp.winding_stats()
        excess = sp.opt_lens.astype(np.int32) - sp.manhattan_dists.astype(np.int32)
        zero_excess_frac = float((excess == 0).mean())
        rho_min_val = float(sp.detour_ratios.min())
        rho_max_val = float(sp.detour_ratios.max())
        rho_in_range = bool(
            rho_min_val >= sp.rho_range[0] - 1e-5 and rho_max_val <= sp.rho_range[1] + 1e-5
        )
        all_rho_ok = all_rho_ok and rho_in_range and (zero_excess_frac == 0.0)

        rec: dict[str, Any] = {
            "count": n,
            "n_pairs": sp.n_pairs,
            "n_solver_audited_mazes": n_audited_mazes,
            "grid_size": sp.grid_size,
            "r_req": sp.r_req,
            "min_gate_chebyshev_dist": int(min_gate_cheb),
            "vocab_verified": vocab_ok,
            "type_counts": tcounts,
            "type_balance_verified": type_balance_ok,
            "wall_count_parity_verified": wall_parity_ok,
            "patch_indistinguishable_verified": bool(patch_ident_ok and label_invert_ok),
            "oracle_r_err": oracle_va_err,
            "oracle_r_vb_err": oracle_vb_err,
            "greedy_err": round(greedy_err, 6),
            "bidir_bfs6_err": round(bfs6_err, 6),
            "inf_peel_err": round(inf_peel_err, 6),
            "inf_peel_type2_err": round(inf_peel_t2_err, 6),
            "exact_bfs_err": round(exact_bfs_err, 6),
            "opt_len_min": int(sp.opt_lens.min()),
            "opt_len_max": int(sp.opt_lens.max()),
            "opt_len_mean": round(float(sp.opt_lens.mean()), 4),
            "opt_len_in_bounds": opt_len_in_bounds,
            "manhattan_dist_mean": round(manh_mean, 4),
            "detour_excess_mean": round(float(excess.mean()), 4),
            "zero_excess_frac": round(zero_excess_frac, 6),
            "detour_ratio_mean": round(rho_mean, 4),
            "detour_ratio_min": round(rho_min_val, 4),
            "detour_ratio_max": round(rho_max_val, 4),
            "rho_in_range": rho_in_range,
            "wall_density_mean": round(sp.wall_density_mean, 4),
            "unique_skel_wall_hashes": len(skel_wall_sets[name]),
            "unique_wall_hashes": len(wall_sets[name]),
            "unique_grid_hashes": len(grid_sets[name]),
            "depth_histogram": sp.depth_histogram(),
        }
        if sp.r_req == 8:
            rec["oracle_r8_err"] = oracle_va_err
        elif sp.r_req == 12:
            rec["oracle_r12_err"] = oracle_va_err
        per_split_audit[name] = rec

    rho_shift_21_over_train: float | None = None
    if (
        "train" in per_split_audit
        and "ood_deep_21" in per_split_audit
        and per_split_audit["train"].get("count", 0) > 0
        and per_split_audit["ood_deep_21"].get("count", 0) > 0
    ):
        rho_shift_21_over_train = round(
            float(per_split_audit["ood_deep_21"]["detour_ratio_mean"])
            / float(max(1e-9, per_split_audit["train"]["detour_ratio_mean"])),
            4,
        )

    pooled_greedy_err = round(float(total_greedy_errs) / float(max(1, total_audited_mazes)), 6)
    pooled_bfs6_err = round(float(total_bfs6_errs) / float(max(1, total_audited_mazes)), 6)
    pooled_peel_err = round(float(total_peel_errs) / float(max(1, total_audited_mazes)), 6)
    pooled_peel_t2_err = (
        round(float(total_peel_t2_errs) / float(max(1, total_t2_audited)), 6) if total_t2_audited > 0 else 1.0
    )
    pooled_exact_bfs_err = round(float(total_exact_bfs_errs) / float(max(1, total_audited_mazes)), 6)

    all_passed = bool(
        zero_leakage_ok
        and all_vocab_ok
        and all_wall_parity_ok
        and all_type_balance_ok
        and all_patch_ident_ok
        and all_oracle_ok
        and all_solver_bounds_ok
        and all_rho_ok
    )

    return {
        "seed": dataset.seed,
        "vocab_size": MAZE_VOCAB_SIZE,
        "cross_split_skel_wall_hash_overlap": cross_skel_wall,
        "cross_split_skel_grid_hash_overlap": cross_skel_grid,
        "cross_split_wall_hash_overlap": cross_wall,
        "cross_split_grid_hash_overlap": cross_grid,
        "hash_integrity_verified": hash_integrity_ok,
        "within_split_unique_verified": within_split_unique_ok,
        "zero_leakage_verified": zero_leakage_ok,
        "vocab_verified": all_vocab_ok,
        "twin_wall_parity_verified": all_wall_parity_ok,
        "type_balance_verified": all_type_balance_ok,
        "twin_indistinguishability_verified": bool(all_patch_ident_ok and all_oracle_ok),
        "solver_bounds_verified": all_solver_bounds_ok,
        "rho_verified": all_rho_ok,
        "oracle_r8_err": per_split_audit.get("train", {}).get("oracle_r8_err"),
        "oracle_r12_err": per_split_audit.get("ood_deep_21", {}).get("oracle_r12_err"),
        "train_oracle_r8_err": per_split_audit.get("train", {}).get("oracle_r8_err"),
        "ood_deep_21_oracle_r12_err": per_split_audit.get("ood_deep_21", {}).get("oracle_r12_err"),
        "greedy_err": pooled_greedy_err,
        "bidir_bfs6_err": pooled_bfs6_err,
        "inf_peel_err": pooled_peel_err,
        "inf_peel_type2_err": pooled_peel_t2_err,
        "exact_bfs_err": pooled_exact_bfs_err,
        "rho_shift_21_over_train": rho_shift_21_over_train,
        "all_passed": all_passed,
        "splits": per_split_audit,
    }


__all__ = [
    "CELL_GOAL",
    "CELL_OPEN",
    "CELL_START",
    "CELL_WALL",
    "DEFAULT_TWINGATE_CACHE_DIR",
    "DEFAULT_TWINGATE_SPECS",
    "DEFAULT_TWINGATE_SPLIT_SIZES",
    "FAST_SMOKE_TWINGATE_SPLIT_SIZES",
    "MAZE_VOCAB_SIZE",
    "TWINGATE_CACHE_VERSION",
    "TWIN_TYPE_CYCLE",
    "TWIN_TYPE_DEADEND",
    "TWIN_TYPE_NAMES",
    "TwinGateDetourMaze",
    "TwinGateSplit",
    "TwinGateSplitSpec",
    "audit_twingate_dataset",
    "bounded_bidirectional_bfs_solver",
    "canonical_grid_hash",
    "canonical_wall_hash",
    "compute_local_oracle_error",
    "default_twingate_cache_path",
    "exact_bfs_shortest_path",
    "exact_grid_hash",
    "generate_twin_gate_pair",
    "greedy_manhattan_solver",
    "infinite_deadend_peeling_solver",
    "verify_maze_prediction",
]
