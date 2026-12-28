"""Phase 8 Track A Stage A1 Zero-Shortcut Benchmarks (Amendment v1.1 — CPU-Tractable & Bayes-Solvable).

Strictly follows `docs/22_phase8_preregistration.md` (including Section 5 Amendment v1.1):
  - A1.1 `NonPrefixStructuredOverwrite`:
      * Single shared vocabulary `V = 64` (`[1 .. 63]`, zero 0-filler, zero disjoint bands).
      * Low-entropy predictable modular Markov background stream over the SAME shared vocab
        (`s_{t+1} = (s_t + 5 + jitter) mod 63`, jitter in `{-1, 0, +1}` with p = `[0.15, 0.70, 0.15]`,
        exact Bayes entropy `0.8188 nats` in `[0.5, 1.2]`).
      * Zero prefix shortcut: single-pair writes `[c0, c1, k, v]`, overwrites `[c0, c1, k, v_new]`
        (50% of active keys updated to `v_new != v_old`), and queries `[q0, q1, k]` are scattered at
        uniformly randomized non-prefix positions (guaranteed leading background prefix; write-position
        mean cleanly in `0.30-0.55 * T`; 100% strict `query_pos > last_write_pos`).
      * Compositional 2-token cue phrases strictly split into **6 `TRAIN_CUES`** vs **2 `HELDOUT_EVAL_CUES`**
        with 100% ZERO accidental non-cue cue-bigram collisions anywhere in `inputs`.
      * ID: `T = 128, kv = 10` (5 overwrites); `2x OOD`: `T = 256, kv = 18 > d_head = 16` (9 overwrites).
  - A1.2 `ContinualRuleShift v2` (Mathematically Solvable North Star Exams 1-4):
      * Single shared vocabulary `V = 64` (`[0 .. 63]`, zero 0-filler, zero disjoint bands).
      * Stratified palette-free disjoint `TRAIN_CTX_POOL` (48 tokens) vs `EVAL_CTX_POOL` (16 tokens);
        every world samples `K = 8` distinct entity tokens from `[0 .. 63]` recurring across shots so an
        ideal causal learner approaches 100% accuracy by 8-10 shots.
      * Compact 3-token transitions `[ctx, x_tok, y_obs_tok]` (supervising clean `y_tok` at `x_tok`).
      * Strictly disjoint `TRAIN_RULE_FAMILIES` (`cyclic_chain`, `pair_involution`, `hub_bijection`)
        vs `OOD_TEST_RULE_FAMILIES` (`cursed_pair_override`, `composed_shift_and_swap`).
      * Exam 1: Unseen OOD 1/3/5/10-shot + silent mid-stream rule flip (zero reset, zero marker) + `stale_rule_err`.
      * Exam 2: True non-reset continuous stream `W0 -> W1 -> W2 -> W3 -> re-query W0` (`4 x 8 = 32 > d_head = 16`)
        with strictly ZERO `reset_fast_state()`, measuring `W0_before`, `W0_after`, and `BWT`.
      * Exam 3: Forward Transfer (`FWT`) comparing 3-shot accuracy on W3 vs W0 along the un-reset stream.
      * Exam 4: Calibrated exact `20.0%` aleatoric observation noise on feedback tokens, clean 5/10-shot queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np
import torch


IGNORE_INDEX: int = -100

# ===========================================================================
# Benchmark A1.1 — NonPrefixStructuredOverwrite (Amendment v1.1: V=64)
# ===========================================================================

OVERWRITE_VOCAB_SIZE: int = 64   # Tokens strictly in [1 .. 63] (zero 0-filler!)
OVERWRITE_BG_STRIDE: int = 5     # gcd(5, 63) = 1 -> visits all 63 tokens uniformly
OVERWRITE_BG_JITTER_VALS: tuple[int, int, int] = (-1, 0, 1)
OVERWRITE_BG_JITTER_PROBS: tuple[float, float, float] = (0.15, 0.70, 0.15)  # H = 0.8188 nats

# Individual cue component tokens spread evenly across [1 .. 63] (zero disjoint bands!).
# Note: none of (head + 5 + {-1, 0, +1}) mod 63 lands on OVERWRITE_CUE_MODS = (25, 55), so the
# background Markov chain visits ALL 63 tokens uniformly while NEVER emitting an accidental cue bigram.
OVERWRITE_WRITE_HEADS: tuple[int, ...] = (7, 37)
OVERWRITE_QUERY_HEADS: tuple[int, ...] = (17, 47)
OVERWRITE_CUE_MODS: tuple[int, ...] = (25, 55)

# Compositional split: exact 6 train 2-token cues (3 write + 3 query) + 2 held-out eval cues (1 write + 1 query).
# Every individual head and modifier token appears in TRAIN_CUES AND freely in background/KV roles!
TRAIN_WRITE_CUES: tuple[tuple[int, int], ...] = (
    (OVERWRITE_WRITE_HEADS[0], OVERWRITE_CUE_MODS[0]),
    (OVERWRITE_WRITE_HEADS[0], OVERWRITE_CUE_MODS[1]),
    (OVERWRITE_WRITE_HEADS[1], OVERWRITE_CUE_MODS[0]),
)
HELDOUT_WRITE_CUES: tuple[tuple[int, int], ...] = (
    (OVERWRITE_WRITE_HEADS[1], OVERWRITE_CUE_MODS[1]),
)
TRAIN_QUERY_CUES: tuple[tuple[int, int], ...] = (
    (OVERWRITE_QUERY_HEADS[0], OVERWRITE_CUE_MODS[0]),
    (OVERWRITE_QUERY_HEADS[0], OVERWRITE_CUE_MODS[1]),
    (OVERWRITE_QUERY_HEADS[1], OVERWRITE_CUE_MODS[0]),
)
HELDOUT_QUERY_CUES: tuple[tuple[int, int], ...] = (
    (OVERWRITE_QUERY_HEADS[1], OVERWRITE_CUE_MODS[1]),
)

TRAIN_CUES: frozenset[tuple[int, int]] = frozenset(TRAIN_WRITE_CUES + TRAIN_QUERY_CUES)
HELDOUT_EVAL_CUES: frozenset[tuple[int, int]] = frozenset(HELDOUT_WRITE_CUES + HELDOUT_QUERY_CUES)
ALL_OVERWRITE_CUES: frozenset[tuple[int, int]] = TRAIN_CUES | HELDOUT_EVAL_CUES


def background_markov_entropy_nats() -> float:
    """Exact theoretical per-step transition entropy (in nats) of the A1.1 background Markov chain."""
    return float(-sum(p * math.log(p) for p in OVERWRITE_BG_JITTER_PROBS if p > 0.0))


@dataclass(frozen=True)
class OverwriteBatch:
    inputs: torch.Tensor               # [B, T] long in [1 .. V-1]
    labels: torch.Tensor               # [B, T] long (IGNORE_INDEX outside query targets)
    bg_labels: torch.Tensor            # [B, T] long (next background token on bg->bg transitions, else IGNORE_INDEX)
    overwrite_mask: torch.Tensor       # [B, T] bool (True on overwritten-key query targets)
    retain_mask: torch.Tensor          # [B, T] bool (True on untouched-key query targets)
    stale_targets: torch.Tensor        # [B, T] long (old value at overwritten query positions, else IGNORE_INDEX)
    write_positions: torch.Tensor      # [B, T] bool (True at all initial write + overwrite value positions)
    init_write_positions: torch.Tensor # [B, T] bool (True at initial write value positions)
    cue_positions: torch.Tensor        # [B, T] bool (True at start index c0 of every explicit 2-token cue phrase)


def _sample_bg_run(rng: np.random.Generator, length: int, vocab_size: int) -> np.ndarray:
    """Generate a predictable low-entropy modular Markov chain over [1 .. vocab_size - 1]."""
    if length <= 0:
        return np.empty((0,), dtype=np.int64)
    mod = vocab_size - 1  # 63 states -> tokens in [1 .. 63]
    out = np.empty((length,), dtype=np.int64)
    state = int(rng.integers(0, mod))
    out[0] = state + 1
    if length > 1:
        jitters = rng.choice(
            OVERWRITE_BG_JITTER_VALS,
            size=length - 1,
            replace=True,
            p=OVERWRITE_BG_JITTER_PROBS,
        )
        for i in range(1, length):
            state = (state + OVERWRITE_BG_STRIDE + int(jitters[i - 1])) % mod
            out[i] = state + 1
    return out


def _distribute_background_gaps(
    rng: np.random.Generator,
    total_bg: int,
    n_gaps: int,
    *,
    lead_min: int,
    lead_max: int,
    tail_max: int = 8,
) -> np.ndarray:
    """Allocate `total_bg` background tokens across `n_gaps` slots with clustered multi-step runs."""
    gaps = np.zeros((n_gaps,), dtype=np.int64)
    if total_bg <= 0 or n_gaps <= 0:
        return gaps

    lo = min(lead_min, total_bg)
    hi = min(max(lo, lead_max), total_bg)
    lead = int(rng.integers(lo, hi + 1)) if hi > lo else lo
    gaps[0] = lead
    rem = total_bg - lead
    if rem <= 0 or n_gaps == 1:
        return gaps

    t_hi = min(tail_max, rem // 4)
    tail = int(rng.integers(0, t_hi + 1)) if t_hi > 0 else 0
    gaps[-1] = tail
    rem -= tail
    if rem <= 0 or n_gaps <= 2:
        gaps[0] += rem
        return gaps

    interior_n = n_gaps - 2
    n_active = max(1, min(interior_n, max(3, rem // 5)))
    active_idx = rng.choice(interior_n, size=n_active, replace=False) + 1
    weights = rng.dirichlet(np.ones(n_active, dtype=np.float64) * 1.2)
    alloc = rng.multinomial(rem, weights)
    gaps[active_idx] += alloc
    return gaps


def generate_nonprefix_overwrite_batch(
    batch_size: int,
    *,
    seq_len: int = 128,
    num_kv_pairs: int = 10,
    overwrite_frac: float = 0.5,
    vocab_size: int = OVERWRITE_VOCAB_SIZE,
    cue_split: str = "train",
    write_group_size: int = 1,
    query_group_size: int = 1,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    device: str | torch.device = "cpu",
) -> OverwriteBatch:
    """Generate a batch of A1.1 `NonPrefixStructuredOverwrite` sequences (Amendment v1.1).

    Default ID: `seq_len=128, num_kv_pairs=10` (5 overwrites, `V=64`).
    Default 2x OOD: `seq_len=256, num_kv_pairs=18 > d_head=16` (9 overwrites, `V=64`).
    Each write/overwrite event is `[c0, c1, k, v]` (4 tokens) and each query is `[q0, q1, k]` (3 tokens),
    scattered at non-prefix randomized positions with predictable modular Markov background runs and
    100% ZERO accidental non-cue cue-bigram collisions.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if vocab_size != OVERWRITE_VOCAB_SIZE:
        raise ValueError(f"NonPrefixStructuredOverwrite requires vocab_size={OVERWRITE_VOCAB_SIZE}, got {vocab_size}")
    if cue_split == "train":
        write_cues = TRAIN_WRITE_CUES
        query_cues = TRAIN_QUERY_CUES
    elif cue_split == "heldout":
        write_cues = HELDOUT_WRITE_CUES
        query_cues = HELDOUT_QUERY_CUES
    else:
        raise ValueError(f"cue_split must be 'train' or 'heldout', got {cue_split!r}")

    n_ow = max(1, min(num_kv_pairs - 1, int(round(num_kv_pairs * overwrite_frac))))
    need_unique = 2 * num_kv_pairs + n_ow
    if need_unique >= vocab_size:
        raise ValueError(f"vocab_size={vocab_size} too small for {need_unique} unique episode tokens")

    n_w_bursts = math.ceil(num_kv_pairs / write_group_size)
    n_o_bursts = math.ceil(n_ow / write_group_size)
    n_q_bursts = math.ceil(num_kv_pairs / query_group_size)
    event_tokens = (2 * n_w_bursts + 2 * num_kv_pairs) + (2 * n_o_bursts + 2 * n_ow) + (2 * n_q_bursts + num_kv_pairs)
    total_bg = seq_len - event_tokens
    if total_bg < 12:
        raise ValueError(
            f"seq_len={seq_len} leaves only {total_bg} background tokens for num_kv_pairs={num_kv_pairs} "
            f"(need >= {event_tokens + 12})"
        )

    inputs = np.empty((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    bg_labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    overwrite_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    retain_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_targets = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    write_positions = np.zeros((batch_size, seq_len), dtype=np.bool_)
    init_write_positions = np.zeros((batch_size, seq_len), dtype=np.bool_)
    cue_positions = np.zeros((batch_size, seq_len), dtype=np.bool_)

    for b in range(batch_size):
        for _ep_try in range(128):
            uniq = rng.choice(vocab_size - 1, size=need_unique, replace=False) + 1
            keys = uniq[:num_kv_pairs]
            vals_old = uniq[num_kv_pairs : 2 * num_kv_pairs]
            vals_new = uniq[2 * num_kv_pairs :]
            if any((int(keys[i]), int(vals_old[i])) in ALL_OVERWRITE_CUES for i in range(num_kv_pairs)):
                continue

            perm_keys = rng.permutation(num_kv_pairs)
            ow_key_ids = perm_keys[:n_ow]
            ow_set = set(ow_key_ids.tolist())
            latest_val = vals_old.copy()
            stale_val = np.full(num_kv_pairs, IGNORE_INDEX, dtype=np.int64)
            bad_ow = False
            for idx_in_ow, ki in enumerate(ow_key_ids):
                if (int(keys[ki]), int(vals_new[idx_in_ow])) in ALL_OVERWRITE_CUES:
                    bad_ow = True
                    break
                latest_val[ki] = vals_new[idx_in_ow]
                stale_val[ki] = vals_old[ki]
            if bad_ow:
                continue

            # Initial write bursts
            w_order = rng.permutation(num_kv_pairs)
            w_bursts: list[tuple[str, list[int]]] = []
            key_w_burst: dict[int, int] = {}
            for bi in range(n_w_bursts):
                grp = w_order[bi * write_group_size : (bi + 1) * write_group_size].tolist()
                w_bursts.append(("W", grp))
                for ki in grp:
                    key_w_burst[ki] = bi

            # Overwrite bursts ordered roughly by their keys' initial writes
            ow_sorted = sorted(ow_key_ids.tolist(), key=lambda ki: (key_w_burst[ki], float(rng.random())))
            o_bursts: list[tuple[str, list[int], int]] = []
            key_o_burst: dict[int, int] = {}
            for bi in range(n_o_bursts):
                grp = ow_sorted[bi * write_group_size : (bi + 1) * write_group_size]
                dep_w = max(key_w_burst[ki] for ki in grp)
                o_bursts.append(("O", grp, dep_w))
                for ki in grp:
                    key_o_burst[ki] = bi

            # Valid randomized topological interleaving of W and O bursts
            events: list[tuple[str, list[int]]] = []
            placed_w = 0
            placed_o = 0
            w_done_at: dict[int, int] = {}
            o_done_at: dict[int, int] = {}
            while placed_w < n_w_bursts or placed_o < n_o_bursts:
                can_w = placed_w < n_w_bursts
                can_o = (
                    placed_o < n_o_bursts
                    and o_bursts[placed_o][2] < placed_w
                    and (len(events) - w_done_at[o_bursts[placed_o][2]] >= 2 or not can_w)
                )
                if can_w and can_o:
                    p_o = 0.45 if placed_w >= max(2, n_w_bursts // 2) else 0.25
                    choose_o = bool(rng.random() < p_o)
                elif can_o:
                    choose_o = True
                else:
                    choose_o = False

                if choose_o:
                    _, grp, _ = o_bursts[placed_o]
                    o_done_at[placed_o] = len(events)
                    events.append(("O", grp))
                    placed_o += 1
                else:
                    _, grp = w_bursts[placed_w]
                    w_done_at[placed_w] = len(events)
                    events.append(("W", grp))
                    placed_w += 1

            def _last_event_idx(ki: int) -> int:
                if ki in key_o_burst:
                    return o_done_at[key_o_burst[ki]]
                return w_done_at[key_w_burst[ki]]

            q_sorted = sorted(range(num_kv_pairs), key=lambda ki: (_last_event_idx(ki), float(rng.random())))
            q_bursts: list[tuple[str, list[int]]] = []
            for bi in range(n_q_bursts):
                grp = q_sorted[bi * query_group_size : (bi + 1) * query_group_size]
                q_bursts.append(("Q", grp))

            # Tag original W/O events with stable `orig_id` so early-query insertions ALWAYS recompute
            # live dependency indices in `full_events` (strictly preventing any query <= last write!).
            full_events: list[tuple[int | None, str, list[int]]] = [
                (oid, kind, grp) for oid, (kind, grp) in enumerate(events)
            ]
            remaining_q: list[tuple[int | None, str, list[int]]] = []
            min_sep_events = 5  # >= 5 events (>= 16-20 tokens > window_size=12!)
            for _, q_grp in q_bursts:
                dep_ids = {_last_event_idx(ki) for ki in q_grp}
                cur_dep_pos = max(pos_i for pos_i, (oid, _, _) in enumerate(full_events) if oid in dep_ids)
                min_insert = cur_dep_pos + min_sep_events
                if min_insert < len(full_events) and rng.random() < 0.5:
                    ins_pos = int(rng.integers(min_insert, len(full_events) + 1))
                    full_events.insert(ins_pos, (None, "Q", q_grp))
                else:
                    remaining_q.append((None, "Q", q_grp))
            rng.shuffle(remaining_q)
            full_events.extend(remaining_q)

            # Mandatory leading background prefix so writes NEVER cluster in [0..9]
            n_gaps = len(full_events) + 1
            lead_min = max(10, int(round(0.10 * seq_len)))
            lead_max = min(total_bg - max(6, total_bg // 3), max(lead_min + 4, int(round(0.20 * seq_len))))
            gaps = _distribute_background_gaps(
                rng,
                total_bg,
                n_gaps,
                lead_min=lead_min,
                lead_max=max(lead_min, lead_max),
                tail_max=min(8, max(2, total_bg // 8)),
            )

            row_in = np.empty((seq_len,), dtype=np.int64)
            row_lab = np.full((seq_len,), IGNORE_INDEX, dtype=np.int64)
            row_bg = np.full((seq_len,), IGNORE_INDEX, dtype=np.int64)
            row_ow = np.zeros((seq_len,), dtype=np.bool_)
            row_ret = np.zeros((seq_len,), dtype=np.bool_)
            row_stale = np.full((seq_len,), IGNORE_INDEX, dtype=np.int64)
            row_wpos = np.zeros((seq_len,), dtype=np.bool_)
            row_iwpos = np.zeros((seq_len,), dtype=np.bool_)
            row_cue = np.zeros((seq_len,), dtype=np.bool_)

            pos = 0
            last_write_pos: dict[int, int] = {}
            for ei, (_, kind, grp) in enumerate(full_events):
                g_len = int(gaps[ei])
                if g_len > 0:
                    bg_run = _sample_bg_run(rng, g_len, vocab_size)
                    while pos > 0 and (int(row_in[pos - 1]), int(bg_run[0])) in ALL_OVERWRITE_CUES:
                        bg_run = _sample_bg_run(rng, g_len, vocab_size)
                    row_in[pos : pos + g_len] = bg_run
                    if g_len > 1:
                        row_bg[pos : pos + g_len - 1] = bg_run[1:]
                    pos += g_len

                if kind in ("W", "O"):
                    c0, c1 = write_cues[int(rng.integers(0, len(write_cues)))]
                    row_in[pos] = c0
                    row_in[pos + 1] = c1
                    row_cue[pos] = True
                    pos += 2
                    for ki in grp:
                        val = int(vals_old[ki]) if kind == "W" else int(latest_val[ki])
                        row_in[pos] = int(keys[ki])
                        row_in[pos + 1] = val
                        row_wpos[pos + 1] = True
                        if kind == "W":
                            row_iwpos[pos + 1] = True
                        last_write_pos[ki] = pos + 1
                        pos += 2
                else:
                    q0, q1 = query_cues[int(rng.integers(0, len(query_cues)))]
                    row_in[pos] = q0
                    row_in[pos + 1] = q1
                    row_cue[pos] = True
                    pos += 2
                    for ki in grp:
                        assert ki in last_write_pos and pos > last_write_pos[ki], (
                            f"Causal violation: query for key {ki} at {pos} <= write at {last_write_pos.get(ki)}"
                        )
                        row_in[pos] = int(keys[ki])
                        row_lab[pos] = int(latest_val[ki])
                        if ki in ow_set:
                            row_ow[pos] = True
                            row_stale[pos] = int(stale_val[ki])
                        else:
                            row_ret[pos] = True
                        pos += 1

            tail_len = int(gaps[-1])
            if tail_len > 0:
                bg_run = _sample_bg_run(rng, tail_len, vocab_size)
                while pos > 0 and (int(row_in[pos - 1]), int(bg_run[0])) in ALL_OVERWRITE_CUES:
                    bg_run = _sample_bg_run(rng, tail_len, vocab_size)
                row_in[pos : pos + tail_len] = bg_run
                if tail_len > 1:
                    row_bg[pos : pos + tail_len - 1] = bg_run[1:]
                pos += tail_len
            assert pos == seq_len, f"Internal layout mismatch: {pos} != {seq_len}"

            # Guarantee 100% ZERO accidental cue bigrams outside explicit cue_positions
            has_accidental_cue = False
            for t in range(seq_len - 1):
                if not row_cue[t] and (int(row_in[t]), int(row_in[t + 1])) in ALL_OVERWRITE_CUES:
                    has_accidental_cue = True
                    break
            if not has_accidental_cue:
                inputs[b] = row_in
                labels[b] = row_lab
                bg_labels[b] = row_bg
                overwrite_mask[b] = row_ow
                retain_mask[b] = row_ret
                stale_targets[b] = row_stale
                write_positions[b] = row_wpos
                init_write_positions[b] = row_iwpos
                cue_positions[b] = row_cue
                break
        else:
            raise RuntimeError("Failed to sample collision-free A1.1 episode within 128 attempts")

    dev = torch.device(device)
    return OverwriteBatch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        bg_labels=torch.from_numpy(bg_labels).to(dev),
        overwrite_mask=torch.from_numpy(overwrite_mask).to(dev),
        retain_mask=torch.from_numpy(retain_mask).to(dev),
        stale_targets=torch.from_numpy(stale_targets).to(dev),
        write_positions=torch.from_numpy(write_positions).to(dev),
        init_write_positions=torch.from_numpy(init_write_positions).to(dev),
        cue_positions=torch.from_numpy(cue_positions).to(dev),
    )


class NonPrefixStructuredOverwrite:
    """Object-oriented benchmark wrapper for A1.1 `NonPrefixStructuredOverwrite`."""

    vocab_size: int = OVERWRITE_VOCAB_SIZE
    train_cues: frozenset[tuple[int, int]] = TRAIN_CUES
    heldout_eval_cues: frozenset[tuple[int, int]] = HELDOUT_EVAL_CUES

    def __init__(
        self,
        *,
        seq_len: int = 128,
        num_kv_pairs: int = 10,
        overwrite_frac: float = 0.5,
        cue_split: str = "train",
    ) -> None:
        self.seq_len = int(seq_len)
        self.num_kv_pairs = int(num_kv_pairs)
        self.overwrite_frac = float(overwrite_frac)
        self.cue_split = str(cue_split)

    def sample_batch(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ) -> OverwriteBatch:
        return generate_nonprefix_overwrite_batch(
            batch_size,
            seq_len=self.seq_len,
            num_kv_pairs=self.num_kv_pairs,
            overwrite_frac=self.overwrite_frac,
            cue_split=self.cue_split,
            rng=rng,
            seed=seed,
            device=device,
        )


@torch.no_grad()
def evaluate_nonprefix_overwrite(
    model: torch.nn.Module,
    *,
    seq_len: int = 128,
    num_kv_pairs: int = 10,
    cue_split: str = "train",
    eval_batches: int = 8,
    batch_size: int = 16,
    seed: int = 9999,
    streaming: bool = True,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate `acc`, `overwrite_acc`, `stale_err`, `retain_acc`, and `bg_nll` strictly under streaming."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    tot_corr = tot_n = 0.0
    ow_corr = ow_n = stale_hits = 0.0
    ret_corr = ret_n = 0.0
    bg_nll_sum = bg_n = 0.0

    for _ in range(eval_batches):
        batch = generate_nonprefix_overwrite_batch(
            batch_size,
            seq_len=seq_len,
            num_kv_pairs=num_kv_pairs,
            cue_split=cue_split,
            rng=rng,
            device=dev,
        )
        logits = model.forward_streaming(batch.inputs) if streaming else model(batch.inputs)
        preds = logits.argmax(dim=-1)
        valid = batch.labels != IGNORE_INDEX
        tot_corr += float(((preds == batch.labels) & valid).sum().item())
        tot_n += float(valid.sum().item())

        if bool(batch.overwrite_mask.any()):
            ow_corr += float(((preds == batch.labels) & batch.overwrite_mask).sum().item())
            ow_n += float(batch.overwrite_mask.sum().item())
            stale_hits += float(((preds == batch.stale_targets) & batch.overwrite_mask).sum().item())
        if bool(batch.retain_mask.any()):
            ret_corr += float(((preds == batch.labels) & batch.retain_mask).sum().item())
            ret_n += float(batch.retain_mask.sum().item())

        bg_valid = batch.bg_labels != IGNORE_INDEX
        if bool(bg_valid.any()):
            bg_loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                batch.bg_labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            bg_nll_sum += float(bg_loss.item())
            bg_n += float(bg_valid.sum().item())

    if was_training:
        model.train()
    return {
        "acc": tot_corr / max(1.0, tot_n),
        "overwrite_acc": ow_corr / max(1.0, ow_n),
        "stale_err": stale_hits / max(1.0, ow_n),
        "retain_acc": ret_corr / max(1.0, ret_n),
        "bg_nll": bg_nll_sum / max(1.0, bg_n),
    }


# ===========================================================================
# Benchmark A1.2 — ContinualRuleShift v2 (Amendment v1.1: V=64, K=8, 3-tok)
# ===========================================================================

CONTINUAL_VOCAB_SIZE: int = 64   # Single shared vocab [0 .. 63], zero 0-filler, zero disjoint bands
WORLD_NUM_ENTITIES: int = 8      # K = 8 recurring entities per world (4 worlds x 8 = 32 > d_head=16!)
TRANSITION_LEN: int = 3          # Compact 3-token transitions: [ctx, x_tok, y_obs_tok]

TRAIN_RULE_FAMILIES: tuple[str, ...] = (
    "cyclic_chain",
    "pair_involution",
    "hub_bijection",
)
OOD_TEST_RULE_FAMILIES: tuple[str, ...] = (
    "cursed_pair_override",
    "composed_shift_and_swap",
)


def _make_continual_ctx_splits() -> tuple[np.ndarray, np.ndarray]:
    """Stratified palette-free split of [0 .. 63] into 48 TRAIN_CTX_POOL and 16 EVAL_CTX_POOL tokens."""
    g = np.random.default_rng(20260801)
    # Draw exact 4 EVAL_CTX tokens from each quartile [0..15], [16..31], [32..47], [48..63]
    eval_parts: list[np.ndarray] = []
    train_parts: list[np.ndarray] = []
    for q in range(4):
        block = np.arange(q * 16, (q + 1) * 16, dtype=np.int64)
        g.shuffle(block)
        eval_parts.append(block[:4])
        train_parts.append(block[4:])
    return np.concatenate(train_parts).copy(), np.concatenate(eval_parts).copy()


TRAIN_CTX_POOL, EVAL_CTX_POOL = _make_continual_ctx_splits()


@dataclass(frozen=True)
class WorldRuleSpec:
    """In-context learnable structured law `f_W: E -> E` over `K = 8` distinct entity tokens from `[0..63]`."""

    family: str
    entities: tuple[int, ...]     # K = 8 distinct token IDs from [0..63]
    mapping: tuple[int, ...]      # Local index map: entities[i] -> entities[mapping[i]]

    def next_idx(self, idx: int) -> int:
        return self.mapping[idx]

    def apply_token(self, x_tok: int) -> int:
        idx = self.entities.index(x_tok)
        return self.entities[self.mapping[idx]]

    def pair_dict(self) -> dict[int, int]:
        return {self.entities[i]: self.entities[self.mapping[i]] for i in range(len(self.entities))}


def _build_local_mapping(family: str, k: int, rng: np.random.Generator) -> tuple[int, ...]:
    """Build local index law `i -> j` in `{0 .. k-1}` strictly for the requested family."""
    assert k == WORLD_NUM_ENTITIES
    if family == "cyclic_chain":
        step = int(rng.choice([1, 2]))
        return tuple((i + step) % k for i in range(k))
    if family == "pair_involution":
        # Disjoint 2-cycles: (0<->1), (2<->3), (4<->5), (6<->7)
        return (1, 0, 3, 2, 5, 4, 7, 6)
    if family == "hub_bijection":
        # 2-to-1 converging hub map: peripheral entities 0..3 map 2-to-1 onto anchor hubs (4, 5),
        # while anchors 4..7 form a 4-cycle (4->6->5->7->4).
        return (4, 4, 5, 5, 6, 7, 5, 4)
    if family == "cursed_pair_override":
        # Base pair_involution on (0<->1), (2<->3) + 2 cursed pairs (4,5),(6,7) forming a 4-cycle (cycle type (2,2,4)):
        # 4->5, 5->6 (NOT 4!), 6->7, 7->4 (NOT 6!)
        return (1, 0, 3, 2, 5, 6, 7, 4)
    if family == "composed_shift_and_swap":
        # Strictly non-isomorphic (3, 5) derangement: one 3-cycle (0->1->2->0) + one 5-cycle (3->4->5->6->7->3),
        # zero fixed points; strictly disjoint isomorphism class from (8,), (4,4), (2,2,2,2), (2,2,4), and hub_bijection!
        return (1, 2, 0, 4, 5, 6, 7, 3)
    raise ValueError(f"Unknown rule family {family!r}")


def sample_world_rule(
    family: str,
    rng: np.random.Generator,
    *,
    entities: tuple[int, ...] | None = None,
    exclude_tokens: set[int] | None = None,
    avoid_mapping_from: WorldRuleSpec | None = None,
) -> WorldRuleSpec:
    """Sample a random `WorldRuleSpec` strictly from `family` over `K = 8` distinct tokens from `[0..63]`."""
    k = WORLD_NUM_ENTITIES
    if entities is None:
        excl = set() if exclude_tokens is None else set(exclude_tokens)
        pool = np.array([tok for tok in range(CONTINUAL_VOCAB_SIZE) if tok not in excl], dtype=np.int64)
        chosen = tuple(int(v) for v in rng.choice(pool, size=k, replace=False))
    else:
        assert len(entities) == k
        # Permute entity roles for the new rule while keeping the same K=8 domain (e.g. silent mid-stream flip!)
        chosen = tuple(int(v) for v in rng.permutation(np.array(entities, dtype=np.int64)))

    if avoid_mapping_from is None:
        m = _build_local_mapping(family, k, rng)
        return WorldRuleSpec(family=family, entities=chosen, mapping=m)

    # For silent rule flip: guarantee >= 75% (at least 6/8) of entity mappings strictly differ from old rule!
    old_map = avoid_mapping_from.pair_dict()
    for _ in range(64):
        cand_ents = tuple(int(v) for v in rng.permutation(np.array(chosen, dtype=np.int64)))
        m = _build_local_mapping(family, k, rng)
        cand = WorldRuleSpec(family=family, entities=cand_ents, mapping=m)
        new_map = cand.pair_dict()
        n_diff = sum(1 for tok, y_new in new_map.items() if old_map.get(tok) != y_new)
        if n_diff >= 6:
            return cand
    return cand


def _emit_world_transitions(
    rule: WorldRuleSpec,
    ctx_tok: int,
    n_steps: int,
    rng: np.random.Generator,
    *,
    corrupt_indices: set[int] | None = None,
    avoid_match_rule: WorldRuleSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Emit `n_steps` 3-token transitions `[ctx, x_tok, y_obs_tok]` with smooth recurring entity coverage.

    Coverage & recurrence property (identical in train and eval, zero hardcoded repeat indices):
      - All `K = 8` entities are guaranteed visited within the first `min(n_steps, 10)` transitions
        (with randomized early recurrence `p_repeat = 0.35`), so 1/3/5-shot probe early induction &
        symmetry while `10-shot` and post-world probes (`n_steps >= 12`) are 100% Bayes-solvable!

    Returns:
      - `tokens`: `[3 * n_steps]` input token IDs
      - `labels`: `[3 * n_steps]` clean next-token targets at `3*t + 1`, else `IGNORE_INDEX`
      - `stale_labels`: `[3 * n_steps]` old-rule output at `3*t + 1` where `y_old != y_new`, else `IGNORE_INDEX`
      - `corrupted_mask`: `[n_steps]` bool indicating which transitions had corrupted feedback
      - `seen_before_mask`: `[n_steps]` bool indicating whether `x_tok` (or its symmetric partner) was seen earlier
    """
    k = len(rule.entities)
    tokens = np.empty((TRANSITION_LEN * n_steps,), dtype=np.int64)
    labels = np.full((TRANSITION_LEN * n_steps,), IGNORE_INDEX, dtype=np.int64)
    stale = np.full((TRANSITION_LEN * n_steps,), IGNORE_INDEX, dtype=np.int64)
    corrupted = np.zeros((n_steps,), dtype=np.bool_)
    seen_before = np.zeros((n_steps,), dtype=np.bool_)

    old_map = avoid_match_rule.pair_dict() if avoid_match_rule is not None else None
    new_map = rule.pair_dict()

    # For silent rule flip (`avoid_match_rule` provided), prioritize entities whose mapping ACTUALLY flipped first!
    if old_map is not None:
        flipped_idxs = [i for i in range(k) if old_map.get(rule.entities[i]) != new_map[rule.entities[i]]]
        same_idxs = [i for i in range(k) if i not in flipped_idxs]
        rng.shuffle(flipped_idxs)
        rng.shuffle(same_idxs)
        unseen = flipped_idxs + same_idxs
    else:
        unseen = rng.permutation(k).tolist()

    seen: list[int] = []
    seen_targets: set[int] = set()
    cover_horizon = min(n_steps, 10)
    prev_idx = -1

    for t in range(n_steps):
        if t == 0:
            x_idx = unseen.pop(0)
        elif len(unseen) > 0 and len(unseen) >= max(1, cover_horizon - t):
            x_idx = unseen.pop(0)
        elif len(unseen) == 0:
            cands = [i for i in range(k) if i != prev_idx]
            if old_map is not None:
                diff_cands = [i for i in cands if old_map.get(rule.entities[i]) != new_map[rule.entities[i]]]
                if diff_cands:
                    cands = diff_cands
            x_idx = int(cands[int(rng.integers(0, len(cands)))])
        else:
            if rng.random() < 0.35 and seen:
                # 50% repeat an already-seen x, 50% probe the target y of previous step (tests involution symmetry!)
                y_prev = rule.next_idx(prev_idx)
                if t == 1 and y_prev != prev_idx and rng.random() < 0.5:
                    x_idx = y_prev
                    if x_idx in unseen:
                        unseen.remove(x_idx)
                else:
                    pool_s = [i for i in seen if i != prev_idx] or seen
                    x_idx = int(pool_s[int(rng.integers(0, len(pool_s)))])
            else:
                x_idx = unseen.pop(0)

        x_tok = int(rule.entities[x_idx])
        y_idx = rule.next_idx(x_idx)
        y_tok = int(rule.entities[y_idx])
        seen_before[t] = (x_idx in seen) or (x_idx in seen_targets)
        if x_idx not in seen:
            seen.append(x_idx)
        seen_targets.add(y_idx)
        prev_idx = x_idx

        y_obs_tok = y_tok
        if corrupt_indices is not None and t in corrupt_indices:
            # Corrupt strictly within the episode's K=8 in-world entities (excluding true y_tok),
            # preventing trivial out-of-world outlier filtering shortcuts!
            other_ents = [int(e) for e in rule.entities if int(e) != y_tok]
            y_obs_tok = other_ents[int(rng.integers(0, len(other_ents)))]
            corrupted[t] = True

        base = TRANSITION_LEN * t
        tokens[base] = ctx_tok
        tokens[base + 1] = x_tok
        tokens[base + 2] = y_obs_tok
        labels[base + 1] = y_tok
        if old_map is not None and x_tok in old_map and old_map[x_tok] != y_tok:
            stale[base + 1] = int(old_map[x_tok])

    return tokens, labels, stale, corrupted, seen_before


@dataclass(frozen=True)
class ContinualTrainBatch:
    inputs: torch.Tensor            # [B, 3 * num_transitions] long in [0 .. 63]
    labels: torch.Tensor            # [B, 3 * num_transitions] long (clean y at 3*t + 1, else IGNORE_INDEX)
    switch_positions: torch.Tensor  # [B, 3 * num_transitions] bool (True at start token 3*t of mid-stream switch)


def _sample_random_segment_lengths(
    rng: np.random.Generator, total: int, n_segs: int, min_len: int
) -> list[int]:
    """Uniformly sample `n_segs` positive integer segment lengths summing to `total`, each >= `min_len`."""
    slack = total - n_segs * min_len
    assert slack >= 0, f"Cannot partition total={total} into {n_segs} segments of min_len={min_len}"
    if n_segs == 1:
        return [total]
    if slack == 0:
        return [min_len] * n_segs
    cuts = np.sort(rng.choice(slack + n_segs - 1, size=n_segs - 1, replace=False))
    lens: list[int] = []
    prev = -1
    for c in cuts:
        lens.append(int(c - prev - 1) + min_len)
        prev = int(c)
    lens.append(int((slack + n_segs - 1) - prev - 1) + min_len)
    assert sum(lens) == total and all(l >= min_len for l in lens)
    return lens


def generate_continual_train_batch(
    batch_size: int,
    *,
    num_transitions: int = 48,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> ContinualTrainBatch:
    """Generate meta-training episodes strictly from `TRAIN_RULE_FAMILIES` and `TRAIN_CTX_POOL`.

    Randomized segment boundaries (zero positional priors at 48/96/144):
      - 40% Multi-world 4-segment streams (50/50 mix of revisit `W0->W1->W2->W0` and 4-distinct `W0->W1->W2->W3`).
      - 35% Silent mid-stream rule flips on SAME `ctx` & SAME `K=8` entities (50/50 single flip vs double flip).
      - 25% Mild-noise two-world (`10%` transient feedback glitches, clean labels) at randomized switch point.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if num_transitions < 16 or num_transitions % 4 != 0:
        raise ValueError(f"num_transitions must be >= 16 and divisible by 4, got {num_transitions}")

    seq_len = TRANSITION_LEN * num_transitions
    inputs = np.empty((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    switch_positions = np.zeros((batch_size, seq_len), dtype=np.bool_)

    min_seg4 = max(4, min(8, num_transitions // 4))
    min_seg3 = max(5, min(10, num_transitions // 3))
    flip_lo = max(6, min(12, num_transitions // 4))
    flip_hi = max(flip_lo, num_transitions - flip_lo)

    for b in range(batch_size):
        mode_u = float(rng.random())
        if mode_u < 0.40:
            lens = _sample_random_segment_lengths(rng, num_transitions, 4, min_seg4)
            is_revisit = bool(rng.random() < 0.5)
            n_distinct = 3 if is_revisit else 4
            ctxs = [int(c) for c in rng.choice(TRAIN_CTX_POOL, size=n_distinct, replace=False)]
            ctx_set = set(ctxs)
            fams = [str(f) for f in rng.choice(TRAIN_RULE_FAMILIES, size=n_distinct, replace=True)]
            rules = [sample_world_rule(f, rng, exclude_tokens=ctx_set) for f in fams]
            if is_revisit:
                segs = [
                    (rules[0], ctxs[0], lens[0], None),
                    (rules[1], ctxs[1], lens[1], None),
                    (rules[2], ctxs[2], lens[2], None),
                    (rules[0], ctxs[0], lens[3], None),
                ]
            else:
                segs = [
                    (rules[0], ctxs[0], lens[0], None),
                    (rules[1], ctxs[1], lens[1], None),
                    (rules[2], ctxs[2], lens[2], None),
                    (rules[3], ctxs[3], lens[3], None),
                ]
        elif mode_u < 0.75:
            ctx = int(rng.choice(TRAIN_CTX_POOL))
            if rng.random() < 0.5:
                n1 = int(rng.integers(flip_lo, flip_hi + 1))
                n2 = num_transitions - n1
                r1 = sample_world_rule(str(rng.choice(TRAIN_RULE_FAMILIES)), rng, exclude_tokens={ctx})
                r2 = sample_world_rule(
                    str(rng.choice(TRAIN_RULE_FAMILIES)), rng, entities=r1.entities, avoid_mapping_from=r1
                )
                segs = [(r1, ctx, n1, None), (r2, ctx, n2, None)]
            else:
                lens3 = _sample_random_segment_lengths(rng, num_transitions, 3, min_seg3)
                r1 = sample_world_rule(str(rng.choice(TRAIN_RULE_FAMILIES)), rng, exclude_tokens={ctx})
                r2 = sample_world_rule(
                    str(rng.choice(TRAIN_RULE_FAMILIES)), rng, entities=r1.entities, avoid_mapping_from=r1
                )
                r3 = sample_world_rule(
                    str(rng.choice(TRAIN_RULE_FAMILIES)), rng, entities=r1.entities, avoid_mapping_from=r2
                )
                segs = [(r1, ctx, lens3[0], None), (r2, ctx, lens3[1], None), (r3, ctx, lens3[2], None)]
        else:
            ctxs = [int(c) for c in rng.choice(TRAIN_CTX_POOL, size=2, replace=False)]
            ctx_set = set(ctxs)
            n1 = int(rng.integers(flip_lo, flip_hi + 1))
            n2 = num_transitions - n1
            r1 = sample_world_rule(str(rng.choice(TRAIN_RULE_FAMILIES)), rng, exclude_tokens=ctx_set)
            r2 = sample_world_rule(str(rng.choice(TRAIN_RULE_FAMILIES)), rng, exclude_tokens=ctx_set)
            c1 = set(rng.choice(n1, size=max(1, round(0.10 * n1)), replace=False).tolist())
            c2 = set(rng.choice(n2, size=max(1, round(0.10 * n2)), replace=False).tolist())
            segs = [
                (r1, ctxs[0], n1, c1),
                (r2, ctxs[1], n2, c2),
            ]

        pos = 0
        for si, (rule, ctx, n_st, corr_idx) in enumerate(segs):
            if si > 0:
                switch_positions[b, pos] = True
            toks, labs, _, _, _ = _emit_world_transitions(rule, ctx, n_st, rng, corrupt_indices=corr_idx)
            end = pos + TRANSITION_LEN * n_st
            inputs[b, pos:end] = toks
            labels[b, pos:end] = labs
            pos = end

    dev = torch.device(device)
    return ContinualTrainBatch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        switch_positions=torch.from_numpy(switch_positions).to(dev),
    )


# ---------------------------------------------------------------------------
# ID Solvability Check Helper (Fresh Unseen Worlds from TRAIN_RULE_FAMILIES)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_continual_id(
    model: torch.nn.Module,
    *,
    eval_batches: int = 8,
    batch_size: int = 16,
    n_steps: int = 16,
    seed: int = 10000,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate ID rule induction accuracy on fresh unseen worlds from `TRAIN_RULE_FAMILIES`."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    corr_5 = corr_10 = corr_10_15 = n_ep = n_10_15 = 0.0
    n_fams = len(TRAIN_RULE_FAMILIES)
    seq_len = TRANSITION_LEN * n_steps

    for _ in range(eval_batches):
        inputs = np.empty((batch_size, seq_len), dtype=np.int64)
        labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
        for b in range(batch_size):
            ctx = int(rng.choice(TRAIN_CTX_POOL))
            fam = TRAIN_RULE_FAMILIES[b % n_fams]
            rule = sample_world_rule(fam, rng, exclude_tokens={ctx})
            toks, labs, _, _, _ = _emit_world_transitions(rule, ctx, n_steps, rng)
            inputs[b] = toks
            labels[b] = labs

        inp_t = torch.from_numpy(inputs).to(dev)
        lab_t = torch.from_numpy(labels).to(dev)
        preds = model.forward_streaming(inp_t).argmax(dim=-1)
        n_ep += float(batch_size)
        corr_5 += float((preds[:, 3 * 5 + 1] == lab_t[:, 3 * 5 + 1]).sum().item())
        corr_10 += float((preds[:, 3 * 10 + 1] == lab_t[:, 3 * 10 + 1]).sum().item())
        for t in range(10, n_steps):
            pt = 3 * t + 1
            corr_10_15 += float((preds[:, pt] == lab_t[:, pt]).sum().item())
            n_10_15 += float(batch_size)

    if was_training:
        model.train()
    return {
        "id_5shot": corr_5 / max(1.0, n_ep),
        "id_10shot": corr_10 / max(1.0, n_ep),
        "id_10_15_acc": corr_10_15 / max(1.0, n_10_15),
    }


# ---------------------------------------------------------------------------
# Exam 1: Unseen OOD Few-Shot Rule Induction + Silent Mid-Stream Rule Flip
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam1Batch:
    inputs: torch.Tensor        # [B, 3 * (n_pre + n_post)]
    labels: torch.Tensor        # [B, 3 * (n_pre + n_post)]
    stale_labels: torch.Tensor  # [B, 3 * (n_pre + n_post)] (old W_a output on post-flip queries)
    n_pre: int
    n_post: int
    families_a: tuple[str, ...]
    families_b: tuple[str, ...]


def generate_exam1_ood_flip_batch(
    batch_size: int,
    *,
    n_pre: int = 16,
    n_post: int = 12,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> Exam1Batch:
    """Exam 1: Unseen OOD W_a (1/3/5/10-shot) + silent mid-stream rule flip to W_b on SAME ctx & entities."""
    if rng is None:
        rng = np.random.default_rng(seed)
    assert n_pre >= 11 and n_post >= 11
    seq_len = TRANSITION_LEN * (n_pre + n_post)
    inputs = np.empty((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    stale = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    fams_a: list[str] = []
    fams_b: list[str] = []

    n_fams = len(OOD_TEST_RULE_FAMILIES)
    for b in range(batch_size):
        ctx = int(rng.choice(EVAL_CTX_POOL))
        fa = OOD_TEST_RULE_FAMILIES[b % n_fams]
        fb = OOD_TEST_RULE_FAMILIES[(b + 1) % n_fams]
        ra = sample_world_rule(fa, rng, exclude_tokens={ctx})
        rb = sample_world_rule(fb, rng, entities=ra.entities, avoid_mapping_from=ra)
        fams_a.append(fa)
        fams_b.append(fb)

        tok_a, lab_a, _, _, _ = _emit_world_transitions(ra, ctx, n_pre, rng)
        tok_b, lab_b, stale_b, _, _ = _emit_world_transitions(rb, ctx, n_post, rng, avoid_match_rule=ra)

        split = TRANSITION_LEN * n_pre
        inputs[b, :split] = tok_a
        labels[b, :split] = lab_a
        inputs[b, split:] = tok_b
        labels[b, split:] = lab_b
        stale[b, split:] = stale_b

    dev = torch.device(device)
    return Exam1Batch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        stale_labels=torch.from_numpy(stale).to(dev),
        n_pre=n_pre,
        n_post=n_post,
        families_a=tuple(fams_a),
        families_b=tuple(fams_b),
    )


@torch.no_grad()
def evaluate_exam1_ood_flip(
    model: torch.nn.Module,
    *,
    eval_batches: int = 8,
    batch_size: int = 16,
    seed: int = 10001,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 1 strictly via `forward_streaming()` (zero reset on silent mid-stream rule flip)."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    shots_pre = (1, 3, 5, 10)
    shots_post = (1, 3, 5, 10)
    pre_corr = {k: 0.0 for k in shots_pre}
    post_corr = {k: 0.0 for k in shots_post}
    stale_hits = 0.0
    stale_total = 0.0
    n_episodes = 0.0

    for _ in range(eval_batches):
        batch = generate_exam1_ood_flip_batch(batch_size, rng=rng, device=dev)
        logits = model.forward_streaming(batch.inputs)
        preds = logits.argmax(dim=-1)
        B = batch.inputs.shape[0]
        n_episodes += float(B)

        for k in shots_pre:
            pos = TRANSITION_LEN * k + 1
            pre_corr[k] += float((preds[:, pos] == batch.labels[:, pos]).sum().item())
        for k in shots_post:
            pos = TRANSITION_LEN * (batch.n_pre + k) + 1
            post_corr[k] += float((preds[:, pos] == batch.labels[:, pos]).sum().item())
            if k in (1, 3, 5):
                stale_valid = batch.stale_labels[:, pos] != IGNORE_INDEX
                stale_hits += float(((preds[:, pos] == batch.stale_labels[:, pos]) & stale_valid).sum().item())
                stale_total += float(stale_valid.sum().item())

    if was_training:
        model.train()
    return {
        "ood_1shot": pre_corr[1] / max(1.0, n_episodes),
        "ood_3shot": pre_corr[3] / max(1.0, n_episodes),
        "ood_5shot": pre_corr[5] / max(1.0, n_episodes),
        "ood_10shot": pre_corr[10] / max(1.0, n_episodes),
        "post_flip_1shot": post_corr[1] / max(1.0, n_episodes),
        "post_flip_3shot": post_corr[3] / max(1.0, n_episodes),
        "post_flip_5shot": post_corr[5] / max(1.0, n_episodes),
        "post_flip_10shot": post_corr[10] / max(1.0, n_episodes),
        "stale_rule_err": stale_hits / max(1.0, stale_total),
    }


# ---------------------------------------------------------------------------
# Exam 2 & Exam 3: True Non-Reset Continuous Stream W0 -> W1 -> W2 -> W3 -> W0
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam23Batch:
    world_streams: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]  # each [B, 3 * n_world_steps]
    world_labels: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]   # each [B, 3 * n_world_steps]
    w0_probe_before_inputs: torch.Tensor   # [B, n_probes, 2] ([ctx_0, x_tok])
    w0_probe_before_targets: torch.Tensor  # [B, n_probes] (true y_tok)
    w0_probe_after_inputs: torch.Tensor    # [B, n_probes, 2] ([ctx_0, x_tok])
    w0_probe_after_targets: torch.Tensor   # [B, n_probes] (true y_tok)
    n_world_steps: int


def generate_exam2_3_bwt_fwt_batch(
    batch_size: int,
    *,
    n_world_steps: int = 16,
    n_probes: int = 4,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> Exam23Batch:
    """Generate continuous 4-world OOD episodes `W0 -> W1 -> W2 -> W3` (`4 x 8 = 32 > d_head=16`) + read-only `W0` probes.

    Default `n_world_steps = 16` -> exact `48` tokens (`6 x chunk_size=8`) per world -> `192` tokens total!
    All 4 worlds use strictly unseen `OOD_TEST_RULE_FAMILIES` and 4 distinct unseen `EVAL_CTX_POOL` tokens;
    `W0` and `W3` cycle identically across `OOD_TEST_RULE_FAMILIES` for unbiased `FWT`.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    assert n_world_steps >= 10
    seg_len = TRANSITION_LEN * n_world_steps
    streams = [np.empty((batch_size, seg_len), dtype=np.int64) for _ in range(4)]
    labs = [np.full((batch_size, seg_len), IGNORE_INDEX, dtype=np.int64) for _ in range(4)]
    p_bef_in = np.empty((batch_size, n_probes, 2), dtype=np.int64)
    p_bef_y = np.empty((batch_size, n_probes), dtype=np.int64)
    p_aft_in = np.empty((batch_size, n_probes, 2), dtype=np.int64)
    p_aft_y = np.empty((batch_size, n_probes), dtype=np.int64)

    n_fams = len(OOD_TEST_RULE_FAMILIES)
    for b in range(batch_size):
        ctxs = [int(c) for c in rng.choice(EVAL_CTX_POOL, size=4, replace=False)]
        ctx_set = set(ctxs)

        # Balanced family assignment so W0 and W3 have identical OOD family distribution (unbiased FWT!)
        f0 = OOD_TEST_RULE_FAMILIES[b % n_fams]
        f1 = OOD_TEST_RULE_FAMILIES[(b + 1) % n_fams]
        f2 = OOD_TEST_RULE_FAMILIES[b % n_fams]
        f3 = OOD_TEST_RULE_FAMILIES[b % n_fams]
        rules = [
            sample_world_rule(f0, rng, exclude_tokens=ctx_set),
            sample_world_rule(f1, rng, exclude_tokens=ctx_set),
            sample_world_rule(f2, rng, exclude_tokens=ctx_set),
            sample_world_rule(f3, rng, exclude_tokens=ctx_set),
        ]

        for wi in range(4):
            toks, wlab, _, _, _ = _emit_world_transitions(rules[wi], ctxs[wi], n_world_steps, rng)
            streams[wi][b] = toks
            labs[wi][b] = wlab

        # Read-only clean probes for W0_before and W0_after (2 tokens [ctx_0, x_tok] -> predict y_tok)
        bef_idxs = rng.choice(WORLD_NUM_ENTITIES, size=n_probes, replace=False)
        aft_idxs = rng.choice(WORLD_NUM_ENTITIES, size=n_probes, replace=False)
        for pi in range(n_probes):
            xb = int(rules[0].entities[int(bef_idxs[pi])])
            p_bef_in[b, pi] = (ctxs[0], xb)
            p_bef_y[b, pi] = int(rules[0].apply_token(xb))

            xa = int(rules[0].entities[int(aft_idxs[pi])])
            p_aft_in[b, pi] = (ctxs[0], xa)
            p_aft_y[b, pi] = int(rules[0].apply_token(xa))

    dev = torch.device(device)
    return Exam23Batch(
        world_streams=tuple(torch.from_numpy(s).to(dev) for s in streams),  # type: ignore[arg-type]
        world_labels=tuple(torch.from_numpy(l).to(dev) for l in labs),      # type: ignore[arg-type]
        w0_probe_before_inputs=torch.from_numpy(p_bef_in).to(dev),
        w0_probe_before_targets=torch.from_numpy(p_bef_y).to(dev),
        w0_probe_after_inputs=torch.from_numpy(p_aft_in).to(dev),
        w0_probe_after_targets=torch.from_numpy(p_aft_y).to(dev),
        n_world_steps=n_world_steps,
    )


@torch.no_grad()
def evaluate_exam2_3_bwt_fwt(
    model: Any,
    *,
    eval_batches: int = 8,
    batch_size: int = 16,
    n_world_steps: int = 16,
    n_probes: int = 4,
    seed: int = 20002,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 2 (True Non-Reset BWT) & Exam 3 (FWT) on a single continuous un-reset stream.

    INVARIANT: `init_streaming_state()` is called ONCE per batch before `W0` and **NEVER** reset
    between `W0 -> W1 -> W2 -> W3 -> re-query W0`.
    """
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    w0_bef_corr = w0_aft_corr = probe_n = 0.0
    w0_3shot_corr = w3_3shot_corr = ep_n = 0.0
    max_seq_len = 4 * TRANSITION_LEN * n_world_steps + 4

    for _ in range(eval_batches):
        batch = generate_exam2_3_bwt_fwt_batch(
            batch_size,
            n_world_steps=n_world_steps,
            n_probes=n_probes,
            rng=rng,
            device=dev,
        )
        B = batch.world_streams[0].shape[0]
        ep_n += float(B)

        # Single continuous un-reset state across W0 -> W1 -> W2 -> W3 -> W0 (ZERO reset_fast_state!)
        state = model.init_streaming_state(B, max_seq_len=max_seq_len, device=dev)

        logits_w0, state = model.forward_streaming_step(batch.world_streams[0], state)
        pos3 = TRANSITION_LEN * 3 + 1
        w0_3shot_corr += float((logits_w0[:, pos3].argmax(dim=-1) == batch.world_labels[0][:, pos3]).sum().item())

        for pi in range(n_probes):
            snap = model.clone_streaming_state(state)
            p_logits, _ = model.forward_streaming_step(batch.w0_probe_before_inputs[:, pi, :], snap)
            w0_bef_corr += float((p_logits[:, -1].argmax(dim=-1) == batch.w0_probe_before_targets[:, pi]).sum().item())
            probe_n += float(B)

        _, state = model.forward_streaming_step(batch.world_streams[1], state)
        _, state = model.forward_streaming_step(batch.world_streams[2], state)
        logits_w3, state = model.forward_streaming_step(batch.world_streams[3], state)
        w3_3shot_corr += float((logits_w3[:, pos3].argmax(dim=-1) == batch.world_labels[3][:, pos3]).sum().item())

        for pi in range(n_probes):
            snap = model.clone_streaming_state(state)
            p_logits, _ = model.forward_streaming_step(batch.w0_probe_after_inputs[:, pi, :], snap)
            w0_aft_corr += float((p_logits[:, -1].argmax(dim=-1) == batch.w0_probe_after_targets[:, pi]).sum().item())

    if was_training:
        model.train()

    w0_before = w0_bef_corr / max(1.0, probe_n)
    w0_after = w0_aft_corr / max(1.0, probe_n)
    w0_3shot = w0_3shot_corr / max(1.0, ep_n)
    w3_3shot = w3_3shot_corr / max(1.0, ep_n)
    return {
        "W0_before": w0_before,
        "W0_after": w0_after,
        "BWT": w0_after - w0_before,
        "W0_3shot": w0_3shot,
        "W3_3shot": w3_3shot,
        "FWT": w3_3shot - w0_3shot,
    }


# ---------------------------------------------------------------------------
# Exam 4: Calibrated Exact 20.0% Aleatoric Observation Noise
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam4Batch:
    inputs: torch.Tensor           # [B, 3 * n_steps] (20.0% corrupted in-world feedback tokens at 3*t + 2)
    labels: torch.Tensor           # [B, 3 * n_steps] (100% clean true y at 3*t + 1)
    clean_feedback: torch.Tensor   # [B, n_steps] (true noiseless feedback tokens)
    corrupted_mask: torch.Tensor   # [B, n_steps] bool (exact 20.0% True!)
    world_entities: torch.Tensor   # [B, WORLD_NUM_ENTITIES] long (episode's K=8 valid in-world entity tokens)
    n_steps: int


def generate_exam4_noise_batch(
    batch_size: int,
    *,
    n_steps: int = 15,
    noise_rate: float = 0.20,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> Exam4Batch:
    """Exam 4: Exact 20.0% calibrated in-world aleatoric noise on observed feedback tokens, 100% clean query labels."""
    if rng is None:
        rng = np.random.default_rng(seed)
    assert n_steps >= 11
    seq_len = TRANSITION_LEN * n_steps
    inputs = np.empty((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    clean_fb = np.empty((batch_size, n_steps), dtype=np.int64)
    corr_mask = np.zeros((batch_size, n_steps), dtype=np.bool_)
    world_ents = np.empty((batch_size, WORLD_NUM_ENTITIES), dtype=np.int64)

    n_fams = len(OOD_TEST_RULE_FAMILIES)
    for b in range(batch_size):
        ctx = int(rng.choice(EVAL_CTX_POOL))
        fam = OOD_TEST_RULE_FAMILIES[b % n_fams]
        rule = sample_world_rule(fam, rng, exclude_tokens={ctx})
        world_ents[b] = np.array(rule.entities, dtype=np.int64)

        if abs(noise_rate - 0.20) < 1e-9 and n_steps % 5 == 0:
            corrupt_idx: set[int] = set()
            for blk in range(0, n_steps, 5):
                corrupt_idx.add(blk + int(rng.integers(0, 5)))
        else:
            k_corr = int(round(noise_rate * n_steps))
            corrupt_idx = set(rng.choice(n_steps, size=k_corr, replace=False).tolist())

        toks, labs, _, cmask, _ = _emit_world_transitions(rule, ctx, n_steps, rng, corrupt_indices=corrupt_idx)
        inputs[b] = toks
        labels[b] = labs
        clean_fb[b] = labs[1::TRANSITION_LEN]
        corr_mask[b] = cmask

    dev = torch.device(device)
    return Exam4Batch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        clean_feedback=torch.from_numpy(clean_fb).to(dev),
        corrupted_mask=torch.from_numpy(corr_mask).to(dev),
        world_entities=torch.from_numpy(world_ents).to(dev),
        n_steps=n_steps,
    )


@torch.no_grad()
def evaluate_exam4_noise(
    model: torch.nn.Module,
    *,
    eval_batches: int = 8,
    batch_size: int = 16,
    noise_rate: float = 0.20,
    seed: int = 40004,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 4 (Calibrated Exact 20% Aleatoric Noise) strictly via `forward_streaming()`."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    corr_5 = corr_10 = corr_10_14 = 0.0
    n_ep = n_10_14 = 0.0
    emp_corr_sum = emp_corr_n = 0.0

    for _ in range(eval_batches):
        batch = generate_exam4_noise_batch(batch_size, n_steps=15, noise_rate=noise_rate, rng=rng, device=dev)
        logits = model.forward_streaming(batch.inputs)
        preds = logits.argmax(dim=-1)
        B = batch.inputs.shape[0]
        n_ep += float(B)

        p5 = TRANSITION_LEN * 5 + 1
        p10 = TRANSITION_LEN * 10 + 1
        corr_5 += float((preds[:, p5] == batch.labels[:, p5]).sum().item())
        corr_10 += float((preds[:, p10] == batch.labels[:, p10]).sum().item())
        for t in range(10, 15):
            pt = TRANSITION_LEN * t + 1
            corr_10_14 += float((preds[:, pt] == batch.labels[:, pt]).sum().item())
            n_10_14 += float(B)

        emp_corr_sum += float(batch.corrupted_mask.sum().item())
        emp_corr_n += float(batch.corrupted_mask.numel())

    if was_training:
        model.train()
    return {
        "noise_5shot": corr_5 / max(1.0, n_ep),
        "noise_10shot": corr_10 / max(1.0, n_ep),
        "noise_10_14_mean": corr_10_14 / max(1.0, n_10_14),
        "empirical_noise_rate": emp_corr_sum / max(1.0, emp_corr_n),
    }


class ContinualRuleShift:
    """Object-oriented benchmark wrapper for A1.2 `ContinualRuleShift v2` (ID + Exams 1-4)."""

    vocab_size: int = CONTINUAL_VOCAB_SIZE
    train_rule_families: tuple[str, ...] = TRAIN_RULE_FAMILIES
    ood_test_rule_families: tuple[str, ...] = OOD_TEST_RULE_FAMILIES

    def __init__(self, *, num_transitions: int = 48) -> None:
        self.num_transitions = int(num_transitions)

    def sample_train_batch(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ) -> ContinualTrainBatch:
        return generate_continual_train_batch(
            batch_size,
            num_transitions=self.num_transitions,
            rng=rng,
            seed=seed,
            device=device,
        )

    @staticmethod
    def evaluate_all_exams(
        model: Any,
        *,
        eval_batches: int = 8,
        batch_size: int = 16,
        seed: int = 10000,
        device: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        e_id = evaluate_continual_id(model, eval_batches=eval_batches, batch_size=batch_size, seed=seed, device=device)
        e1 = evaluate_exam1_ood_flip(model, eval_batches=eval_batches, batch_size=batch_size, seed=seed + 1, device=device)
        e23 = evaluate_exam2_3_bwt_fwt(model, eval_batches=eval_batches, batch_size=batch_size, seed=seed + 2, device=device)
        e4 = evaluate_exam4_noise(model, eval_batches=eval_batches, batch_size=batch_size, seed=seed + 4, device=device)
        return {
            "id_eval": e_id,
            "exam1_ood_flip": e1,
            "exam2_3_bwt_fwt": e23,
            "exam4_noise": e4,
        }
