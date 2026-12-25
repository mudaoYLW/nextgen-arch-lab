"""Domain 5 (`RuleShift-Stream`): Pure Token-Stream Continual Rule-Induction Benchmark.

ZERO domain slot parsers, ZERO action tables, ZERO task-ID hints during rule shifts!
Every contender (`M0-Full`, `M0-Window`, `M1-GDN`, `M2-Titans`, `A10-TriMemory`) consumes
the exact same raw integer token sequence `tokens ∈ {0..255}^T` and is evaluated strictly on
next-token prediction accuracy over masked answer tokens on **disjoint held-out worlds**.

Compact canonical pure-token triples `[ctx, x, y]` (and `[ctx, x0, x1, y0, y1, y2]` for S1)
inside ONE unified `V = 256` vocabulary with disjoint input/output symbol bands, eliminating
asymmetric syntactic padding and exclusion-counting shortcuts:
  - **S1 (`compositional_zeroshot`)**: Unseen compositional modular rule
    `(x0, x1) -> (x0+b0, x1+b1, x0+x1+b2) mod 12`, separated from queries by a 144-token
    distractor chasm `> 4 * W_loc`; strictly unseen `(x0, x1)` queries and disjoint `(b0+b1+b2)%2`.
  - **S2 (`galois_rule_shift`)**: High-rank nonlinear map over `F_23`, PLUS a **silent mid-stream
    rule shift** (`f_1 -> f_2`) under the EXACT SAME context tag across two 136-token chasms.
  - **S3 (`continual_zero_forgetting`)**: Long-horizon streaming (`T = 512` train; `T = 2048`
    and `T = 4096` eval = `4x-8x` length extrapolation!): learn `World 0`, stream up to `40`
    unrelated intervening worlds (~330 independent facts, `> 10x` per-head linear rank!), then
    immediately query `World 0` with ZERO reminder and ZERO gradient updates.
  - **S4 (`hybrid_regular_exception`)**: Global regular rule `y = (x + delta) mod 23` (unseen
    regular queries on held-out context tags) PLUS 5 arbitrary nonlinear "cursed exception"
    overrides (1-shot seen exceptions), separated by a 144-token distractor chasm `> 4 * W_loc`.
  - **S5 (`noisy_consensus`)**: Unseen nonlinear map where `30%` of observed support transitions
    are randomly corrupted across a 136-token distractor chasm.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


# Unified V = 256 token vocabulary
VOCAB_SIZE = 256

PAD_TOK = 0
BOS_TOK = 1
SEP_TOK = 2
CTX_TOK = 3
IN_TOK = 4
ARROW_TOK = 5
QUERY_TOK = 6
DIST_TOK = 7

# Reserved disjoint token bands inside [16..255]
SYM_BASE = 16       # 48 input symbols:  [16..63]
OUT_BASE = 64       # 32 output symbols: [64..95]
SYM_COUNT = 32
CTX_BASE = 96       # 72 world context tags: [96..167]
CTX_COUNT = 72
DIST_BASE = 168     # 88 distractor/chatter tokens: [168..255]
DIST_COUNT = 88

PRIME_P = 23        # Prime field F_23 (10x exceeded by multi-world S3 state count ~330 facts!)
MOD_LIN = 12        # Compositional ring Z_12 for multi-variable modular addition rules


@dataclass(frozen=True)
class StreamBatch:
    """Batch of raw integer token streams + evaluation target mask.

    For standard causal next-token prediction:
      input  = tokens[:, :-1]
      target = tokens[:, 1:]
      mask   = loss_mask[:, 1:]  (1.0 on answer tokens to predict, 0.0 elsewhere)
    """

    tokens: torch.Tensor      # [B, T] long
    loss_mask: torch.Tensor   # [B, T] float32 (1.0 at answer token positions)
    sub_mask_a: torch.Tensor  # [B, T] float32 (auxiliary metric mask: e.g. pre-shift / regular)
    sub_mask_b: torch.Tensor  # [B, T] float32 (auxiliary metric mask: e.g. post-shift / exception)


def _append_distractors(
    buf: list[int],
    lm: list[float],
    sa: list[float],
    sb: list[float],
    rng: np.random.Generator,
    length: int,
) -> None:
    if length <= 0:
        return
    toks = rng.integers(DIST_BASE, DIST_BASE + DIST_COUNT, size=length, dtype=np.int64).tolist()
    buf.extend(toks)
    lm.extend([0.0] * length)
    sa.extend([0.0] * length)
    sb.extend([0.0] * length)


def _pad_or_truncate(
    buf: list[int],
    lm: list[float],
    sa: list[float],
    sb: list[float],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(buf)
    if n >= seq_len:
        return (
            np.asarray(buf[:seq_len], dtype=np.int64),
            np.asarray(lm[:seq_len], dtype=np.float32),
            np.asarray(sa[:seq_len], dtype=np.float32),
            np.asarray(sb[:seq_len], dtype=np.float32),
        )
    pad = seq_len - n
    return (
        np.asarray(buf + [PAD_TOK] * pad, dtype=np.int64),
        np.asarray(lm + [0.0] * pad, dtype=np.float32),
        np.asarray(sa + [0.0] * pad, dtype=np.float32),
        np.asarray(sb + [0.0] * pad, dtype=np.float32),
    )


def _sample_ctx_id(rng: np.random.Generator, split: str) -> int:
    """Disjoint context tags for train ([0..47]) vs eval ([48..71]) on single-world tasks."""
    if split == "train":
        return CTX_BASE + int(rng.integers(0, 48))
    return CTX_BASE + 48 + int(rng.integers(0, CTX_COUNT - 48))


# ---------------------------------------------------------------------------
# Strictly Disjoint Train vs Held-Out Rule Samplers (Zero Leakage!)
# ---------------------------------------------------------------------------

def _sample_s1_affine_params(rng: np.random.Generator, split: str) -> tuple[int, int, int]:
    """Sample unseen compositional 2-input -> 3-output modular rule over Z_12:
      y0 = (x0 + b0) mod 12
      y1 = (x1 + b1) mod 12
      y2 = (x0 + x1 + b2) mod 12   (cross-variable compositional term!)
    Train vs Eval enforce strictly disjoint (b0 + b1 + b2) % 2 parity (864 train vs 864 eval rules!).
    """
    b0 = int(rng.integers(0, MOD_LIN))
    b1 = int(rng.integers(0, MOD_LIN))
    target_par = 0 if split == "train" else 1
    b2 = int(rng.choice([v for v in range(MOD_LIN) if (b0 + b1 + v) % 2 == target_par]))
    return b0, b1, b2


def _apply_s1(x: tuple[int, int], params: tuple[int, int, int]) -> tuple[int, int, int]:
    b0, b1, b2 = params
    return (x[0] + b0) % MOD_LIN, (x[1] + b1) % MOD_LIN, (x[0] + x[1] + b2) % MOD_LIN


def _sample_nonlinear_map(rng: np.random.Generator, split: str, *, key_domain: int = PRIME_P) -> np.ndarray:
    """Sample a high-rank non-bijective nonlinear lookup table over F_23 (zero exclusion shortcuts!).
    Train vs Eval enforce strictly disjoint parity on f[0] (`even` vs `odd`).
    """
    tbl = rng.integers(0, key_domain, size=key_domain, dtype=np.int64)
    target_par = 0 if split == "train" else 1
    if int(tbl[0]) % 2 != target_par:
        tbl[0] = (int(tbl[0]) + 1) % key_domain
    return tbl


# ---------------------------------------------------------------------------
# Five Pure-Token Sequence Generators (S1 .. S5)
# ---------------------------------------------------------------------------

def gen_s1_compositional(
    rng: np.random.Generator,
    *,
    seq_len: int = 512,
    split: str = "train",
    distractor_len: int = 144,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S1: Unseen compositional rule `(x0, x1) -> (x0+b0, x1+b1, x0+x1+b2) mod 12` + 144-token chasm + unseen queries."""
    params = _sample_s1_affine_params(rng, split)
    ctx_id = _sample_ctx_id(rng, split)

    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    while len(pairs) < 40:
        t = (int(rng.integers(0, MOD_LIN)), int(rng.integers(0, MOD_LIN)))
        if t not in seen:
            seen.add(t)
            pairs.append(t)

    n_query = 10
    max_demos = max(12, (seq_len - distractor_len - n_query * 6 - 4) // 6)
    n_demos = min(28, max_demos)
    demos = pairs[:n_demos]
    queries = pairs[n_demos : n_demos + n_query]

    buf: list[int] = [BOS_TOK]
    lm: list[float] = [0.0]
    sa: list[float] = [0.0]
    sb: list[float] = [0.0]

    for idx, x in enumerate(demos):
        y = _apply_s1(x, params)
        seg = [ctx_id, SYM_BASE + x[0], SYM_BASE + x[1], OUT_BASE + y[0], OUT_BASE + y[1], OUT_BASE + y[2]]
        buf.extend(seg)
        w_d = 0.25 if (split == "train" and idx >= 4) else 0.0
        lm.extend([0.0, 0.0, 0.0, w_d, w_d, w_d])
        sa.extend([0.0] * 6)
        sb.extend([0.0] * 6)

    _append_distractors(buf, lm, sa, sb, rng, distractor_len)

    for x in queries:
        y = _apply_s1(x, params)
        seg = [ctx_id, SYM_BASE + x[0], SYM_BASE + x[1], OUT_BASE + y[0], OUT_BASE + y[1], OUT_BASE + y[2]]
        buf.extend(seg)
        lm.extend([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        sa.extend([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        sb.extend([0.0] * 6)

    return _pad_or_truncate(buf, lm, sa, sb, seq_len)


def gen_s2_galois_rule_shift(
    rng: np.random.Generator,
    *,
    seq_len: int = 512,
    split: str = "train",
    distractor_len: int = 136,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S2: Nonlinear lookup map over F_23 + silent mid-stream rule shift (f1 -> f2) under SAME ctx across 136-token chasms!"""
    f1 = _sample_nonlinear_map(rng, split, key_domain=PRIME_P)
    f2 = _sample_nonlinear_map(rng, split, key_domain=PRIME_P)
    same = f2 == f1
    f2[same] = (f2[same] + 1) % PRIME_P

    ctx_id = _sample_ctx_id(rng, split)
    keys = rng.choice(PRIME_P, size=12, replace=False).tolist()

    buf: list[int] = [BOS_TOK]
    lm: list[float] = [0.0]
    sa: list[float] = [0.0]
    sb: list[float] = [0.0]

    # Phase 1: Observe 12 pairs under f1 (36 tokens)
    for x in keys:
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + int(f1[x])])
        lm.extend([0.0, 0.0, 0.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 0.0])

    _append_distractors(buf, lm, sa, sb, rng, distractor_len)

    # Query 8 keys under f1 (with replacement -> zero exclusion shortcut!)
    for x in rng.choice(keys, size=8, replace=True).tolist():
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + int(f1[x])])
        lm.extend([0.0, 0.0, 1.0])
        sa.extend([0.0, 0.0, 1.0])
        sb.extend([0.0, 0.0, 0.0])

    # SILENT MID-STREAM RULE SHIFT (exact same ctx_id, ZERO reset token!)
    shifted_keys = rng.choice(keys, size=10, replace=False).tolist()
    for x in shifted_keys:
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + int(f2[x])])
        lm.extend([0.0, 0.0, 0.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 0.0])

    _append_distractors(buf, lm, sa, sb, rng, distractor_len)

    # Query 10 shifted keys under f2 (sub_mask_b = 1.0)
    for x in rng.choice(shifted_keys, size=10, replace=True).tolist():
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + int(f2[x])])
        lm.extend([0.0, 0.0, 1.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 1.0])

    return _pad_or_truncate(buf, lm, sa, sb, seq_len)


def gen_s3_continual_retention(
    rng: np.random.Generator,
    *,
    seq_len: int = 512,
    split: str = "train",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S3: Continual Zero-Forgetting across up to 40 intervening worlds (train T=512, eval T=2048 & 4096!)."""
    # Each intervening world uses 8*3 (demos) + 48 (distractors) + 3*3 (queries) = 81 tokens -> ~48 worlds at T=4096!
    n_worlds_max = max(4, min(CTX_COUNT, (seq_len // 75) + 2))
    ctx_tags = (CTX_BASE + rng.choice(CTX_COUNT, size=n_worlds_max, replace=False)).tolist()
    ctx0 = ctx_tags[0]

    f0 = _sample_nonlinear_map(rng, split, key_domain=PRIME_P)
    keys0 = rng.choice(PRIME_P, size=10, replace=False).tolist()

    buf: list[int] = [BOS_TOK]
    lm: list[float] = [0.0]
    sa: list[float] = [0.0]
    sb: list[float] = [0.0]

    for x in keys0:
        buf.extend([ctx0, SYM_BASE + x, OUT_BASE + int(f0[x])])
        lm.extend([0.0, 0.0, 0.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 0.0])

    reserve_end = 36
    wi = 1
    while len(buf) + 84 < seq_len - reserve_end and wi < len(ctx_tags):
        ctxi = ctx_tags[wi]
        fi = _sample_nonlinear_map(rng, split, key_domain=PRIME_P)
        ki = rng.choice(PRIME_P, size=8, replace=False).tolist()
        for x in ki:
            buf.extend([ctxi, SYM_BASE + x, OUT_BASE + int(fi[x])])
            lm.extend([0.0, 0.0, 0.0])
            sa.extend([0.0, 0.0, 0.0])
            sb.extend([0.0, 0.0, 0.0])
        _append_distractors(buf, lm, sa, sb, rng, 48)
        for x in rng.choice(ki, size=3, replace=True).tolist():
            buf.extend([ctxi, SYM_BASE + x, OUT_BASE + int(fi[x])])
            lm.extend([0.0, 0.0, 0.5])
            sa.extend([0.0, 0.0, 1.0])
            sb.extend([0.0, 0.0, 0.0])
        wi += 1

    gap = (seq_len - reserve_end) - len(buf)
    if gap > 0:
        _append_distractors(buf, lm, sa, sb, rng, gap)

    for x in rng.choice(keys0, size=10, replace=True).tolist():
        if len(buf) + 3 > seq_len:
            break
        buf.extend([ctx0, SYM_BASE + x, OUT_BASE + int(f0[x])])
        lm.extend([0.0, 0.0, 1.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 1.0])

    return _pad_or_truncate(buf, lm, sa, sb, seq_len)


def gen_s4_hybrid_regular_exception(
    rng: np.random.Generator,
    *,
    seq_len: int = 512,
    split: str = "train",
    distractor_len: int = 144,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S4: True Tri-Memory Synergy Test!

    World law = Regular global shift `y = (x + delta) mod 23` (ALL unseen regular inputs `x`,
                disjoint train vs eval world context tags!)
              + 5 arbitrary nonlinear "cursed exception" overrides (1-shot seen exceptions!).
    Distractor chasm `144 > 4*W_loc` blocks pure local sliding-window attention!
    """
    delta = int(rng.integers(1, PRIME_P))
    ctx_id = _sample_ctx_id(rng, split)
    all_x = rng.permutation(PRIME_P).tolist()
    exc_keys = all_x[:5]
    reg_support = all_x[5:17]   # 12 regular demos
    reg_unseen = all_x[17:23]   # 6 strictly UNSEEN regular queries!

    exc_map: dict[int, int] = {}
    for x in exc_keys:
        reg_y = (x + delta) % PRIME_P
        trap_y = int(rng.integers(0, PRIME_P))
        if trap_y == reg_y:
            trap_y = (trap_y + 7) % PRIME_P
        exc_map[x] = trap_y

    support_items: list[tuple[int, int]] = [(x, (x + delta) % PRIME_P) for x in reg_support] + [
        (x, exc_map[x]) for x in exc_keys
    ]
    rng.shuffle(support_items)

    buf: list[int] = [BOS_TOK]
    lm: list[float] = [0.0]
    sa: list[float] = [0.0]
    sb: list[float] = [0.0]

    for idx, (x, y) in enumerate(support_items):
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + y])
        w_d = 0.25 if (split == "train" and idx >= 4) else 0.0
        lm.extend([0.0, 0.0, w_d])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 0.0])

    _append_distractors(buf, lm, sa, sb, rng, distractor_len)

    # Query unseen regular inputs + seen exception overrides (shuffled!)
    q_items: list[tuple[int, int, bool]] = [(x, (x + delta) % PRIME_P, False) for x in reg_unseen] + [
        (x, exc_map[x], True) for x in rng.choice(exc_keys, size=6, replace=True).tolist()
    ]
    rng.shuffle(q_items)
    for x, y, is_exc in q_items:
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + y])
        lm.extend([0.0, 0.0, 1.0])
        sa.extend([0.0, 0.0, 0.0 if is_exc else 1.0])
        sb.extend([0.0, 0.0, 1.0 if is_exc else 0.0])

    return _pad_or_truncate(buf, lm, sa, sb, seq_len)


def gen_s5_noisy_consensus(
    rng: np.random.Generator,
    *,
    seq_len: int = 512,
    split: str = "train",
    noise_prob: float = 0.30,
    distractor_len: int = 136,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """S5: Stochastic Noise Anti-Poisoning (30% of observed support transitions are randomly corrupted!)."""
    f_true = _sample_nonlinear_map(rng, split, key_domain=PRIME_P)
    ctx_id = _sample_ctx_id(rng, split)
    keys = rng.choice(PRIME_P, size=10, replace=False).tolist()

    obs_list: list[tuple[int, int]] = []
    for x in keys:
        true_y = int(f_true[x])
        # Exact i.i.d. Bernoulli(noise_prob) corruption across 5 observations per key
        # (fixes historical clipping bug that silently lowered 30% noise to 20.15%).
        corrupt_flags = [rng.random() < noise_prob for _ in range(5)]
        for cflag in corrupt_flags:
            if cflag:
                bad_y = int(rng.integers(0, PRIME_P))
                if bad_y == true_y:
                    bad_y = (bad_y + 7) % PRIME_P
                obs_list.append((x, bad_y))
            else:
                obs_list.append((x, true_y))
    rng.shuffle(obs_list)

    buf: list[int] = [BOS_TOK]
    lm: list[float] = [0.0]
    sa: list[float] = [0.0]
    sb: list[float] = [0.0]

    for x, y in obs_list:
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + y])
        lm.extend([0.0, 0.0, 0.0])
        sa.extend([0.0, 0.0, 0.0])
        sb.extend([0.0, 0.0, 0.0])

    _append_distractors(buf, lm, sa, sb, rng, distractor_len)

    for x in rng.choice(keys, size=10, replace=True).tolist():
        buf.extend([ctx_id, SYM_BASE + x, OUT_BASE + int(f_true[x])])
        lm.extend([0.0, 0.0, 1.0])
        sa.extend([0.0, 0.0, 1.0])
        sb.extend([0.0, 0.0, 0.0])

    return _pad_or_truncate(buf, lm, sa, sb, seq_len)


STREAM_TASKS: dict[str, str] = {
    "S1": "compositional_zeroshot",
    "S2": "galois_rule_shift",
    "S3": "continual_zero_forgetting",
    "S4": "hybrid_regular_exception",
    "S5": "noisy_consensus",
}


def sample_stream_batch(
    batch_size: int,
    *,
    seq_len: int = 512,
    task: str = "mixed",
    split: str = "train",
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    device: torch.device | str = "cpu",
) -> StreamBatch:
    """Sample a pure-token batch for training (`task='mixed'`) or evaluation (`task='S1'..'S5'`)."""
    if rng is None:
        rng = np.random.default_rng(seed)

    gens = {
        "S1": gen_s1_compositional,
        "S2": gen_s2_galois_rule_shift,
        "S3": gen_s3_continual_retention,
        "S4": gen_s4_hybrid_regular_exception,
        "S5": gen_s5_noisy_consensus,
    }
    task_names = ("S1", "S2", "S3", "S4", "S5")
    mix_probs = (0.20, 0.22, 0.20, 0.22, 0.16)

    toks_arr = np.empty((batch_size, seq_len), dtype=np.int64)
    lm_arr = np.empty((batch_size, seq_len), dtype=np.float32)
    sa_arr = np.empty((batch_size, seq_len), dtype=np.float32)
    sb_arr = np.empty((batch_size, seq_len), dtype=np.float32)

    for b in range(batch_size):
        t_key = str(rng.choice(task_names, p=mix_probs)) if task == "mixed" else task
        t_i, lm_i, sa_i, sb_i = gens[t_key](rng, seq_len=seq_len, split=split)
        toks_arr[b] = t_i
        lm_arr[b] = lm_i
        sa_arr[b] = sa_i
        sb_arr[b] = sb_i

    return StreamBatch(
        tokens=torch.from_numpy(toks_arr).to(device),
        loss_mask=torch.from_numpy(lm_arr).to(device),
        sub_mask_a=torch.from_numpy(sa_arr).to(device),
        sub_mask_b=torch.from_numpy(sb_arr).to(device),
    )
