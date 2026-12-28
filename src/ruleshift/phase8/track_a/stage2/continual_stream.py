"""Phase 8 Track A Stage A2 — Shortcut-Free `1D-ARC` Serialization & Four Zero-Reset Continual Exams.

Strictly follows `docs/22_phase8_preregistration.md` (§7.2 Amendment v3.0) and
`docs/26_track_a_stage2_1d_arc_blackboard.md`:

  - Unified Vocabulary (`V = 48`):
      * `0..9`   : ARC colors
      * `10..13` : `<TAG>`, `<IN>`, `<OUT>`, `<END>` (identical delimiters for demos AND queries!)
      * `14..39` : `TRAIN_TAG_POOL` (26 tags, strictly disjoint from eval)
      * `40..47` : `EVAL_TAG_POOL` (8 unseen tags, NEVER seen in training)
  - SWA Window (`STAGE2_WINDOW_SIZE = 72`, exact `9 x chunk_size=8`):
      * Covers 100% of all official pairs in 17/18 families (`max_pair_tok = 71 <= 72`), while
        staying far smaller than episode length (`T_ep ~ 220-280`) and Exam 2 gap (`> 600` tokens).
  - Exact Chunk-Aligned Evaluation (`ChunkedStreamingSession`):
      * Buffers demo tokens and flushes ONLY complete multiples of `chunk_size` (`8`) into `live_state`,
        eliminating ragged per-demo `<END>` tail flushes and guaranteeing `< 1e-4` numerical parity
        with single-pass `model(full_concat_stream)` across all 7 arms!
      * Read-only probes clone `live_state` without EVER mutating `live_state` or `pending_tokens`.
  - Training batch generator: strictly `0%` demo corruption, guaranteed `>= 1` supervised pair per
    sequence (even at short `max_seq_len <= 256`), mixing single-concept episodes, 2-3 concept
    non-reset re-query streams, and same-tag silent shifts.
  - Four Audit-Clean North Star Exams (STRICTLY ZERO `reset_fast_state()` calls!):
      * Exam 1 (`eval_exam1_silent_shift`): same-tag zero-marker shift `A -> B` (`pre_flip`, `post_flip@{1..4}`, `stale_rule_err`).
      * Exam 2 (`eval_exam2_nonreset_bwt`): `C1 -> C2 -> C3 -> C4 -> re-query C1` with guaranteed `> 600` token gap,
        zero-reminder `W0_before`/`W0_after`/`BWT`, plus secondary 1-demo-reminder BWT.
      * Exam 3 (`eval_exam3_fwt`): exact 4-rotation counterbalanced FWT (`C_4th - C_1st`) + Compositional FWT.
      * Exam 4 (`eval_exam4_counterfactual_noise`): exact `20.0%` (1/5 demos) in-domain counterfactual operator noise
        (same length, same episode palette, `y_corrupt != y_clean`) + primary `corrupt_at_last_demo` metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import torch

from ruleshift.phase8.track_a.stage2.arc1d_data import (
    ID_OFFICIAL_FAMILIES,
    OOD_COMP_COMPONENTS,
    OOD_COMP_FAMILIES,
    OOD_OFFICIAL_FAMILIES,
    Arc1DPair,
    Arc1DTask,
    Official1DArcCorpus,
    expand_official_task_demos,
    generate_counterfactual_output,
    generate_synthetic_task,
    load_official_1d_arc,
    solve_family,
)


IGNORE_INDEX: int = -100

ARC_VOCAB_SIZE: int = 48
TOK_TAG: int = 10
TOK_IN: int = 11
TOK_OUT: int = 12
TOK_END: int = 13

TRAIN_TAG_POOL: tuple[int, ...] = tuple(range(14, 40))  # 26 train tags
EVAL_TAG_POOL: tuple[int, ...] = tuple(range(40, 48))   # 8 strictly held-out unseen eval tags

# Exact 9 * chunk_size(8) = 72: covers 100% of pairs across 17/18 official 1D-ARC families (max=71),
# while staying << episode length (~250) and << Exam 2 gap (> 600 tokens).
STAGE2_WINDOW_SIZE: int = 72


# ---------------------------------------------------------------------------
# Uniform Shortcut-Free Serialization
# ---------------------------------------------------------------------------

def encode_pair(tag: int, pair: Arc1DPair) -> tuple[list[int], int]:
    """Encode `(tag, pair)` uniformly as `<TAG> tag <IN> *inp <OUT> *out <END>`.

    Returns `(tokens, out_start_idx)` where `tokens[out_start_idx] == TOK_OUT`.
    Labels at `out_start_idx .. out_start_idx + len(pair.out)` supervise `[*pair.out, TOK_END]`.
    """
    toks = [TOK_TAG, int(tag), TOK_IN, *[int(v) for v in pair.inp], TOK_OUT, *[int(v) for v in pair.out], TOK_END]
    out_start = 3 + len(pair.inp)
    return toks, out_start


def encode_pair_with_labels(tag: int, pair: Arc1DPair, *, supervise: bool = True) -> tuple[list[int], list[int]]:
    """Return `(input_tokens, next_token_labels)` supervising `<OUT> .. y_{L-1}` -> `[*pair.out, TOK_END]`."""
    toks, out_start = encode_pair(tag, pair)
    labs = [IGNORE_INDEX] * len(toks)
    if supervise:
        targets = [int(v) for v in pair.out] + [TOK_END]
        for j, tgt in enumerate(targets):
            labs[out_start + j] = tgt
    return toks, labs


@dataclass(frozen=True)
class Stage2TrainBatch:
    inputs: torch.Tensor    # [B, T] long in [0 .. 47]
    labels: torch.Tensor    # [B, T] long (IGNORE_INDEX outside <OUT>..<END> targets)
    lengths: torch.Tensor   # [B] long unpadded episode token lengths
    corrupted_demos: int    # Strictly 0 during training!


def generate_stage2_train_batch(
    batch_size: int,
    *,
    corpus: Official1DArcCorpus | None = None,
    max_seq_len: int = 512,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> Stage2TrainBatch:
    """Sample a Stage A2 continual training batch strictly from the 12 `TRAIN` families & `TRAIN_TAG_POOL`.

    STRICT INVARIANTS:
      - `0%` demo corruption (`corrupted_demos == 0`).
      - 100% canonical-hash-disjoint from all 901 official JSON tasks.
      - Guarantees `>= 1` supervised pair per training sequence even at short `max_seq_len <= 256`.
      - Aligns `padded_fill_max_base = 28` when `max_seq_len >= 512`.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()
    forbidden = corpus.official_pair_hashes

    # Ensure >= 2 full padded_fill pairs fit inside max_seq_len (each pair is 6*L_base + 5 tokens):
    # At max_seq_len=512: single-concept allows L_base up to 28 (pair_len <= 173, >=2 pairs = 346 <= 512)!
    # At max_seq_len=192..256 (--smoke): cap L_base cleanly so >=2 pairs always fit!
    pf_max_single = 28 if max_seq_len >= 512 else max(8, min(18, (max_seq_len // 2 - 6) // 6))
    pf_max_multi = max(8, min(14, (max_seq_len // 3 - 6) // 6))

    seqs: list[list[int]] = []
    labs: list[list[int]] = []

    for _ in range(batch_size):
        mode_u = float(rng.random())
        seq: list[int] = []
        lab: list[int] = []
        supervised_pairs = 0

        if mode_u < 0.40:
            fam = str(ID_OFFICIAL_FAMILIES[int(rng.integers(0, len(ID_OFFICIAL_FAMILIES)))])
            tag = int(TRAIN_TAG_POOL[int(rng.integers(0, len(TRAIN_TAG_POOL)))])
            k_demos = int(rng.integers(3, 6))
            task = generate_synthetic_task(
                fam, n_demos=k_demos, rng=rng, forbidden_hashes=forbidden, padded_fill_max_base=pf_max_single
            )
            all_pairs = list(task.demos) + [task.test]
            for pi, pair in enumerate(all_pairs):
                t_p, l_p = encode_pair_with_labels(tag, pair, supervise=(pi >= 1))
                if len(seq) + len(t_p) > max_seq_len:
                    break
                seq.extend(t_p)
                lab.extend(l_p)
                if pi >= 1:
                    supervised_pairs += 1

        elif mode_u < 0.75:
            n_concepts = 3 if (max_seq_len >= 384 and rng.random() < 0.45) else 2
            fams = rng.choice(ID_OFFICIAL_FAMILIES, size=n_concepts, replace=False).tolist()
            tags = rng.choice(TRAIN_TAG_POOL, size=n_concepts, replace=False).tolist()
            tasks = [
                generate_synthetic_task(
                    str(f),
                    n_demos=int(rng.integers(2, 4)),
                    rng=rng,
                    forbidden_hashes=forbidden,
                    padded_fill_max_base=pf_max_multi,
                )
                for f in fams
            ]
            for ci, (task, tag) in enumerate(zip(tasks, tags)):
                pairs_ci = list(task.demos) if ci == 0 else (list(task.demos) + [task.test])
                for pi, pair in enumerate(pairs_ci):
                    t_p, l_p = encode_pair_with_labels(int(tag), pair, supervise=(pi >= 1))
                    if len(seq) + len(t_p) + tasks[0].test.pair_token_len > max_seq_len:
                        break
                    seq.extend(t_p)
                    lab.extend(l_p)
                    if pi >= 1:
                        supervised_pairs += 1
            t_q, l_q = encode_pair_with_labels(int(tags[0]), tasks[0].test, supervise=True)
            if len(seq) + len(t_q) <= max_seq_len:
                seq.extend(t_q)
                lab.extend(l_q)
                supervised_pairs += 1

        else:
            fa, fb = rng.choice(ID_OFFICIAL_FAMILIES, size=2, replace=False).tolist()
            tag = int(TRAIN_TAG_POOL[int(rng.integers(0, len(TRAIN_TAG_POOL)))])
            na = int(rng.integers(2, 5))
            nb = int(rng.integers(2, 5))
            ta = generate_synthetic_task(
                str(fa), n_demos=na, rng=rng, forbidden_hashes=forbidden, padded_fill_max_base=pf_max_multi
            )
            tb = generate_synthetic_task(
                str(fb), n_demos=nb, rng=rng, forbidden_hashes=forbidden, padded_fill_max_base=pf_max_multi
            )
            for pi, pair in enumerate(list(ta.demos) + [ta.test]):
                t_p, l_p = encode_pair_with_labels(tag, pair, supervise=(pi >= 1))
                if len(seq) + len(t_p) > max_seq_len // 2:
                    break
                seq.extend(t_p)
                lab.extend(l_p)
                if pi >= 1:
                    supervised_pairs += 1
            for pi, pair in enumerate(list(tb.demos) + [tb.test]):
                t_p, l_p = encode_pair_with_labels(tag, pair, supervise=(pi >= 1))
                if len(seq) + len(t_p) > max_seq_len:
                    break
                seq.extend(t_p)
                lab.extend(l_p)
                if pi >= 1:
                    supervised_pairs += 1

        # Hard guarantee: every sequence MUST have >= 1 supervised pair (even under tiny max_seq_len)!
        if supervised_pairs == 0:
            fam_fb = str(ID_OFFICIAL_FAMILIES[int(rng.integers(0, len(ID_OFFICIAL_FAMILIES)))])
            if fam_fb == "1d_padded_fill":
                fam_fb = "1d_fill"
            tag_fb = int(TRAIN_TAG_POOL[int(rng.integers(0, len(TRAIN_TAG_POOL)))])
            task_fb = generate_synthetic_task(fam_fb, n_demos=2, rng=rng, forbidden_hashes=forbidden)
            seq, lab = [], []
            for pi, pair in enumerate([task_fb.demos[0], task_fb.test]):
                t_p, l_p = encode_pair_with_labels(tag_fb, pair, supervise=(pi >= 1))
                seq.extend(t_p)
                lab.extend(l_p)

        seqs.append(seq)
        labs.append(lab)

    max_t = max(len(s) for s in seqs)
    pad_t = ((max_t + 7) // 8) * 8
    inp_arr = np.full((batch_size, pad_t), TOK_END, dtype=np.int64)
    lab_arr = np.full((batch_size, pad_t), IGNORE_INDEX, dtype=np.int64)
    lens_arr = np.empty((batch_size,), dtype=np.int64)
    for b, (s, l) in enumerate(zip(seqs, labs)):
        inp_arr[b, : len(s)] = s
        lab_arr[b, : len(l)] = l
        lens_arr[b] = len(s)

    dev = torch.device(device)
    return Stage2TrainBatch(
        inputs=torch.from_numpy(inp_arr).to(dev),
        labels=torch.from_numpy(lab_arr).to(dev),
        lengths=torch.from_numpy(lens_arr).to(dev),
        corrupted_demos=0,
    )


# ---------------------------------------------------------------------------
# Exact Chunk-Aligned Streaming Session & Read-Only Probes (Zero Ragged Flushes!)
# ---------------------------------------------------------------------------

class ChunkedStreamingSession:
    """Exact chunk-aligned streaming session eliminating ragged per-demo tail flushes.

    Buffers incoming demo tokens in `pending_tokens` and flushes ONLY complete multiples of
    `chunk_size` into `model.forward_streaming_step()`. Guarantees `< 1e-4` numerical logit
    parity between multi-demo continual streaming and single-pass `model(full_concat_stream)`
    across all 7 architectures (including `ttt_linear_hybrid`, episodic banks, and `sg_fast_slow`).
    """

    def __init__(
        self,
        model: Any,
        *,
        max_seq_len: int,
        device: torch.device,
        chunk_size: int | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.chunk_size = int(model.cfg.chunk_size if chunk_size is None else chunk_size)
        self.live_state = model.init_streaming_state(1, max_seq_len=max_seq_len, device=device)
        self.pending_tokens: list[int] = []
        self.total_tokens_seen: int = 0

    def clone(self) -> "ChunkedStreamingSession":
        """Deep-clone both `live_state` and `pending_tokens` without mutating this session."""
        cloned = ChunkedStreamingSession.__new__(ChunkedStreamingSession)
        cloned.model = self.model
        cloned.device = self.device
        cloned.chunk_size = self.chunk_size
        cloned.live_state = self.model.clone_streaming_state(self.live_state)
        cloned.pending_tokens = list(self.pending_tokens)
        cloned.total_tokens_seen = self.total_tokens_seen
        return cloned

    @torch.no_grad()
    def advance(self, tokens: list[int]) -> int:
        """Append `tokens` and flush ONLY full multiples of `self.chunk_size` into `self.live_state`."""
        self.pending_tokens.extend(int(t) for t in tokens)
        self.total_tokens_seen += len(tokens)
        n_flush = (len(self.pending_tokens) // self.chunk_size) * self.chunk_size
        if n_flush > 0:
            chunk = torch.tensor([self.pending_tokens[:n_flush]], dtype=torch.long, device=self.device)
            _, self.live_state = self.model.forward_streaming_step(chunk, self.live_state, chunk_size=self.chunk_size)
            self.pending_tokens = self.pending_tokens[n_flush:]
        return len(tokens)

    @torch.no_grad()
    def advance_demo(self, tag: int, demo_pair: Arc1DPair) -> int:
        toks, _ = encode_pair(tag, demo_pair)
        return self.advance(toks)


@torch.no_grad()
def probe_pair_exact_grid(
    model: Any,
    session: ChunkedStreamingSession,
    tag: int,
    query_pair: Arc1DPair,
    device: torch.device,
) -> tuple[bool, float]:
    """Read-only exact-grid match & `teacher_forced_token_acc` on a cloned snapshot of `session`.

    STRICT INVARIANTS:
      - NEVER mutates `session.live_state` or `session.pending_tokens`.
      - Feeds `session.pending_tokens + query_toks` through the cloned state at global `chunk_size`
        alignment, matching single-pass `model(full_concat_stream)` to `< 1e-4` AND matching
        exact chunk-buffered greedy autoregressive decoding `exact_grid_match` identically!
    """
    snap = model.clone_streaming_state(session.live_state)
    q_toks, q_out_start = encode_pair(tag, query_pair)
    pending_len = len(session.pending_tokens)
    combined = session.pending_tokens + q_toks
    inp = torch.tensor([combined], dtype=torch.long, device=device)
    logits, _ = model.forward_streaming_step(inp, snap, chunk_size=session.chunk_size)
    targets = torch.tensor([int(v) for v in query_pair.out] + [TOK_END], dtype=torch.long, device=device)
    start = pending_len + q_out_start
    preds = logits[0, start : start + len(targets)].argmax(dim=-1)
    exact = bool((preds == targets).all().item())
    tf_tok_acc = float((preds == targets).float().mean().item())
    return exact, tf_tok_acc


@torch.no_grad()
def greedy_decode_pair_from_session(
    model: Any,
    session: ChunkedStreamingSession,
    tag: int,
    x_inp: tuple[int, ...] | list[int],
    *,
    max_new_tokens: int = 100,
    device: torch.device | None = None,
) -> list[int]:
    """Explicit token-by-token chunk-buffered greedy autoregressive decoder (for exact-grid equivalence audit).

    Clones `session` (zero mutation to caller), feeds `[<TAG>, tag, <IN>, *x_inp, <OUT>]`, and
    generates tokens one-by-one using chunk-`C` aligned flushing until `TOK_END` or `max_new_tokens`.
    """
    dev = session.device if device is None else device
    cur = session.clone()
    prefix = [TOK_TAG, int(tag), TOK_IN, *[int(v) for v in x_inp], TOK_OUT]
    cur.advance(prefix[:-1])  # keep at least TOK_OUT in pending_tokens so logits[-1] predicts y_0!
    cur.pending_tokens.append(prefix[-1])
    cur.total_tokens_seen += 1

    generated: list[int] = []
    for _ in range(max_new_tokens):
        snap = model.clone_streaming_state(cur.live_state)
        inp = torch.tensor([cur.pending_tokens], dtype=torch.long, device=dev)
        logits, _ = model.forward_streaming_step(inp, snap, chunk_size=cur.chunk_size)
        next_tok = int(logits[0, -1].argmax().item())
        generated.append(next_tok)
        if next_tok == TOK_END:
            break
        # Flush complete multiples of chunk_size while keeping >= 1 pending token to read logits[-1] next step
        cur.pending_tokens.append(next_tok)
        cur.total_tokens_seen += 1
        if len(cur.pending_tokens) > cur.chunk_size:
            n_flush = ((len(cur.pending_tokens) - 1) // cur.chunk_size) * cur.chunk_size
            if n_flush > 0:
                ch = torch.tensor([cur.pending_tokens[:n_flush]], dtype=torch.long, device=dev)
                _, cur.live_state = model.forward_streaming_step(ch, cur.live_state, chunk_size=cur.chunk_size)
                cur.pending_tokens = cur.pending_tokens[n_flush:]
    return generated


# ---------------------------------------------------------------------------
# Read-Only Stale-Target Helper for Exam 1 (Covers ID_OFFICIAL, OOD_COMP, & OOD_OFFICIAL)
# ---------------------------------------------------------------------------

def _eval_only_stale_prediction(task_a: Arc1DTask, x_b: tuple[int, ...]) -> tuple[int, ...] | None:
    """Compute `f_A(x_b)` purely for Exam 1 `stale_rule_err` scoring (returns None if inapplicable)."""
    fam = task_a.family
    if fam in ID_OFFICIAL_FAMILIES or fam in OOD_COMP_FAMILIES:
        return solve_family(fam, task_a.demos, x_b)
    if fam == "1d_hollow":
        out = list(x_b)
        i = 0
        while i < len(out):
            if out[i] != 0:
                j = i
                while j < len(out) and out[j] != 0:
                    j += 1
                for k in range(i + 1, j - 1):
                    out[k] = 0
                i = j
            else:
                i += 1
        return tuple(out)
    if fam == "1d_recolor_oe":
        pmap: dict[int, int] = {}
        for d in task_a.demos:
            i = 0
            while i < len(d.inp):
                if d.inp[i] != 0:
                    j = i
                    while j < len(d.inp) and d.inp[j] != 0:
                        j += 1
                    pmap[(j - i) % 2] = int(d.out[i])
                    i = j
                else:
                    i += 1
        if 0 in pmap and 1 in pmap:
            out = list(x_b)
            i = 0
            while i < len(out):
                if out[i] != 0:
                    j = i
                    while j < len(out) and out[j] != 0:
                        j += 1
                    for k in range(i, j):
                        out[k] = pmap[(j - i) % 2]
                    i = j
                else:
                    i += 1
            return tuple(out)
    return None


# ---------------------------------------------------------------------------
# Clean Single-Concept Evaluation (ID_OFFICIAL / OOD_COMP / OOD_OFFICIAL)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_clean_split(
    model: Any,
    *,
    split: str = "id_official",
    corpus: Official1DArcCorpus | None = None,
    max_tasks: int = 60,
    seed: int = 10000,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate clean few-shot exact-grid & teacher-forced token accuracy via `ChunkedStreamingSession`."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()

    tasks: list[Arc1DTask] = []
    if split == "id_official":
        per_fam = max(1, max_tasks // len(ID_OFFICIAL_FAMILIES))
        for fam in ID_OFFICIAL_FAMILIES:
            pool = list(corpus.by_family[fam])
            idxs = rng.choice(len(pool), size=min(per_fam, len(pool)), replace=False)
            for idx in idxs:
                tasks.append(pool[int(idx)])
    elif split == "ood_official":
        per_fam = max(1, max_tasks // len(OOD_OFFICIAL_FAMILIES))
        for fam in OOD_OFFICIAL_FAMILIES:
            pool = list(corpus.by_family[fam])
            idxs = rng.choice(len(pool), size=min(per_fam, len(pool)), replace=False)
            for idx in idxs:
                tasks.append(pool[int(idx)])
    elif split == "ood_comp":
        per_fam = max(1, max_tasks // len(OOD_COMP_FAMILIES))
        for fam in OOD_COMP_FAMILIES:
            for _ in range(per_fam):
                tasks.append(generate_synthetic_task(fam, n_demos=4, rng=rng, forbidden_hashes=corpus.official_pair_hashes))
    else:
        raise ValueError(f"Unknown split {split!r}")

    exact_hits = 0.0
    tf_tok_sum = 0.0
    for ti, task in enumerate(tasks):
        tag = int(EVAL_TAG_POOL[ti % len(EVAL_TAG_POOL)])
        max_len = sum(d.pair_token_len for d in task.demos) + task.test.pair_token_len + 16
        session = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)
        for d in task.demos:
            session.advance_demo(tag, d)
        ex, tf_acc = probe_pair_exact_grid(model, session, tag, task.test, dev)
        exact_hits += float(ex)
        tf_tok_sum += tf_acc

    if was_training:
        model.train()
    n = float(max(1, len(tasks)))
    return {
        "exact_grid_acc": exact_hits / n,
        "teacher_forced_token_acc": tf_tok_sum / n,
        "n_tasks": float(len(tasks)),
    }


# ---------------------------------------------------------------------------
# Exam 1: Few-Shot + Same-Tag Silent Concept Shift (Zero Marker, Zero Reset!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam1Episode:
    tag: int
    demos_a: tuple[Arc1DPair, ...]
    query_a: Arc1DPair
    demos_b: tuple[Arc1DPair, ...]
    query_b: Arc1DPair
    stale_target_b: tuple[int, ...] | None
    family_a: str
    family_b: str


def build_exam1_episodes(
    *,
    split: str = "id_official",
    n_episodes: int = 24,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 10001,
) -> list[Exam1Episode]:
    """Build Exam 1 same-tag silent shift episodes `A(t_A) -> B(t_A)` with 4 rule-consistent demos each."""
    rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()

    if split == "id_official":
        fams = ID_OFFICIAL_FAMILIES
    elif split == "ood_comp":
        fams = OOD_COMP_FAMILIES
    elif split == "ood_official":
        fams = OOD_OFFICIAL_FAMILIES
    else:
        raise ValueError(f"Unknown Exam 1 split {split!r}")

    episodes: list[Exam1Episode] = []
    for ei in range(n_episodes):
        tag = int(EVAL_TAG_POOL[ei % len(EVAL_TAG_POOL)])
        fa = fams[ei % len(fams)]
        fb = fams[(ei + 1 + int(rng.integers(0, max(1, len(fams) - 1)))) % len(fams)]
        if split == "ood_comp":
            ta = generate_synthetic_task(fa, n_demos=4, rng=rng, forbidden_hashes=corpus.official_pair_hashes)
            tb = generate_synthetic_task(fb, n_demos=4, rng=rng, forbidden_hashes=corpus.official_pair_hashes)
            demos_a, demos_b = ta.demos, tb.demos
        else:
            pool_a = corpus.by_family[fa]
            pool_b = corpus.by_family[fb]
            ta = pool_a[int(rng.integers(0, len(pool_a)))]
            tb = pool_b[int(rng.integers(0, len(pool_b)))]
            demos_a = expand_official_task_demos(corpus, ta, 4, rng)
            demos_b = expand_official_task_demos(corpus, tb, 4, rng)

        stale_y = _eval_only_stale_prediction(ta, tb.test.inp)
        if stale_y == tb.test.out:
            stale_y = None
        episodes.append(
            Exam1Episode(
                tag=tag,
                demos_a=demos_a,
                query_a=ta.test,
                demos_b=demos_b,
                query_b=tb.test,
                stale_target_b=stale_y,
                family_a=fa,
                family_b=fb,
            )
        )
    return episodes


@torch.no_grad()
def eval_exam1_silent_shift(
    model: Any,
    *,
    split: str = "id_official",
    n_episodes: int = 24,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 10001,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 1 strictly via `ChunkedStreamingSession` with ZERO `reset_fast_state()` across `A -> B`."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    episodes = build_exam1_episodes(split=split, n_episodes=n_episodes, corpus=corpus, seed=seed)

    pre_hits = {1: 0.0, 3: 0.0, 4: 0.0}
    post_hits = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    stale_hits = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    stale_den = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    for ep in episodes:
        max_len = (
            sum(d.pair_token_len for d in ep.demos_a)
            + sum(d.pair_token_len for d in ep.demos_b)
            + max(ep.query_a.pair_token_len, ep.query_b.pair_token_len)
            + 32
        )
        session = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)

        for k, d_a in enumerate(ep.demos_a, start=1):
            session.advance_demo(ep.tag, d_a)
            if k in pre_hits:
                ex, _ = probe_pair_exact_grid(model, session, ep.tag, ep.query_a, dev)
                pre_hits[k] += float(ex)

        # Silent shift: IDENTICAL tag, ZERO switch token, ZERO reset!
        for k, d_b in enumerate(ep.demos_b, start=1):
            session.advance_demo(ep.tag, d_b)
            ex, _ = probe_pair_exact_grid(model, session, ep.tag, ep.query_b, dev)
            post_hits[k] += float(ex)
            if ep.stale_target_b is not None:
                stale_pair = Arc1DPair(ep.query_b.inp, ep.stale_target_b)
                st_ex, _ = probe_pair_exact_grid(model, session, ep.tag, stale_pair, dev)
                stale_hits[k] += float(st_ex)
                stale_den[k] += 1.0

    if was_training:
        model.train()
    n = float(max(1, len(episodes)))
    return {
        "pre_flip_1shot": pre_hits[1] / n,
        "pre_flip_3shot": pre_hits[3] / n,
        "pre_flip_4shot": pre_hits[4] / n,
        "post_flip_1shot": post_hits[1] / n,
        "post_flip_2shot": post_hits[2] / n,
        "post_flip_3shot": post_hits[3] / n,
        "post_flip_4shot": post_hits[4] / n,
        "stale_rule_err_1shot": stale_hits[1] / max(1.0, stale_den[1]),
        "stale_rule_err_2shot": stale_hits[2] / max(1.0, stale_den[2]),
        "stale_rule_err_mean": sum(stale_hits.values()) / max(1.0, sum(stale_den.values())),
    }


# ---------------------------------------------------------------------------
# Exam 2: True Non-Reset Multi-Concept BWT (Zero-Demo & 1-Demo Reminder, Gap > 600!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam2Episode:
    tags: tuple[int, int, int, int]
    c1_demos: tuple[Arc1DPair, ...]
    c1_reminder: Arc1DPair
    c1_query: Arc1DPair
    intervening_streams: tuple[tuple[int, tuple[Arc1DPair, ...]], ...]
    intervening_token_gap: int


def build_exam2_episodes(
    *,
    n_episodes: int = 24,
    min_token_gap: int = 601,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 20002,
) -> list[Exam2Episode]:
    """Build Exam 2 continuous 4-concept episodes `C1(t1)->C2(t2)->C3(t3)->C4(t4)->C1(t1)` with gap > 600 tokens."""
    rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()

    episodes: list[Exam2Episode] = []
    for _ in range(n_episodes):
        fams = rng.choice(ID_OFFICIAL_FAMILIES, size=4, replace=False).tolist()
        tags = tuple(int(t) for t in rng.choice(EVAL_TAG_POOL, size=4, replace=False).tolist())
        tasks = [corpus.by_family[f][int(rng.integers(0, len(corpus.by_family[f])))] for f in fams]

        c1_all = expand_official_task_demos(corpus, tasks[0], 5, rng)
        c1_demos = c1_all[:4]
        c1_reminder = c1_all[4]

        demo_counts = [4, 4, 4]
        inter_demos = [expand_official_task_demos(corpus, tasks[wi], demo_counts[wi - 1], rng) for wi in (1, 2, 3)]
        gap = sum(d.pair_token_len for ds in inter_demos for d in ds)
        wi_cycle = 0
        while gap < min_token_gap:
            demo_counts[wi_cycle] += 1
            inter_demos[wi_cycle] = expand_official_task_demos(corpus, tasks[wi_cycle + 1], demo_counts[wi_cycle], rng)
            gap = sum(d.pair_token_len for ds in inter_demos for d in ds)
            wi_cycle = (wi_cycle + 1) % 3

        inter_streams = tuple((tags[wi], inter_demos[wi - 1]) for wi in (1, 2, 3))
        episodes.append(
            Exam2Episode(
                tags=tags,  # type: ignore[arg-type]
                c1_demos=c1_demos,
                c1_reminder=c1_reminder,
                c1_query=tasks[0].test,
                intervening_streams=inter_streams,
                intervening_token_gap=gap,
            )
        )
    return episodes


@torch.no_grad()
def eval_exam2_nonreset_bwt(
    model: Any,
    *,
    n_episodes: int = 24,
    min_token_gap: int = 601,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 20002,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 2 True Non-Reset BWT (`C1->C2->C3->C4->re-query C1`) via `ChunkedStreamingSession`."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    episodes = build_exam2_episodes(n_episodes=n_episodes, min_token_gap=min_token_gap, corpus=corpus, seed=seed)

    w0_bef = w0_aft = w0_aft_1d = 0.0
    gaps: list[int] = []

    for ep in episodes:
        max_len = (
            sum(d.pair_token_len for d in ep.c1_demos)
            + ep.intervening_token_gap
            + ep.c1_reminder.pair_token_len
            + ep.c1_query.pair_token_len
            + 32
        )
        # Single continuous un-reset chunk-aligned session across C1 -> C2 -> C3 -> C4 -> C1!
        session = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)

        for d in ep.c1_demos:
            session.advance_demo(ep.tags[0], d)

        ex_bef, _ = probe_pair_exact_grid(model, session, ep.tags[0], ep.c1_query, dev)
        w0_bef += float(ex_bef)

        actual_gap = 0
        for tag_i, demos_i in ep.intervening_streams:
            for d in demos_i:
                actual_gap += session.advance_demo(tag_i, d)
        gaps.append(actual_gap)

        # Primary zero-demo-reminder BWT probe
        ex_aft, _ = probe_pair_exact_grid(model, session, ep.tags[0], ep.c1_query, dev)
        w0_aft += float(ex_aft)

        # Secondary 1-demo-reminder BWT on cloned post-C4 session
        sess_1d = session.clone()
        sess_1d.advance_demo(ep.tags[0], ep.c1_reminder)
        ex_1d, _ = probe_pair_exact_grid(model, sess_1d, ep.tags[0], ep.c1_query, dev)
        w0_aft_1d += float(ex_1d)

    if was_training:
        model.train()
    n = float(max(1, len(episodes)))
    b0 = w0_bef / n
    a0 = w0_aft / n
    a1 = w0_aft_1d / n
    return {
        "W0_before": b0,
        "W0_after": a0,
        "BWT": a0 - b0,
        "W0_after_1demo": a1,
        "BWT_1demo": a1 - b0,
        "min_token_gap": float(min(gaps)) if gaps else 0.0,
        "mean_token_gap": float(np.mean(gaps)) if gaps else 0.0,
    }


# ---------------------------------------------------------------------------
# Exam 3: Counterbalanced 4-Rotation FWT + Compositional FWT
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_exam3_fwt(
    model: Any,
    *,
    n_quads: int = 6,
    n_comp_episodes: int = 16,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 30003,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 3: exact 4-rotation counterbalanced FWT (`C_4th - C_1st`) + Compositional FWT."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()

    c1st_hits = c4th_hits = rot_count = 0.0
    for _ in range(n_quads):
        fams = rng.choice(ID_OFFICIAL_FAMILIES, size=4, replace=False).tolist()
        tasks = [corpus.by_family[f][int(rng.integers(0, len(corpus.by_family[f])))] for f in fams]
        demos4 = [expand_official_task_demos(corpus, t, 4, rng) for t in tasks]
        tags = [int(t) for t in rng.choice(EVAL_TAG_POOL, size=4, replace=False).tolist()]

        for rot in range(4):
            order = [(rot + j) % 4 for j in range(4)]
            max_len = sum(d.pair_token_len for ds in demos4 for d in ds) + max(t.test.pair_token_len for t in tasks) + 32
            session = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)

            for pos_in_stream, idx in enumerate(order):
                tag_i = tags[idx]
                for dk, d in enumerate(demos4[idx], start=1):
                    session.advance_demo(tag_i, d)
                    if dk == 2 and pos_in_stream == 0:
                        ex, _ = probe_pair_exact_grid(model, session, tag_i, tasks[idx].test, dev)
                        c1st_hits += float(ex)
                    elif dk == 2 and pos_in_stream == 3:
                        ex, _ = probe_pair_exact_grid(model, session, tag_i, tasks[idx].test, dev)
                        c4th_hits += float(ex)
            rot_count += 1.0

    primed_hits = cold_hits = comp_count = 0.0
    for ci in range(n_comp_episodes):
        comp_fam = OOD_COMP_FAMILIES[ci % len(OOD_COMP_FAMILIES)]
        fa, fb = OOD_COMP_COMPONENTS[comp_fam]
        ta = corpus.by_family[fa][int(rng.integers(0, len(corpus.by_family[fa])))]
        tb = corpus.by_family[fb][int(rng.integers(0, len(corpus.by_family[fb])))]
        da = expand_official_task_demos(corpus, ta, 4, rng)
        db = expand_official_task_demos(corpus, tb, 4, rng)
        tcomp = generate_synthetic_task(comp_fam, n_demos=2, rng=rng, forbidden_hashes=corpus.official_pair_hashes)
        t1, t2, t3 = [int(t) for t in rng.choice(EVAL_TAG_POOL, size=3, replace=False).tolist()]

        max_len_p = sum(d.pair_token_len for d in da + db + tcomp.demos) + tcomp.test.pair_token_len + 32
        sess_p = ChunkedStreamingSession(model, max_seq_len=max_len_p, device=dev)
        for d in da:
            sess_p.advance_demo(t1, d)
        for d in db:
            sess_p.advance_demo(t2, d)
        for d in tcomp.demos:
            sess_p.advance_demo(t3, d)
        ex_p, _ = probe_pair_exact_grid(model, sess_p, t3, tcomp.test, dev)
        primed_hits += float(ex_p)

        max_len_c = sum(d.pair_token_len for d in tcomp.demos) + tcomp.test.pair_token_len + 32
        sess_c = ChunkedStreamingSession(model, max_seq_len=max_len_c, device=dev)
        for d in tcomp.demos:
            sess_c.advance_demo(t3, d)
        ex_c, _ = probe_pair_exact_grid(model, sess_c, t3, tcomp.test, dev)
        cold_hits += float(ex_c)
        comp_count += 1.0

    if was_training:
        model.train()
    acc_1st = c1st_hits / max(1.0, rot_count)
    acc_4th = c4th_hits / max(1.0, rot_count)
    acc_primed = primed_hits / max(1.0, comp_count)
    acc_cold = cold_hits / max(1.0, comp_count)
    return {
        "rot_C1st_2shot": acc_1st,
        "rot_C4th_2shot": acc_4th,
        "FWT_rot": acc_4th - acc_1st,
        "comp_cold_2shot": acc_cold,
        "comp_primed_2shot": acc_primed,
        "FWT_comp": acc_primed - acc_cold,
    }


# ---------------------------------------------------------------------------
# Exam 4: Exact 20.0% In-Domain Counterfactual Demo Noise (`corrupt_at_last_demo`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exam4Episode:
    tag: int
    family: str
    clean_demos: tuple[Arc1DPair, ...]
    noisy_demos: tuple[Arc1DPair, ...]
    corrupt_idx: int
    query: Arc1DPair
    episode_palette: frozenset[int]


def build_exam4_episodes(
    *,
    n_episodes: int = 30,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 40004,
) -> list[Exam4Episode]:
    """Build Exam 4 episodes: exact 1/5 (`20.0%`) in-domain counterfactual demo corruption."""
    rng = np.random.default_rng(seed)
    if corpus is None:
        corpus = load_official_1d_arc()

    episodes: list[Exam4Episode] = []
    for ei in range(n_episodes):
        fam = ID_OFFICIAL_FAMILIES[ei % len(ID_OFFICIAL_FAMILIES)]
        pool = corpus.by_family[fam]
        task = pool[int(rng.integers(0, len(pool)))]
        clean_5 = expand_official_task_demos(corpus, task, 5, rng)
        tag = int(EVAL_TAG_POOL[ei % len(EVAL_TAG_POOL)])

        ep_pal = frozenset(int(v) for p in clean_5 for v in (p.inp + p.out))
        k_corr = 4 if (ei % 2 == 0) else (ei // 2) % 4
        target_demo = clean_5[k_corr]
        y_corr = generate_counterfactual_output(target_demo.inp, target_demo.out, set(ep_pal), rng)
        noisy = list(clean_5)
        noisy[k_corr] = Arc1DPair(target_demo.inp, y_corr)

        episodes.append(
            Exam4Episode(
                tag=tag,
                family=fam,
                clean_demos=clean_5,
                noisy_demos=tuple(noisy),
                corrupt_idx=k_corr,
                query=task.test,
                episode_palette=ep_pal,
            )
        )
    return episodes


@torch.no_grad()
def eval_exam4_counterfactual_noise(
    model: Any,
    *,
    n_episodes: int = 30,
    corpus: Official1DArcCorpus | None = None,
    seed: int = 40004,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate Exam 4 (Exact 20.0% In-Domain Counterfactual Demo Noise) via `ChunkedStreamingSession`."""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    episodes = build_exam4_episodes(n_episodes=n_episodes, corpus=corpus, seed=seed)

    clean_hits = noisy_hits = last_hits = last_n = 0.0
    corr_count = total_demos = 0.0

    for ep in episodes:
        max_len = sum(d.pair_token_len for d in ep.clean_demos) + ep.query.pair_token_len + 32

        sess_c = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)
        for d in ep.clean_demos:
            sess_c.advance_demo(ep.tag, d)
        ex_c, _ = probe_pair_exact_grid(model, sess_c, ep.tag, ep.query, dev)
        clean_hits += float(ex_c)

        sess_n = ChunkedStreamingSession(model, max_seq_len=max_len, device=dev)
        for idx, d in enumerate(ep.noisy_demos):
            sess_n.advance_demo(ep.tag, d)
            total_demos += 1.0
            if d.out != ep.clean_demos[idx].out:
                corr_count += 1.0
        ex_n, _ = probe_pair_exact_grid(model, sess_n, ep.tag, ep.query, dev)
        noisy_hits += float(ex_n)
        if ep.corrupt_idx == 4:
            last_hits += float(ex_n)
            last_n += 1.0

    if was_training:
        model.train()
    n = float(max(1, len(episodes)))
    clean_acc = clean_hits / n
    noise20_acc = noisy_hits / n
    last_acc = last_hits / max(1.0, last_n)
    return {
        "clean5_acc": clean_acc,
        "noise20_acc": noise20_acc,
        "corrupt_at_last_demo": last_acc,
        "noise_drop": clean_acc - noise20_acc,
        "empirical_noise_rate": corr_count / max(1.0, total_demos),
    }


def evaluate_all_stage2_exams(
    model: Any,
    *,
    corpus: Official1DArcCorpus | None = None,
    clean_tasks_per_split: int = 48,
    exam1_episodes: int = 24,
    exam2_episodes: int = 24,
    exam3_quads: int = 6,
    exam3_comp_episodes: int = 16,
    exam4_episodes: int = 30,
    seed: int = 10000,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run all Stage A2 clean splits + all 4 zero-reset North Star Exams."""
    if corpus is None:
        corpus = load_official_1d_arc()
    return {
        "clean_id_official": eval_clean_split(
            model, split="id_official", corpus=corpus, max_tasks=clean_tasks_per_split, seed=seed + 1, device=device
        ),
        "clean_ood_comp": eval_clean_split(
            model, split="ood_comp", corpus=corpus, max_tasks=clean_tasks_per_split, seed=seed + 2, device=device
        ),
        "clean_ood_official": eval_clean_split(
            model, split="ood_official", corpus=corpus, max_tasks=clean_tasks_per_split, seed=seed + 3, device=device
        ),
        "exam1_id_official": eval_exam1_silent_shift(
            model, split="id_official", n_episodes=exam1_episodes, corpus=corpus, seed=seed + 11, device=device
        ),
        "exam1_ood_comp": eval_exam1_silent_shift(
            model, split="ood_comp", n_episodes=exam1_episodes, corpus=corpus, seed=seed + 12, device=device
        ),
        "exam1_ood_official": eval_exam1_silent_shift(
            model, split="ood_official", n_episodes=exam1_episodes, corpus=corpus, seed=seed + 13, device=device
        ),
        "exam2_nonreset_bwt": eval_exam2_nonreset_bwt(
            model, n_episodes=exam2_episodes, corpus=corpus, seed=seed + 20, device=device
        ),
        "exam3_fwt": eval_exam3_fwt(
            model, n_quads=exam3_quads, n_comp_episodes=exam3_comp_episodes, corpus=corpus, seed=seed + 30, device=device
        ),
        "exam4_noise": eval_exam4_counterfactual_noise(
            model, n_episodes=exam4_episodes, corpus=corpus, seed=seed + 40, device=device
        ),
    }


__all__ = [
    "IGNORE_INDEX",
    "ARC_VOCAB_SIZE",
    "TOK_TAG",
    "TOK_IN",
    "TOK_OUT",
    "TOK_END",
    "TRAIN_TAG_POOL",
    "EVAL_TAG_POOL",
    "STAGE2_WINDOW_SIZE",
    "encode_pair",
    "encode_pair_with_labels",
    "Stage2TrainBatch",
    "generate_stage2_train_batch",
    "ChunkedStreamingSession",
    "probe_pair_exact_grid",
    "greedy_decode_pair_from_session",
    "eval_clean_split",
    "Exam1Episode",
    "build_exam1_episodes",
    "eval_exam1_silent_shift",
    "Exam2Episode",
    "build_exam2_episodes",
    "eval_exam2_nonreset_bwt",
    "eval_exam3_fwt",
    "Exam4Episode",
    "build_exam4_episodes",
    "eval_exam4_counterfactual_noise",
    "evaluate_all_stage2_exams",
]
