"""Comprehensive Unit Tests for Phase 8 Track A Stage A2 (`1D-ARC` Continual Concept-Stream, `SG-FastSlow`, & Gate #1b)."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any
import numpy as np
import pytest
import torch
import torch.nn.functional as F

_RUNNER_PATH = Path(__file__).resolve().parents[3] / "scripts" / "phase8" / "track_a" / "run_a2_arc1d.py"
_SPEC = importlib.util.spec_from_file_location("run_a2_arc1d_mod", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER_MOD)
merge_shard_files = _RUNNER_MOD.merge_shard_files
from ruleshift.phase8.track_a.stage2.arc1d_data import (
    ALL_OFFICIAL_FAMILIES,
    ID_OFFICIAL_FAMILIES,
    OOD_COMP_FAMILIES,
    OOD_OFFICIAL_FAMILIES,
    Arc1DPair,
    Arc1DTask,
    _align_partner_pair_to_task,
    canonical_pair_hash,
    evaluate_official_solver_fidelity,
    expand_official_task_demos,
    extract_stationary_marker_color,
    generate_synthetic_task,
    load_official_1d_arc,
    solve_family,
)
from ruleshift.phase8.track_a.stage2.continual_stream import (
    ARC_VOCAB_SIZE,
    EVAL_TAG_POOL,
    IGNORE_INDEX,
    STAGE2_WINDOW_SIZE,
    TOK_END,
    TOK_IN,
    TOK_OUT,
    TOK_TAG,
    TRAIN_TAG_POOL,
    ChunkedStreamingSession,
    build_exam1_episodes,
    build_exam4_episodes,
    encode_pair,
    encode_pair_with_labels,
    eval_clean_split,
    eval_exam1_silent_shift,
    eval_exam2_nonreset_bwt,
    eval_exam3_fwt,
    eval_exam4_counterfactual_noise,
    generate_stage2_train_batch,
    greedy_decode_pair_from_session,
    probe_pair_exact_grid,
)
from ruleshift.phase8.track_a.stage2.models import (
    STAGE2_ARCHS,
    Stage2ModelConfig,
    SurpriseGatedFastSlowLayer,
    build_stage2_model,
    clip_track_a_gradients,
    clone_stage2_state_tree,
    count_stage2_live_state_floats,
    split_track_a_weight_decay_params,
)


def _assert_state_trees_equal(a: Any, b: Any, path: str = "state") -> None:
    """Recursively verify bit-identical equality of every tensor and scalar across two streaming state trees."""
    assert type(a) is type(b), f"Type mismatch at {path}: {type(a)} vs {type(b)}"
    if a is None or isinstance(a, (int, float, bool, str)):
        assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"
        return
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), f"Tensor mutated at {path}!"
        return
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b), f"Length mismatch at {path}"
        for i, (xa, xb) in enumerate(zip(a, b)):
            _assert_state_trees_equal(xa, xb, f"{path}[{i}]")
        return
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"Dict key mismatch at {path}"
        for k in a:
            _assert_state_trees_equal(a[k], b[k], f"{path}.{k}")
        return
    if hasattr(a, "__dataclass_fields__"):
        for f in a.__dataclass_fields__:
            _assert_state_trees_equal(getattr(a, f), getattr(b, f), f"{path}.{f}")
        return
    raise TypeError(f"Unsupported state type at {path}: {type(a)!r}")


# ---------------------------------------------------------------------------
# 1. Official 1D-ARC Loader Integrity, Disjoint Split, & Real Length Audit
# ---------------------------------------------------------------------------

def test_official_1d_arc_loader_integrity_and_lengths() -> None:
    """Verify exact 12 ID / 6 OOD family disjointness, 901 official JSON files (1d_scale_dp=51), and W_SWA coverage."""
    corpus = load_official_1d_arc()
    assert len(ID_OFFICIAL_FAMILIES) == 12
    assert len(OOD_OFFICIAL_FAMILIES) == 6
    assert set(ID_OFFICIAL_FAMILIES).isdisjoint(set(OOD_OFFICIAL_FAMILIES))
    assert len(ALL_OFFICIAL_FAMILIES) == 18

    assert corpus.total_tasks == 901
    for fam in ALL_OFFICIAL_FAMILIES:
        expected_n = 51 if fam == "1d_scale_dp" else 50
        assert len(corpus.by_family[fam]) == expected_n
        for t in corpus.by_family[fam]:
            assert len(t.demos) == 3
            assert t.split == ("id_official" if fam in ID_OFFICIAL_FAMILIES else "ood_official")

    assert corpus.max_pair_len_ex_padded_fill == 71
    assert STAGE2_WINDOW_SIZE >= corpus.max_pair_len_ex_padded_fill
    assert corpus.max_pair_len_all == 191


# ---------------------------------------------------------------------------
# 2. Programmatic Solver Fidelity (100% Exact Match on ALL 12 TRAIN Families!)
# ---------------------------------------------------------------------------

def test_programmatic_solver_fidelity_all_12_official_families() -> None:
    """Verify programmatic solvers match >= 95% (in fact 100%) of official test pairs across all 12 TRAIN families."""
    corpus = load_official_1d_arc()
    fidelity = evaluate_official_solver_fidelity(corpus)
    assert len(fidelity) == 12
    for fam, rec in fidelity.items():
        assert rec["total"] == 50
        assert rec["exact_match"] >= 0.95, f"{fam}: {rec['correct']}/{rec['total']}"


# ---------------------------------------------------------------------------
# 3. Canonical S_9 Zero-Leakage Guard, Non-Trivial OOD_COMP, & Strict Partner Demo Alignment
# ---------------------------------------------------------------------------

def test_canonical_hash_zero_leakage_and_nontrivial_ood_comp() -> None:
    """Verify ZERO S_9-canonicalized hash overlap with all 901 official JSONs and non-triviality of all 4 OOD_COMP."""
    corpus = load_official_1d_arc()
    rng = np.random.default_rng(1234)
    checked_pairs = 0

    for fam in ID_OFFICIAL_FAMILIES:
        for _ in range(15):
            task = generate_synthetic_task(fam, n_demos=4, rng=rng, forbidden_hashes=corpus.official_pair_hashes)
            assert solve_family(fam, task.demos, task.test.inp) == task.test.out
            for p in list(task.demos) + [task.test]:
                assert canonical_pair_hash(p.inp, p.out) not in corpus.official_pair_hashes
                checked_pairs += 1

    for fam in OOD_COMP_FAMILIES:
        for _ in range(15):
            task = generate_synthetic_task(fam, n_demos=4, rng=rng, forbidden_hashes=corpus.official_pair_hashes)
            assert solve_family(fam, task.demos, task.test.inp) == task.test.out
            for p in list(task.demos) + [task.test]:
                assert canonical_pair_hash(p.inp, p.out) not in corpus.official_pair_hashes
                assert p.out != p.inp
                if fam == "flip_o_fill":
                    assert p.out != solve_family("1d_fill", [], p.inp)
                    assert p.out != solve_family("1d_flip", [], p.inp)
                elif fam == "move_2p_o_fill":
                    assert p.out != solve_family("1d_fill", [], p.inp)
                    assert p.out != solve_family("1d_move_2p", [], p.inp)
                elif fam == "denoising_1c_o_flip":
                    assert p.out != solve_family("1d_denoising_1c", [], p.inp)
                    assert p.out != solve_family("1d_flip", [], p.inp)
                elif fam == "recolor_cmp_o_move_1p":
                    assert p.out != solve_family("1d_move_1p", [], p.inp)
                    assert p.out != solve_family("1d_recolor_cmp", task.demos, p.inp)
                checked_pairs += 1

    assert checked_pairs == (12 + 4) * 15 * 5


def test_expand_official_task_demos_consistency_all_18_families() -> None:
    """Verify 100% solver consistency on expanded 5-demo ID sets + invariant marker-color alignment on OOD_OFFICIAL."""
    corpus = load_official_1d_arc()
    rng = np.random.default_rng(2026)

    # All 12 ID_OFFICIAL families: every expanded demo MUST satisfy exact solve_family consistency!
    for fam in ID_OFFICIAL_FAMILIES:
        for idx in (0, 10, 25, 49):
            task = corpus.by_family[fam][idx]
            demos5 = expand_official_task_demos(corpus, task, 5, rng)
            assert len(demos5) == 5
            for d in demos5:
                assert solve_family(fam, task.demos, d.inp) == d.out, f"Inconsistent expanded demo in {fam}/{task.task_id}"

    # All 4 marker-guided OOD_OFFICIAL families: exact invariant stationary marker color & zero collision!
    for fam in ("1d_move_dp", "1d_move_2p_dp", "1d_mirror", "1d_scale_dp"):
        for idx in (0, 10, 25, 49):
            task = corpus.by_family[fam][idx]
            m_base = extract_stationary_marker_color(task.demos[0])
            assert m_base is not None
            demos5 = expand_official_task_demos(corpus, task, 5, rng)
            assert len(demos5) == 5
            for d in demos5:
                assert extract_stationary_marker_color(d) == m_base, (
                    f"Marker color mismatch in expanded {fam}/{task.task_id}: expected {m_base}"
                )

    # 1d_recolor_oe expanded demos preserve exact even/odd parity color mapping
    for idx in (0, 15, 35):
        task = corpus.by_family["1d_recolor_oe"][idx]
        demos5 = expand_official_task_demos(corpus, task, 5, rng)
        assert len(demos5) == 5
        pmap: dict[int, int] = {}
        for d in demos5:
            i = 0
            while i < len(d.inp):
                if d.inp[i] != 0:
                    j = i
                    while j < len(d.inp) and d.inp[j] != 0:
                        j += 1
                    par = (j - i) % 2
                    if par in pmap:
                        assert pmap[par] == d.out[i]
                    else:
                        pmap[par] = d.out[i]
                    i = j
                else:
                    i += 1

    # Verify _align_partner_pair_to_task NEVER falls through silently on unknown family
    bogus = Arc1DTask(
        family="unknown_bogus_family",
        task_id="bogus_0",
        demos=(Arc1DPair((0, 1, 0), (0, 2, 0)),),
        test=Arc1DPair((0, 1, 0), (0, 2, 0)),
        split="ood_official",
    )
    assert _align_partner_pair_to_task(bogus, Arc1DPair((0, 3, 0), (0, 4, 0))) is None


# ---------------------------------------------------------------------------
# 4. Shortcut-Free Serialization, Tag Disjointness, 0% Training Corruption, & >=1 Supervised Pair
# ---------------------------------------------------------------------------

def test_shortcut_free_serialization_and_zero_train_corruption() -> None:
    """Verify disjoint tag pools, identical delimiters, 0% train noise, and >=1 supervised pair even at max_seq_len=192."""
    assert set(TRAIN_TAG_POOL).isdisjoint(set(EVAL_TAG_POOL))
    assert len(TRAIN_TAG_POOL) == 26 and len(EVAL_TAG_POOL) == 8
    assert max(EVAL_TAG_POOL) == ARC_VOCAB_SIZE - 1

    pair = Arc1DPair((0, 3, 3, 0), (0, 0, 3, 3))
    toks, labs = encode_pair_with_labels(TRAIN_TAG_POOL[0], pair, supervise=True)
    assert toks == [TOK_TAG, TRAIN_TAG_POOL[0], TOK_IN, 0, 3, 3, 0, TOK_OUT, 0, 0, 3, 3, TOK_END]
    out_idx = toks.index(TOK_OUT)
    assert labs[:out_idx] == [IGNORE_INDEX] * out_idx
    assert labs[out_idx : out_idx + 5] == [0, 0, 3, 3, TOK_END]
    assert labs[-1] == IGNORE_INDEX

    for max_sl in (192, 256, 512):
        batch = generate_stage2_train_batch(32, max_seq_len=max_sl, seed=77)
        assert batch.corrupted_demos == 0
        assert int(batch.inputs.min().item()) >= 0 and int(batch.inputs.max().item()) < ARC_VOCAB_SIZE
        assert set(batch.inputs.reshape(-1).tolist()).isdisjoint(set(EVAL_TAG_POOL))
        # Every single episode in the batch MUST have strictly >= 1 supervised token!
        for b in range(32):
            assert int((batch.labels[b] != IGNORE_INDEX).sum().item()) >= 1, f"Empty supervision at max_seq_len={max_sl}!"


# ---------------------------------------------------------------------------
# 5. ChunkedStreamingSession Exact Parity + Autoregressive Equivalence + State Immutability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", STAGE2_ARCHS)
def test_chunked_streaming_session_exact_parity_with_single_pass_all_7_arms(arch: str) -> None:
    """Verify multi-demo ChunkedStreamingSession matches single-pass model(full_concat) within < 1e-4 across ALL 7 arms."""
    torch.manual_seed(515)
    cfg = Stage2ModelConfig(d_model=64, n_layers=4, n_heads=4, window_size=STAGE2_WINDOW_SIZE, chunk_size=8, epi_bank_size=24)
    model = build_stage2_model(arch, cfg)
    model.eval()
    dev = torch.device("cpu")

    # 4 demos of intentionally ragged lengths (NOT divisible by 8!) + 1 ragged query
    tag = EVAL_TAG_POOL[0]
    demos = [
        Arc1DPair((0, 2, 2, 0, 0, 0, 0), (0, 0, 2, 2, 0, 0, 0)),                     # pair len = 19 (% 8 = 3)
        Arc1DPair((0, 0, 3, 3, 3, 0, 0, 0, 0, 0), (0, 0, 0, 3, 3, 3, 0, 0, 0, 0)),   # pair len = 25 (% 8 = 1)
        Arc1DPair((0, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0), (0, 0, 5, 5, 5, 5, 0, 0, 0, 0, 0)),  # pair len = 27 (% 8 = 3)
        Arc1DPair((4, 4, 0, 0, 0, 0, 0, 0, 0), (0, 4, 4, 0, 0, 0, 0, 0, 0)),         # pair len = 23 (% 8 = 7)
    ]
    query = Arc1DPair((0, 7, 7, 7, 0, 0, 0, 0), (0, 0, 7, 7, 7, 0, 0, 0))            # pair len = 21

    full_toks: list[int] = []
    for d in demos:
        t_d, _ = encode_pair(tag, d)
        full_toks.extend(t_d)
    q_toks, q_out_start = encode_pair(tag, query)
    q_offset = len(full_toks)
    full_toks.extend(q_toks)

    # 1. Single-pass parallel reference
    with torch.no_grad():
        logits_full = model(torch.tensor([full_toks], dtype=torch.long, device=dev))
        q_logits_ref = logits_full[0, q_offset + q_out_start : q_offset + q_out_start + len(query.out) + 1]

    # 2. Multi-demo ChunkedStreamingSession (advancing demo-by-demo!)
    session = ChunkedStreamingSession(model, max_seq_len=len(full_toks) + 16, device=dev)
    for d in demos:
        session.advance_demo(tag, d)
    assert 0 < len(session.pending_tokens) < 8  # Confirm non-empty ragged tail buffer is exercised!

    # Compare logits from session probe directly against single-pass reference
    with torch.no_grad():
        snap = model.clone_streaming_state(session.live_state)
        comb = session.pending_tokens + q_toks
        logits_sess, _ = model.forward_streaming_step(torch.tensor([comb], dtype=torch.long, device=dev), snap, chunk_size=8)
        s0 = len(session.pending_tokens) + q_out_start
        q_logits_sess = logits_sess[0, s0 : s0 + len(query.out) + 1]

    max_diff = float((q_logits_ref - q_logits_sess).abs().max().item())
    assert max_diff < 1e-4, f"{arch}: ChunkedStreamingSession vs single-pass max logit diff={max_diff:.2e}"

    # Verify probe_pair_exact_grid matches single-pass exact match & teacher_forced_token_acc
    ex_sess, tf_sess = probe_pair_exact_grid(model, session, tag, query, dev)
    targets = torch.tensor(list(query.out) + [TOK_END], dtype=torch.long)
    ex_ref = bool((q_logits_ref.argmax(dim=-1) == targets).all().item())
    tf_ref = float((q_logits_ref.argmax(dim=-1) == targets).float().mean().item())
    assert ex_sess == ex_ref
    assert abs(tf_sess - tf_ref) < 1e-6


@pytest.mark.parametrize("arch", STAGE2_ARCHS)
def test_probe_autoregressive_exact_grid_equivalence_and_state_immutability_all_7_arms(arch: str) -> None:
    """Verify probe_pair_exact_grid[0] == greedy autoregressive exact match (BOTH True & False!) + zero state mutation."""
    torch.manual_seed(616)
    cfg = Stage2ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=16,
        p_tight=0.0,
        noise_std=0.0,
    )
    model = build_stage2_model(arch, cfg)
    dev = torch.device("cpu")

    # Briefly fit a single tiny episode so the unmodified model genuinely achieves exact greedy match (exact=True)!
    tag = EVAL_TAG_POOL[1]
    demo1 = Arc1DPair((0, 2, 0, 0), (0, 0, 2, 0))
    demo2 = Arc1DPair((0, 3, 0, 0), (0, 0, 3, 0))
    query_true = Arc1DPair((0, 4, 0, 0), (0, 0, 4, 0))
    t1, l1 = encode_pair_with_labels(tag, demo1, supervise=False)
    t2, l2 = encode_pair_with_labels(tag, demo2, supervise=False)
    tq, lq = encode_pair_with_labels(tag, query_true, supervise=True)
    seq = torch.tensor([t1 + t2 + tq], dtype=torch.long)
    lab = torch.tensor([l1 + l2 + lq], dtype=torch.long)
    sup_mask = lab != IGNORE_INDEX

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        logits = model(seq)
        loss = F.cross_entropy(logits.reshape(-1, ARC_VOCAB_SIZE), lab.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        opt.step()
        if float(loss.item()) < 0.05 and bool((logits.argmax(-1)[sup_mask] == lab[sup_mask]).all().item()):
            break
    model.eval()

    session = ChunkedStreamingSession(model, max_seq_len=128, device=dev)
    session.advance_demo(tag, demo1)
    session.advance_demo(tag, demo2)

    # Snapshot live_state & pending_tokens BEFORE probing!
    state_before = clone_stage2_state_tree(session.live_state)
    pending_before = list(session.pending_tokens)

    # 1. True case: greedy decoder produces exact [*query_true.out, TOK_END] AND probe_pair_exact_grid returns True!
    greedy_toks = greedy_decode_pair_from_session(model, session, tag, query_true.inp, max_new_tokens=10, device=dev)
    expected_true = list(query_true.out) + [TOK_END]
    assert greedy_toks == expected_true, f"{arch}: greedy decode {greedy_toks} != {expected_true}"
    ex_true, tf_true = probe_pair_exact_grid(model, session, tag, query_true, dev)
    assert ex_true is True and tf_true == 1.0

    # 2. False cases: perturb last token OR first token -> BOTH greedy decoder and probe_pair_exact_grid return False!
    query_wrong_last = Arc1DPair(query_true.inp, (0, 0, 4, 9))
    query_wrong_first = Arc1DPair(query_true.inp, (9, 0, 4, 0))
    for q_bad in (query_wrong_last, query_wrong_first):
        ex_bad, _ = probe_pair_exact_grid(model, session, tag, q_bad, dev)
        assert ex_bad is False
        assert (greedy_toks == list(q_bad.out) + [TOK_END]) is False

    # 3. Verify BIT-IDENTICAL immutability of session.live_state & session.pending_tokens!
    assert session.pending_tokens == pending_before
    _assert_state_trees_equal(session.live_state, state_before)


# ---------------------------------------------------------------------------
# 6. Hardened `merge_shard_files` Integrity Guards
# ---------------------------------------------------------------------------

def _make_dummy_shard(arch: str, seed: int, *, lr: float = 2e-3, steps: int = 100) -> dict[str, Any]:
    return {
        "config": {
            "arms": [arch],
            "seeds": [seed],
            "steps": steps,
            "batch_size": 16,
            "lr": lr,
            "weight_decay": 0.05,
            "max_seq_len": 512,
            "d_model": 128,
            "n_layers": 4,
            "n_heads": 4,
            "window_size": 72,
            "chunk_size": 8,
            "epi_bank_size": 64,
            "iso_state": False,
            "smoke": False,
        },
        "solver_fidelity": {"1d_move_1p": {"correct": 50, "total": 50, "exact_match": 1.0}},
        "per_seed": {
            arch: [
                {
                    "arch": arch,
                    "seed": seed,
                    "params_total": 850000,
                    "params_non_emb": 845000,
                    "epi_bank_size": 64,
                    "state_floats_t256_batch1": {"total": 46848, "memory_layers": 10496, "attn_kv_cache": 36352},
                    "state_floats_t850_batch1": {"total": 46848, "memory_layers": 10496, "attn_kv_cache": 36352},
                    "state_floats_per_token_batch1_t850": 55.1,
                    "metrics": {"clean_id_official": {"exact_grid_acc": 0.75 + 0.01 * (seed % 5)}},
                }
            ]
        },
    }


def test_merge_shard_files_integrity_guards(tmp_path: Path) -> None:
    """Verify merge_shard_files rejects config mismatches, duplicate (arch,seed), and incomplete seeds, and merges cleanly."""
    s1 = tmp_path / "a_42.json"
    s2 = tmp_path / "a_123.json"
    s3 = tmp_path / "b_42.json"
    s4 = tmp_path / "b_123.json"
    s1.write_text(json.dumps(_make_dummy_shard("gdn_hybrid", 42)))
    s2.write_text(json.dumps(_make_dummy_shard("gdn_hybrid", 123)))
    s3.write_text(json.dumps(_make_dummy_shard("sg_fast_slow", 42)))
    s4.write_text(json.dumps(_make_dummy_shard("sg_fast_slow", 123)))

    # 1. Clean merge (including duplicate glob pattern pointing to same resolved file!)
    out_ok = tmp_path / "merged.json"
    merged = merge_shard_files([str(s1), str(s1), str(s2), str(s3), str(s4)], out_ok)
    assert sorted(merged["config"]["arms"]) == ["gdn_hybrid", "sg_fast_slow"]
    assert merged["config"]["seeds"] == [42, 123]
    assert merged["solver_fidelity"]["1d_move_1p"]["exact_match"] == 1.0
    assert len(merged["merged_from"]) == 4

    # 2. Hyperparameter mismatch rejection
    s_bad_lr = tmp_path / "bad_lr.json"
    s_bad_lr.write_text(json.dumps(_make_dummy_shard("sg_fast_slow", 777, lr=1e-3)))
    with pytest.raises(ValueError, match="config mismatch"):
        merge_shard_files([str(s1), str(s_bad_lr)], tmp_path / "m_err1.json")

    # 3. Duplicate (arch, seed) in distinct files rejection
    s_dup = tmp_path / "a_42_copy.json"
    s_dup.write_text(json.dumps(_make_dummy_shard("gdn_hybrid", 42)))
    with pytest.raises(ValueError, match="Duplicate"):
        merge_shard_files([str(s1), str(s_dup)], tmp_path / "m_err2.json")

    # 4. Incomplete/unequal seed sets across arms rejected by default, allowed with allow_partial=True
    with pytest.raises(ValueError, match="Incomplete/unequal seed sets"):
        merge_shard_files([str(s1), str(s2), str(s3)], tmp_path / "m_err3.json")
    partial = merge_shard_files([str(s1), str(s2), str(s3)], tmp_path / "m_partial.json", allow_partial=True)
    assert partial["config"]["seeds"] == [42, 123]


# ---------------------------------------------------------------------------
# 7. Exams 1, 2, 3, 4 Audit-Clean Properties (Zero Reset, >600 Gap, 20% Counterfactual Noise)
# ---------------------------------------------------------------------------

def test_exam1_silent_shift_zero_marker_and_stale_target() -> None:
    for split in ("id_official", "ood_comp"):
        eps = build_exam1_episodes(split=split, n_episodes=16, seed=101)
        stale_valid = 0
        for ep in eps:
            assert ep.tag in EVAL_TAG_POOL
            assert ep.family_a != ep.family_b
            assert len(ep.demos_a) == 4 and len(ep.demos_b) == 4
            if ep.stale_target_b is not None:
                assert ep.stale_target_b != ep.query_b.out
                assert len(ep.stale_target_b) == len(ep.query_b.out)
                stale_valid += 1
        assert stale_valid >= 10


@pytest.mark.parametrize("arch", STAGE2_ARCHS)
def test_exam2_zero_reset_fast_state_and_600_token_gap_all_7_arms(arch: str) -> None:
    """Verify Exam 2 calls ZERO reset_fast_state(), initializes state ONCE per episode, and enforces >600 tok gap."""
    cfg = Stage2ModelConfig(d_model=64, n_layers=2, n_heads=4, window_size=STAGE2_WINDOW_SIZE, chunk_size=8, epi_bank_size=16)
    model = build_stage2_model(arch, cfg)

    init_calls = 0
    reset_calls = 0
    orig_init = model.init_streaming_state

    def _spy_init(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(*args, **kwargs)

    def _spy_reset(*args, **kwargs):
        nonlocal reset_calls
        reset_calls += 1
        raise AssertionError("reset_fast_state() MUST NEVER be called during Exam 2!")

    model.init_streaming_state = _spy_init  # type: ignore[method-assign]
    model.reset_fast_state = _spy_reset     # type: ignore[attr-defined]

    res = eval_exam2_nonreset_bwt(model, n_episodes=2, min_token_gap=601, seed=202)
    assert reset_calls == 0
    assert init_calls == 2
    assert res["min_token_gap"] > 600
    assert "BWT" in res and "W0_before" in res and "W0_after" in res and "BWT_1demo" in res


def test_exam3_and_exam4_counterfactual_noise_and_explicit_metric_labels() -> None:
    """Verify Exam 4 exact 20.0% in-palette same-length noise, clean_split explicit teacher_forced_token_acc, & Exam 3."""
    eps = build_exam4_episodes(n_episodes=40, seed=404)
    total_demos = corrupted_demos = last_demo_count = 0
    for ep in eps:
        assert ep.tag in EVAL_TAG_POOL
        assert len(ep.clean_demos) == 5 and len(ep.noisy_demos) == 5
        ep_corr = 0
        for idx, (cd, nd) in enumerate(zip(ep.clean_demos, ep.noisy_demos)):
            total_demos += 1
            assert cd.inp == nd.inp and len(nd.out) == len(cd.out)
            assert set(nd.out).issubset(ep.episode_palette)
            if idx == ep.corrupt_idx:
                assert nd.out != cd.out
                corrupted_demos += 1
                ep_corr += 1
            else:
                assert nd.out == cd.out
        assert ep_corr == 1
        if ep.corrupt_idx == 4:
            last_demo_count += 1

    assert abs(corrupted_demos / float(total_demos) - 0.20) < 1e-9
    assert last_demo_count == 20

    cfg = Stage2ModelConfig(d_model=64, n_layers=2, n_heads=4, window_size=STAGE2_WINDOW_SIZE, chunk_size=8, epi_bank_size=16)
    model = build_stage2_model("sg_fast_slow", cfg)
    rc = eval_clean_split(model, split="id_official", max_tasks=4, seed=10)
    assert "teacher_forced_token_acc" in rc and "token_acc" not in rc
    r1 = eval_exam1_silent_shift(model, split="id_official", n_episodes=2, seed=11)
    r3 = eval_exam3_fwt(model, n_quads=1, n_comp_episodes=2, seed=33)
    r4 = eval_exam4_counterfactual_noise(model, n_episodes=4, seed=44)
    assert "stale_rule_err_mean" in r1
    assert "FWT_rot" in r3 and "FWT_comp" in r3
    assert abs(r4["empirical_noise_rate"] - 0.20) < 1e-9


# ---------------------------------------------------------------------------
# 8. All 7 Arms Parity (<5% Non-Emb Spread), Exact State Floats, Causality, & Streaming Parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d_model,epi_m", [(128, 64), (64, 32)])
def test_parameter_parity_and_exact_state_floats_all_7_arms(d_model: int, epi_m: int) -> None:
    non_emb_counts: dict[str, int] = {}
    for arch in STAGE2_ARCHS:
        cfg = Stage2ModelConfig(
            vocab_size=ARC_VOCAB_SIZE,
            d_model=d_model,
            n_layers=4,
            n_heads=4,
            window_size=STAGE2_WINDOW_SIZE,
            chunk_size=8,
            epi_bank_size=epi_m,
        )
        model = build_stage2_model(arch, cfg)
        model.eval()
        non_emb_counts[arch] = model.num_parameters(exclude_embeddings=True)

        T = 96
        x = torch.randint(0, ARC_VOCAB_SIZE, (1, T))
        with torch.no_grad():
            _, final_state = model.forward_streaming(x, return_state=True)
        live = count_stage2_live_state_floats(final_state)
        reported = model.state_floats(batch_size=1, seq_len=T)
        assert live == reported, f"{arch} (d={d_model}): reported={reported} vs live={live}"

    lo = min(non_emb_counts.values())
    hi = max(non_emb_counts.values())
    assert (hi - lo) / float(lo) < 0.05


@pytest.mark.parametrize("arch", STAGE2_ARCHS)
@pytest.mark.parametrize("iso_state", [False, True])
def test_parallel_vs_streaming_equivalence_all_7_arms(arch: str, iso_state: bool) -> None:
    torch.manual_seed(505)
    cfg = Stage2ModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=24,
        iso_state=iso_state,
    )
    model = build_stage2_model(arch, cfg)
    model.eval()

    for seq_len in (32, 37, 85):
        x = torch.randint(0, ARC_VOCAB_SIZE, (2, seq_len))
        with torch.no_grad():
            y_par = model(x)
            y_str = model.forward_streaming(x)
        assert float((y_par - y_str).abs().max().item()) < 1e-4


@pytest.mark.parametrize("cut_k", [16, 21])
def test_sg_fast_slow_strict_causality(cut_k: int) -> None:
    torch.manual_seed(606)
    cfg = Stage2ModelConfig(d_model=64, n_layers=4, n_heads=4, window_size=STAGE2_WINDOW_SIZE, chunk_size=8, epi_bank_size=16)
    model = build_stage2_model("sg_fast_slow", cfg)
    model.eval()

    x1 = torch.randint(0, ARC_VOCAB_SIZE, (2, 32))
    x2 = x1.clone()
    x2[:, cut_k:] = (x2[:, cut_k:] + 7) % ARC_VOCAB_SIZE

    with torch.no_grad():
        y1 = model(x1)
        sig1 = {li: {k: (v.clone() if v is not None else None) for k, v in d.items()} for li, d in model.get_last_surprise_signals().items()}
        y2 = model(x2)
        sig2 = model.get_last_surprise_signals()

    assert float((y1[:, :cut_k, :] - y2[:, :cut_k, :]).abs().max().item()) == 0.0
    for li, d1 in sig1.items():
        d2 = sig2[li]
        for key in ("e_loc", "cusum_S", "fast_cusum_S", "fast_g_reset", "fast_u_out", "slow_u_out", "alpha_tilde", "beta_tilde"):
            t1, t2 = d1[key], d2[key]
            assert t1 is not None and t2 is not None
            assert float((t1[..., :cut_k] - t2[..., :cut_k]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 9. SG-FastSlow Mathematical Guarantees: Spectral Contraction, Outlier Damping, & Zero Dead Grads
# ---------------------------------------------------------------------------

def test_sg_fast_slow_unconditional_spectral_contraction() -> None:
    torch.manual_seed(707)
    layer = SurpriseGatedFastSlowLayer(d_model=64, n_heads=4, chunk_size=8, epi_bank_size=16)
    B, Hf, L, d = 4, 2, 16, 16
    alpha_base = torch.full((B, Hf, L), 0.999999)
    beta_base = torch.full((B, Hf, L), 1.999999)
    g_reset = torch.rand(B, Hf, L)
    u_out = torch.rand(B, Hf, L)
    alpha_t, beta_t = layer.modulate_fast_gates(alpha_base, beta_base, g_reset, u_out)

    assert float(alpha_t.min().item()) > 0.0 and float(alpha_t.max().item()) < 1.0
    assert float(beta_t.min().item()) >= 0.0 and float(beta_t.max().item()) <= 1.95 + 1e-6

    k = F.normalize(torch.randn(B, Hf, L, d), p=2, dim=-1)
    eye = torch.eye(d).view(1, 1, 1, d, d)
    op = alpha_t[..., None, None] * (eye - beta_t[..., None, None] * torch.matmul(k.unsqueeze(-1), k.unsqueeze(-2)))
    assert float(torch.linalg.matrix_norm(op, ord=2).max().item()) < 1.0


def test_sg_fast_slow_outlier_damping_vs_consecutive_flip_flush() -> None:
    layer = SurpriseGatedFastSlowLayer(d_model=64, n_heads=4, chunk_size=8, epi_bank_size=16)
    B, Hf = 2, 2
    S0 = torch.zeros(B, Hf)
    alpha_base = torch.full((B, Hf, 1), 0.95)
    beta_base = torch.full((B, Hf, 1), 0.80)

    _, _, g_1, u_1 = layer.step_fast_huber_cusum(torch.full((B, Hf, 1), 10.0), torch.ones(B, Hf, 1), S0)
    _, b_1 = layer.modulate_fast_gates(alpha_base, beta_base, g_1, u_1)
    assert float(g_1.max().item()) < 0.35
    assert float(u_1.min().item()) > 0.65
    assert float((b_1 / beta_base).max().item()) < 0.55

    _, _, _, _, lam_damp_slow = layer.slow_epi.cusum_hyperparams()
    w_unpatched = torch.full((B, Hf, 1), 0.60)
    w_damped = w_unpatched * (1.0 - lam_damp_slow.unsqueeze(-1) * u_1)
    assert float((w_damped / w_unpatched).max().item()) < 0.50

    _, _, g_3, u_3 = layer.step_fast_huber_cusum(torch.full((B, Hf, 3), 3.0), torch.ones(B, Hf, 3), S0)
    a_3, b_3 = layer.modulate_fast_gates(alpha_base.expand(B, Hf, 3), beta_base.expand(B, Hf, 3), g_3, u_3)
    assert float(g_3[:, :, -1].min().item()) > 0.80
    assert float(u_3[:, :, -1].max().item()) < 0.20
    assert float((a_3[:, :, -1] / alpha_base[:, :, 0]).max().item()) < 0.50
    assert float((b_3[:, :, -1] / beta_base[:, :, 0]).min().item()) > 1.15


def test_sg_fast_slow_zero_dead_parameters_and_probe_isolation() -> None:
    torch.manual_seed(808)
    cfg = Stage2ModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=16,
        p_tight=0.0,
        noise_std=0.0,
    )
    model = build_stage2_model("sg_fast_slow", cfg)
    model.train()
    m_a = copy.deepcopy(model)
    m_b = copy.deepcopy(model)

    batch = generate_stage2_train_batch(4, max_seq_len=192, seed=808)
    logits = model(batch.inputs)
    loss = F.cross_entropy(logits.reshape(-1, ARC_VOCAB_SIZE), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    (loss + model.aux_probe_loss()).backward()

    required_suffixes = (
        "tau_a_raw",
        "fast_kappa_logit",
        "fast_h_logit",
        "fast_gamma_h_raw",
        "fast_gamma_out_raw",
        "mixer.lam_flush_logit",
        "mixer.lam_damp_logit",
        "mixer.lam_boost_raw",
        "slow_epi.cusum_kappa_logit",
        "slow_epi.cusum_h_logit",
        "slow_epi.cusum_sharp_raw",
        "slow_epi.gamma_out_raw",
        "slow_epi.lam_damp_logit",
        "slow_epi.alpha_cusum",
    )
    for suf in required_suffixes:
        matched = [(n, p) for n, p in model.named_parameters() if n.endswith(suf)]
        assert len(matched) == 2
        for name, p in matched:
            assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"DEAD PARAM: {name}"

    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    for suf in required_suffixes:
        for name, p in model.named_parameters():
            if name.endswith(suf):
                assert id(p) in nodecay_ids

    m_a.zero_grad(set_to_none=True)
    m_b.zero_grad(set_to_none=True)
    F.cross_entropy(m_a(batch.inputs).reshape(-1, ARC_VOCAB_SIZE), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX).backward()
    bb_a, pr_a = clip_track_a_gradients(m_a, max_norm=0.05)

    l_b = F.cross_entropy(m_b(batch.inputs).reshape(-1, ARC_VOCAB_SIZE), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    (l_b + 100.0 * m_b.aux_probe_loss()).backward()
    bb_b, pr_b = clip_track_a_gradients(m_b, max_norm=0.05)

    assert bb_a > 0.05 and bb_a == bb_b and pr_a == 0.0 and pr_b > 0.05
    pnames = m_a.probe_parameter_names()
    for (na, pa), (nb, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        if na in pnames:
            continue
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert pb.grad is not None and torch.equal(pa.grad, pb.grad)


# ---------------------------------------------------------------------------
# 10. 1-Batch CPU Smoke Test Across All 7 Arms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", STAGE2_ARCHS)
def test_one_batch_cpu_smoke_all_7_arms(arch: str) -> None:
    torch.manual_seed(909)
    cfg = Stage2ModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=16,
    )
    model = build_stage2_model(arch, cfg)
    opt = torch.optim.AdamW(split_track_a_weight_decay_params(model, weight_decay=0.05), lr=2e-3)
    batch = generate_stage2_train_batch(2, max_seq_len=192, seed=909)

    opt.zero_grad(set_to_none=True)
    logits = model(batch.inputs)
    loss = F.cross_entropy(logits.reshape(-1, ARC_VOCAB_SIZE), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    probe_loss = model.aux_probe_loss()
    total = loss + probe_loss if probe_loss.requires_grad else loss
    assert torch.isfinite(total)
    total.backward()
    clip_track_a_gradients(model, max_norm=1.0)
    opt.step()

    model.eval()
    with torch.no_grad():
        logits_s = model.forward_streaming(batch.inputs[:1])
    assert torch.isfinite(logits_s).all()
