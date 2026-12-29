"""Comprehensive Integration Test Suite for Phase 8 Track A Flagships (`FLAGSHIP_ARCHS`).

Covers all 5 pre-registered Flagship arms:
  - `df_sdn_v2`
  - `df_sdn_v2_oab`
  - `bayes_delta_sr_v2`
  - `bayes_delta_sr_v2_atcd`
  - `sbrm_pebf_cste`

Verifies at both Stage A1 (`d=64, W=12`) and Stage A2 (`d=128, W=72`):
  1. `< 5%` non-embedding parameter parity vs `transformer_rope` & `gdn_hybrid`.
  2. Exact `state_floats == count_flagship_live_state_floats` + Iso-State `<= gdn_hybrid` + immutable state clone.
  3. Chunk vs streaming `< 1e-4` parity (including Stage A2 `ChunkedStreamingSession` & non-mutating probes).
  4. Strict causality (`0.0` prefix drift under future perturbation at chunk & mid-chunk boundaries).
  5. Strict zero auxiliary loss (`aux_probe_loss() == 0.0`, `requires_grad=False`, `probe_parameter_names() == set()`).
  6. Step-0 zero dead parameters (with Lock L1 exact gauge check on `sbrm_pebf_cste.write_proj.bias`) & clean `WD=0` split.
  7. 1-batch CPU training smoke on Stage A1 + Stage A2 + CLI `--smoke` / `--shard-out` / `--merge-shards` +
     cross-runner `run_a2_arc1d.py` shard-merge compatibility.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_a.benchmarks import (
    CONTINUAL_VOCAB_SIZE,
    IGNORE_INDEX,
    OVERWRITE_VOCAB_SIZE,
    generate_continual_train_batch,
    generate_nonprefix_overwrite_batch,
)
from ruleshift.phase8.track_a.flagships import (
    FLAGSHIP_ARCHS,
    FlagshipModelConfig,
    build_flagship_model,
    clip_track_a_gradients,
    clone_flagship_state_tree,
    count_flagship_live_state_floats,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.models import (
    TrackAModelConfig,
    build_track_a_model,
)
from ruleshift.phase8.track_a.stage2.arc1d_data import (
    generate_synthetic_task,
    load_official_1d_arc,
)
from ruleshift.phase8.track_a.stage2.continual_stream import (
    ARC_VOCAB_SIZE,
    EVAL_TAG_POOL,
    STAGE2_WINDOW_SIZE,
    ChunkedStreamingSession,
    encode_pair,
    eval_exam2_nonreset_bwt,
    generate_stage2_train_batch,
    probe_pair_exact_grid,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Parameter Parity (< 5% vs transformer_rope & gdn_hybrid) at Stage A1 & A2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "stage,d_model,window_size,epi_bank_size,vocab_size",
    [
        ("A1", 64, 12, 32, OVERWRITE_VOCAB_SIZE),
        ("A2", 128, STAGE2_WINDOW_SIZE, 64, ARC_VOCAB_SIZE),
    ],
)
@pytest.mark.parametrize("iso_state", [False, True])
def test_flagship_non_emb_parameter_parity_under_5pct(
    stage: str,
    d_model: int,
    window_size: int,
    epi_bank_size: int,
    vocab_size: int,
    iso_state: bool,
) -> None:
    ref_cfg = TrackAModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=window_size,
        chunk_size=8,
        epi_bank_size=epi_bank_size,
        iso_state=iso_state,
    )
    p_rope = build_track_a_model("transformer_rope", ref_cfg).num_parameters(exclude_embeddings=True)
    p_gdn = build_track_a_model("gdn_hybrid", ref_cfg).num_parameters(exclude_embeddings=True)

    counts: dict[str, int] = {"transformer_rope": p_rope, "gdn_hybrid": p_gdn}
    for arch in FLAGSHIP_ARCHS:
        cfg = FlagshipModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=4,
            n_heads=4,
            window_size=window_size,
            chunk_size=8,
            epi_bank_size=epi_bank_size,
            iso_state=iso_state,
            use_rb_cusum=(stage == "A2"),
        )
        model = build_flagship_model(arch, cfg)
        p_ne = model.num_parameters(exclude_embeddings=True)
        counts[arch] = p_ne

        rel_rope = abs(p_ne - p_rope) / float(p_rope)
        rel_gdn = abs(p_ne - p_gdn) / float(p_gdn)
        assert rel_rope < 0.05, f"{stage} {arch} (iso={iso_state}) vs transformer_rope: {rel_rope:.4f} >= 0.05 ({p_ne} vs {p_rope})"
        assert rel_gdn < 0.05, f"{stage} {arch} (iso={iso_state}) vs gdn_hybrid: {rel_gdn:.4f} >= 0.05 ({p_ne} vs {p_gdn})"

    lo = min(counts.values())
    hi = max(counts.values())
    assert (hi - lo) / float(lo) < 0.05, f"{stage} (iso={iso_state}) total spread {(hi - lo) / lo:.4f} >= 0.05: {counts}"


# ---------------------------------------------------------------------------
# 2. Exact Live State Floats, Iso-State <= gdn_hybrid, & Immutable State Clone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "stage,d_model,window_size,epi_bank_size,vocab_size,seq_len",
    [
        ("A1", 64, 12, 32, OVERWRITE_VOCAB_SIZE, 96),
        ("A2", 128, STAGE2_WINDOW_SIZE, 64, ARC_VOCAB_SIZE, 96),
    ],
)
@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
@pytest.mark.parametrize("iso_state", [False, True])
@pytest.mark.parametrize("use_rb_cusum", [False, True])
def test_flagship_exact_state_floats_and_iso_state_budget(
    stage: str,
    d_model: int,
    window_size: int,
    epi_bank_size: int,
    vocab_size: int,
    seq_len: int,
    arch: str,
    iso_state: bool,
    use_rb_cusum: bool,
) -> None:
    cfg = FlagshipModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=window_size,
        chunk_size=8,
        epi_bank_size=epi_bank_size,
        iso_state=iso_state,
        use_rb_cusum=use_rb_cusum,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    x = torch.randint(1, vocab_size, (1, seq_len))
    with torch.no_grad():
        _, final_state = model.forward_streaming(x, return_state=True)

    live = count_flagship_live_state_floats(final_state)
    reported = model.state_floats(batch_size=1, seq_len=seq_len)
    bd = model.state_floats_breakdown(batch_size=1, seq_len=seq_len)
    assert bd["total"] == reported == live, (
        f"{stage} {arch} (iso={iso_state}, rb={use_rb_cusum}): live={live} != reported={reported} (bd={bd})"
    )

    if iso_state:
        gdn = build_track_a_model("gdn_hybrid", cfg.to_track_a_config())
        gdn_bd = gdn.state_floats_breakdown(batch_size=1, seq_len=seq_len)
        assert bd["memory_layers"] <= gdn_bd["memory_layers"], (
            f"{stage} {arch} (rb={use_rb_cusum}) Iso-State memory_layers {bd['memory_layers']} > gdn {gdn_bd['memory_layers']}"
        )
        assert bd["total"] <= gdn_bd["total"], (
            f"{stage} {arch} (rb={use_rb_cusum}) Iso-State total {bd['total']} > gdn {gdn_bd['total']}"
        )


@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
def test_flagship_clone_streaming_state_is_immutable(arch: str) -> None:
    torch.manual_seed(17)
    cfg = FlagshipModelConfig(
        vocab_size=OVERWRITE_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=12,
        chunk_size=8,
        epi_bank_size=16,
        use_rb_cusum=True,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()
    x1 = torch.randint(1, OVERWRITE_VOCAB_SIZE, (2, 24))
    x2a = torch.randint(1, OVERWRITE_VOCAB_SIZE, (2, 16))
    x2b = torch.randint(1, OVERWRITE_VOCAB_SIZE, (2, 16))

    with torch.no_grad():
        st0 = model.init_streaming_state(2, max_seq_len=64)
        _, st1 = model.forward_streaming_step(x1, st0)
        st1_snap = model.clone_streaming_state(st1)
        st1_snap2 = clone_flagship_state_tree(st1)

        out_a1, _ = model.forward_streaming_step(x2a, st1)
        # Advancing original branch via `st1` must NEVER corrupt `st1_snap` or `st1_snap2`
        out_b, _ = model.forward_streaming_step(x2b, st1_snap)
        out_a2, _ = model.forward_streaming_step(x2a, st1_snap2)
        assert torch.allclose(out_a1, out_a2, atol=1e-6), f"{arch}: clone_streaming_state mutated original!"
        assert not torch.allclose(out_a1, out_b, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Chunk vs Streaming < 1e-4 Parity & Stage A2 ChunkedStreamingSession
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
@pytest.mark.parametrize("iso_state", [False, True])
@pytest.mark.parametrize("use_rb_cusum", [False, True])
def test_flagship_chunk_vs_streaming_parity_under_1e4(
    arch: str,
    iso_state: bool,
    use_rb_cusum: bool,
) -> None:
    torch.manual_seed(2026)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=24,
        iso_state=iso_state,
        use_rb_cusum=use_rb_cusum,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    for seq_len in (32, 37, 64):
        x = torch.randint(0, ARC_VOCAB_SIZE, (2, seq_len))
        with torch.no_grad():
            y_par = model(x)
            y_str = model.forward_streaming(x)
        max_err = float((y_par - y_str).abs().max().item())
        assert max_err < 1e-4, f"{arch} (iso={iso_state}, rb={use_rb_cusum}, T={seq_len}): diff={max_err:.3e}"


@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
def test_flagship_stage2_chunked_streaming_session_parity_and_exam2_zero_reset(arch: str) -> None:
    """Verify Stage A2 ChunkedStreamingSession exact < 1e-4 parity, probe immutability, & Exam 2 zero-reset."""
    torch.manual_seed(303)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=24,
        iso_state=True,
        use_rb_cusum=True,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    rng = np.random.default_rng(303)
    task = generate_synthetic_task("1d_move_1p", n_demos=3, rng=rng)
    tag = int(EVAL_TAG_POOL[0])

    # Build multi-demo ChunkedStreamingSession and verify exact parity vs single-pass full concat
    sess = ChunkedStreamingSession(model, max_seq_len=512, device=torch.device("cpu"))
    full_toks: list[int] = []
    for d_pair in task.demos:
        dt, _ = encode_pair(tag, d_pair)
        full_toks.extend(dt)
        sess.advance_demo(tag, d_pair)

    pending_before = list(sess.pending_tokens)
    q_toks, q_out_start = encode_pair(tag, task.test)
    full_inp = torch.tensor([full_toks + q_toks], dtype=torch.long)

    with torch.no_grad():
        full_logits = model(full_inp)
        snap = model.clone_streaming_state(sess.live_state)
        comb = sess.pending_tokens + q_toks
        step_logits, _ = model.forward_streaming_step(
            torch.tensor([comb], dtype=torch.long), snap, chunk_size=sess.chunk_size
        )
        exact1, tf1 = probe_pair_exact_grid(model, sess, tag, task.test, torch.device("cpu"))
        exact2, tf2 = probe_pair_exact_grid(model, sess, tag, task.test, torch.device("cpu"))

    assert sess.pending_tokens == pending_before
    assert exact1 == exact2 and tf1 == tf2

    tail_len = len(q_toks)
    max_err = float((full_logits[0, -tail_len:] - step_logits[0, -tail_len:]).abs().max().item())
    assert max_err < 1e-4, f"{arch}: ChunkedStreamingSession vs full forward diff={max_err:.3e}"

    # Verify Exam 2 runs end-to-end with zero reset_fast_state() and > 600 token gap
    init_calls = 0
    orig_init = model.init_streaming_state

    def _spy_init(*args: Any, **kwargs: Any) -> Any:
        nonlocal init_calls
        init_calls += 1
        return orig_init(*args, **kwargs)

    def _forbid_reset(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("reset_fast_state() MUST NEVER be called during Exam 2!")

    model.init_streaming_state = _spy_init  # type: ignore[method-assign]
    model.reset_fast_state = _forbid_reset  # type: ignore[attr-defined]
    res = eval_exam2_nonreset_bwt(model, n_episodes=1, min_token_gap=601, seed=304)
    assert init_calls == 1
    assert res["min_token_gap"] > 600


# ---------------------------------------------------------------------------
# 4. Strict Causality & Strict Zero Auxiliary Loss
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
@pytest.mark.parametrize("cut_k", [16, 21])
def test_flagship_strict_causality(arch: str, cut_k: int) -> None:
    torch.manual_seed(404)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=12,
        chunk_size=8,
        epi_bank_size=16,
        use_rb_cusum=True,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    x1 = torch.randint(0, ARC_VOCAB_SIZE, (2, 32))
    x2 = x1.clone()
    x2[:, cut_k:] = (x2[:, cut_k:] + 7) % ARC_VOCAB_SIZE

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    prefix_diff = float((y1[:, :cut_k, :] - y2[:, :cut_k, :]).abs().max().item())
    assert prefix_diff == 0.0, f"{arch} causality leak at cut_k={cut_k}: {prefix_diff:.3e}"


@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
def test_flagship_zero_aux_probe_loss_and_capacity_scale(arch: str) -> None:
    cfg = FlagshipModelConfig(vocab_size=OVERWRITE_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4)
    model = build_flagship_model(arch, cfg)
    model.set_capacity_scale(0.5)
    assert model.probe_parameter_names() == set()

    aux_before = model.aux_probe_loss()
    assert aux_before.shape == ()
    assert float(aux_before.item()) == 0.0
    assert aux_before.requires_grad is False

    x = torch.randint(1, OVERWRITE_VOCAB_SIZE, (2, 24))
    _ = model(x)
    aux_after = model.aux_probe_loss()
    assert aux_after.shape == ()
    assert float(aux_after.item()) == 0.0
    assert aux_after.requires_grad is False

    for blk in model.blocks:
        if hasattr(blk.mixer, "aux_probe_loss"):
            a = blk.mixer.aux_probe_loss()
            assert float(a.item()) == 0.0 and a.requires_grad is False


# ---------------------------------------------------------------------------
# 5. Step-0 Zero Dead Params & Clean Weight-Decay Split (Stage A1 & Stage A2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
@pytest.mark.parametrize("stage", ["A1", "A2"])
def test_flagship_step0_zero_dead_params_and_clean_wd_split(arch: str, stage: str) -> None:
    torch.manual_seed(505)
    if stage == "A1":
        vocab = OVERWRITE_VOCAB_SIZE
        window = 12
        use_rb = False
        batch = generate_nonprefix_overwrite_batch(2, seq_len=128, num_kv_pairs=10, seed=505)
    else:
        vocab = ARC_VOCAB_SIZE
        window = STAGE2_WINDOW_SIZE
        use_rb = True
        corpus = load_official_1d_arc()
        batch = generate_stage2_train_batch(2, corpus=corpus, max_seq_len=192, seed=505)

    cfg = FlagshipModelConfig(
        vocab_size=vocab,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=window,
        chunk_size=8,
        epi_bank_size=16,
        iso_state=(stage == "A2"),
        use_rb_cusum=use_rb,
    )
    model = build_flagship_model(arch, cfg)
    model.train()

    # Verify split_track_a_weight_decay_params partitions ALL trainable params cleanly with WD=0 on 1D/scalar/CUSUM/gate
    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    decay_ids = {id(p) for p in groups[0]["params"]}
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    assert decay_ids.isdisjoint(nodecay_ids)
    all_req_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert (decay_ids | nodecay_ids) == all_req_ids

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_1d_or_scalar = sum(s > 1 for s in p.shape) < 2
        is_special = any(tok in name for tok in ("tok_emb", "lm_head", "norm", "bias"))
        if is_1d_or_scalar or is_special:
            assert id(p) in nodecay_ids, f"{arch} ({stage}): expected WD=0 for {name} (shape={tuple(p.shape)})"

    # Step-0 forward + backward: zero NaN/Inf and zero dead trainable parameters
    logits = model(batch.inputs)
    loss = F.cross_entropy(logits.reshape(-1, vocab), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"DEAD (None) grad at Step 0 in {arch} ({stage}): {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad at Step 0 in {arch} ({stage}): {name}"
        grad_sum = float(p.grad.abs().sum().item())
        if arch == "sbrm_pebf_cste" and name.endswith("write_proj.bias"):
            # Lock L1 exact shift invariance: dL/d(write_proj.bias) === 0 by gauge symmetry!
            assert float(p.grad.abs().max().item()) < 1e-4, f"Lock L1 shift invariance violated: {name} max={p.grad.abs().max().item()}"
        else:
            assert grad_sum > 0.0, f"DEAD (0.0) grad at Step 0 in {arch} ({stage}): {name}"


# ---------------------------------------------------------------------------
# 6. 1-Batch CPU Training Smoke on Stage A1 + Stage A2 (All 5 Flagships)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
def test_flagship_one_batch_cpu_smoke_a1_and_a2(arch: str) -> None:
    torch.manual_seed(606)

    # Stage A1 (a1_overwrite + a1_continual)
    for task, vocab in (("a1_overwrite", OVERWRITE_VOCAB_SIZE), ("a1_continual", CONTINUAL_VOCAB_SIZE)):
        cfg_a1 = FlagshipModelConfig(
            vocab_size=vocab,
            d_model=64,
            n_layers=4,
            n_heads=4,
            window_size=12,
            chunk_size=8,
            epi_bank_size=16,
            use_rb_cusum=False,
        )
        m1 = build_flagship_model(arch, cfg_a1)
        opt1 = torch.optim.AdamW(split_track_a_weight_decay_params(m1, weight_decay=0.05), lr=2e-3, betas=(0.9, 0.95))
        if task == "a1_overwrite":
            b1 = generate_nonprefix_overwrite_batch(2, seq_len=128, num_kv_pairs=10, seed=606)
        else:
            b1 = generate_continual_train_batch(2, num_transitions=24, seed=606)
        opt1.zero_grad(set_to_none=True)
        logits1 = m1(b1.inputs)
        loss1 = F.cross_entropy(logits1.reshape(-1, vocab), b1.labels.reshape(-1), ignore_index=IGNORE_INDEX)
        assert torch.isfinite(loss1)
        loss1.backward()
        bb_norm, pr_norm = clip_track_a_gradients(m1, max_norm=1.0)
        assert bb_norm > 0.0 and pr_norm == 0.0
        opt1.step()

    # Stage A2 (1D-ARC with use_rb_cusum=True)
    corpus = load_official_1d_arc()
    cfg_a2 = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=16,
        iso_state=True,
        use_rb_cusum=True,
    )
    m2 = build_flagship_model(arch, cfg_a2)
    opt2 = torch.optim.AdamW(split_track_a_weight_decay_params(m2, weight_decay=0.05), lr=2e-3, betas=(0.9, 0.95))
    b2 = generate_stage2_train_batch(2, corpus=corpus, max_seq_len=192, seed=606)
    opt2.zero_grad(set_to_none=True)
    logits2 = m2(b2.inputs)
    loss2 = F.cross_entropy(logits2.reshape(-1, ARC_VOCAB_SIZE), b2.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss2)
    loss2.backward()
    bb_norm2, pr_norm2 = clip_track_a_gradients(m2, max_norm=1.0)
    assert bb_norm2 > 0.0 and pr_norm2 == 0.0
    opt2.step()


@pytest.mark.parametrize("arch", FLAGSHIP_ARCHS)
def test_flagship_bf16_autocast_finite_forward_and_backward(arch: str) -> None:
    """Verify all 5 Flagships run BF16 autocast forward + backward cleanly with finite loss & grads."""
    torch.manual_seed(617)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=STAGE2_WINDOW_SIZE,
        chunk_size=8,
        epi_bank_size=16,
        iso_state=True,
        use_rb_cusum=True,
    )
    model = build_flagship_model(arch, cfg)
    model.train()
    x = torch.randint(0, ARC_VOCAB_SIZE, (2, 32))
    y = torch.randint(0, ARC_VOCAB_SIZE, (2, 32))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, ARC_VOCAB_SIZE), y.reshape(-1))
    assert torch.isfinite(loss), f"{arch}: non-finite BF16 loss {loss}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arch}: non-finite BF16 grad on {name}"


# ---------------------------------------------------------------------------
# 7. CLI `--smoke`, `--shard-out`, `--merge-shards`, & Bit-Identical Runner Parity
# ---------------------------------------------------------------------------

def test_cli_smoke_and_shard_merge_run_flagships_a1(tmp_path: Path) -> None:
    mod_a1 = _load_script_module("scripts/phase8/track_a/run_flagships_a1.py", "run_flagships_a1_test")
    mod_a1_ref = _load_script_module("scripts/phase8/track_a/run_a1_probe.py", "run_a1_probe_ref_test")

    shard1 = tmp_path / "a1_df_s42.json"
    shard2 = tmp_path / "a1_bd_s42.json"
    shard_cont = tmp_path / "a1_cont_sbrm_s42.json"
    merged_out = tmp_path / "a1_merged.json"

    res1 = mod_a1.main(
        [
            "--task",
            "a1_overwrite",
            "--models",
            "df_sdn_v2",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard1),
        ]
    )
    res2 = mod_a1.main(
        [
            "--task",
            "a1_overwrite",
            "--models",
            "bayes_delta_sr_v2_atcd",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard2),
        ]
    )
    res_c = mod_a1.main(
        [
            "--task",
            "a1_continual",
            "--models",
            "sbrm_pebf_cste",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard_cont),
        ]
    )
    assert shard1.exists() and shard2.exists() and shard_cont.exists()
    assert res1["config"]["use_rb_cusum"] is False
    assert "a1_overwrite" in res1["tasks"] and "a1_overwrite" in res2["tasks"]
    assert "a1_continual" in res_c["tasks"]

    merged = mod_a1.main(
        [
            "--merge-shards",
            f"{shard1},{shard2},{shard_cont}",
            "--out",
            str(merged_out),
        ]
    )
    assert merged_out.exists()
    loaded = json.loads(merged_out.read_text())
    assert sorted(loaded["tasks"]["a1_overwrite"]["per_seed"].keys()) == ["bayes_delta_sr_v2_atcd", "df_sdn_v2"]
    assert sorted(loaded["tasks"]["a1_continual"]["per_seed"].keys()) == ["sbrm_pebf_cste"]
    assert merged["config"]["seeds"] == [42]

    # Bit-identical training stream & optimizer parity vs frozen `run_a1_probe.py` on shared `gdn_hybrid` arm
    rec_flag = mod_a1.run_single_arm(
        "a1_overwrite",
        "gdn_hybrid",
        seed=42,
        steps=2,
        batch_size=2,
        eval_batches=1,
        lr=2e-3,
        weight_decay=0.05,
        bg_loss_weight=0.25,
        d_model=64,
        n_layers=4,
        n_heads=4,
        epi_bank_size=32,
        iso_state=False,
        use_rb_cusum=False,
        window_size=12,
        chunk_size=8,
        device=torch.device("cpu"),
    )
    rec_ref = mod_a1_ref.run_single_arm(
        "a1_overwrite",
        "gdn_hybrid",
        seed=42,
        steps=2,
        batch_size=2,
        eval_batches=1,
        lr=2e-3,
        weight_decay=0.05,
        bg_loss_weight=0.25,
        d_model=64,
        n_layers=4,
        n_heads=4,
        epi_bank_size=32,
        iso_state=False,
        window_size=12,
        chunk_size=8,
        device=torch.device("cpu"),
    )
    assert rec_flag["train_loss_final"] == rec_ref["train_loss_final"]
    assert rec_flag["metrics"] == rec_ref["metrics"]


def test_cli_smoke_and_cross_runner_shard_merge_run_flagships_a2(tmp_path: Path) -> None:
    mod_a2_flag = _load_script_module("scripts/phase8/track_a/run_flagships_a2.py", "run_flagships_a2_test")
    mod_a2_base = _load_script_module("scripts/phase8/track_a/run_a2_arc1d.py", "run_a2_arc1d_compat_test")

    shard_flag = tmp_path / "a2_flag_df_s42.json"
    shard_base = tmp_path / "a2_base_gdn_s42.json"
    shard_flag_gdn = tmp_path / "a2_flag_gdn_s42.json"
    merged_flag_cli = tmp_path / "a2_merged_flag_cli.json"
    merged_base_cli = tmp_path / "a2_merged_base_cli.json"

    res_flag = mod_a2_flag.main(
        [
            "--arms",
            "df_sdn_v2",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard_flag),
        ]
    )
    assert shard_flag.exists()
    assert res_flag["config"]["use_rb_cusum"] is True
    assert res_flag["per_seed"]["df_sdn_v2"][0]["use_rb_cusum"] is True

    # Run a matching baseline shard via the frozen `run_a2_arc1d.py` runner AND via `run_flagships_a2.py`
    res_base = mod_a2_base.main(
        [
            "--arms",
            "gdn_hybrid",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard_base),
        ]
    )
    res_flag_gdn = mod_a2_flag.main(
        [
            "--arms",
            "gdn_hybrid",
            "--seeds",
            "42",
            "--smoke",
            "--device",
            "cpu",
            "--shard-out",
            str(shard_flag_gdn),
        ]
    )
    assert shard_base.exists() and shard_flag_gdn.exists()
    # Bit-identical training stream, optimizer, & eval parity vs frozen `run_a2_arc1d.py`!
    assert res_flag_gdn["per_seed"]["gdn_hybrid"][0]["train_loss_final"] == res_base["per_seed"]["gdn_hybrid"][0]["train_loss_final"]
    assert res_flag_gdn["per_seed"]["gdn_hybrid"][0]["metrics"] == res_base["per_seed"]["gdn_hybrid"][0]["metrics"]

    # Merge flagship + baseline shards using BOTH `run_flagships_a2.py` AND frozen `run_a2_arc1d.py`!
    m1 = mod_a2_flag.main(["--merge-shards", f"{shard_flag},{shard_base}", "--out", str(merged_flag_cli)])
    m2 = mod_a2_base.main(["--merge-shards", f"{shard_flag},{shard_base}", "--out", str(merged_base_cli)])

    assert sorted(m1["per_seed"].keys()) == ["df_sdn_v2", "gdn_hybrid"]
    assert sorted(m2["per_seed"].keys()) == ["df_sdn_v2", "gdn_hybrid"]
    assert m2["config"]["seeds"] == [42]
