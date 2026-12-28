"""Comprehensive Unit Tests for Phase 8 Track A Stage A1 (Amendment v1.1 + All Gate #1b Checks)."""

from __future__ import annotations

import copy
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_a.benchmarks import (
    ALL_OVERWRITE_CUES,
    CONTINUAL_VOCAB_SIZE,
    EVAL_CTX_POOL,
    HELDOUT_EVAL_CUES,
    HELDOUT_QUERY_CUES,
    HELDOUT_WRITE_CUES,
    IGNORE_INDEX,
    OOD_TEST_RULE_FAMILIES,
    OVERWRITE_VOCAB_SIZE,
    TRAIN_CTX_POOL,
    TRAIN_CUES,
    TRAIN_QUERY_CUES,
    TRAIN_RULE_FAMILIES,
    TRAIN_WRITE_CUES,
    TRANSITION_LEN,
    WORLD_NUM_ENTITIES,
    background_markov_entropy_nats,
    evaluate_exam2_3_bwt_fwt,
    generate_continual_train_batch,
    generate_exam1_ood_flip_batch,
    generate_exam4_noise_batch,
    generate_nonprefix_overwrite_batch,
    sample_world_rule,
)
from ruleshift.phase8.track_a.models import (
    TRACK_A_ARCHS,
    SurpriseCompactEpisodicLayer,
    TTTLinearLayer,
    TrackAModelConfig,
    build_track_a_model,
    clip_track_a_gradients,
    count_live_state_floats,
    split_track_a_weight_decay_params,
)


# ---------------------------------------------------------------------------
# 1. Zero Disjoint Vocab Bands, Zero 0-Filler, & Stratified Disjoint Context Pools
# ---------------------------------------------------------------------------

def test_a1_overwrite_shared_vocab_zero_filler_and_bg_entropy() -> None:
    """Verify A1.1 uses single shared vocab [1..63], zero 0-filler, zero disjoint bands, and low-entropy bg."""
    batch = generate_nonprefix_overwrite_batch(128, seq_len=128, num_kv_pairs=10, cue_split="train", seed=11)
    assert int(batch.inputs.min().item()) >= 1, "Zero-filler token 0 must NEVER appear in A1.1 inputs!"
    assert int(batch.inputs.max().item()) < OVERWRITE_VOCAB_SIZE

    valid_labels = batch.labels[batch.labels != IGNORE_INDEX]
    assert int(valid_labels.min().item()) >= 1
    assert int(valid_labels.max().item()) < OVERWRITE_VOCAB_SIZE

    val_tokens = set(batch.inputs[batch.write_positions].numpy().tolist())
    bg_tokens = set(batch.bg_labels[batch.bg_labels != IGNORE_INDEX].numpy().tolist())
    assert len(val_tokens) == OVERWRITE_VOCAB_SIZE - 1, f"KV values must cover all 63 tokens, got {len(val_tokens)}"
    assert len(bg_tokens) == OVERWRITE_VOCAB_SIZE - 1, f"Background must cover all 63 tokens, got {len(bg_tokens)}"
    assert len(val_tokens & bg_tokens) == OVERWRITE_VOCAB_SIZE - 1

    h_bg = background_markov_entropy_nats()
    assert 0.5 <= h_bg <= 1.2, f"Expected background entropy in [0.5, 1.2] nats, got {h_bg:.4f}"


def test_a1_continual_v2_shared_vocab_and_stratified_ctx_pools() -> None:
    """Verify A1.2 v2 uses single shared vocab [0..63] with quartile-stratified disjoint ctx pools."""
    batch = generate_continual_train_batch(128, num_transitions=48, seed=22)
    assert int(batch.inputs.min().item()) == 0
    assert int(batch.inputs.max().item()) == CONTINUAL_VOCAB_SIZE - 1

    # Entity x and y tokens span the ENTIRE shared [0..63] vocabulary (zero disjoint bands!)
    x_toks = set(batch.inputs[:, 1::TRANSITION_LEN].reshape(-1).tolist())
    y_toks = set(batch.labels[:, 1::TRANSITION_LEN].reshape(-1).tolist())
    assert len(x_toks) == CONTINUAL_VOCAB_SIZE, f"x tokens must cover all 64 tokens, got {len(x_toks)}"
    assert len(y_toks) == CONTINUAL_VOCAB_SIZE, f"y tokens must cover all 64 tokens, got {len(y_toks)}"

    # Stratified quartile split: 48 train ctx vs 16 eval ctx (4 per quartile, strictly disjoint)
    eval_set = set(EVAL_CTX_POOL.tolist())
    train_set = set(TRAIN_CTX_POOL.tolist())
    assert eval_set.isdisjoint(train_set)
    assert len(eval_set) == 16 and len(train_set) == 48
    for q in range(4):
        q_set = set(range(q * 16, (q + 1) * 16))
        assert len(eval_set & q_set) == 4, f"Quartile {q} must contribute exact 4 tokens to EVAL_CTX_POOL"
        assert len(train_set & q_set) == 12, f"Quartile {q} must contribute exact 12 tokens to TRAIN_CTX_POOL"


# ---------------------------------------------------------------------------
# 2. Zero Prefix Shortcut & 100% Strict Write/Overwrite -> Query Causality (ID & 2x OOD)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len,kv", [(128, 10), (256, 18)])
def test_a1_overwrite_zero_prefix_shortcut_and_strict_query_causality(seq_len: int, kv: int) -> None:
    """Verify non-prefix write positions AND 100% query_pos > last_write_pos across batch_size=256."""
    batch = generate_nonprefix_overwrite_batch(256, seq_len=seq_len, num_kv_pairs=kv, seed=33)
    pos_grid = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand_as(batch.inputs)

    all_w_pos = pos_grid[batch.write_positions]
    init_w_pos = pos_grid[batch.init_write_positions]
    mean_all_frac = float(all_w_pos.mean().item()) / float(seq_len)
    mean_init_frac = float(init_w_pos.mean().item()) / float(seq_len)

    assert 0.30 <= mean_all_frac <= 0.55, f"All-write mean pos frac {mean_all_frac:.3f} outside [0.30, 0.55]"
    assert 0.28 <= mean_init_frac <= 0.50, f"Init-write mean pos frac {mean_init_frac:.3f} outside [0.28, 0.50]"
    assert not bool(batch.write_positions[:, :10].any()), "Writes leaked into initial leading prefix [0..9]!"

    inp = batch.inputs.numpy()
    labs = batch.labels.numpy()
    wpos = batch.write_positions.numpy()
    iwpos = batch.init_write_positions.numpy()
    ow_mask = batch.overwrite_mask.numpy()

    total_queries_checked = 0
    for b in range(256):
        init_pos: dict[int, int] = {}
        last_pos: dict[int, int] = {}
        last_val: dict[int, int] = {}
        for t in range(seq_len):
            if wpos[b, t]:
                k_tok = int(inp[b, t - 1])
                v_tok = int(inp[b, t])
                if iwpos[b, t]:
                    assert k_tok not in init_pos
                    init_pos[k_tok] = t
                else:
                    assert k_tok in init_pos and t > init_pos[k_tok]
                last_pos[k_tok] = t
                last_val[k_tok] = v_tok
        for t in range(seq_len):
            if labs[b, t] != IGNORE_INDEX:
                k_tok = int(inp[b, t])
                target_v = int(labs[b, t])
                assert k_tok in last_pos and t > last_pos[k_tok], (
                    f"CAUSAL BUG in batch {b}: query for key {k_tok} at {t} <= last_write_pos={last_pos.get(k_tok)}"
                )
                assert target_v == last_val[k_tok]
                if ow_mask[b, t]:
                    assert last_pos[k_tok] > init_pos[k_tok]
                total_queries_checked += 1
    assert total_queries_checked == 256 * kv


# ---------------------------------------------------------------------------
# 3. Strict Train / OOD Disjointness, Zero Accidental Cues, Solvable 10-Shot Coverage & Randomized Splits
# ---------------------------------------------------------------------------

def test_strict_train_vs_ood_family_and_zero_accidental_cue_pairs() -> None:
    """Verify strict 6 train vs 2 heldout cue disjointness (0 accidental hits over B=256) and 3 train vs 2 OOD families."""
    assert TRAIN_CUES.isdisjoint(HELDOUT_EVAL_CUES)
    assert set(TRAIN_WRITE_CUES).isdisjoint(set(HELDOUT_WRITE_CUES))
    assert set(TRAIN_QUERY_CUES).isdisjoint(set(HELDOUT_QUERY_CUES))
    assert set(TRAIN_WRITE_CUES).isdisjoint(set(TRAIN_QUERY_CUES))
    assert len(TRAIN_CUES) == 6 and len(HELDOUT_EVAL_CUES) == 2

    for split_name, expected_set in (("train", TRAIN_CUES), ("heldout", HELDOUT_EVAL_CUES)):
        batch = generate_nonprefix_overwrite_batch(256, seq_len=128, num_kv_pairs=10, cue_split=split_name, seed=44)
        arr = batch.inputs.numpy()
        cpos = batch.cue_positions.numpy()
        found_at_cues: set[tuple[int, int]] = set()
        accidental_hits = 0
        for b in range(256):
            for t in range(arr.shape[1] - 1):
                pair = (int(arr[b, t]), int(arr[b, t + 1]))
                if cpos[b, t]:
                    assert pair in expected_set, f"Cue at explicit cue_pos ({b},{t})={pair} not in {split_name}!"
                    found_at_cues.add(pair)
                else:
                    if pair in ALL_OVERWRITE_CUES:
                        accidental_hits += 1
        assert accidental_hits == 0, f"Found {accidental_hits} accidental non-cue cue-bigram collisions in {split_name}!"
        assert found_at_cues == expected_set

    # A1.2 v2 rule families
    assert set(TRAIN_RULE_FAMILIES).isdisjoint(set(OOD_TEST_RULE_FAMILIES))
    assert set(TRAIN_RULE_FAMILIES) == {"cyclic_chain", "pair_involution", "hub_bijection"}
    assert set(OOD_TEST_RULE_FAMILIES) == {"cursed_pair_override", "composed_shift_and_swap"}

    # Verify Exam 1 OOD families, silent flip ctx identity, AND 100% Bayes-solvable 10-shot coverage!
    e1 = generate_exam1_ood_flip_batch(64, seed=46)
    assert set(e1.families_a).issubset(set(OOD_TEST_RULE_FAMILIES))
    assert set(e1.families_b).issubset(set(OOD_TEST_RULE_FAMILIES))
    assert torch.equal(e1.inputs[:, 0], e1.inputs[:, TRANSITION_LEN * e1.n_pre])
    # Check that by shot 10 (transitions 0..9), ALL K=8 entities have appeared so 10-shot is 100% Bayes-solvable!
    inp_np = e1.inputs.numpy()
    for b in range(64):
        seen_0_9 = set(int(inp_np[b, TRANSITION_LEN * t + 1]) for t in range(10))
        x_at_10 = int(inp_np[b, TRANSITION_LEN * 10 + 1])
        assert len(seen_0_9) == WORLD_NUM_ENTITIES, f"Expected all {WORLD_NUM_ENTITIES} entities covered in shots 0..9!"
        assert x_at_10 in seen_0_9, "10-shot query entity must have been seen earlier (100% Bayes-solvable)!"


def test_a1_continual_randomized_training_switch_positions() -> None:
    """Verify A1.2 v2 training switch positions vary widely (std > 8 tokens, NOT pinned at fixed boundaries)."""
    batch = generate_continual_train_batch(256, num_transitions=48, seed=66)
    pos_grid = torch.arange(batch.inputs.shape[1], dtype=torch.float32).unsqueeze(0).expand_as(batch.inputs)
    sw_pos = pos_grid[batch.switch_positions].numpy()
    assert len(sw_pos) >= 256
    sw_std = float(sw_pos.std())
    unique_pos = set(int(p) for p in sw_pos.tolist())
    assert sw_std > 8.0, f"Training switch positions too pinned! std={sw_std:.2f} <= 8.0"
    assert len(unique_pos) >= 16, f"Expected wide diversity of switch positions, got {len(unique_pos)} unique"
    pinned_frac = float(np.isin(sw_pos, [36, 48, 72, 96, 108]).mean())
    assert pinned_frac < 0.35, f"Too many switches pinned at fixed grid boundaries: {pinned_frac:.3f}"


# ---------------------------------------------------------------------------
# 4. Exam 2 Calls ZERO `reset_fast_state()` (ALL 6 Models Verified on [48,96,144,192])
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
def test_exam2_zero_reset_fast_state(arch: str) -> None:
    """Verify Exam 2/3 initializes state ONCE per batch and NEVER calls reset_fast_state() across W0->W1->W2->W3."""
    cfg = TrackAModelConfig(vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8)
    model = build_track_a_model(arch, cfg)

    init_calls = 0
    reset_calls = 0
    orig_init = model.init_streaming_state
    orig_step = model.forward_streaming_step
    seen_step_counts: list[int] = []

    def _spy_init(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(*args, **kwargs)

    def _spy_reset(*args, **kwargs):
        nonlocal reset_calls
        reset_calls += 1
        raise AssertionError("reset_fast_state() MUST NEVER be called in Exam 2/3!")

    def _extract_step_count(full_state: list) -> int:
        st1 = full_state[1]
        if hasattr(st1, "step_count"):
            return int(st1.step_count)
        if hasattr(st1, "pos"):
            return int(st1.pos)
        if hasattr(st1, "slow_state"):
            return int(st1.slow_state.step_count)
        st0 = full_state[0]
        if isinstance(st0, tuple) and len(st0) == 3:
            return int(st0[2])
        if hasattr(st0, "pos"):
            return int(st0.pos)
        raise AssertionError(f"Could not extract step counter for {arch}")

    def _spy_step(tokens_chunk, state, **kwargs):
        logits, new_state = orig_step(tokens_chunk, state, **kwargs)
        if tokens_chunk.shape[1] == 48:
            seen_step_counts.append(_extract_step_count(new_state))
        return logits, new_state

    model.init_streaming_state = _spy_init  # type: ignore[method-assign]
    model.reset_fast_state = _spy_reset     # type: ignore[attr-defined]
    model.forward_streaming_step = _spy_step  # type: ignore[method-assign]

    res = evaluate_exam2_3_bwt_fwt(model, eval_batches=2, batch_size=4, n_world_steps=16, n_probes=2, seed=77)
    assert reset_calls == 0
    assert init_calls == 2, f"Expected exactly 1 init_streaming_state per batch (2), got {init_calls}"
    assert seen_step_counts == [48, 96, 144, 192, 48, 96, 144, 192], f"{arch} state was reset! Got {seen_step_counts}"
    assert "BWT" in res and "FWT" in res and "W0_before" in res and "W0_after" in res


# ---------------------------------------------------------------------------
# 5. Exam 4 Empirical Aleatoric Noise Rate within 0.20 ± 0.01
# ---------------------------------------------------------------------------

def test_exam4_calibrated_exact_20pct_noise() -> None:
    """Verify Exam 4 corrupts exact 20.0% of observed feedback strictly within each world's K=8 entities."""
    batch = generate_exam4_noise_batch(256, n_steps=15, noise_rate=0.20, seed=55)
    mask_rate = float(batch.corrupted_mask.float().mean().item())
    assert abs(mask_rate - 0.20) < 0.01, f"corrupted_mask rate {mask_rate:.4f} outside 0.20 ± 0.01"

    obs_feedback = batch.inputs[:, 2::TRANSITION_LEN]
    actual_diff_rate = float((obs_feedback != batch.clean_feedback).float().mean().item())
    assert abs(actual_diff_rate - 0.20) < 0.01, f"Actual feedback diff rate {actual_diff_rate:.4f} outside 0.20 ± 0.01"

    assert abs(float(batch.corrupted_mask[:, :5].float().mean().item()) - 0.20) < 1e-6
    assert abs(float(batch.corrupted_mask[:, :10].float().mean().item()) - 0.20) < 1e-6
    assert torch.equal(batch.labels[:, 1::TRANSITION_LEN], batch.clean_feedback)

    # Verify 100% of corrupted feedback tokens belong strictly to rule.entities, != clean y_tok, AND != ctx_tok!
    obs_np = obs_feedback.numpy()
    clean_np = batch.clean_feedback.numpy()
    mask_np = batch.corrupted_mask.numpy()
    ents_np = batch.world_entities.numpy()
    ctx_np = batch.inputs[:, 0].numpy()
    n_checked = 0
    for b in range(256):
        ent_set = set(int(e) for e in ents_np[b].tolist())
        ctx_tok = int(ctx_np[b])
        assert ctx_tok not in ent_set
        for t in range(batch.n_steps):
            if mask_np[b, t]:
                tok = int(obs_np[b, t])
                assert tok in ent_set, f"Out-of-world noise shortcut! tok={tok} not in world entities {ent_set}"
                assert tok != int(clean_np[b, t]), "Corrupted token matched clean y_tok!"
                assert tok != ctx_tok, "Corrupted token matched ctx_tok!"
                n_checked += 1
    assert n_checked == 256 * 3


# ---------------------------------------------------------------------------
# 6. Strict Causality for ALL 6 Models (Logits & Surprise Signals Exact 0.0 Diff)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
@pytest.mark.parametrize("cut_k", [16, 21])
def test_strict_causality_all_models(arch: str, cut_k: int) -> None:
    """Perturbing tokens t >= k must produce EXACT 0.0 diff on logits & surprise signals for t < k."""
    torch.manual_seed(101)
    cfg = TrackAModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, epi_bank_size=32)
    model = build_track_a_model(arch, cfg)
    model.eval()

    x1 = torch.randint(1, 64, (2, 32))
    x2 = x1.clone()
    x2[:, cut_k:] = (x2[:, cut_k:] + 13) % 63 + 1

    with torch.no_grad():
        y1 = model(x1)
        sig1 = {li: {k: (v.clone() if v is not None else None) for k, v in d.items()} for li, d in model.get_last_surprise_signals().items()}
        y2 = model(x2)
        sig2 = model.get_last_surprise_signals()

    logit_diff = float((y1[:, :cut_k, :] - y2[:, :cut_k, :]).abs().max().item())
    assert logit_diff == 0.0, f"{arch} violated strict causality at k={cut_k}: max logit diff = {logit_diff}"

    for li, d1 in sig1.items():
        d2 = sig2[li]
        for sname in ("e_loc", "cusum_S"):
            t1, t2 = d1[sname], d2[sname]
            assert t1 is not None and t2 is not None
            s_diff = float((t1[..., :cut_k] - t2[..., :cut_k]).abs().max().item())
            assert s_diff == 0.0, f"{arch} layer {li} {sname} leaked future at k={cut_k}: diff={s_diff}"
        c1, c2 = d1["ctx_trace"], d2["ctx_trace"]
        assert c1 is not None and c2 is not None
        c_diff = float((c1[:, :cut_k, :] - c2[:, :cut_k, :]).abs().max().item())
        assert c_diff == 0.0, f"{arch} layer {li} ctx_trace leaked future at k={cut_k}: diff={c_diff}"


# ---------------------------------------------------------------------------
# 7. Parallel vs O(1) Streaming Equivalence (< 1e-4) Across All 6 Models (M=32 & Iso M=8)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
@pytest.mark.parametrize("iso_state", [False, True])
def test_parallel_vs_streaming_equivalence(arch: str, iso_state: bool) -> None:
    """Verify parallel `forward()` and O(1) `forward_streaming()` agree within < 1e-4 (both M=32 and Iso M=8)."""
    torch.manual_seed(202)
    cfg = TrackAModelConfig(
        vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, epi_bank_size=32, iso_state=iso_state
    )
    model = build_track_a_model(arch, cfg)
    model.eval()

    for seq_len in (32, 37):
        x = torch.randint(1, 64, (2, seq_len))
        with torch.no_grad():
            y_par = model(x)
            y_str = model.forward_streaming(x)
        max_diff = float((y_par - y_str).abs().max().item())
        assert max_diff < 1e-4, f"{arch} (iso={iso_state}, T={seq_len}) parallel/streaming diff={max_diff:.2e}"


# ---------------------------------------------------------------------------
# 8. Strictly Detached Probe Isolation + Bit-Identical Post-Clip Backbone Grads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
def test_aux_probe_loss_zero_backbone_gradient(arch: str) -> None:
    """Verify `aux_probe_loss().backward()` produces EXACT ZERO grad on every non-probe backbone parameter."""
    torch.manual_seed(303)
    cfg = TrackAModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8)
    model = build_track_a_model(arch, cfg)
    model.train()

    x = torch.randint(1, 64, (2, 24))
    _ = model(x)
    probe_loss = model.aux_probe_loss()
    probe_names = model.probe_parameter_names()

    if not probe_names:
        assert float(probe_loss.item()) == 0.0
        assert not probe_loss.requires_grad
        return

    assert probe_loss.requires_grad and float(probe_loss.item()) > 0.0
    model.zero_grad(set_to_none=True)
    probe_loss.backward()

    for name, p in model.named_parameters():
        if name in probe_names:
            assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"LEAKAGE on {name}!"

    model.zero_grad(set_to_none=True)
    logits = model(x)
    main_loss = logits.pow(2).mean()
    main_loss.backward()
    for name, p in model.named_parameters():
        if name in probe_names:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"REWARD HACK LEAKAGE on {name}!"


@pytest.mark.parametrize("arch", ("surprise_dual_memory", "surprise_fast_slow_hybrid"))
def test_independent_grad_clip_bit_identical_backbone_grads(arch: str) -> None:
    """Verify separate backbone/probe `clip_track_a_gradients` gives BIT-IDENTICAL post-clip trunk grads."""
    torch.manual_seed(304)
    cfg = TrackAModelConfig(
        vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, p_tight=0.0, noise_std=0.0
    )
    model_a = build_track_a_model(arch, cfg)
    model_b = copy.deepcopy(model_a)
    model_a.train()
    model_b.train()

    x = torch.randint(1, 64, (2, 24))
    targets = torch.randint(1, 64, (2, 24))

    logits_a = model_a(x)
    F.cross_entropy(logits_a.reshape(-1, 64), targets.reshape(-1)).backward()
    bb_norm_a, pr_norm_a = clip_track_a_gradients(model_a, max_norm=0.05)

    logits_b = model_b(x)
    loss_b = F.cross_entropy(logits_b.reshape(-1, 64), targets.reshape(-1))
    (loss_b + 100.0 * model_b.aux_probe_loss()).backward()
    bb_norm_b, pr_norm_b = clip_track_a_gradients(model_b, max_norm=0.05)

    assert bb_norm_a > 0.05 and bb_norm_b > 0.05 and pr_norm_b > 0.05 and pr_norm_a == 0.0
    assert bb_norm_a == bb_norm_b

    probe_names = model_a.probe_parameter_names()
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb
        if na in probe_names:
            continue
        if pa.grad is None:
            assert pb.grad is None
        else:
            assert pb.grad is not None and torch.equal(pa.grad, pb.grad)


# ---------------------------------------------------------------------------
# 9. Parameter Parity (< 5% at d=64), Exact State Floats, Weight Decay, TTT Init, & Archival Ordering
# ---------------------------------------------------------------------------

def test_parameter_parity_and_exact_state_floats() -> None:
    """Verify < 5% non-embedding param spread at Amendment v1.1 scale (d=64, M=32 / Iso M=8) & live state match."""
    non_emb_counts: dict[str, int] = {}
    for iso_state in (False, True):
        for arch in TRACK_A_ARCHS:
            cfg = TrackAModelConfig(
                vocab_size=OVERWRITE_VOCAB_SIZE,
                d_model=64,
                n_layers=4,
                n_heads=4,
                window_size=12,
                chunk_size=8,
                epi_bank_size=32,
                iso_state=iso_state,
            )
            model = build_track_a_model(arch, cfg)
            model.eval()
            if not iso_state:
                non_emb_counts[arch] = model.num_parameters(exclude_embeddings=True)
            else:
                assert cfg.effective_epi_bank_size == 8

            T = 64
            x = torch.randint(1, OVERWRITE_VOCAB_SIZE, (1, T))
            with torch.no_grad():
                _, final_state = model.forward_streaming(x, return_state=True)
            live_floats = count_live_state_floats(final_state)
            reported_floats = model.state_floats(batch_size=1, seq_len=T)
            assert live_floats == reported_floats, (
                f"{arch} (iso={iso_state}) state_floats mismatch: reported={reported_floats} vs live={live_floats}"
            )

    lo = min(non_emb_counts.values())
    hi = max(non_emb_counts.values())
    spread = (hi - lo) / float(lo)
    assert spread < 0.05, f"Non-embedding param spread {spread * 100:.2f}% >= 5%! Counts: {non_emb_counts}"


@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
def test_weight_decay_parity_all_models(arch: str) -> None:
    """Verify `ln_weight`, `ln_bias`, `b_0`, all biases, norms, embeddings, & scalars get weight_decay == 0.0."""
    cfg = TrackAModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8)
    model = build_track_a_model(arch, cfg)
    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    decay_ids = {id(p) for p in groups[0]["params"]}
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    assert groups[0]["weight_decay"] == 0.05 and groups[1]["weight_decay"] == 0.0
    assert decay_ids.isdisjoint(nodecay_ids)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        must_be_zero = (
            any(tok in name for tok in ("tok_emb", "lm_head", "ln_weight", "ln_bias", ".b_0", "norm", "bias"))
            or sum(s > 1 for s in p.shape) < 2
        )
        if must_be_zero:
            assert id(p) in nodecay_ids, f"{arch}: param {name} MUST have weight_decay=0.0!"
        else:
            assert id(p) in decay_ids, f"{arch}: matrix param {name} should have weight_decay=0.05!"


def test_ttt_linear_analytic_gradient_chunk0_no_clip_saturation_and_meta_grads() -> None:
    """Verify TTTLinearLayer analytic grad matches autograd, Chunk-0 norm << 5.0 clip, and lr_base_logit has nonzero grad."""
    torch.manual_seed(404)
    layer = TTTLinearLayer(d_model=64, n_heads=4, chunk_size=8)
    B, H, C, d = 2, 4, 8, 16
    q = F.normalize(torch.randn(B, H, C, d), p=2, dim=-1)
    k = F.normalize(torch.randn(B, H, C, d), p=2, dim=-1)
    v = torch.randn(B, H, C, d)
    eta = torch.sigmoid(torch.randn(B, H, C))
    st = layer.init_state(B, torch.device("cpu"))

    _, st_analytic = layer._step_chunk(q, k, v, eta, st)

    W_ref = st.W.detach().clone().requires_grad_(True)
    b_ref = st.b.detach().clone().requires_grad_(True)
    z_k = torch.matmul(k, W_ref.transpose(-1, -2)) + b_ref
    ln_k, _, _ = layer._ln_fwd(z_k)
    eta_sum = eta.sum(dim=-1).clamp_min(1.0)
    lr_base = 4.0 * torch.sigmoid(layer.lr_base_logit.float()).squeeze(-1)
    step_w = (lr_base / float(d)) * (eta / eta_sum.unsqueeze(-1))
    loss_inner = (0.5 * step_w.unsqueeze(-1) * (ln_k - (v - k)).pow(2)).sum()
    gW, gb = torch.autograd.grad(loss_inner, (W_ref, b_ref))
    g_norm = torch.sqrt((gW * gW).sum(dim=(-2, -1)) + (gb * gb).sum(dim=(-2, -1)) + 1e-6)
    clip = (5.0 / g_norm.clamp_min(5.0))[..., None, None]
    W_expected = W_ref - gW * clip
    b_expected = b_ref - gb * clip

    assert float((st_analytic.W - W_expected).abs().max().item()) < 1e-5
    assert float((st_analytic.b - b_expected).abs().max().item()) < 1e-5

    # Full TrackASequenceLM (Amendment v1.1 d_model=64, n_heads=4, d_head=16) init check
    torch.manual_seed(405)
    cfg = TrackAModelConfig(vocab_size=OVERWRITE_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8)
    model = build_track_a_model("ttt_linear_hybrid", cfg)
    x = torch.randint(1, OVERWRITE_VOCAB_SIZE, (4, 32))
    targets = torch.randint(1, OVERWRITE_VOCAB_SIZE, (4, 32))
    logits = model(x)
    F.cross_entropy(logits.reshape(-1, OVERWRITE_VOCAB_SIZE), targets.reshape(-1)).backward()

    ttt_layers = [blk.mixer for blk in model.blocks if isinstance(blk.mixer, TTTLinearLayer)]
    assert len(ttt_layers) == 2
    for li, ttt in enumerate(ttt_layers):
        assert ttt._last_chunk0_g_norm is not None
        max_c0_norm = float(ttt._last_chunk0_g_norm.max().item())
        assert 0.05 < max_c0_norm < 4.5, f"TTT layer {li} Chunk-0 norm {max_c0_norm:.3f} outside (0.05, 4.5)!"
        for pname in ("W_0", "b_0", "ln_weight", "ln_bias", "lr_base_logit"):
            p = getattr(ttt, pname)
            assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        assert ttt.eta_proj.weight.grad is not None and float(ttt.eta_proj.weight.grad.abs().sum().item()) > 0.0


def test_surprise_archival_head_alignment() -> None:
    """Verify archival head (h = n_heads - 1, gamma === 1.0) has slowest EMA and strictest Huber-CUSUM threshold."""
    layer = SurpriseCompactEpisodicLayer(d_in=64, n_heads=4, use_chunk_decay=True, n_archive_heads=1)
    gamma = layer.effective_chunk_decay()
    assert gamma is not None
    assert float(gamma[0, -1, 0, 0].item()) == 1.0
    assert float(gamma[0, 0, 0, 0].item()) < 1.0
    lam_loc = torch.sigmoid(layer.pers_loc_logit).detach()[0]
    kappa, h_thr, _ = layer.cusum_hyperparams()
    assert float(lam_loc[-1]) < float(lam_loc[0])
    assert float(kappa[0, -1].detach()) > float(kappa[0, 0].detach())
    assert float(h_thr[0, -1].detach()) > float(h_thr[0, 0].detach())


# ---------------------------------------------------------------------------
# 9b. A-MathUpgrade Dedicated Unit Tests (Huber-CUSUM, Context-Bound Keys, Heteroscedastic Probe)
# ---------------------------------------------------------------------------

def test_huber_cusum_glitch_immunity_vs_consecutive_flip_trigger() -> None:
    """Verify Huber-CUSUM rejects a single z=10 glitch (< 0.35), fires on 3x z=3 (> 0.70), ignores alpha=0 bg, and resets on z=0."""
    layer = SurpriseCompactEpisodicLayer(d_in=64, n_heads=4, c_huber=2.0)
    B, H = 2, 4
    S0 = torch.zeros(B, H, dtype=torch.float32)

    # 1. Single huge z_t = 10.0 glitch with alpha = 1.0: bounded by c_huber=2.0 -> ow_cusum_gate MUST stay < 0.35!
    z_glitch = torch.full((B, H, 1), 10.0)
    alpha_one = torch.ones((B, H, 1))
    S_g, S_after_g, gate_g = layer.step_huber_cusum(z_glitch, alpha_one, S0)
    assert float(S_after_g.max().item()) <= layer.c_huber, "Single spike must be strictly bounded by c_huber!"
    assert float(gate_g.max().item()) < 0.35, f"Single z=10 glitch triggered overwrite! gate={float(gate_g.max().item()):.3f}"

    # 2. Background / unknown tokens (alpha = 0.0) MUST NOT passively dilute S_t!
    z_bg = torch.zeros((B, H, 5))
    alpha_zero = torch.zeros((B, H, 5))
    _, S_after_bg, _ = layer.step_huber_cusum(z_bg, alpha_zero, S_after_g)
    assert torch.equal(S_after_bg, S_after_g), "Background tokens with alpha=0 passively diluted CUSUM state S_t!"

    # 3. 3 consecutive z_t = 3.0 conflicts (alpha = 1.0) from S0=0 MUST drive S_t > h_cusum & gate > 0.70!
    _, h_thr, _ = layer.cusum_hyperparams()
    z_flip = torch.full((B, H, 3), 3.0)
    alpha_3 = torch.ones((B, H, 3))
    S_flip, S_after_flip, gate_flip = layer.step_huber_cusum(z_flip, alpha_3, S0)
    assert bool((S_after_flip > h_thr).all()), f"3 consecutive z=3 conflicts failed to cross h_cusum: S={S_after_flip} vs h={h_thr}"
    assert float(gate_flip[:, :, -1].min().item()) > 0.70, (
        f"3 consecutive z=3 conflicts failed to open ow_cusum_gate > 0.70: min gate={float(gate_flip[:, :, -1].min().item()):.3f}"
    )

    # 4. Subsequent clean confirmations (z_t = 0.0, alpha = 1.0) pull S_t cleanly back down to 0.0!
    z_conf = torch.zeros((B, H, 8))
    alpha_8 = torch.ones((B, H, 8))
    _, S_after_conf, gate_conf = layer.step_huber_cusum(z_conf, alpha_8, S_after_flip)
    assert float(S_after_conf.max().item()) == 0.0, f"Confirmations failed to pull S_t back to 0: S={S_after_conf}"
    assert float(gate_conf[:, :, -1].max().item()) < 0.05


@pytest.mark.parametrize("arch", ("surprise_dual_memory", "surprise_fast_slow_hybrid"))
def test_context_bound_key_separation(arch: str) -> None:
    """Verify identical entity token x preceded by distinct contexts ctx_A vs ctx_B yields distinct episodic keys (cos < 0.99)."""
    torch.manual_seed(606)
    cfg = TrackAModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, epi_bank_size=32)
    model = build_track_a_model(arch, cfg)
    model.eval()

    # Construct two sequences differing ONLY in a distant context block (> window_size=12 tokens before final entity x=7),
    # followed by identical neutral suffix tokens so SWA (window=12) at the final token sees IDENTICAL inputs,
    # proving the running O(D) context trace c_t binds keys to world context beyond window_size=12!
    ctx_a = torch.full((1, 16), 3, dtype=torch.long)
    ctx_b = torch.full((1, 16), 41, dtype=torch.long)
    shared_suffix = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 7]], dtype=torch.long)
    seq_a = torch.cat([ctx_a, shared_suffix], dim=1)  # len=32; ctx block ends at pos 15, final token x=7 at pos 31 (dist=16 > W=12!)
    seq_b = torch.cat([ctx_b, shared_suffix], dim=1)

    with torch.no_grad():
        _ = model(seq_a)
        k_a = model.get_last_surprise_signals()[1]["keys"][0, :, -1, :].clone()  # [H, d] at final token x=7
        _ = model(seq_b)
        k_b = model.get_last_surprise_signals()[1]["keys"][0, :, -1, :].clone()

    cos_sim = (k_a * k_b).sum(dim=-1)  # keys are L2-normalized -> dot product is exact cosine similarity
    max_cos = float(cos_sim.max().item())
    assert max_cos < 0.99, f"{arch}: context-bound keys for distinct distant contexts too similar! max cos={max_cos:.5f}"


@pytest.mark.parametrize("arch", ("surprise_dual_memory", "surprise_fast_slow_hybrid"))
def test_heteroscedastic_probe_nll_and_isolation(arch: str) -> None:
    """Verify heteroscedastic probe log_sigma in [-2,2], trains via aux_probe_loss, and leaks ZERO grad to trunk."""
    torch.manual_seed(707)
    cfg = TrackAModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8)
    model = build_track_a_model(arch, cfg)
    model.train()

    # Check direct output bounds of DetachedLocalPredictor
    probe_layer = model.blocks[1].mixer.slow_epi.local_probe if arch == "surprise_fast_slow_hybrid" else model.blocks[1].mixer.local_probe
    u_big = torch.randn(2, 16, 64) * 50.0
    u_hat, log_sigma = probe_layer(u_big)
    assert u_hat.shape == u_big.shape and log_sigma.shape == u_big.shape
    assert float(log_sigma.min().item()) >= -2.0 and float(log_sigma.max().item()) <= 2.0

    # Verify fc2_logsig & fc2_mu both receive non-zero grads from aux_probe_loss while trunk gets EXACT ZERO
    x = torch.randint(1, 64, (2, 24))
    _ = model(x)
    probe_loss = model.aux_probe_loss()
    assert torch.isfinite(probe_loss) and float(probe_loss.item()) >= 0.0
    model.zero_grad(set_to_none=True)
    probe_loss.backward()

    probe_names = model.probe_parameter_names()
    assert any("fc2_logsig" in n for n in probe_names) and any("fc2_mu" in n for n in probe_names)
    for name, p in model.named_parameters():
        if name in probe_names:
            assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Probe param {name} got zero grad!"
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Heteroscedastic probe leaked grad to {name}!"


def _canonical_functional_graph_signature(mapping: tuple[int, ...]) -> tuple:
    """Compute exact canonical isomorphism invariant of a finite functional graph `i -> mapping[i]`.

    Two functional graphs are isomorphic iff they have identical sorted multisets of component signatures,
    where each component is canonicalized by the lexicographically minimal cyclic rotation of its
    directed-cycle vertices' rooted in-tree AHU signatures.
    """
    n = len(mapping)
    # 1. Identify all cycle vertices via standard functional-graph cycle walk
    state = [0] * n  # 0=unvisited, 1=in_stack, 2=done
    in_cycle = [False] * n
    cycles: list[list[int]] = []
    for start in range(n):
        if state[start] != 0:
            continue
        path: list[int] = []
        pos_in_path: dict[int, int] = {}
        u = start
        while state[u] == 0:
            state[u] = 1
            pos_in_path[u] = len(path)
            path.append(u)
            u = mapping[u]
        if state[u] == 1:
            cyc = path[pos_in_path[u] :]
            for v in cyc:
                in_cycle[v] = True
            cycles.append(cyc)
        for v in path:
            state[v] = 2

    # 2. Build reverse adjacency of non-cycle in-tree edges
    children: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        if not in_cycle[u]:
            children[mapping[u]].append(u)

    def _tree_sig(v: int) -> tuple:
        return tuple(sorted(_tree_sig(ch) for ch in children[v]))

    # 3. Canonicalize each cycle component up to cyclic rotation
    comp_sigs: list[tuple] = []
    for cyc in cycles:
        ring = tuple(_tree_sig(v) for v in cyc)
        rotations = [ring[r:] + ring[:r] for r in range(len(cyc))]
        comp_sigs.append((len(cyc), min(rotations)))
    return tuple(sorted(comp_sigs))


def test_functional_graph_isomorphism_disjointness() -> None:
    """Verify ZERO functional-graph isomorphism overlap between TRAIN_RULE_FAMILIES and OOD_TEST_RULE_FAMILIES."""
    rng = np.random.default_rng(808)
    train_sigs: set[tuple] = set()
    ood_sigs: set[tuple] = set()
    by_family: dict[str, set[tuple]] = {}

    for fam in TRAIN_RULE_FAMILIES:
        sigs = {_canonical_functional_graph_signature(sample_world_rule(fam, rng).mapping) for _ in range(64)}
        by_family[fam] = sigs
        train_sigs |= sigs

    for fam in OOD_TEST_RULE_FAMILIES:
        sigs = {_canonical_functional_graph_signature(sample_world_rule(fam, rng).mapping) for _ in range(64)}
        by_family[fam] = sigs
        ood_sigs |= sigs

    assert train_sigs.isdisjoint(ood_sigs), (
        f"ISOMORPHISM LEAKAGE between train & OOD rule families! Overlap: {train_sigs & ood_sigs}"
    )
    # Also verify the two OOD families are strictly non-isomorphic to each other (exact (2,2,4) vs (3,5))
    assert by_family["cursed_pair_override"].isdisjoint(by_family["composed_shift_and_swap"])
    sig_35 = next(iter(by_family["composed_shift_and_swap"]))
    assert tuple(comp[0] for comp in sig_35) == (3, 5)
    sig_224 = next(iter(by_family["cursed_pair_override"]))
    assert tuple(comp[0] for comp in sig_224) == (2, 2, 4)


@pytest.mark.parametrize("arch", ("surprise_dual_memory", "surprise_fast_slow_hybrid"))
def test_surprise_zero_dead_parameters_at_init(arch: str) -> None:
    """Verify scale-invariant z_innov keeps Huber-CUSUM alive at Step 0 (S_t > 0) with ZERO dead parameters."""
    torch.manual_seed(909)
    cfg = TrackAModelConfig(
        vocab_size=OVERWRITE_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=12,
        chunk_size=8,
        epi_bank_size=32,
        p_tight=0.0,
        noise_std=0.0,
    )
    model = build_track_a_model(arch, cfg)
    model.train()

    # Feed real A1.1 sequence (contains repeated keys across chunks -> high readout confidence alpha_kb & real conflicts!)
    batch = generate_nonprefix_overwrite_batch(4, seq_len=128, num_kv_pairs=10, seed=909)
    logits = model(batch.inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    probe_loss = model.aux_probe_loss()
    (loss + probe_loss).backward()

    sigs = model.get_last_surprise_signals()
    assert len(sigs) == 2
    for li, sdict in sigs.items():
        cusum_S = sdict["cusum_S"]
        assert cusum_S is not None
        assert float(cusum_S.max().item()) > 0.0, f"{arch} layer {li}: cusum_S stayed identically 0 at init!"

    required_live_suffixes = (
        "cusum_kappa_logit",
        "cusum_h_logit",
        "cusum_sharp_raw",
        "alpha_cusum",
        "ctx_decay_logit",
        "k_ctx_down.weight",
        "k_ctx_norm.weight",
        "k_ctx_up.weight",
    )
    for suffix in required_live_suffixes:
        matched = [(n, p) for n, p in model.named_parameters() if n.endswith(suffix)]
        assert len(matched) == 2, f"Expected 2 params matching {suffix} in {arch}, got {len(matched)}"
        for name, p in matched:
            assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, (
                f"DEAD PARAMETER at init in {arch}: {name} got zero gradient!"
            )


# ---------------------------------------------------------------------------
# 10. 2-Step CPU Training Smoke Run for All 6 Models (A1.1 & A1.2 v2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", TRACK_A_ARCHS)
def test_two_step_cpu_training_smoke_all_models(arch: str) -> None:
    """Verify clean 2-step CPU training + independent clipping + finite streaming eval for all 6 models."""
    torch.manual_seed(505)
    cfg = TrackAModelConfig(
        vocab_size=OVERWRITE_VOCAB_SIZE,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=12,
        chunk_size=8,
        epi_bank_size=32,
    )
    model = build_track_a_model(arch, cfg)
    opt = torch.optim.AdamW(split_track_a_weight_decay_params(model, weight_decay=0.05), lr=2e-3)
    rng = np.random.default_rng(505)

    for _ in range(2):
        batch = generate_nonprefix_overwrite_batch(4, seq_len=128, num_kv_pairs=10, rng=rng)
        opt.zero_grad(set_to_none=True)
        logits = model(batch.inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
        probe_loss = model.aux_probe_loss()
        total = loss + probe_loss if probe_loss.requires_grad else loss
        assert torch.isfinite(total), f"Non-finite loss for {arch}: {total}"
        total.backward()
        clip_track_a_gradients(model, max_norm=1.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        logits_s = model.forward_streaming(batch.inputs[:2])
    assert torch.isfinite(logits_s).all()
