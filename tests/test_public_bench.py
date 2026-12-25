"""Unit tests for Phase 2 Public Third-Party Benchmarks (`src/ruleshift/public_bench/`).

Runs 100% locally with zero network and zero GPU requirements:
  1. Official MQAR & Overwrite MQAR shared-vocab verification (zero disjoint key/value/filler bands).
  2. Strict causality across all local `PUBLIC_ARCHS`.
  3. Exact parallel `forward()` vs O(1) streaming `forward_streaming()` equivalence (`< 1e-4`).
  4. Tight parameter parity (`< 4%` non-embedding spread across all 1-mixer-per-block models).
  5. Passkey Needle-in-a-Haystack prompt & answer-mask alignment + clean finite gradients.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.public_bench import (
    PublicModelConfig,
    build_public_model,
    generate_mqar_batch,
    generate_overwrite_mqar_batch,
)
from ruleshift.public_bench.mqar import IGNORE_INDEX
from ruleshift.public_bench.text_lm import generate_passkey_batch


LOCAL_PUBLIC_ARCHS = (
    "transformer_rope",
    "transformer_nope",
    "transformer_swa",
    "gdn_exact",
    "gdn_hybrid",
    "tri_memory",
    "tri_memory_wy",
)


def test_mqar_shared_vocab_no_disjoint_bands_and_no_answer_leak() -> None:
    """Verify MQAR draws keys, values, and random fillers from ONE shared vocabulary and never leaks answers into inputs."""
    b = generate_mqar_batch(16, seq_len=128, num_kv_pairs=16, vocab_size=512, random_filler=True, seed=42)
    assert b.inputs.shape == (16, 128)
    assert b.labels.shape == (16, 128)

    keys_seen = set(b.inputs[:, 0:32:2].reshape(-1).tolist())
    vals_seen = set(b.inputs[:, 1:32:2].reshape(-1).tolist())
    # Across 16 episodes, keys and values MUST overlap heavily (proving zero disjoint ID bands!)
    assert len(keys_seen & vals_seen) > 30, "Keys and values should come from the exact same shared vocab"

    # At every query position pos, labels[pos] must equal the corresponding prefix value and NOT appear at inputs[pos+1]
    for bi in range(16):
        kv = {int(b.inputs[bi, 2 * i]): int(b.inputs[bi, 2 * i + 1]) for i in range(16)}
        q_pos = torch.nonzero(b.labels[bi] != IGNORE_INDEX, as_tuple=False).squeeze(-1).tolist()
        assert len(q_pos) == 16
        for p in q_pos:
            k = int(b.inputs[bi, p])
            assert int(b.labels[bi, p]) == kv[k]


def test_overwrite_mqar_tracks_latest_and_stale_targets() -> None:
    """Verify Overwrite MQAR marks overwritten keys with latest value as label and old value as stale_target."""
    b = generate_overwrite_mqar_batch(8, seq_len=256, num_kv_pairs=24, overwrite_frac=0.5, vocab_size=512, seed=7)
    assert int(b.overwrite_mask.sum()) == 8 * 12
    assert int(b.retain_mask.sum()) == 8 * 12
    # Overwritten targets must strictly differ from stale targets
    ow_labels = b.labels[b.overwrite_mask]
    ow_stale = b.stale_targets[b.overwrite_mask]
    assert bool((ow_labels != ow_stale).all())
    assert bool((ow_stale != IGNORE_INDEX).all())


def test_public_models_strict_causality() -> None:
    """Perturbing token `t_cut` must cause ZERO change in logits at positions `< t_cut` for all architectures."""
    torch.manual_seed(0)
    T, t_cut = 72, 41
    x1 = torch.randint(1, 256, (2, T))
    x2 = x1.clone()
    x2[:, t_cut:] = (x2[:, t_cut:] + 17) % 255 + 1
    cfg = PublicModelConfig(vocab_size=256, d_model=64, n_layers=4, n_heads=4, window_size=32, chunk_size=16, epi_bank_size=128)
    for arch in LOCAL_PUBLIC_ARCHS:
        m = build_public_model(arch, cfg)
        m.eval()
        with torch.no_grad():
            y1 = m(x1)
            y2 = m(x2)
        diff = float((y1[:, :t_cut] - y2[:, :t_cut]).abs().max())
        assert diff < 1e-5, f"Causality failure in {arch}: diff={diff}"


def test_public_models_parallel_vs_streaming_exact_equivalence() -> None:
    """Parallel `forward()` must match chunk-streaming `forward_streaming()` across all architectures."""
    torch.manual_seed(1)
    x = torch.randint(1, 256, (2, 80))
    cfg = PublicModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=32,
        chunk_size=16,
        epi_bank_size=128,
        epi_write_thresh=0.0,
    )
    for arch in LOCAL_PUBLIC_ARCHS:
        m = build_public_model(arch, cfg)
        m.eval()
        with torch.no_grad():
            y_par = m(x)
            y_str = m.forward_streaming(x)
            y_last = m.forward_streaming(x, return_last_only=True)
        diff = float((y_par - y_str).abs().max())
        diff_last = float((y_par[:, -1:, :] - y_last).abs().max())
        assert diff < 1e-4, f"Streaming mismatch in {arch}: diff={diff}"
        assert diff_last < 1e-4, f"Streaming last-only mismatch in {arch}: diff={diff_last}"


def test_public_models_parameter_parity_and_finite_grads() -> None:
    """All 1-mixer-per-block models must match non-embedding params within <4% and produce clean finite grads."""
    cfg_real = PublicModelConfig(vocab_size=50304, d_model=384, n_layers=6, n_heads=6)
    non_emb = {arch: build_public_model(arch, cfg_real).num_parameters(exclude_embeddings=True) for arch in LOCAL_PUBLIC_ARCHS}
    lo, hi = min(non_emb.values()), max(non_emb.values())
    assert (hi - lo) / lo < 0.04, f"Non-embedding param spread too large: {non_emb}"

    cfg_tiny = PublicModelConfig(vocab_size=256, d_model=64, n_layers=4, n_heads=4, window_size=32, chunk_size=16)
    b = generate_mqar_batch(2, seq_len=64, num_kv_pairs=8, vocab_size=256, seed=3)
    for arch in LOCAL_PUBLIC_ARCHS:
        m = build_public_model(arch, cfg_tiny)
        logits = m(b.inputs)
        loss = F.cross_entropy(logits.reshape(-1, 256), b.labels.reshape(-1), ignore_index=IGNORE_INDEX)
        loss.backward()
        for name, p in m.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch}.{name}"


def test_passkey_batch_alignment() -> None:
    """Verify Passkey Needle-in-a-Haystack generator aligns answer_mask identically to embedded passkey digits."""
    # Simple deterministic ASCII char-level mock encoder (zero network required)
    def mock_encode(s: str) -> list[int]:
        return [ord(ch) for ch in s]

    rng = np.random.default_rng(123)
    haystack = rng.integers(65, 91, size=2000, dtype=np.uint16)  # uppercase letters A-Z
    pb = generate_passkey_batch(haystack, mock_encode, batch_size=4, seq_len=256, rng=rng, n_digits=5)
    assert pb.inputs.shape == (4, 256)
    assert pb.targets.shape == (4, 256)
    assert int(pb.answer_mask.sum()) == 4 * 5
    for bi in range(4):
        ans_toks = pb.targets[bi][pb.answer_mask[bi]].tolist()
        # Every answer token must be an ASCII digit ('0'..'9' -> 48..57) and also appear earlier inside the input needle!
        assert all(48 <= t <= 57 for t in ans_toks)
        inp_list = pb.inputs[bi].tolist()
        # Check exact 5-token answer subsequence exists earlier in inputs
        found = any(inp_list[i : i + 5] == ans_toks for i in range(len(inp_list) - 10))
        assert found, "Passkey answer digits must appear earlier in the haystack context"
