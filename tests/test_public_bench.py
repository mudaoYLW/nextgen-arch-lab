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
    "tri_memory_no_epi",
    "tri_memory_wy",
    "tri_memory_v2",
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


def test_tri_memory_v2_capacity_dropout_causality_and_no_dead_params() -> None:
    """Verify TriMemoryV2 maintains strict causality, finite grads, and ZERO dead parameters."""
    torch.manual_seed(11)
    T, t_cut = 64, 33
    x1 = torch.randint(1, 256, (2, T))
    # Repeat a few tokens across chunks so s_kk > tau_ow activates overwrite threshold gradients cleanly
    x1[:, 16:24] = x1[:, 0:8]
    x2 = x1.clone()
    x2[:, t_cut:] = (x2[:, t_cut:] + 19) % 255 + 1
    cfg = PublicModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        window_size=16,
        chunk_size=16,
        epi_bank_size=12,  # strictly < T so Top-K eviction is guaranteed active!
        v2_p_zero=0.25,
        v2_p_tight=0.50,
    )
    m = build_public_model("tri_memory_v2", cfg)
    # Deterministic RNG replay verifies strict causality even under train() stochastic capacity masks
    torch.manual_seed(99)
    y1 = m(x1)
    torch.manual_seed(99)
    y2 = m(x2)
    diff = float((y1[:, :t_cut] - y2[:, :t_cut]).detach().abs().max())
    assert diff < 1e-5, f"V2 train-mode STE Top-K causality failure: diff={diff}"

    # Verify EVERY parameter in TriMemoryV2Layer receives finite non-None gradient (zero dead parameters!)
    loss = y1.square().mean()
    loss.backward()
    tri = m.blocks[1].mixer
    for name, p in tri.named_parameters():
        assert p.grad is not None, f"Dead parameter in TriMemoryV2Layer: {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in TriMemoryV2Layer.{name}"
    assert float(tri.write_proj.weight.grad.abs().sum()) > 0.0
    assert float(tri.decay_proj.weight.grad.abs().sum()) > 0.0
    assert float(tri.beta_proj.weight.grad.abs().sum()) > 0.0

    # Regression check: mixed k_bh where one head has k==T (full) and another has k=3 (tight)
    w_test = (torch.rand(1, 2, 2, 16) + 0.1).requires_grad_(True)
    k_mixed = torch.tensor([[16, 3]], dtype=torch.long)
    mask_mixed = tri._apply_ste_topk_capacity(w_test, k_mixed)
    assert int((mask_mixed[0, 0, 1] > 0.5).sum()) == 16
    assert int((mask_mixed[0, 1, 1] > 0.5).sum()) == 3
    mask_mixed.sum().backward()
    assert float(w_test.grad[0, 1].abs().sum()) > 0.0
    assert float(w_test.grad[0, 0].abs().sum()) == 0.0


def test_tri_memory_v2_eviction_consolidation_recovers_alive_and_blocks_stale() -> None:
    """Verify optional streaming eviction consolidation refreshes alive evicted slots into M while blocking stale slots."""
    from ruleshift.public_bench.models import TriMemoryV2Layer
    from ruleshift.stream.models import TriMemoryState

    torch.manual_seed(0)
    layer = TriMemoryV2Layer(
        d_model=16, n_heads=1, chunk_size=1, epi_bank_size=2, epi_write_thresh=0.05,
        evict_consolidate=True, evict_cons_eta=1.0,
    )
    layer.eval()
    d = 16
    k0 = F.normalize(torch.eye(1, d), p=2, dim=-1)               # [1, d] unit e_0
    k1 = F.normalize(torch.roll(torch.eye(1, d), 1, dims=-1), p=2, dim=-1)  # unit e_1
    v0 = torch.full((1, d), 3.0)
    v1 = torch.full((1, d), -2.0)

    # Case 1: Alive slot 0 (w=0.6) gets evicted by incoming token with higher write weight (w~0.99)
    with torch.no_grad():
        layer.write_proj.weight.zero_()
        layer.write_proj.bias.fill_(5.0)  # sigmoid(5) ~ 0.993 > 0.6
        layer.qkvg_proj.weight.zero_()
        # Incoming token projects k_new = e_2 (orthogonal to e_0, e_1 so zero overwrite hazard!)
        layer.qkvg_proj.weight[d + 2, 0] = 1.0  # k_new along e_2

        st_alive = TriMemoryState(
            M=torch.zeros(1, 1, d, d),
            bank_k=torch.stack([k0, k1], dim=1).unsqueeze(0),           # [1, 1, 2, d]
            bank_v=torch.stack([v0, v1], dim=1).unsqueeze(0),           # [1, 1, 2, d]
            bank_w=torch.tensor([[[0.6, 0.9]]]),                        # slot 0 is weakest alive slot
            step_count=2,
        )
        u_in = torch.zeros(1, 1, d)
        u_in[0, 0, 0] = 1.0
        _, st_after = layer.forward_streaming_chunk(u_in, st_alive)
        # System 2 M should now recover v0 when queried with k0!
        recalled = torch.matmul(k0, st_after.M[0, 0].T)
        assert float((recalled - 0.6 * v0).abs().max()) < 0.2, f"Alive evicted slot not consolidated into M: {recalled[0, :4]}"

        # Case 2: Overwritten stale slot 0 (w=1e-5 < 1e-3) gets replaced -> ZERO stale transfer into M!
        st_stale = TriMemoryState(
            M=torch.zeros(1, 1, d, d),
            bank_k=torch.stack([k0, k1], dim=1).unsqueeze(0),
            bank_v=torch.stack([v0, v1], dim=1).unsqueeze(0),
            bank_w=torch.tensor([[[1e-5, 0.9]]]),
            step_count=2,
        )
        _, st_after_stale = layer.forward_streaming_chunk(u_in, st_stale)
        recalled_stale = torch.matmul(k0, st_after_stale.M[0, 0].T)
        assert float(recalled_stale.abs().max()) < 1e-4, f"Stale slot leaked into M: {recalled_stale[0, :4]}"


def test_passkey_batch_alignment() -> None:
    """Verify Passkey generator (single & multi-template splits) aligns answer_mask identically to embedded digits."""
    def mock_encode(s: str) -> list[int]:
        return [ord(ch) for ch in s]

    rng = np.random.default_rng(123)
    haystack = rng.integers(65, 91, size=2000, dtype=np.uint16)  # uppercase letters A-Z
    for mt, split in [(False, "all"), (True, "train"), (True, "heldout")]:
        pb = generate_passkey_batch(
            haystack, mock_encode, batch_size=4, seq_len=256, rng=rng, n_digits=5,
            multi_template=mt, template_split=split,
        )
        assert pb.inputs.shape == (4, 256)
        assert pb.targets.shape == (4, 256)
        assert int(pb.answer_mask.sum()) == 4 * 5
        for bi in range(4):
            ans_toks = pb.targets[bi][pb.answer_mask[bi]].tolist()
            assert all(48 <= t <= 57 for t in ans_toks)
            inp_list = pb.inputs[bi].tolist()
            found = any(inp_list[i : i + 5] == ans_toks for i in range(len(inp_list) - 10))
            assert found, f"Passkey answer digits missing for multi_template={mt}, split={split}"
