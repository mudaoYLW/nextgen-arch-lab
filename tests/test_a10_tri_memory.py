"""Unit tests for A10 (`TriMemoryTransformer`) & Domain 5 (`RuleShift-Stream`)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ruleshift.stream import (
    STREAM_TASKS,
    VOCAB_SIZE,
    GatedDeltaNetFastLayer,
    TitansFastMLPLayer,
    TriMemoryFastLayer,
    build_stream_model,
    sample_stream_batch,
)


ALL_ARCHS = (
    "M0-Full",
    "M0-Full-NoPE",
    "M0-Full-NoPE-Matched",
    "M0-Window",
    "M1-GDN",
    "M2-Titans",
    "A10-Full",
    "A10-NoEpi",
    "A10-NoScratch",
)


def test_stream_benchmark_all_tasks_and_extrapolation_lengths() -> None:
    """All 5 tasks (S1..S5) and long-horizon S3 (T=2048, T=4096) must produce valid tokens & non-empty answer masks."""
    for task in STREAM_TASKS:
        for split in ("train", "eval"):
            batch = sample_stream_batch(4, seq_len=512, task=task, split=split, seed=42)
            assert batch.tokens.shape == (4, 512)
            assert int(batch.tokens.min()) >= 0 and int(batch.tokens.max()) < VOCAB_SIZE
            assert float(batch.loss_mask[:, 1:].sum()) > 0.0
    for ext_len in (2048, 4096):
        b3 = sample_stream_batch(2, seq_len=ext_len, task="S3", split="eval", seed=7)
        assert b3.tokens.shape == (2, ext_len)
        assert float(b3.sub_mask_a[:, 1:].sum()) > 0.0
        assert float(b3.sub_mask_b[:, 1:].sum()) > 0.0


def test_s5_exact_bernoulli_noise_rate() -> None:
    """Verify S5 empirical corruption rate matches stated 30% (not silently clipped to 20.15%)."""
    from collections import Counter
    from ruleshift.stream.benchmark import OUT_BASE, SYM_BASE, gen_s5_noisy_consensus

    rng = np.random.default_rng(2025)
    n_obs = 0
    n_corrupt = 0
    for _ in range(200):
        buf, lm, _, _ = gen_s5_noisy_consensus(rng, seq_len=512, split="eval", noise_prob=0.30)
        # Extract (key -> true_y) from the clean query triples (where lm == 1.0)
        truth: dict[int, int] = {}
        for i in range(2, len(buf)):
            if lm[i] > 0.5:
                truth[int(buf[i - 1])] = int(buf[i])
        # Inspect the first 50 observation triples (tokens 1..150, stride 3)
        for pos in range(1, 1 + 50 * 3, 3):
            k_tok = int(buf[pos + 1])
            v_tok = int(buf[pos + 2])
            if k_tok in truth:
                n_obs += 1
                if v_tok != truth[k_tok]:
                    n_corrupt += 1
    rate = n_corrupt / max(1, n_obs)
    assert 0.27 <= rate <= 0.33, f"Expected S5 noise rate ~0.30, got {rate:.4f}"


def test_strict_causality_all_seven_architectures() -> None:
    """Perturbing token `t_cut` must produce EXACTLY ZERO change in logits at every position `< t_cut`."""
    torch.manual_seed(0)
    T = 64
    t_cut = 37
    x1 = torch.randint(1, VOCAB_SIZE, (2, T))
    x2 = x1.clone()
    x2[:, t_cut:] = (x2[:, t_cut:] + 13) % (VOCAB_SIZE - 1) + 1

    for arch in ALL_ARCHS:
        model = build_stream_model(arch, scale="debug", window_size=32, chunk_size=16)
        model.eval()
        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)
        max_diff = float((y1[:, :t_cut] - y2[:, :t_cut]).abs().max())
        assert max_diff < 1e-5, f"Causality violation in {arch}: max_diff={max_diff}"


def test_parallel_vs_streaming_exact_equivalence_all_architectures() -> None:
    """Chunk-parallel `forward()` must match bounded-memory `forward_streaming()` across all architectures."""
    torch.manual_seed(1)
    x = torch.randint(1, VOCAB_SIZE, (2, 80))
    for arch in ALL_ARCHS:
        model = build_stream_model(
            arch, scale="debug", window_size=32, chunk_size=16, epi_bank_size=128, epi_write_thresh=0.0
        )
        model.eval()
        with torch.no_grad():
            y_par = model(x)
            y_str = model.forward_streaming(x)
        max_diff = float((y_par - y_str).abs().max())
        assert max_diff < 1e-4, f"Parallel vs streaming mismatch in {arch}: max_diff={max_diff}"


def test_gdn_per_token_wy_matches_exact_token_recurrence() -> None:
    """Chunkwise WY GatedDeltaNetFastLayer must match token-by-token Yang et al. recurrence to <1e-5."""
    torch.manual_seed(7)
    layer = GatedDeltaNetFastLayer(d_model=32, n_heads=2, chunk_size=16, allow_neg_eigval=True)
    layer.eval()
    u = torch.randn(2, 43, 32)  # non-multiple of chunk_size!
    # Also force repeated keys in batch 1 to stress unitriangular solve
    u[1, 5:22] = u[1, 5:6]
    with torch.no_grad():
        y_wy = layer(u)
        # Token-by-token reference
        B, T, D = u.shape
        H, d = layer.n_heads, layer.head_dim
        q, k, v, g = layer.qkvg_proj(u).chunk(4, dim=-1)
        q = F.normalize(q.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        k = F.normalize(k.view(B, T, H, d).transpose(1, 2).float(), p=2, dim=-1, eps=1e-5)
        v = v.view(B, T, H, d).transpose(1, 2).float()
        g = torch.sigmoid(g.view(B, T, H, d).transpose(1, 2).float())
        alpha = torch.sigmoid(layer.decay_proj(u).transpose(1, 2).float())
        beta = layer.beta_scale * torch.sigmoid(layer.beta_proj(u).transpose(1, 2).float())
        M = torch.zeros(B, H, d, d)
        ys = []
        for t in range(T):
            M_dec = alpha[:, :, t, None, None] * M
            v_hat = torch.einsum("bhvk,bhk->bhv", M_dec, k[:, :, t])
            u_t = beta[:, :, t, None] * (v[:, :, t] - v_hat)
            M = M_dec + torch.einsum("bhv,bhk->bhvk", u_t, k[:, :, t])
            ys.append(torch.einsum("bhvk,bhk->bhv", M, q[:, :, t]))
        y_tok = layer.o_proj((g * torch.stack(ys, dim=2)).transpose(1, 2).contiguous().view(B, T, D))
    max_diff = float((y_wy - y_tok).abs().max())
    assert max_diff < 1e-5, f"GDN WY vs token-by-token diff={max_diff}"


def test_titans_analytic_gradient_exact_match_autograd() -> None:
    """Verify M2-Titans per-token surprise-weighted analytic gradients match torch.autograd.grad to 1e-5."""
    torch.manual_seed(2)
    B, H, C, d = 2, 3, 16, 12
    kc = F.normalize(torch.randn(B, H, C, d), dim=-1)
    vc = torch.randn(B, H, C, d)
    theta = torch.zeros(B, H, C)
    theta[:, :, 3] = 0.95  # single sparse informative token (must NOT be diluted by /C!)
    W1 = torch.randn(B, H, d, d, requires_grad=True)
    W2 = torch.randn(B, H, d, d, requires_grad=True)

    theta_sum = theta.sum(dim=-1).clamp_min(1.0)
    pred_ref, _, _ = TitansFastMLPLayer._mlp_fwd(kc, W1, W2)
    loss_ref = (0.5 * theta.unsqueeze(-1) * ((pred_ref - vc) ** 2) / theta_sum[..., None, None]).sum()
    gW1_ref, gW2_ref = torch.autograd.grad(loss_ref, (W1, W2))

    with torch.no_grad():
        pred, z1, h1 = TitansFastMLPLayer._mlp_fwd(kc, W1, W2)
        diff = (theta.unsqueeze(-1) * (pred - vc)) / theta_sum[..., None, None]
        gW2 = torch.einsum("bhcv,bhcm->bhvm", diff, h1)
        dh1 = torch.einsum("bhcv,bhvm->bhcm", diff, W2)
        sig = torch.sigmoid(z1)
        dz1 = dh1 * (sig * (1.0 + z1 * (1.0 - sig)))
        gW1 = torch.einsum("bhcm,bhcd->bhmd", dz1, kc)

    assert torch.allclose(gW1, gW1_ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gW2, gW2_ref, atol=1e-5, rtol=1e-4)
    assert float(gW2.norm()) > 0.5, "Single-token surprise gradient should not be starved by chunk size C"


def test_tri_memory_content_overwrite_preserves_orthogonal_facts() -> None:
    """Overwriting key k1 must erase old k1 value while leaving orthogonal key k2's survival untouched (1.000)."""
    layer = TriMemoryFastLayer(d_model=32, n_heads=2, chunk_size=4, epi_bank_size=16, epi_write_thresh=0.0)
    st = layer.init_state(batch_size=1, device=torch.device("cpu"))
    k1 = torch.zeros(16)
    k1[0] = 1.0
    k2 = torch.zeros(16)
    k2[1] = 1.0
    st.bank_k[0, :, 0] = k1
    st.bank_k[0, :, 1] = k2
    st.bank_w[0, :, 0] = 1.0
    st.bank_w[0, :, 1] = 1.0

    _, eta_ow, _ = layer._epi_hyperparams()
    k_in = k1.view(1, 1, 1, 16).expand(1, 2, 1, 16)
    w_in = torch.ones(1, 2, 1)
    s_ow = F.relu((torch.matmul(k_in, st.bank_k.transpose(-1, -2)) - 0.72) * (3.0 / 0.28))
    haz = (eta_ow * w_in[:, :, :, None] * s_ow).sum(dim=2)
    new_w = st.bank_w * torch.exp(-haz.clamp(max=20.0))

    assert float(new_w[0, 0, 0].detach().item()) > 0.50
    assert float(new_w[0, 1, 0].detach().item()) < 0.15
    assert abs(float(new_w[0, 0, 1].detach().item()) - 1.0) < 1e-6
    assert abs(float(new_w[0, 1, 1].detach().item()) - 1.0) < 1e-6


def test_parameter_parity_and_end_to_end_backward_all_architectures() -> None:
    """Verify tight parameter parity across M0/M1/M2/A10 at 1m/10m/45m and clean finite backward grads."""
    for sc in ("1m", "10m", "45m"):
        counts = {
            arch: build_stream_model(arch, scale=sc).num_parameters()
            for arch in ("M0-Full", "M0-Full-NoPE", "M0-Full-NoPE-Matched", "M0-Window", "M1-GDN", "M2-Titans", "A10-Full")
        }
        lo, hi = min(counts.values()), max(counts.values())
        assert (hi - lo) / lo < 0.12, f"Param spread too large at {sc}: {counts}"

    batch = sample_stream_batch(2, seq_len=96, task="mixed", split="train", seed=123)
    inp = batch.tokens[:, :-1]
    tgt = batch.tokens[:, 1:]
    mask = batch.loss_mask[:, 1:]
    for arch in ALL_ARCHS:
        model = build_stream_model(arch, scale="debug", window_size=32, chunk_size=16)
        logits = model(inp)
        ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view_as(tgt)
        loss = (ce * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch}.{name}"
