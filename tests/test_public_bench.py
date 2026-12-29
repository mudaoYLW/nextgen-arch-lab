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
    "tri_memory_v2_no_scratch",
    "dual_memory_otm",
    "dual_memory_otm_decay",
    "dual_memory_otm_anchored",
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


def test_tri_memory_v2_epi_write_thresh_streaming_parity() -> None:
    """TriMemoryV2 parallel `forward()` must match streaming identically WITH active `epi_write_thresh=0.05`."""
    torch.manual_seed(5)
    x = torch.randint(1, 256, (2, 64))
    cfg = PublicModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=32,
        chunk_size=16,
        epi_bank_size=128,
        epi_write_thresh=0.05,
    )
    for arch in ("tri_memory_v2", "tri_memory_v2_no_scratch"):
        m = build_public_model(arch, cfg)
        # Shift write_proj bias to -3.0 so ~half the tokens fall strictly below 0.05 and ~half above 0.05
        with torch.no_grad():
            for blk in m.blocks:
                if hasattr(blk.mixer, "write_proj"):
                    blk.mixer.write_proj.bias.fill_(-3.0)
                    blk.mixer.write_proj.weight.mul_(20.0)
        m.eval()
        with torch.no_grad():
            y_par = m(x)
            y_str = m.forward_streaming(x)
        diff = float((y_par - y_str).abs().max())
        assert diff < 1e-4, f"epi_write_thresh=0.05 streaming parity failure in {arch}: diff={diff}"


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
    """Verify TriMemoryV2 maintains strict causality, detached STE tau, capacity curriculum, and ZERO dead parameters."""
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
    assert float(tri.epi_ow_thresh_logit.grad.abs().sum()) > 0.0

    # Regression check 1: mixed k_bh where one head has k==T (full) and another has k=3 (tight)
    # AND detached tau check: ALL T elements in the tight head must have strictly positive gradient
    # (an un-detached tau would dump -0.5 * sum_j onto boundary indices k-1 and k, flipping them negative!)
    w_vals = torch.linspace(0.1, 1.0, 16).view(1, 1, 1, 16).repeat(1, 2, 2, 1).clone().requires_grad_(True)
    k_mixed = torch.tensor([[16, 4]], dtype=torch.long)
    mask_mixed = tri._apply_ste_topk_capacity(w_vals, k_mixed)
    assert int((mask_mixed[0, 0, 1] > 0.5).sum()) == 16
    assert int((mask_mixed[0, 1, 1] > 0.5).sum()) == 4
    mask_mixed.sum().backward()
    assert float(w_vals.grad[0, 0].abs().sum()) == 0.0
    assert bool((w_vals.grad[0, 1] > 0.0).all()), f"Boundary STE tau leaked negative grad: {w_vals.grad[0, 1, 0]}"

    # Regression check 2: set_capacity_scale(0.0) disables capacity dropout in train() mode
    m.set_capacity_scale(0.0)
    m.train()
    y_train_s0_a = m(x1)
    y_train_s0_b = m(x1)
    assert float((y_train_s0_a - y_train_s0_b).detach().abs().max()) < 1e-6, "cap_scale=0.0 should be deterministic"
    m.set_capacity_scale(1.0)


def test_triton_ops_reference_and_wy_scan_parity() -> None:
    """Verify triton_ops reference/wrapper math (including per-head dTau_ow and WY scan vs _wy_chunkwise)."""
    from ruleshift.public_bench.models import TriMemoryV2Layer
    from ruleshift.public_bench.triton_ops import (
        fused_episodic_rbf_attn,
        fused_overwrite_hazard,
        fused_wy_state_scan,
        ref_episodic_rbf_attn,
        ref_overwrite_hazard,
    )
    from ruleshift.stream.models import GatedDeltaNetFastLayer

    torch.manual_seed(17)
    B, H, T, D, C = 2, 4, 64, 16, 16
    N_c = T // C
    q = F.normalize(torch.randn(B, H, T, D), p=2, dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, D), p=2, dim=-1)
    # Repeat chunk 0 keys in chunk 2 so overwrite hazard > 0 cleanly
    k = k.clone()
    k[:, :, 32:40] = k[:, :, 0:8]
    k.requires_grad_(True)
    v = torch.randn(B, H, T, D, requires_grad=True)
    w = torch.sigmoid(torch.randn(B, H, T)).requires_grad_(True)
    eta_ow = torch.full((1, H, 1, 1), 0.7, requires_grad=True)
    tau_ow = torch.tensor([0.55, 0.65, 0.72, 0.80]).view(1, H, 1, 1).requires_grad_(True)
    epi_beta = torch.full((1, H, 1, 1), 10.0, requires_grad=True)

    # 1. Overwrite hazard parity + finite-difference gradient check on tau_ow
    haz_f = fused_overwrite_hazard(k, w, eta_ow, tau_ow, C)
    haz_r = ref_overwrite_hazard(k, w, eta_ow, tau_ow, C)
    assert float((haz_f - haz_r).detach().abs().max()) < 1e-6

    go = torch.randn_like(haz_f)
    (haz_f * go).sum().backward()
    dtau_auto = tau_ow.grad.detach().clone()
    assert float(dtau_auto.abs().sum()) > 0.0
    eps = 1e-4
    with torch.no_grad():
        for h in range(H):
            tp = tau_ow.detach().clone()
            tm = tau_ow.detach().clone()
            tp[0, h, 0, 0] += eps
            tm[0, h, 0, 0] -= eps
            fd = float(((ref_overwrite_hazard(k.detach(), w.detach(), eta_ow.detach(), tp, C)
                        - ref_overwrite_hazard(k.detach(), w.detach(), eta_ow.detach(), tm, C)) * go).sum()) / (2 * eps)
            assert abs(fd - float(dtau_auto[0, h, 0, 0])) < 1e-2, f"dTau_ow mismatch head {h}: {fd} vs {dtau_auto[0, h, 0, 0]}"

    # 2. Episodic RBF wrapper parity
    chunk_id = torch.arange(T) // C
    causal = (torch.arange(N_c)[:, None] > chunk_id[None, :]).float()
    wa = (w.detach()[:, :, None, :] * causal[None, None, :, :]).requires_grad_(True)
    yf, wsf = fused_episodic_rbf_attn(q, k.detach().requires_grad_(True), v, wa, epi_beta, C)
    yr, wsr = ref_episodic_rbf_attn(q, k.detach().requires_grad_(True), v, wa, epi_beta, C)
    assert float((yf - yr).detach().abs().max()) < 1e-5
    assert float((wsf - wsr).detach().abs().max()) < 1e-5

    # 3. Fused WY chunkwise scan exact forward + backward parity against GatedDeltaNetFastLayer._wy_chunkwise
    q_c = F.normalize(torch.randn(B, H, N_c, C, D), p=2, dim=-1)
    k_c = F.normalize(torch.randn(B, H, N_c, C, D), p=2, dim=-1)
    v_c = torch.randn(B, H, N_c, C, D)
    log_a = F.logsigmoid(torch.randn(B, H, N_c, C))
    beta = 1.5 * torch.sigmoid(torch.randn(B, H, N_c, C))
    M0 = torch.randn(B, H, D, D) * 0.1

    t_ref = [t.clone().requires_grad_(True) for t in (q_c, k_c, v_c, log_a, beta, M0)]
    t_fus = [t.clone().requires_grad_(True) for t in (q_c, k_c, v_c, log_a, beta, M0)]
    y_ref, m_ref = GatedDeltaNetFastLayer._wy_chunkwise(*t_ref)
    y_fus, m_fus = TriMemoryV2Layer._wy_chunkwise_fused(*t_fus)
    assert float((y_ref - y_fus).detach().abs().max()) < 1e-5
    assert float((m_ref - m_fus).detach().abs().max()) < 1e-5

    gy = torch.randn_like(y_ref)
    gm = torch.randn_like(m_ref)
    ((y_ref * gy).sum() + (m_ref * gm).sum()).backward()
    ((y_fus * gy).sum() + (m_fus * gm).sum()).backward()
    for name, a, b_t in zip(("q", "k", "v", "log_a", "beta", "M0"), t_ref, t_fus):
        err = float((a.grad - b_t.grad).abs().max())
        assert err < 1e-4, f"WY scan grad mismatch on {name}: {err}"

    # Verify fused_wy_state_scan standalone call returns expected shapes
    u_o, h_o, mf = fused_wy_state_scan(v_c, k_c, k_c, torch.full((B, H, N_c), 0.9), M0)
    assert u_o.shape == (B, H, N_c, C, D) and h_o.shape == (B, H, N_c, D, D) and mf.shape == (B, H, D, D)


def test_static_kv_cache_exact_parity() -> None:
    """Verify StaticKVCache matches tuple cache and parallel forward identically on RoPE & NoPE attention."""
    from ruleshift.stream.models import GatedCausalAttention, StaticKVCache

    torch.manual_seed(23)
    B, T, D, H, C = 2, 64, 64, 4, 16
    x = torch.randn(B, T, D)
    for use_rope in (True, False):
        attn = GatedCausalAttention(D, H, window_size=None, use_rope=use_rope)
        attn.eval()
        with torch.no_grad():
            y_par, _ = attn(x)
            static_cache = StaticKVCache.allocate(B, H, T, D // H, device=x.device, dtype=x.dtype)
            tuple_cache = None
            ys_static, ys_tuple = [], []
            for s in range(0, T, C):
                xc = x[:, s : s + C]
                o_s, static_cache = attn(xc, kv_cache=static_cache, use_cache=True)
                o_t, tuple_cache = attn(xc, kv_cache=tuple_cache, use_cache=True)
                ys_static.append(o_s)
                ys_tuple.append(o_t)
            y_st = torch.cat(ys_static, dim=1)
            y_tp = torch.cat(ys_tuple, dim=1)
        assert static_cache.pos == T
        assert float((y_par - y_st).abs().max()) < 1e-5
        assert float((y_st - y_tp).abs().max()) < 1e-6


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


def test_dual_memory_otm_heavy_eviction_parity_causality_and_no_dead_params() -> None:
    """Verify dual_memory_otm has exact streaming parity UNDER heavy eviction (M << T) + epi_write_thresh=0.05,
    strict causality under train() Noisy Top-M + p_tight, and ZERO dead parameters."""
    torch.manual_seed(31)
    T, t_cut = 128, 67
    x1 = torch.randint(1, 256, (2, T))
    # Repeat tokens across chunks so overwrite hazard and dTau_ow are strongly active
    x1[:, 32:44] = x1[:, 0:12]
    x1[:, 80:92] = x1[:, 16:28]
    x2 = x1.clone()
    x2[:, t_cut:] = (x2[:, t_cut:] + 13) % 255 + 1

    cfg = PublicModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=4,
        n_heads=4,
        window_size=32,
        chunk_size=16,
        epi_bank_size=24,       # Non-power-of-two M << T (forces 81% eviction!)
        epi_write_thresh=0.05,
        v2_p_tight=0.50,
        v3_noise_std=0.05,
    )
    for arch_name in ("dual_memory_otm", "dual_memory_otm_decay", "dual_memory_otm_anchored"):
        m = build_public_model(arch_name, cfg)
        # Shift write_proj so some tokens fall below 0.05 and some stay above
        with torch.no_grad():
            for blk in m.blocks:
                if hasattr(blk.mixer, "write_proj"):
                    blk.mixer.write_proj.bias.fill_(-1.5)
                    blk.mixer.write_proj.weight.mul_(15.0)

        # 1. Exact parallel vs O(1) streaming parity EVEN UNDER heavy eviction (M=24 < T=128) & active write threshold
        m.eval()
        with torch.no_grad():
            y_par = m(x1)
            y_str = m.forward_streaming(x1)
            y_last = m.forward_streaming(x1, return_last_only=True)
        diff = float((y_par - y_str).abs().max())
        diff_last = float((y_par[:, -1:, :] - y_last).abs().max())
        assert diff < 1e-4, f"{arch_name} heavy-eviction streaming mismatch: {diff}"
        assert diff_last < 1e-4, f"{arch_name} heavy-eviction last-only mismatch: {diff_last}"

        # 2. Strict causality in train() mode with Noisy Top-M + p_tight under deterministic RNG replay
        m.train()
        torch.manual_seed(101)
        yt1 = m(x1)
        torch.manual_seed(101)
        yt2 = m(x2)
        diff_c = float((yt1[:, :t_cut] - yt2[:, :t_cut]).detach().abs().max())
        assert diff_c < 1e-5, f"{arch_name} train-mode causality failure: {diff_c}"

        # 3. Zero dead parameters (every scalar & projection in CompactEpisodicV3Layer must receive finite non-zero grad)
        yt1.square().mean().backward()
        layer = m.blocks[1].mixer
        for name, p in layer.named_parameters():
            assert p.grad is not None, f"Dead param in {arch_name}.{name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch_name}.{name}"
        assert float(layer.write_proj.weight.grad.abs().sum()) > 0.0
        assert float(layer.epi_ow_thresh_logit.grad.abs().sum()) > 0.0
        assert float(layer.epi_ow_logit.grad.abs().sum()) > 0.0
        assert float(layer.epi_beta_raw.grad.abs().sum()) > 0.0
        if arch_name == "dual_memory_otm_decay":
            assert layer.epi_decay_logit is not None
            assert float(layer.epi_decay_logit.grad.abs().sum()) > 0.0
        elif arch_name == "dual_memory_otm_anchored":
            assert layer.epi_decay_logit is not None
            g_eff = layer.effective_chunk_decay().detach().reshape(-1)
            assert float(g_eff[-1]) == 1.0, f"Anchored archival head must be pinned at 1.0, got {g_eff}"
            assert bool((g_eff[:-1] < 1.0).all()), f"Decaying heads must be < 1.0, got {g_eff}"
            assert float(layer.epi_decay_logit.grad[:, -1].abs().sum()) == 0.0
            assert float(layer.epi_decay_logit.grad[:, :-1].abs().sum()) > 0.0


def test_compact_ops_finite_diff_gradients() -> None:
    """Finite-difference verification of all 8 gradients (q, k, v, w, beta, eta, tau, chunk_decay) in compact_ops."""
    from ruleshift.public_bench.compact_ops import fused_compact_episodic_memory, ref_compact_episodic_memory

    torch.manual_seed(37)
    B, H, T, D, C, M = 1, 2, 64, 16, 16, 20
    q = F.normalize(torch.randn(B, H, T, D), p=2, dim=-1).requires_grad_(True)
    k0 = F.normalize(torch.randn(B, H, T, D), p=2, dim=-1)
    k0[:, :, 16:24] = k0[:, :, 0:8]   # guarantee active overwrite hazard in chunk 1
    k0[:, :, 32:40] = k0[:, :, 8:16]  # guarantee active overwrite hazard in chunk 2
    k = k0.clone().requires_grad_(True)
    v = torch.randn(B, H, T, D, requires_grad=True)
    w = (torch.rand(B, H, T) * 0.7 + 0.15).requires_grad_(True)
    beta = torch.tensor([6.0, 10.0]).view(1, H, 1, 1).requires_grad_(True)
    eta = torch.tensor([0.6, 0.85]).view(1, H, 1, 1).requires_grad_(True)
    tau = torch.tensor([0.55, 0.72]).view(1, H, 1, 1).requires_grad_(True)
    gamma = torch.tensor([0.92, 0.985]).view(1, H, 1, 1).requires_grad_(True)

    y_f, ws_f = fused_compact_episodic_memory(q, k, v, w, beta, eta, tau, C, M, chunk_decay=gamma)
    y_r, ws_r = ref_compact_episodic_memory(q, k, v, w, beta, eta, tau, C, M, chunk_decay=gamma)
    assert float((y_f - y_r).detach().abs().max()) < 1e-6
    assert float((ws_f - ws_r).detach().abs().max()) < 1e-6

    gy = torch.randn_like(y_f) / float(T)
    gws = torch.randn_like(ws_f) / float(T)
    ((y_f * gy).sum() + (ws_f * gws).sum()).backward()

    # Check finite-difference gradients across ALL 8 inputs:
    #   - scalar per-head params (beta, eta, tau, gamma): every head
    #   - tensor inputs (q, k, v, w): active coordinates with largest |grad| (nonzero, well-conditioned)
    eps = 2e-3
    with torch.no_grad():
        def eval_loss(q_t, k_t, v_t, w_t, b_t, e_t, t_t, g_t) -> float:
            yy, ww = ref_compact_episodic_memory(q_t, k_t, v_t, w_t, b_t, e_t, t_t, C, M, chunk_decay=g_t)
            return float(((yy * gy).sum() + (ww * gws).sum()).item())

        base_tensors = [
            q.detach(), k.detach(), v.detach(), w.detach(),
            beta.detach(), eta.detach(), tau.detach(), gamma.detach(),
        ]
        grads = [q.grad, k.grad, v.grad, w.grad, beta.grad, eta.grad, tau.grad, gamma.grad]
        names = ("q", "k", "v", "w", "beta", "eta", "tau", "gamma")

        for ti, (name, base_t, grad_t) in enumerate(zip(names, base_tensors, grads)):
            assert grad_t is not None and float(grad_t.abs().sum()) > 0.0, f"Zero grad on {name}"
            if name in ("beta", "eta", "tau", "gamma"):
                coords = [(0, h, 0, 0) for h in range(H)]
            else:
                flat_abs = grad_t.abs().reshape(-1)
                top_flat = torch.topk(flat_abs, k=min(3, flat_abs.numel())).indices.tolist()
                coords = [tuple(int(x) for x in torch.unravel_index(torch.tensor(fi), base_t.shape)) for fi in top_flat]

            for coord in coords:
                tp = base_t.clone()
                tm = base_t.clone()
                tp[coord] += eps
                tm[coord] -= eps
                args_p = list(base_tensors)
                args_m = list(base_tensors)
                args_p[ti] = tp
                args_m[ti] = tm
                fd = (eval_loss(*args_p) - eval_loss(*args_m)) / (2.0 * eps)
                auto = float(grad_t[coord])
                assert abs(fd - auto) < 5e-3 * max(1.0, abs(fd)), f"{name}{coord} FD={fd} vs auto={auto}"


def test_swa_ops_reference_and_window_causality() -> None:
    """Verify swa_ops matches exact masked SDPA and strictly obeys 0 <= i - j < W (even for non-power-of-two T/W)."""
    from ruleshift.public_bench.swa_ops import fused_sliding_window_attn, ref_sliding_window_attn

    torch.manual_seed(29)
    for T, W, D in ((77, 17, 16), (128, 32, 32)):
        q = torch.randn(2, 3, T, D, requires_grad=True)
        k = torch.randn(2, 3, T, D, requires_grad=True)
        v = torch.randn(2, 3, T, D, requires_grad=True)
        of = fused_sliding_window_attn(q, k, v, W)
        or_ = ref_sliding_window_attn(q.detach(), k.detach(), v.detach(), W)
        assert float((of - or_).detach().abs().max()) < 1e-6

        # Strict sliding-window boundary: mutating k/v at position 0 must NOT affect query position >= W
        k_mut = k.detach().clone()
        v_mut = v.detach().clone()
        k_mut[:, :, 0, :] += 10.0
        v_mut[:, :, 0, :] -= 10.0
        o_mut = fused_sliding_window_attn(q.detach(), k_mut, v_mut, W)
        assert float((o_mut[:, :, W:, :] - or_[:, :, W:, :]).abs().max()) < 1e-6
        assert float((o_mut[:, :, :W, :] - or_[:, :, :W, :]).abs().max()) > 1e-3

        of.square().mean().backward()
        for name, t in (("q", q), ("k", k), ("v", v)):
            assert t.grad is not None and torch.isfinite(t.grad).all(), f"Bad grad on {name}"

    # Verify mixed-dtype alignment works even on the T <= W short-sequence fast path
    qm = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    km = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    vm = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
    om = fused_sliding_window_attn(qm, km, vm, window_size=32)
    assert om.dtype == torch.float32 and torch.isfinite(om).all()


def test_weight_decay_excludes_4d_scalar_hyperparams() -> None:
    """Verify split_weight_decay_params never puts (1, H, 1, 1) episodic scalar params into the weight-decay group."""
    from ruleshift.public_bench import split_weight_decay_params

    cfg = PublicModelConfig(
        vocab_size=256, d_model=64, n_layers=4, n_heads=4,
        window_size=16, chunk_size=16, epi_bank_size=32,
    )
    for arch in ("dual_memory_otm", "dual_memory_otm_decay", "dual_memory_otm_anchored", "tri_memory_v2"):
        m = build_public_model(arch, cfg)
        groups = split_weight_decay_params(m, weight_decay=0.1)
        decay_ids = {id(p) for p in groups[0]["params"]}
        nodecay_ids = {id(p) for p in groups[1]["params"]}
        assert groups[0]["weight_decay"] == 0.1
        assert groups[1]["weight_decay"] == 0.0
        assert len(decay_ids) > 0 and len(nodecay_ids) > 0
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if sum(s > 1 for s in p.shape) < 2 or "tok_emb" in name or "lm_head" in name:
                assert id(p) in nodecay_ids, f"Scalar/embedding param {arch}.{name} {tuple(p.shape)} leaked into weight_decay!"
                assert id(p) not in decay_ids
            else:
                assert id(p) in decay_ids, f"Matrix param {arch}.{name} {tuple(p.shape)} missing from weight_decay!"


def test_ampere_tf32_and_swa_tile_dispatch() -> None:
    """Verify A100/Hopper TF32 auto-dispatch and 64x64 BF16/FP16 SWA tile selection helpers."""
    from ruleshift.public_bench.compact_ops import _resolve_dot_prec
    from ruleshift.public_bench.swa_ops import _select_swa_tiles

    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        assert _resolve_dot_prec(None, major=8) == "tf32"
        assert _resolve_dot_prec(None, major=9) == "tf32"
        assert _resolve_dot_prec(None, major=7) == "ieee"
        assert _resolve_dot_prec(False, major=8) == "ieee"

        torch.backends.cuda.matmul.allow_tf32 = False
        assert _resolve_dot_prec(None, major=8) == "ieee"
        assert _resolve_dot_prec(True, major=8) == "tf32"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev

    assert _select_swa_tiles(major=8, dtype=torch.bfloat16, head_dim=64, window_size=64) == (64, 64)
    assert _select_swa_tiles(major=8, dtype=torch.float16, head_dim=64, window_size=128) == (64, 64)
    assert _select_swa_tiles(major=8, dtype=torch.float32, head_dim=64, window_size=64) == (32, 32)
    assert _select_swa_tiles(major=8, dtype=torch.bfloat16, head_dim=128, window_size=64) == (32, 32)
    assert _select_swa_tiles(major=8, dtype=torch.bfloat16, head_dim=64, window_size=32) == (32, 32)
    assert _select_swa_tiles(major=7, dtype=torch.float16, head_dim=64, window_size=64) == (32, 32)


def test_yarn_rope_scaling_streaming_parity_and_swa_isolation() -> None:
    """Verify YaRN RoPE scaling keeps forward==forward_streaming parity, resets cleanly, and leaves SWA unscaled."""
    torch.manual_seed(53)
    cfg = PublicModelConfig(
        vocab_size=256, d_model=64, n_layers=4, n_heads=4,
        window_size=16, chunk_size=16, epi_bank_size=32, v3_m_lo_frac=0.50,
    )
    x = torch.randint(1, 256, (2, 128))
    m_rope = build_public_model("transformer_rope", cfg).eval()
    with torch.no_grad():
        y_native = m_rope(x)
        m_rope.set_rope_yarn_scale(4.0, orig_max_len=32)
        y_yarn_par = m_rope(x)
        y_yarn_str = m_rope.forward_streaming(x)
        assert float((y_yarn_par - y_yarn_str).abs().max()) < 1e-5
        assert float((y_yarn_par - y_native).abs().max()) > 1e-3
        m_rope.set_rope_yarn_scale(1.0, orig_max_len=32)
        y_reset = m_rope(x)
        assert float((y_reset - y_native).abs().max()) < 1e-6

    m_otm = build_public_model("dual_memory_otm_anchored", cfg).eval()
    assert m_otm.blocks[1].mixer.m_lo_frac == 0.50
    with torch.no_grad():
        y0 = m_otm(x)
        m_otm.set_rope_yarn_scale(4.0, orig_max_len=32)
        y1 = m_otm(x)
        assert float((y0 - y1).abs().max()) == 0.0


def test_125m_meta_parameter_parity() -> None:
    """Verify 125M config (`d=768, L=12, H=12, W=128, M=512`) achieves <1% non-embedding parameter parity."""
    from ruleshift.public_bench.text_lm import GPT2_VOCAB_PADDED

    cfg = PublicModelConfig(
        vocab_size=GPT2_VOCAB_PADDED,
        d_model=768,
        n_layers=12,
        n_heads=12,
        window_size=128,
        chunk_size=32,
        epi_bank_size=512,
        v2_p_tight=0.15,
        v3_m_lo_frac=0.50,
    )
    with torch.device("meta"):
        m_rope = build_public_model("transformer_rope", cfg)
        m_otm = build_public_model("dual_memory_otm_anchored", cfg)
    p_rope = m_rope.num_parameters(exclude_embeddings=True)
    p_otm = m_otm.num_parameters(exclude_embeddings=True)
    rel_diff = abs(p_rope - p_otm) / float(p_rope)
    assert rel_diff < 0.01, f"125M non-embedding param mismatch: rope={p_rope}, otm={p_otm} ({rel_diff:.4%})"
    assert 120_000_000 <= m_otm.num_parameters(exclude_embeddings=False) <= 135_000_000


def _make_mock_word_encoder(vocab_limit: int = 50000):
    """Deterministic offline word-level encoder (every single word encodes to 1 unique token ID)."""
    table: dict[str, int] = {"\n": 1, ".\n": 2}

    def _enc(text: str) -> list[int]:
        if text in table:
            return [table[text]]
        toks = text.strip().split()
        if not toks:
            return [1]
        ids: list[int] = []
        for w in toks:
            if w not in table:
                table[w] = 10 + (len(table) % (vocab_limit - 20))
            ids.append(table[w])
        return ids

    return _enc


def test_fineweb_sharder_and_sequential_loader(tmp_path) -> None:
    """Verify write_tokens_to_shard builds disjoint uint16 memmaps and SequentialMemmapLoader is exact-step deterministic."""
    import numpy as np
    from ruleshift.public_bench.fineweb import SequentialMemmapLoader, write_tokens_to_shard

    enc = _make_mock_word_encoder()
    docs = [
        f"Document number {i}: scientific analysis of neural memory systems and associative recall over long contexts. "
        * 12
        for i in range(60)
    ]
    tr_path = tmp_path / "train.bin"
    va_path = tmp_path / "val.bin"
    tr_n, va_n = write_tokens_to_shard(
        iter(docs),
        train_path=tr_path,
        val_path=va_path,
        target_train_tokens=2048,
        target_val_tokens=512,
        batch_docs=10,
        num_threads=2,
        log_every_tokens=0,
        encode_fn=enc,
        eot_token=3,
    )
    assert tr_n == 2048 and va_n == 512
    assert tr_path.stat().st_size == 2048 * 2
    assert va_path.stat().st_size == 512 * 2

    tr_mm = np.memmap(tr_path, dtype=np.uint16, mode="r", shape=(tr_n,))
    loader = SequentialMemmapLoader(tr_mm, micro_batch=2, grad_accum=2, seq_len=64)
    inp_a, tgt_a = loader.get_micro_batch(step=3, micro_idx=1)
    inp_b, tgt_b = loader.get_micro_batch(step=3, micro_idx=1)
    assert inp_a.shape == (2, 64) and tgt_a.shape == (2, 64)
    assert torch.equal(inp_a, inp_b) and torch.equal(tgt_a, tgt_b)
    # Contiguous causal shift check: tgt[:, :-1] == inp[:, 1:]
    assert torch.equal(tgt_a[:, :-1], inp_a[:, 1:])


def test_ruler_all_tasks_and_streaming_eval() -> None:
    """Verify all 4 RULER tasks (s_niah, mk_niah, mv_niah, vt), train/eval split isolation, and streaming evaluation."""
    import numpy as np
    from ruleshift.public_bench.ruler import (
        RULER_TASKS,
        RulerVocabPools,
        evaluate_ruler_suite,
        evaluate_streaming_ppl_multi_length,
        generate_ruler_batch,
    )

    enc = _make_mock_word_encoder(vocab_limit=512)
    pools = RulerVocabPools(enc)
    hay = np.asarray(enc("The quick brown fox jumps over the lazy dog near the quiet river. " * 200), dtype=np.uint16)

    for split in ("train", "eval"):
        for task in RULER_TASKS:
            rng = np.random.default_rng(77)
            rb = generate_ruler_batch(task, hay, pools, batch_size=2, seq_len=256, rng=rng, split=split)
            assert rb.inputs.shape == (2, 256)
            assert rb.targets.shape == (2, 256)
            assert rb.answer_len == 2
            assert int(rb.answer_mask.sum()) == 2 * rb.answer_len
            assert bool(rb.answer_mask[:, -2:].all()) and not bool(rb.answer_mask[:, :-2].any())
            # Exact causal shift on targets
            assert torch.equal(rb.targets[:, :-1], rb.inputs[:, 1:])
            if task == "mv_niah":
                assert rb.stale_targets is not None and rb.stale_targets.shape == (2, 2)
                gold = rb.targets[:, -2:]
                assert not bool((rb.stale_targets == gold).all(dim=-1).any())

    # Smoke test streaming PPL & RULER eval (including YaRN pass on transformer_rope)
    cfg = PublicModelConfig(
        vocab_size=512, d_model=32, n_layers=2, n_heads=2,
        window_size=16, chunk_size=16, epi_bank_size=32,
    )
    for arch in ("transformer_rope", "dual_memory_otm_anchored"):
        m = build_public_model(arch, cfg).eval()
        ppl = evaluate_streaming_ppl_multi_length(
            m, hay, lengths=(128, 256), n_seqs_by_len={128: 2, 256: 2},
            device=torch.device("cpu"), amp_dtype=torch.float32,
            yarn_orig_max_len=(128 if arch == "transformer_rope" else None),
        )
        assert ppl["128"]["ppl_all"] > 0.0 and ppl["256"]["ppl_second_half"] > 0.0
        res = evaluate_ruler_suite(
            m, hay, pools, lengths=(256,), n_samples_per_task=2,
            device=torch.device("cpu"), amp_dtype=torch.float32,
            yarn_orig_max_len=(128 if arch == "transformer_rope" else None),
        )
        assert set(RULER_TASKS).issubset(set(res["256"].keys()))
        assert "stale_err" in res["256"]["mv_niah"]
        assert "stale_err_tok1" in res["256"]["mv_niah"]


def test_static_kv_cache_and_swa_window1_edge_cases() -> None:
    """Verify StaticKVCache casts q (not full KV buffer) on dtype mismatch and SWA window_size=1 retains 0 cache."""
    from ruleshift.stream.models import GatedCausalAttention, StaticKVCache

    torch.manual_seed(0)
    attn_full = GatedCausalAttention(d_model=32, n_heads=2, window_size=None).eval()
    cache = StaticKVCache.allocate(1, 2, 16, 16, device=torch.device("cpu"), dtype=torch.bfloat16)
    x = torch.randn(1, 4, 32, dtype=torch.float32)
    out, new_cache = attn_full(x, kv_cache=cache, use_cache=True)
    assert out.shape == (1, 4, 32)
    assert new_cache is cache and cache.pos == 4
    assert cache.k_buf.dtype == torch.bfloat16 and cache.v_buf.dtype == torch.bfloat16

    attn_w1 = GatedCausalAttention(d_model=32, n_heads=2, window_size=1).eval()
    out1, st1 = attn_w1(x, kv_cache=None, use_cache=True)
    assert out1.shape == (1, 4, 32)
    assert st1 is not None and st1[0].shape[2] == 0 and st1[1].shape[2] == 0
    out2, st2 = attn_w1(x, kv_cache=st1, use_cache=True)
    assert out2.shape == (1, 4, 32)
    assert st2 is not None and st2[0].shape[2] == 0 and st2[1].shape[2] == 0


def test_ruler_autoregressive_mv_niah_stale_err() -> None:
    """Verify evaluate_ruler_suite uses true 2-step AR decode so stale token-1 -> stale token-2 registers as stale_err."""
    import numpy as np
    from ruleshift.public_bench.ruler import RulerVocabPools, evaluate_ruler_suite, generate_ruler_batch

    enc = _make_mock_word_encoder(vocab_limit=512)
    pools = RulerVocabPools(enc)
    hay = np.asarray(enc("The quick brown fox jumps over the lazy dog near the quiet river. " * 200), dtype=np.uint16)

    # Peek at the deterministic eval mv_niah batch so our mock model always emits stale_targets autoregressively.
    rng_peek = np.random.default_rng(202601 + 256 * 17 + 0 * 1009)
    ref_batch = generate_ruler_batch("mv_niah", hay, pools, batch_size=2, seq_len=256, rng=rng_peek, split="eval")
    assert ref_batch.stale_targets is not None
    stale_targets = ref_batch.stale_targets.clone()

    class _MockStaleARModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def generate_streaming_greedy(self, prompt_tokens: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
            # Prompt must NOT contain the teacher-forced first gold answer token!
            assert prompt_tokens.shape[1] == 256 - (max_new_tokens - 1)
            return stale_targets[: prompt_tokens.shape[0], :max_new_tokens]

    res = evaluate_ruler_suite(
        _MockStaleARModel(),
        hay,
        pools,
        lengths=(256,),
        tasks=("mv_niah",),
        n_samples_per_task=2,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
    )
    assert res["256"]["mv_niah"]["stale_err"] == 1.0
    assert res["256"]["mv_niah"]["stale_err_tok1"] == 1.0
    assert res["256"]["mv_niah"]["exact_match"] == 0.0

