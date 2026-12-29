"""Comprehensive Verification Suite for Context-RoPE + Iso-State Wide-Key Rectangular Anchored GDN.

Verifies all 4 arms (`gdn_s45_conv`, `gdn_ctx_add`, `cr_gdn_wide`, `cr_gdn_pure`) across Stage A1
(`d=64, W=12, iso=True`) and Stage A2 (`d=128, W=72, iso=False`):
  1. Exact rectangular `_wy_chunkwise_rect` vs sequential token-by-token recurrence (`< 1e-6`).
  2. Context-RoPE `SO(2)^{d_k/2}` exact norm-1 isometry (`< 1e-6`), same-context invariance (`< 1e-6`),
     lag-1 causality at `t=0` (`c_{-1}=0 -> phi_0=0`), and cross-context orthogonality / BWT retention.
  3. Exact zero-decay conservation (`alpha === 1.0`) on archived heads vs learned decay heads.
  4. Exact `0.0` causality & parallel vs streaming parity (`< 1e-5`) across `C in {1, 3, 7, 8, 17}`.
  5. Step-0 zero dead params (FP32 & BF16 autocast + `.to(bfloat16)`), clean `WD=0` split, zero aux loss.
  6. Strict Iso-State (`<= 6,016` A1, `<= 46,848` A2), exact live state counting, `< 5%` param parity.
  7. CPU median-of-5 wall-clock speed check (`cr_gdn_wide` & `cr_gdn_pure` `<= 1.35x` `gdn_hybrid`).
"""

from __future__ import annotations

import statistics
import time

import pytest
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_a.benchmarks import (
    CONTINUAL_VOCAB_SIZE,
    IGNORE_INDEX,
    OVERWRITE_VOCAB_SIZE,
    generate_nonprefix_overwrite_batch,
)
from ruleshift.phase8.track_a.flagships import (
    ContextRoPEGDNLayer,
    FlagshipModelConfig,
    build_flagship_model,
    clone_flagship_state_tree,
    count_flagship_live_state_floats,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.flagships.context_rope_gdn import (
    _apply_context_rope,
    _wy_chunkwise_rect,
)
from ruleshift.phase8.track_a.models import TrackAModelConfig, build_track_a_model
from ruleshift.phase8.track_a.stage2.arc1d_data import load_official_1d_arc
from ruleshift.phase8.track_a.stage2.continual_stream import (
    ARC_VOCAB_SIZE,
    STAGE2_WINDOW_SIZE,
    generate_stage2_train_batch,
)


CR_GDN_ARMS: tuple[str, ...] = (
    "gdn_s45_conv",
    "gdn_ctx_add",
    "cr_gdn_wide",
    "cr_gdn_pure",
)

STAGE_CONFIGS = [
    ("A1", 64, 12, OVERWRITE_VOCAB_SIZE, True, 6016, 1600),
    ("A2", 128, STAGE2_WINDOW_SIZE, ARC_VOCAB_SIZE, False, 46848, 5248),
]


# ---------------------------------------------------------------------------
# 1. Exact Rectangular `_wy_chunkwise_rect` vs Sequential Recurrence (< 1e-6)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("H,d_k,d_v,N_c,C", [(2, 32, 16, 3, 8), (2, 64, 32, 2, 7), (4, 16, 16, 4, 5), (3, 24, 12, 2, 11)])
def test_wy_chunkwise_rect_exact_sequential_parity(H: int, d_k: int, d_v: int, N_c: int, C: int) -> None:
    torch.manual_seed(101 + d_k + C)
    B, T = 2, N_c * C
    q = F.normalize(torch.randn(B, H, T, d_k), p=2, dim=-1)
    k = F.normalize(torch.randn(B, H, T, d_k), p=2, dim=-1)
    v = torch.randn(B, H, T, d_v)
    log_a = F.logsigmoid(torch.randn(B, H, T) + 2.5)
    # Pin head 0 to exact zero-decay (log_a === 0.0) to test mixed archived + decaying heads
    log_a[:, 0, :] = 0.0
    beta = torch.sigmoid(torch.randn(B, H, T))
    M0 = torch.randn(B, H, d_v, d_k) * 0.25

    # Naive sequential token-by-token recurrence
    M_seq = M0.clone()
    ys_seq = []
    for t in range(T):
        at = torch.exp(log_a[:, :, t])[..., None, None]
        bt = beta[:, :, t][..., None]
        kt = k[:, :, t]  # [B, H, d_k]
        vt = v[:, :, t]  # [B, H, d_v]
        qt = q[:, :, t]  # [B, H, d_k]
        pred = torch.matmul(M_seq, kt.unsqueeze(-1)).squeeze(-1)  # [B, H, d_v]
        M_seq = at * M_seq + torch.matmul((bt * (vt - at.squeeze(-1) * pred)).unsqueeze(-1), kt.unsqueeze(-2))
        ys_seq.append(torch.matmul(M_seq, qt.unsqueeze(-1)).squeeze(-1))
    y_seq = torch.stack(ys_seq, dim=2)

    y_wy, M_wy = _wy_chunkwise_rect(
        q.view(B, H, N_c, C, d_k),
        k.view(B, H, N_c, C, d_k),
        v.view(B, H, N_c, C, d_v),
        log_a.view(B, H, N_c, C),
        beta.view(B, H, N_c, C),
        M0.clone(),
    )
    assert float((y_wy - y_seq).abs().max().item()) < 1e-6
    assert float((M_wy - M_seq).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 2. Context-RoPE SO(2)^{d_k/2} Isometry, Invariance, Causality, Orthogonality
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d_k", [16, 32, 64])
def test_context_rope_exact_isometry_and_same_context_invariance(d_k: int) -> None:
    torch.manual_seed(202 + d_k)
    q_hat = F.normalize(torch.randn(3, 2, 19, d_k), p=2, dim=-1)
    k_hat = F.normalize(torch.randn(3, 2, 19, d_k), p=2, dim=-1)
    phi_a = torch.randn(3, 2, 19, d_k // 2) * 5.0
    phi_b = torch.randn(3, 2, 19, d_k // 2) * 5.0

    # Exact unit-norm preservation (isometry) in FP32 and under BF16 autocast
    q_rot = _apply_context_rope(q_hat, phi_a)
    k_rot = _apply_context_rope(k_hat, phi_a)
    assert q_rot.dtype == torch.float32
    assert float((q_rot.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((k_rot.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        q_rot_bf = _apply_context_rope(q_hat.to(torch.bfloat16), phi_a.to(torch.bfloat16))
    assert q_rot_bf.dtype == torch.float32
    assert float((q_rot_bf.norm(dim=-1) - q_hat.to(torch.bfloat16).float().norm(dim=-1)).abs().max().item()) < 1e-6

    # Exact same-context inner-product invariance: (R(phi) q)^T (R(phi) k) == q^T k
    dot_raw = (q_hat * k_hat).sum(dim=-1)
    dot_same = (q_rot * k_rot).sum(dim=-1)
    assert float((dot_same - dot_raw).abs().max().item()) < 1e-6

    # Cross-context orthogonality on identical raw keys: E[|(R(phi_a) k)^T (R(phi_b) k)|] << 1
    k_rot_b = _apply_context_rope(k_hat, phi_b)
    cross_overlap = (k_rot * k_rot_b).sum(dim=-1).abs().mean().item()
    assert cross_overlap < 0.30, f"Expected cross-context orthogonality, got mean |dot|={cross_overlap:.4f}"


def test_context_rope_multiworld_zero_forgetting_vs_additive_ctx() -> None:
    """Verify Context-RoPE + Wide-Key (d_k=32, d_v=16) + Zero-Decay eliminates additive +0.50 overlap."""
    torch.manual_seed(209)
    d_k, d_v, n_items = 32, 16, 4
    # Orthonormal base keys in first half-space so R(0)k and R(pi/2)k span disjoint orthogonal subspaces!
    q_orth, _ = torch.linalg.qr(torch.randn(d_k // 2, n_items))
    raw_k_orth = torch.cat([q_orth.T, torch.zeros(n_items, d_k // 2)], dim=-1)  # [4, 32], unit orthonormal
    v_w0 = F.normalize(torch.randn(n_items, d_v), p=2, dim=-1)
    v_w1 = F.normalize(torch.randn(n_items, d_v), p=2, dim=-1)

    # Exact SO(2) phase separation: phi_0 = 0, phi_1 = pi/2 => (R(phi_0) k_i)^T (R(phi_1) k_j) === 0.0!
    phi0 = torch.zeros(n_items, d_k // 2)
    phi1 = torch.full((n_items, d_k // 2), 0.5 * 3.141592653589793)
    k0 = _apply_context_rope(raw_k_orth, phi0)
    k1 = _apply_context_rope(raw_k_orth, phi1)
    assert float(torch.matmul(k0, k1.T).abs().max().item()) < 1e-6

    # Write W0 then overwrite with W1 on the EXACT SAME raw entity keys (alpha=1.0, beta=1.0): 100% W0 retention!
    M_rope = torch.zeros(1, 1, d_v, d_k)
    for kw, vw in ((k0, v_w0), (k1, v_w1)):
        _, M_rope = _wy_chunkwise_rect(
            kw.view(1, 1, 1, n_items, d_k), kw.view(1, 1, 1, n_items, d_k),
            vw.view(1, 1, 1, n_items, d_v), torch.zeros(1, 1, 1, n_items), torch.ones(1, 1, 1, n_items), M_rope,
        )
    cos_w0_exact = float(F.cosine_similarity(torch.matmul(k0, M_rope[0, 0].T), v_w0, dim=-1).mean().item())
    cos_w1_exact = float(F.cosine_similarity(torch.matmul(k1, M_rope[0, 0].T), v_w1, dim=-1).mean().item())
    assert cos_w0_exact > 0.9999 and cos_w1_exact > 0.9999

    # Contrast with additive context at d_k=16 (norm(k + c_w)): irreducible +0.50 cross-world overlap degrades W0!
    q16, _ = torch.linalg.qr(torch.randn(16, n_items + 2))
    raw_k16 = q16[:, :n_items].T
    c0, c1 = q16[:, n_items : n_items + 1].T, q16[:, n_items + 1 : n_items + 2].T
    ka0, ka1 = F.normalize(raw_k16 + c0, p=2, dim=-1), F.normalize(raw_k16 + c1, p=2, dim=-1)
    assert abs(float((ka0 * ka1).sum(dim=-1).mean().item()) - 0.5) < 1e-5
    M_add = torch.zeros(1, 1, d_v, 16)
    for kw, vw in ((ka0, v_w0), (ka1, v_w1)):
        kw2 = kw.view(1, 1, 1, n_items, 16).repeat(1, 1, 2, 1, 1)
        vw2 = vw.view(1, 1, 1, n_items, d_v).repeat(1, 1, 2, 1, 1)
        _, M_add = _wy_chunkwise_rect(kw2, kw2, vw2, torch.zeros(1, 1, 2, n_items), torch.full((1, 1, 2, n_items), 0.95), M_add)
    cos_w0_add = float(F.cosine_similarity(torch.matmul(ka0, M_add[0, 0].T), v_w0, dim=-1).mean().item())
    assert cos_w0_exact > cos_w0_add + 0.30, f"Context-RoPE ({cos_w0_exact:.4f}) should dominate additive ({cos_w0_add:.4f})"

    # Also verify 3-world random-phase Context-RoPE beats additive context on W0 retention
    raw_rand = F.normalize(torch.randn(n_items, d_k), p=2, dim=-1)
    v_worlds = [F.normalize(torch.randn(n_items, d_v), p=2, dim=-1) for _ in range(3)]
    phis = [torch.randn(1, d_k // 2) * 3.14159 for _ in range(3)]
    M_r3 = torch.zeros(1, 1, d_v, d_k)
    for w_idx in range(3):
        kw = _apply_context_rope(raw_rand, phis[w_idx].expand(n_items, -1)).view(1, 1, 1, n_items, d_k).repeat(1, 1, 2, 1, 1)
        vw = v_worlds[w_idx].view(1, 1, 1, n_items, d_v).repeat(1, 1, 2, 1, 1)
        _, M_r3 = _wy_chunkwise_rect(kw, kw, vw, torch.zeros(1, 1, 2, n_items), torch.full((1, 1, 2, n_items), 0.95), M_r3)
    q_r0 = _apply_context_rope(raw_rand, phis[0].expand(n_items, -1))
    pred_r0 = torch.matmul(q_r0, M_r3[0, 0].T)
    acc_r0 = float((torch.matmul(F.normalize(pred_r0, dim=-1), v_worlds[0].T).argmax(dim=-1) == torch.arange(n_items)).float().mean().item())
    assert acc_r0 == 1.0, f"Expected 100% 3-world W0 retrieval accuracy, got {acc_r0:.2f}"


@pytest.mark.parametrize("arch", ("cr_gdn_wide", "cr_gdn_pure"))
def test_context_rope_lag1_causality_and_clean_t0(arch: str) -> None:
    torch.manual_seed(215)
    cfg = FlagshipModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, iso_state=True)
    lay = build_flagship_model(arch, cfg).blocks[1].mixer
    assert isinstance(lay, ContextRoPEGDNLayer)
    lay.eval()

    # At t=0, c_{-1} == 0 => RMSNorm(0) == 0 => phi_0 === 0.0 (identity rotation)
    u = torch.randn(2, 16, 64)
    st0 = lay.init_state(2, u.device)
    assert st0.c is not None and float(st0.c.abs().max().item()) == 0.0
    with torch.no_grad():
        c_tilde0 = lay.ctx_norm(st0.c)  # type: ignore[misc]
        phi0 = lay.phi_proj(c_tilde0)   # type: ignore[misc]
    assert float(phi0.abs().max().item()) == 0.0

    # Strict lag-1 context causality: changing u[:, t] does NOT alter z_prev[:, :t+1]
    u2 = u.clone()
    u2[:, 7:] = torch.randn_like(u2[:, 7:])
    with torch.no_grad():
        from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import _gated_ema_scan_logspace

        r1, x1 = lay.rho_proj(u).squeeze(-1).float(), lay.ctx_down(u).float()    # type: ignore[misc]
        r2, x2 = lay.rho_proj(u2).squeeze(-1).float(), lay.ctx_down(u2).float()  # type: ignore[misc]
        zp1, _, _ = _gated_ema_scan_logspace(F.logsigmoid(r1), torch.sigmoid(-r1).unsqueeze(-1) * x1, st0.c)
        zp2, _, _ = _gated_ema_scan_logspace(F.logsigmoid(r2), torch.sigmoid(-r2).unsqueeze(-1) * x2, st0.c)
    # Position 7 reads c_6, which depends ONLY on u[:, :7] => exact 0.0 diff through index 7 inclusive!
    assert float((zp1[:, :8] - zp2[:, :8]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Exact Zero-Decay Conservation on Archived Heads (`alpha === 1.0`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch,expected_archived", [("cr_gdn_wide", [0]), ("cr_gdn_pure", [0, 1])])
def test_zero_decay_conservation_on_archived_heads(arch: str, expected_archived: list[int]) -> None:
    torch.manual_seed(303)
    cfg = FlagshipModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, iso_state=True)
    lay = build_flagship_model(arch, cfg).blocks[1].mixer
    assert isinstance(lay, ContextRoPEGDNLayer)
    lay.eval()

    # Check exact structural archive count & zero dead alpha_proj channels
    assert lay.n_archive == len(expected_archived)
    if arch == "cr_gdn_pure":
        assert lay.alpha_proj is None
    else:
        assert lay.alpha_proj is not None and lay.alpha_proj.out_features == lay.H_mem - lay.n_archive

    # Step 1: populate M with random tokens
    st = lay.init_state(2, torch.device("cpu"))
    with torch.no_grad():
        _, st = lay.forward_streaming_chunk(torch.randn(2, 16, 64), st)
    M_snap = st.M.clone()
    assert float(M_snap.abs().max().item()) > 1e-3

    # Step 2: suppress writes (beta -> 0 via eta_proj = 0, bias = -60) and increase decay rate on non-archived heads
    with torch.no_grad():
        lay.eta_proj.weight.zero_()
        lay.eta_proj.bias.fill_(-60.0)
        if lay.alpha_proj is not None:
            lay.alpha_proj.weight.zero_()
            lay.alpha_proj.bias.fill_(0.0)  # alpha = 0.5 per token on decaying head!
        _, st_after = lay.forward_streaming_chunk(torch.randn(2, 32, 64), st)

    for h in range(lay.H_mem):
        diff = float((st_after.M[:, h] - M_snap[:, h]).abs().max().item())
        if h in expected_archived:
            assert diff < 1e-6, f"{arch} archived head {h} decayed! diff={diff:.3e}"
        else:
            ratio = float(st_after.M[:, h].norm().item() / M_snap[:, h].norm().clamp_min(1e-8).item())
            assert ratio < 1e-4, f"{arch} decaying head {h} failed to decay! ratio={ratio:.3e}"


def test_four_arm_exact_structural_isolation() -> None:
    cfg_a1 = FlagshipModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, iso_state=True)
    cfg_a2 = FlagshipModelConfig(vocab_size=64, d_model=128, n_layers=4, n_heads=4, iso_state=False)

    l_s45 = build_flagship_model("gdn_s45_conv", cfg_a1).blocks[1].mixer
    l_add_iso = build_flagship_model("gdn_ctx_add", cfg_a1).blocks[1].mixer
    l_add_a2 = build_flagship_model("gdn_ctx_add", cfg_a2).blocks[1].mixer
    l_wide = build_flagship_model("cr_gdn_wide", cfg_a1).blocks[1].mixer
    l_pure = build_flagship_model("cr_gdn_pure", cfg_a1).blocks[1].mixer
    assert all(isinstance(x, ContextRoPEGDNLayer) for x in (l_s45, l_add_iso, l_add_a2, l_wide, l_pure))

    assert (l_s45.H_mem, l_s45.d_k, l_s45.d_v, l_s45.use_short_conv, l_s45.ctx_mode, l_s45.n_archive) == (4, 16, 16, True, "none", 0)
    assert l_s45.rho_proj is None and l_s45.phi_proj is None and l_s45.alpha_proj is not None
    assert torch.allclose(l_s45.alpha_proj.bias, torch.full((4,), 4.5))
    assert torch.allclose(l_s45.eta_proj.bias, torch.full((4,), -0.5))

    assert (l_add_iso.H_mem, l_add_iso.n_groups, l_add_iso.use_short_conv, l_add_iso.ctx_mode, l_add_iso.n_archive) == (4, 1, False, "add", 0)
    assert (l_add_a2.H_mem, l_add_a2.n_groups, l_add_a2.ctx_rank) == (4, 2, 32)
    assert l_add_iso.conv_q is None and l_add_iso.phi_proj is None and l_add_iso.q_ctx_proj is not None

    assert (l_wide.H_mem, l_wide.d_k, l_wide.d_v, l_wide.use_short_conv, l_wide.ctx_mode, l_wide.n_archive, l_wide.n_decay) == (2, 32, 16, True, "rope", 1, 1)
    assert l_wide.phi_proj is not None and l_wide.phi_proj.bias is None and l_wide.q_ctx_proj is None
    assert (l_pure.H_mem, l_pure.d_k, l_pure.d_v, l_pure.use_short_conv, l_pure.ctx_mode, l_pure.n_archive, l_pure.n_decay) == (2, 32, 16, True, "rope", 2, 0)
    assert l_pure.alpha_proj is None and l_pure.phi_proj is not None and l_pure.phi_proj.bias is None


# ---------------------------------------------------------------------------
# 4. Exact 0.0 Causality & Parallel vs Streaming Parity Across C in {1,3,7,8,17}
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage,d_model,window_size,vocab_size,iso_state,_cap,_lcap", STAGE_CONFIGS)
@pytest.mark.parametrize("arch", CR_GDN_ARMS)
def test_causality_and_streaming_parity_across_chunk_sizes(
    stage: str, d_model: int, window_size: int, vocab_size: int, iso_state: bool, _cap: int, _lcap: int, arch: str
) -> None:
    torch.manual_seed(404)
    cfg = FlagshipModelConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4,
        window_size=window_size, chunk_size=8, iso_state=iso_state,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    # Exact 0.0 causality at multiple cut points (t=0, chunk boundary, mid-chunk)
    x1 = torch.randint(0, vocab_size, (2, 32))
    for cut_k in (1, 8, 16, 21):
        x2 = x1.clone()
        x2[:, cut_k:] = (x2[:, cut_k:] + 5) % vocab_size
        with torch.no_grad():
            diff = float((model(x1)[:, :cut_k] - model(x2)[:, :cut_k]).abs().max().item())
        assert diff == 0.0, f"{stage} {arch} causality leak at cut_k={cut_k}: {diff:.3e}"

    # Exact parallel vs streaming parity (< 1e-5) across C in {1, 3, 7, 8, 17} on ragged T=41
    x = torch.randint(0, vocab_size, (2, 41))
    with torch.no_grad():
        y_par = model(x)
        for C_stream in (1, 3, 7, 8, 17):
            y_str, st = model.forward_streaming(x, chunk_size=C_stream, return_state=True)
            err = float((y_par - y_str).abs().max().item())
            assert err < 1e-5, f"{stage} {arch} C={C_stream} streaming parity err={err:.3e}"
            # Verify clone immutability on C=7
            if C_stream == 7:
                snap = clone_flagship_state_tree(st)
                xt_a = torch.randint(0, vocab_size, (2, 9))
                xt_b = torch.randint(0, vocab_size, (2, 9))
                oa1, _ = model.forward_streaming_step(xt_a, st, chunk_size=5)
                _, _ = model.forward_streaming_step(xt_b, snap, chunk_size=5)
                oa2, _ = model.forward_streaming_step(xt_a, clone_flagship_state_tree(st), chunk_size=5)
                assert float((oa1 - oa2).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Step-0 Zero Dead Params (FP32 & BF16), Pure BF16 Cast, WD=0, Zero Aux
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage,d_model,window_size,vocab_size,iso_state,_cap,_lcap", STAGE_CONFIGS)
@pytest.mark.parametrize("arch", CR_GDN_ARMS)
@pytest.mark.parametrize("bf16", [False, True])
def test_step0_zero_dead_params_bf16_and_wd_split(
    stage: str, d_model: int, window_size: int, vocab_size: int, iso_state: bool, _cap: int, _lcap: int, arch: str, bf16: bool
) -> None:
    torch.manual_seed(505)
    if stage == "A1":
        batch = generate_nonprefix_overwrite_batch(2, seq_len=128, num_kv_pairs=10, seed=505)
    else:
        corpus = load_official_1d_arc()
        batch = generate_stage2_train_batch(2, corpus=corpus, max_seq_len=128, seed=505)

    cfg = FlagshipModelConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4,
        window_size=window_size, chunk_size=8, iso_state=iso_state,
    )
    model = build_flagship_model(arch, cfg)
    model.train()

    # Zero aux loss & capacity_scale no-op
    model.set_capacity_scale(0.5)
    aux = model.aux_probe_loss()
    assert aux.shape == () and float(aux.item()) == 0.0 and not aux.requires_grad

    # Clean WD=0 split on all 1D/bias/norm/emb params
    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    for name, p in model.named_parameters():
        if p.requires_grad and (sum(s > 1 for s in p.shape) < 2 or any(t in name for t in ("norm", "bias", "tok_emb"))):
            assert id(p) in nodecay_ids, f"{arch} expected WD=0 on {name}"

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
        logits = model(batch.inputs)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss), f"{stage} {arch} (bf16={bf16}) non-finite loss"
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{stage} {arch} (bf16={bf16}) bad grad: {name}"
            assert float(p.grad.abs().sum().item()) > 0.0, f"{stage} {arch} (bf16={bf16}) DEAD (0.0) grad: {name}"

    # Pure .to(torch.bfloat16) cast keeps FP32 M & c streaming state and finite outputs
    if bf16 and stage == "A1":
        m_bf = build_flagship_model(arch, cfg).to(torch.bfloat16).eval()
        with torch.no_grad():
            y_bf, st_bf = m_bf.forward_streaming(batch.inputs[:, :32], chunk_size=7, return_state=True)
        assert torch.isfinite(y_bf).all()
        assert st_bf[1].M.dtype == torch.float32
        if st_bf[1].c is not None:
            assert st_bf[1].c.dtype == torch.float32


# ---------------------------------------------------------------------------
# 6. Strict Iso-State & Parameter Parity (< 5% vs gdn_hybrid)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage,d_model,window_size,vocab_size,iso_state,iso_cap,layer_cap", STAGE_CONFIGS)
@pytest.mark.parametrize("arch", CR_GDN_ARMS)
def test_strict_iso_state_and_param_parity(
    stage: str, d_model: int, window_size: int, vocab_size: int, iso_state: bool, iso_cap: int, layer_cap: int, arch: str
) -> None:
    ref_cfg = TrackAModelConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4,
        window_size=window_size, chunk_size=8, iso_state=iso_state,
    )
    gdn = build_track_a_model("gdn_hybrid", ref_cfg)
    p_gdn = gdn.num_parameters(exclude_embeddings=True)
    p_rope = build_track_a_model("transformer_rope", ref_cfg).num_parameters(exclude_embeddings=True)

    cfg = FlagshipModelConfig(
        vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4,
        window_size=window_size, chunk_size=8, iso_state=iso_state,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()
    p_ne = model.num_parameters(exclude_embeddings=True)
    assert abs(p_ne - p_gdn) / float(p_gdn) < 0.05
    assert abs(p_ne - p_rope) / float(p_rope) < 0.05
    if stage == "A1":
        # Zero d_ff modification on Stage A1 across all 4 arms!
        assert model.blocks[1].ffn.w_down.in_features == gdn.blocks[1].ffn.w_down.in_features

    x = torch.randint(1, vocab_size, (1, 128))
    with torch.no_grad():
        _, st = model.forward_streaming(x, return_state=True)
    live = count_flagship_live_state_floats(st)
    reported = model.state_floats(batch_size=1, seq_len=128)
    layer_sf = model.blocks[1].mixer.state_floats(1)
    assert live == reported <= iso_cap
    assert layer_sf <= layer_cap

    # Verify exact analytical state float targets from spec
    if arch == "gdn_s45_conv":
        assert reported == iso_cap and layer_sf == layer_cap
    elif arch in ("cr_gdn_wide", "cr_gdn_pure"):
        expected_layer = 1520 if stage == "A1" else 5088
        expected_total = 5856 if stage == "A1" else 46528
        assert layer_sf == expected_layer and reported == expected_total


# ---------------------------------------------------------------------------
# 7. CPU Median-of-5 Wall-Clock Check (cr_gdn_wide & cr_gdn_pure <= 1.35x gdn_hybrid)
# ---------------------------------------------------------------------------

def test_cpu_wall_clock_speed_within_1_35x_gdn_hybrid() -> None:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(707)
        x = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        y = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        ms: dict[str, float] = {}
        for name in ("gdn_hybrid", *CR_GDN_ARMS):
            m = (
                build_track_a_model(
                    name,
                    TrackAModelConfig(
                        vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4,
                        window_size=12, chunk_size=8, iso_state=True,
                    ),
                )
                if name == "gdn_hybrid"
                else build_flagship_model(
                    name,
                    FlagshipModelConfig(
                        vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4,
                        window_size=12, chunk_size=8, iso_state=True,
                    ),
                )
            )
            # Warmup
            F.cross_entropy(m(x).reshape(-1, CONTINUAL_VOCAB_SIZE), y.reshape(-1)).backward()
            m.zero_grad(set_to_none=True)
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                F.cross_entropy(m(x).reshape(-1, CONTINUAL_VOCAB_SIZE), y.reshape(-1)).backward()
                m.zero_grad(set_to_none=True)
                samples.append((time.perf_counter() - t0) * 1000.0)
            ms[name] = statistics.median(samples)
    finally:
        torch.set_num_threads(prev_threads)

    print(
        f"\n[Context-RoPE GDN 4L LM B=8 T=192 median-5] gdn_hybrid={ms['gdn_hybrid']:.1f}ms | "
        + " | ".join(f"{k}={ms[k]:.1f}ms ({ms[k] / ms['gdn_hybrid']:.2f}x)" for k in CR_GDN_ARMS)
    )
    for arch in ("cr_gdn_wide", "cr_gdn_pure"):
        ratio = ms[arch] / ms["gdn_hybrid"]
        assert ratio <= 1.35, f"{arch} too slow vs gdn_hybrid: {ratio:.2f}x ({ms[arch]:.1f}ms vs {ms['gdn_hybrid']:.1f}ms)"
