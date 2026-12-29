"""Comprehensive Verification Suite for Occam's-Razor `MinimalKalmanDelta` Ablation Arms.

Verifies all 3 nested ablation arms:
  - `kalman_delta_minimal` (pure 5-line Cholesky-WY Kalman/RLS core)
  - `kalman_delta_huber`   (+2-line detached Huber observation-variance damping)
  - `kalman_delta_flush`   (+3-line telescoping CUSUM flush + optional Stage A2 RB-CUSUM)

Checks:
  1. Occam's-Razor ablation isolation & backbone parity vs `gdn_hybrid` (zero confounders).
  2. `< 5%` non-embedding parameter parity & exact Iso-State (`<= 6,016` A1, `<= 46,848` A2).
  3. Exact Cholesky-WY vs sequential token-by-token Kalman/RLS recurrence parity (`< 1e-5`).
  4. Chunk vs streaming `< 1e-4` parity across ragged `T` & `d={64, 128}` + strict causality (`0.0`).
  5. Strict SPD guarantee (`0 < min_eig(Sigma) <= max_eig(Sigma) <= 1 + 1e-5`) under random, zero,
     huge (`* 50`), long-horizon (`T=128`), and BF16 autocast inputs.
  6. Step-0 zero dead params in FP32 & BF16 autocast + clean `WD=0` split + zero `aux_probe_loss`.
  7. Behavioral tests: correlated-key RLS, 20% outlier damping (`huber`), and closed-loop `A -> B`
     silent shift with zero post-flip amnesia deadlock (`flush`).
  8. Wall-clock speed benchmark vs `gdn_hybrid` and `bayes_delta_sr_v2`.
"""

from __future__ import annotations

import math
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
    FlagshipModelConfig,
    MinimalKalmanDeltaLayer,
    MinimalKalmanDeltaState,
    build_flagship_model,
    clone_flagship_state_tree,
    count_flagship_live_state_floats,
    split_track_a_weight_decay_params,
)
from ruleshift.phase8.track_a.flagships.minimal_kalman_delta import _unpack_sym_tril
from ruleshift.phase8.track_a.models import TrackAModelConfig, build_track_a_model
from ruleshift.phase8.track_a.stage2.arc1d_data import load_official_1d_arc
from ruleshift.phase8.track_a.stage2.continual_stream import (
    ARC_VOCAB_SIZE,
    STAGE2_WINDOW_SIZE,
    generate_stage2_train_batch,
)


KALMAN_ARMS: tuple[str, ...] = (
    "kalman_delta_minimal",
    "kalman_delta_huber",
    "kalman_delta_flush",
)


# ---------------------------------------------------------------------------
# 1. Occam's-Razor Ablation Isolation & Backbone Parity
# ---------------------------------------------------------------------------

def test_ablation_ladder_strict_isolation_and_backbone_parity() -> None:
    cfg = FlagshipModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, iso_state=True)
    m_min = build_flagship_model("kalman_delta_minimal", cfg)
    m_hub = build_flagship_model("kalman_delta_huber", cfg)
    m_fl = build_flagship_model("kalman_delta_flush", cfg)

    l_min = m_min.blocks[1].mixer
    l_hub = m_hub.blocks[1].mixer
    l_fl = m_fl.blocks[1].mixer
    assert isinstance(l_min, MinimalKalmanDeltaLayer)
    assert isinstance(l_hub, MinimalKalmanDeltaLayer)
    assert isinstance(l_fl, MinimalKalmanDeltaLayer)

    # Strict toggle hierarchy
    assert (l_min.use_huber, l_min.use_flush, l_min.use_rb_cusum) == (False, False, False)
    assert (l_hub.use_huber, l_hub.use_flush, l_hub.use_rb_cusum) == (True, False, False)
    assert (l_fl.use_huber, l_fl.use_flush, l_fl.use_rb_cusum) == (True, True, False)

    # Strict parameter delta: huber adds ONLY tau_rob_logit (+G); flush adds ONLY 4 CUSUM scalars (+4G)
    G = l_min.n_groups
    assert G == 1
    p_min = {n for n, _ in l_min.named_parameters()}
    p_hub = {n for n, _ in l_hub.named_parameters()}
    p_fl = {n for n, _ in l_fl.named_parameters()}
    assert p_hub - p_min == {"tau_rob_logit"}
    assert p_fl - p_hub == {"cusum_kappa_logit", "cusum_h_logit", "cusum_sharp_raw", "lam_rst_raw"}
    assert sum(p.numel() for p in l_hub.parameters()) - sum(p.numel() for p in l_min.parameters()) == G
    assert sum(p.numel() for p in l_fl.parameters()) - sum(p.numel() for p in l_hub.parameters()) == 4 * G

    # Backbone conventions match gdn_hybrid (alpha bias=3.0, eta bias=-0.5, RMSNorm(d_h), no ShortConv/ctx)
    assert torch.allclose(l_min.alpha_proj.bias, torch.full((G,), 3.0))
    assert torch.allclose(l_min.eta_proj.bias, torch.full((G,), -0.5))
    assert isinstance(l_min.o_norm, torch.nn.RMSNorm)
    assert not hasattr(l_min, "q_conv") and not hasattr(l_min, "ctx_down")

    # State isolation: minimal & huber have ZERO CUSUM state tensors
    st_min = l_min.init_state(2, torch.device("cpu"))
    st_hub = l_hub.init_state(2, torch.device("cpu"))
    st_fl = l_fl.init_state(2, torch.device("cpu"))
    assert st_min.S is None and st_min.rb_bp is None and st_min.rb_bm is None
    assert st_hub.S is None and st_hub.rb_bp is None and st_hub.rb_bm is None
    assert st_fl.S is not None and st_fl.rb_bp is None and st_fl.rb_bm is None


# ---------------------------------------------------------------------------
# 2. Parameter Parity (< 5%) & Exact Iso-State Budget (A1 <= 6,016, A2 <= 46,848)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "stage,d_model,window_size,vocab_size,iso_cap",
    [
        ("A1", 64, 12, OVERWRITE_VOCAB_SIZE, 6016),
        ("A2", 128, STAGE2_WINDOW_SIZE, ARC_VOCAB_SIZE, 46848),
    ],
)
@pytest.mark.parametrize("iso_state", [False, True])
@pytest.mark.parametrize("arch", KALMAN_ARMS)
def test_param_parity_and_iso_state_budget(
    stage: str, d_model: int, window_size: int, vocab_size: int, iso_cap: int, iso_state: bool, arch: str
) -> None:
    ref_cfg = TrackAModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=window_size,
        chunk_size=8,
        iso_state=iso_state,
    )
    p_rope = build_track_a_model("transformer_rope", ref_cfg).num_parameters(exclude_embeddings=True)
    gdn = build_track_a_model("gdn_hybrid", ref_cfg)
    p_gdn = gdn.num_parameters(exclude_embeddings=True)

    cfg = FlagshipModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=window_size,
        chunk_size=8,
        iso_state=iso_state,
        use_rb_cusum=(stage == "A2"),
    )
    model = build_flagship_model(arch, cfg)
    p_ne = model.num_parameters(exclude_embeddings=True)
    assert abs(p_ne - p_rope) / float(p_rope) < 0.05
    assert abs(p_ne - p_gdn) / float(p_gdn) < 0.05

    x = torch.randint(1, vocab_size, (1, 96))
    with torch.no_grad():
        _, st = model.forward_streaming(x, return_state=True)
    live = count_flagship_live_state_floats(st)
    reported = model.state_floats(batch_size=1, seq_len=96)
    assert live == reported
    if iso_state:
        assert live <= gdn.state_floats(batch_size=1, seq_len=96) <= iso_cap
        # Also check per-layer memory budget <= 1,600 (d=64) / <= 5,248 (d=128)
        per_layer_cap = 1600 if d_model == 64 else 5248
        assert model.blocks[1].mixer.state_floats(1) <= per_layer_cap

    # Strictly zero aux_probe_loss
    aux = model.aux_probe_loss()
    assert aux.shape == () and float(aux.item()) == 0.0 and not aux.requires_grad


# ---------------------------------------------------------------------------
# 3. Exact Cholesky-WY vs Sequential Token-by-Token Kalman/RLS Parity (< 1e-5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d_model,n_groups", [(64, 1), (64, 2), (128, 1)])
def test_cholesky_wy_exact_sequential_kalman_parity(d_model: int, n_groups: int) -> None:
    torch.manual_seed(101)
    B, H, C = 2, 4, 8
    d = d_model // H
    hpg = H // n_groups
    layer = MinimalKalmanDeltaLayer(
        d_model, H, chunk_size=C, n_groups=n_groups, use_huber=False, use_flush=False
    )
    layer.eval()

    u = torch.randn(B, C, d_model)
    q_f, k_f, v_f, _, log_a, eta, _ = layer._project(u)
    r_g = (0.15 + 1.85 * torch.sigmoid(layer.sig_ale2_logit.float())).view(1, n_groups, 1)

    # Random non-identity SPD initial Sigma <= I and non-zero M0
    A0 = torch.randn(B, n_groups, d, d) * 0.25
    S_raw = torch.matmul(A0, A0.transpose(-1, -2))
    emax = torch.linalg.eigvalsh(S_raw).amax(dim=-1, keepdim=True).unsqueeze(-1)
    Sig0 = 0.4 * torch.eye(d) + 0.5 * S_raw / emax.clamp_min(1.0)
    M0 = torch.randn(B, H, d, d) * 0.2

    # Sequential token-by-token reference
    M_seq = M0.clone()
    Sig_seq = Sig0.clone()
    ys_seq = []
    for t in range(C):
        kt = k_f[:, :, t]
        wt = eta[:, :, t]
        at = torch.exp(log_a[:, :, t])
        sk = torch.matmul(Sig_seq, kt.unsqueeze(-1)).squeeze(-1)
        denom = r_g.squeeze(-1) + wt * (kt * sk).sum(dim=-1)
        gt = (wt / denom).unsqueeze(-1) * sk
        Sig_seq = Sig_seq - torch.matmul(gt.unsqueeze(-1), sk.unsqueeze(-2))
        kt_h = kt.repeat_interleave(hpg, dim=1)
        gt_h = gt.repeat_interleave(hpg, dim=1)
        at_h = at.repeat_interleave(hpg, dim=1)
        pred = at_h.unsqueeze(-1) * torch.matmul(M_seq, kt_h.unsqueeze(-1)).squeeze(-1)
        M_seq = at_h[..., None, None] * M_seq + torch.matmul((v_f[:, :, t] - pred).unsqueeze(-1), gt_h.unsqueeze(-2))
        ys_seq.append(torch.matmul(M_seq, q_f[:, :, t].unsqueeze(-1)).squeeze(-1))
    y_seq = torch.stack(ys_seq, dim=2)
    e_tot = torch.exp(log_a.sum(dim=-1).clamp(min=-60.0)).clamp(max=1.0 - 1e-4)[..., None, None]
    Sig_seq_end = e_tot * (0.5 * (Sig_seq + Sig_seq.transpose(-1, -2))) + (1.0 - e_tot) * torch.eye(d)

    # Vectorized Cholesky-WY core
    q_g = q_f.view(B, n_groups, hpg, C, d)
    v_flat = v_f.view(B, n_groups, hpg, C, d).permute(0, 1, 3, 2, 4).reshape(B, n_groups, C, hpg * d)
    M_flat = M0.view(B, n_groups, hpg, d, d).permute(0, 1, 4, 2, 3).reshape(B, n_groups, d, hpg * d).contiguous()
    with torch.no_grad():
        y_vec, M_flat_next, Sig_vec_end, _, _, _, _ = layer._kalman_chunk_core(
            q_g, k_f, v_flat, log_a, eta, M_flat, Sig0, None, None, None,
            r_g=r_g, I_c=layer._I_sub, tril0=layer._tril0_sub, tril_s=layer._tril_s_sub,
        )
    y_vec = y_vec.reshape(B, H, C, d)
    M_vec = M_flat_next.view(B, n_groups, d, hpg, d).permute(0, 1, 3, 4, 2).reshape(B, H, d, d)

    assert float((y_vec - y_seq).abs().max().item()) < 1e-5
    assert float((M_vec - M_seq).abs().max().item()) < 1e-5
    assert float((Sig_vec_end - Sig_seq_end).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. Chunk vs Streaming (< 1e-4) Parity & Strict Causality (0.0)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", KALMAN_ARMS)
@pytest.mark.parametrize("d_model", [64, 128])
@pytest.mark.parametrize("use_rb_cusum", [False, True])
def test_chunk_vs_streaming_and_strict_causality(arch: str, d_model: int, use_rb_cusum: bool) -> None:
    torch.manual_seed(202)
    cfg = FlagshipModelConfig(
        vocab_size=ARC_VOCAB_SIZE,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=12,
        chunk_size=8,
        iso_state=True,
        use_rb_cusum=use_rb_cusum,
    )
    model = build_flagship_model(arch, cfg)
    model.eval()

    # Ragged and aligned sequence lengths
    for seq_len in (13, 32, 37, 64):
        x = torch.randint(0, ARC_VOCAB_SIZE, (2, seq_len))
        with torch.no_grad():
            y_par = model(x)
            y_str = model.forward_streaming(x)
        err = float((y_par - y_str).abs().max().item())
        assert err < 1e-4, f"{arch} (d={d_model}, rb={use_rb_cusum}, T={seq_len}) parity err={err:.3e}"

    # Strict causality at chunk boundary (16) and mid-chunk (21)
    x1 = torch.randint(0, ARC_VOCAB_SIZE, (2, 32))
    for cut_k in (16, 21):
        x2 = x1.clone()
        x2[:, cut_k:] = (x2[:, cut_k:] + 5) % ARC_VOCAB_SIZE
        with torch.no_grad():
            diff = float((model(x1)[:, :cut_k] - model(x2)[:, :cut_k]).abs().max().item())
        assert diff == 0.0, f"{arch} causality leak at cut_k={cut_k}: {diff:.3e}"


# ---------------------------------------------------------------------------
# 5. Strict SPD Guarantee Under Random, Zero, Huge (*50), Long-Horizon & BF16
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", KALMAN_ARMS)
def test_strict_spd_guarantee_extreme_inputs_and_bf16(arch: str) -> None:
    torch.manual_seed(303)
    use_huber = arch in ("kalman_delta_huber", "kalman_delta_flush")
    use_flush = arch == "kalman_delta_flush"
    layer = MinimalKalmanDeltaLayer(
        64, 4, chunk_size=8, iso_state=True, use_huber=use_huber, use_flush=use_flush
    )
    layer.eval()

    test_inputs = {
        "random_long": torch.randn(2, 128, 64),
        "zeros": torch.zeros(2, 64, 64),
        "huge_50x": torch.randn(2, 64, 64) * 50.0,
    }
    for label, u in test_inputs.items():
        st = layer.init_state(u.shape[0], u.device)
        with torch.no_grad():
            for start in range(0, u.shape[1], 8):
                out, st = layer.forward_streaming_chunk(u[:, start : start + 8], st)
                assert torch.isfinite(out).all(), f"{arch} ({label}) non-finite out"
                Sig = _unpack_sym_tril(st.Sigma_tril, layer.head_dim, layer._tril_rows, layer._tril_cols)
                assert torch.isfinite(Sig).all(), f"{arch} ({label}) non-finite Sigma"
                assert float((Sig - Sig.transpose(-1, -2)).abs().max().item()) == 0.0
                eigs = torch.linalg.eigvalsh(Sig)
                assert float(eigs.min().item()) > 0.0, f"{arch} ({label}) SPD violated: min_eig={eigs.min().item()}"
                assert float(eigs.max().item()) <= 1.0 + 1e-5, f"{arch} ({label}) Sigma > I: max_eig={eigs.max().item()}"

    # BF16 autocast forward + backward finite check
    layer.train()
    u_bf = torch.randn(2, 40, 64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf = layer(u_bf)
        loss = y_bf.float().pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arch} BF16 bad grad: {name}"


# ---------------------------------------------------------------------------
# 6. Step-0 Zero Dead Params (FP32 & BF16) + Clean WD=0 Split
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", KALMAN_ARMS)
@pytest.mark.parametrize("stage", ["A1", "A2"])
@pytest.mark.parametrize("bf16", [False, True])
def test_step0_zero_dead_params_and_wd_split(arch: str, stage: str, bf16: bool) -> None:
    torch.manual_seed(404)
    if stage == "A1":
        vocab, window, d_model, use_rb = OVERWRITE_VOCAB_SIZE, 12, 64, False
        batch = generate_nonprefix_overwrite_batch(2, seq_len=128, num_kv_pairs=10, seed=404)
    else:
        vocab, window, d_model, use_rb = ARC_VOCAB_SIZE, STAGE2_WINDOW_SIZE, 128, True
        corpus = load_official_1d_arc()
        batch = generate_stage2_train_batch(2, corpus=corpus, max_seq_len=128, seed=404)

    cfg = FlagshipModelConfig(
        vocab_size=vocab,
        d_model=d_model,
        n_layers=4,
        n_heads=4,
        window_size=window,
        chunk_size=8,
        iso_state=True,
        use_rb_cusum=use_rb,
    )
    model = build_flagship_model(arch, cfg)
    model.train()

    # Clean WD=0 split on all 1D/scalar/norm/bias params
    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    for name, p in model.named_parameters():
        if p.requires_grad and (sum(s > 1 for s in p.shape) < 2 or any(t in name for t in ("norm", "bias", "tok_emb"))):
            assert id(p) in nodecay_ids, f"{arch} expected WD=0 on {name}"

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
        logits = model(batch.inputs)
        loss = F.cross_entropy(logits.reshape(-1, vocab), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arch} ({stage}, bf16={bf16}) bad grad on {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"{arch} ({stage}, bf16={bf16}) DEAD (0.0) grad on {name}"


# ---------------------------------------------------------------------------
# 7. Behavioral Tests: Correlated RLS, 20% Outlier Damping, A -> B Zero Amnesia
# ---------------------------------------------------------------------------

def _drive_core_sequence(
    layer: MinimalKalmanDeltaLayer,
    keys: torch.Tensor,    # [T, d]
    vals: torch.Tensor,    # [T, d]
    *,
    alpha: float = 0.995,
    eta: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run `MinimalKalmanDeltaLayer._kalman_chunk_core` directly on synthetic unit `(k, v)` pairs."""
    T, d = keys.shape
    H, G, hpg = layer.n_heads, layer.n_groups, layer.heads_per_group
    C = layer.sub_chunk_size
    r_g = (0.15 + 1.85 * torch.sigmoid(layer.sig_ale2_logit.float())).view(1, G, 1)

    M_flat = torch.zeros(1, G, d, hpg * d)
    Sig = torch.eye(d).view(1, 1, d, d).expand(1, G, d, d).clone()
    S_st = torch.zeros(1, G) if layer.use_flush else None
    w_hist, u_hist = [], []

    with torch.no_grad():
        for start in range(0, T, C):
            end = min(T, start + C)
            c = end - start
            I_c, t0, ts = layer._get_masks(c, keys.device)
            kc = keys[start:end].view(1, 1, c, d).expand(1, G, c, d)
            qc = kc.unsqueeze(2).expand(1, G, hpg, c, d)
            vc_flat = vals[start:end].view(1, 1, c, 1, d).expand(1, G, c, hpg, d).reshape(1, G, c, hpg * d)
            la = torch.full((1, G, c), math.log(alpha))
            et = torch.full((1, G, c), eta)
            _, M_flat, Sig, S_st, _, _, diag = layer._kalman_chunk_core(
                qc, kc, vc_flat, la, et, M_flat, Sig, S_st, None, None,
                r_g=r_g, I_c=I_c, tril0=t0, tril_s=ts,
            )
            if diag[0] is not None:
                w_hist.append(diag[0].squeeze(0).squeeze(0))
            if diag[1] is not None:
                u_hist.append(diag[1].squeeze(0).squeeze(0))

    M_out = M_flat.view(1, G, d, hpg, d)[0, 0, :, 0, :].T.contiguous()  # [d, d]
    return (
        M_out,
        Sig[0, 0],
        torch.cat(w_hist) if w_hist else None,
        torch.cat(u_hist) if u_hist else None,
    )


def test_behavioral_correlated_rls_outlier_damping_and_ab_shift_zero_amnesia() -> None:
    torch.manual_seed(505)
    d = 16
    base = F.normalize(torch.randn(1, d), dim=-1)
    keys = F.normalize(0.65 * base + 0.75 * F.normalize(torch.randn(8, d), dim=-1), dim=-1)
    v_A = F.normalize(torch.randn(8, d), dim=-1) * 2.0
    v_B = F.normalize(torch.randn(8, d), dim=-1) * 2.0

    l_min = MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=False, use_flush=False)
    l_hub = MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=False)
    l_fl = MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=True)

    # (a) Correlated-key RLS beats plain DeltaNet
    idx3 = torch.arange(8).repeat(3)
    M_kal, Sig_kal, _, _ = _drive_core_sequence(l_min, keys[idx3], v_A[idx3], alpha=0.999, eta=0.9)
    M_gdn = torch.zeros(d, d)
    for i in idx3:
        ki, vi = keys[i], v_A[i]
        M_gdn = 0.999 * M_gdn + 0.5 * torch.outer(vi - 0.999 * (M_gdn @ ki), ki)
    cos_kal = float(F.cosine_similarity(keys @ M_kal.T, v_A, dim=-1).mean().item())
    cos_gdn = float(F.cosine_similarity(keys @ M_gdn.T, v_A, dim=-1).mean().item())
    assert cos_kal > cos_gdn + 0.05, f"Expected Kalman RLS ({cos_kal:.4f}) >> GDN ({cos_gdn:.4f})"
    assert float(torch.linalg.eigvalsh(Sig_kal).min().item()) > 0.0

    # (b) 20% outlier damping (`kalman_delta_huber` vs `kalman_delta_minimal`)
    idx4 = torch.arange(8).repeat(4)
    k_out = torch.cat([keys[idx4], keys], dim=0)
    v_out = torch.cat([v_A[idx4], v_A.clone()], dim=0)
    # 20% huge outlier corruption on slots 0 and 3 in final chunk
    v_out[32] = -3.0 * v_A[0]
    v_out[35] = -3.0 * v_A[3]
    M_o_min, _, _, _ = _drive_core_sequence(l_min, k_out, v_out, alpha=0.995, eta=0.8)
    M_o_hub, _, w_hub, _ = _drive_core_sequence(l_hub, k_out, v_out, alpha=0.995, eta=0.8)
    err_min = float((M_o_min @ keys[0] - v_A[0]).norm().item())
    err_hub = float((M_o_hub @ keys[0] - v_A[0]).norm().item())
    assert err_hub < err_min * 0.90, f"Huber failed to damp outlier: huber={err_hub:.4f} vs minimal={err_min:.4f}"
    assert w_hub is not None and float(w_hub[32].item()) < 0.70 and float(w_hub[33].item()) > 0.85

    # (c) Closed-loop A -> B silent shift: fires ONCE at shift, ZERO post-flip amnesia deadlock!
    idx8 = torch.arange(8).repeat(8)
    v_ab = torch.cat([v_A.repeat(4, 1), v_B.repeat(4, 1)], dim=0)
    M_ab_min, _, _, _ = _drive_core_sequence(l_min, keys[idx8], v_ab, alpha=0.995, eta=0.7)
    M_ab_fl, Sig_ab_fl, _, u_fl = _drive_core_sequence(l_fl, keys[idx8], v_ab, alpha=0.995, eta=0.7)
    assert u_fl is not None
    cosB_min = float(F.cosine_similarity(keys @ M_ab_min.T, v_B, dim=-1).mean().item())
    cosB_fl = float(F.cosine_similarity(keys @ M_ab_fl.T, v_B, dim=-1).mean().item())
    assert float(u_fl[:32].max().item()) < 0.05, f"False flush in Regime A: {u_fl[:32].max().item():.4f}"
    assert float(u_fl[32:48].sum().item()) > 0.50, f"Missed A->B flush: sum={u_fl[32:48].sum().item():.4f}"
    assert float(u_fl[48:].max().item()) < 0.05, f"Post-flip amnesia deadlock: {u_fl[48:].max().item():.4f}"
    assert cosB_fl > 0.92 and cosB_fl > cosB_min + 0.03, f"Flush did not lock B: {cosB_fl:.4f} vs {cosB_min:.4f}"
    assert float(torch.linalg.eigvalsh(Sig_ab_fl).min().item()) > 0.0


def test_nullspace_zero_key_no_spurious_flush_and_bf16_cast_init_state() -> None:
    """Regression: u in null(k_proj) must yield a_conf==0, w_hub==1, S==0, u_flush==0; bf16 cast keeps fp32 state."""
    torch.manual_seed(707)
    layer = MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=True)
    layer.eval()

    # Construct unit-norm inputs lying strictly in the 48D nullspace of k_proj (k_proj(u_null) === 0)
    W_k = layer.k_proj.weight.detach()  # [16, 64]
    _, _, Vh = torch.linalg.svd(W_k, full_matrices=True)
    null_basis = Vh[16:, :]  # [48, 64] orthonormal nullspace rows
    coeffs = torch.randn(2, 32, 48)
    u_null = F.normalize(torch.matmul(coeffs, null_basis), p=2, dim=-1)
    assert float(layer.k_proj(u_null).abs().max().item()) < 1e-6

    with torch.no_grad():
        out = layer(u_null)
    assert torch.isfinite(out).all()
    diag = layer.get_last_diagnostics()
    assert diag["w_hub"] is not None and torch.allclose(diag["w_hub"], torch.ones_like(diag["w_hub"]), atol=1e-6)
    assert diag["u_flush"] is not None and float(diag["u_flush"].abs().max().item()) == 0.0
    assert diag["cusum_S"] is not None and float(diag["cusum_S"].abs().max().item()) == 0.0

    # Module cast via .to(torch.bfloat16) must still initialize strictly fp32 streaming state & run cleanly
    layer_bf16 = MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=True).to(
        torch.bfloat16
    )
    st_bf16 = layer_bf16.init_state(2, torch.device("cpu"))
    assert st_bf16.M.dtype == torch.float32
    assert st_bf16.Sigma_tril.dtype == torch.float32
    u_bf = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        y_par = layer_bf16(u_bf)
        y_str, st_next = layer_bf16.forward_streaming_chunk(u_bf, st_bf16)
    assert torch.isfinite(y_par).all() and torch.isfinite(y_str).all()
    assert st_next.Sigma_tril.dtype == torch.float32


# ---------------------------------------------------------------------------
# 8. Wall-Clock Speed Benchmark (`minimal / gdn_hybrid` & `bayes / minimal`)
# ---------------------------------------------------------------------------

def test_wall_clock_speedup_over_bayes_delta_sr_v2() -> None:
    import statistics
    from ruleshift.phase8.track_a.flagships.bayes_delta_sr_v2 import BayesDeltaSRv2Layer
    from ruleshift.public_bench.models import ExactGatedDeltaNetLayer

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(606)
        # (a) Full 4L LM forward + backward (B=8, T=192), median-of-5 for CI jitter immunity
        x = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        y = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        arms = ("gdn_hybrid", "bayes_delta_sr_v2", *KALMAN_ARMS)
        ms: dict[str, float] = {}
        for name in arms:
            if name == "gdn_hybrid":
                m = build_track_a_model(
                    name,
                    TrackAModelConfig(
                        vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4,
                        window_size=12, chunk_size=8, iso_state=True,
                    ),
                )
            else:
                m = build_flagship_model(
                    name,
                    FlagshipModelConfig(
                        vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4,
                        window_size=12, chunk_size=8, iso_state=True,
                    ),
                )
            F.cross_entropy(m(x).reshape(-1, CONTINUAL_VOCAB_SIZE), y.reshape(-1)).backward()
            m.zero_grad(set_to_none=True)
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                F.cross_entropy(m(x).reshape(-1, CONTINUAL_VOCAB_SIZE), y.reshape(-1)).backward()
                m.zero_grad(set_to_none=True)
                samples.append((time.perf_counter() - t0) * 1000.0)
            ms[name] = statistics.median(samples)

        # (b) Mixer-only forward + backward (B=16, T=192), median-of-5
        u = torch.randn(16, 192, 64, requires_grad=True)
        mixers = {
            "gdn_hybrid": ExactGatedDeltaNetLayer(64, 4, chunk_size=8, short_conv_k=4),
            "bayes_delta_sr_v2": BayesDeltaSRv2Layer(64, 4, chunk_size=8, iso_state=True),
            "kalman_delta_minimal": MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=False, use_flush=False),
            "kalman_delta_huber": MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=False),
            "kalman_delta_flush": MinimalKalmanDeltaLayer(64, 4, chunk_size=8, iso_state=True, use_huber=True, use_flush=True),
        }
        mix_ms: dict[str, float] = {}
        for name, lay in mixers.items():
            lay(u).pow(2).mean().backward(); lay.zero_grad(set_to_none=True); u.grad = None
            samples = []
            for _ in range(5):
                t0 = time.perf_counter()
                lay(u).pow(2).mean().backward(); lay.zero_grad(set_to_none=True); u.grad = None
                samples.append((time.perf_counter() - t0) * 1000.0)
            mix_ms[name] = statistics.median(samples)
    finally:
        torch.set_num_threads(prev_threads)

    lm_ratio_gdn = ms["kalman_delta_minimal"] / ms["gdn_hybrid"]
    lm_speedup_bayes = ms["bayes_delta_sr_v2"] / ms["kalman_delta_minimal"]
    mix_ratio_gdn = mix_ms["kalman_delta_minimal"] / mix_ms["gdn_hybrid"]
    mix_speedup_bayes = mix_ms["bayes_delta_sr_v2"] / mix_ms["kalman_delta_minimal"]
    print(
        f"\n[4L LM B=8 T=192 median-5] gdn={ms['gdn_hybrid']:.1f}ms | bayes={ms['bayes_delta_sr_v2']:.1f}ms | "
        f"min={ms['kalman_delta_minimal']:.1f}ms ({lm_ratio_gdn:.2f}x gdn, {lm_speedup_bayes:.2f}x vs bayes) | "
        f"hub={ms['kalman_delta_huber']:.1f}ms | fl={ms['kalman_delta_flush']:.1f}ms"
    )
    print(
        f"[Mixer B=16 T=192 median-5] gdn={mix_ms['gdn_hybrid']:.1f}ms | bayes={mix_ms['bayes_delta_sr_v2']:.1f}ms | "
        f"min={mix_ms['kalman_delta_minimal']:.1f}ms ({mix_ratio_gdn:.2f}x gdn, {mix_speedup_bayes:.2f}x vs bayes) | "
        f"hub={mix_ms['kalman_delta_huber']:.1f}ms | fl={mix_ms['kalman_delta_flush']:.1f}ms"
    )
    assert lm_speedup_bayes >= 1.3, f"Full LM speedup too small: {lm_speedup_bayes:.2f}x"
    assert lm_ratio_gdn <= 1.8, f"Full LM minimal/gdn ratio too high: {lm_ratio_gdn:.2f}x"
    assert mix_speedup_bayes >= 1.5, f"Mixer speedup vs bayes_delta_sr_v2 too small: {mix_speedup_bayes:.2f}x"
    assert mix_ratio_gdn <= 1.35, f"Mixer minimal/gdn ratio too high: {mix_ratio_gdn:.2f}x"


# ---------------------------------------------------------------------------
# 9. Zero-Confounder `gdn_clean` & 3-Line Aux-Loss-Free Fast-Weight MoE Suite
# ---------------------------------------------------------------------------

FW_MOE_ARMS: tuple[str, ...] = ("gdn_clean", "gdn_fw_moe", "kalman_fw_moe")


def test_gdn_clean_zero_confounder_diff_vs_kalman_delta_minimal() -> None:
    from ruleshift.phase8.track_a.flagships.minimal_fw_moe import CleanGDNLayer

    cfg = FlagshipModelConfig(vocab_size=64, d_model=64, n_layers=4, n_heads=4, iso_state=True)
    m_gdn = build_flagship_model("gdn_clean", cfg)
    m_kal = build_flagship_model("kalman_delta_minimal", cfg)
    l_gdn, l_kal = m_gdn.blocks[1].mixer, m_kal.blocks[1].mixer
    assert isinstance(l_gdn, CleanGDNLayer) and isinstance(l_kal, MinimalKalmanDeltaLayer)
    p_gdn = {n: tuple(p.shape) for n, p in l_gdn.named_parameters()}
    p_kal = {n: tuple(p.shape) for n, p in l_kal.named_parameters()}
    assert set(p_kal.keys()) - set(p_gdn.keys()) == {"sig_ale2_logit"}
    assert set(p_gdn.keys()) - set(p_kal.keys()) == set()
    for n, shp in p_gdn.items():
        assert p_kal[n] == shp
    assert torch.allclose(l_gdn.alpha_proj.bias, torch.full((1,), 3.0))
    assert torch.allclose(l_gdn.eta_proj.bias, torch.full((1,), -0.5))


@pytest.mark.parametrize("stage,d_model,window_size,vocab_size,iso_cap", [("A1", 64, 12, OVERWRITE_VOCAB_SIZE, 6016), ("A2", 128, STAGE2_WINDOW_SIZE, ARC_VOCAB_SIZE, 46848)])
@pytest.mark.parametrize("iso_state", [False, True])
@pytest.mark.parametrize("arch", FW_MOE_ARMS)
def test_fw_moe_param_parity_iso_state_streaming_and_causality(
    stage: str, d_model: int, window_size: int, vocab_size: int, iso_cap: int, iso_state: bool, arch: str
) -> None:
    torch.manual_seed(808)
    ref_cfg = TrackAModelConfig(vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4, window_size=window_size, chunk_size=8, iso_state=iso_state)
    p_rope = build_track_a_model("transformer_rope", ref_cfg).num_parameters(exclude_embeddings=True)
    gdn = build_track_a_model("gdn_hybrid", ref_cfg)
    p_gdn = gdn.num_parameters(exclude_embeddings=True)

    cfg = FlagshipModelConfig(vocab_size=vocab_size, d_model=d_model, n_layers=4, n_heads=4, window_size=window_size, chunk_size=8, iso_state=iso_state)
    model = build_flagship_model(arch, cfg)
    model.eval()
    p_ne = model.num_parameters(exclude_embeddings=True)
    assert abs(p_ne - p_rope) / float(p_rope) < 0.05
    assert abs(p_ne - p_gdn) / float(p_gdn) < 0.05

    aux = model.aux_probe_loss()
    assert aux.shape == () and float(aux.item()) == 0.0 and not aux.requires_grad

    for seq_len in (13, 37, 64):
        x = torch.randint(0, vocab_size, (2, seq_len))
        with torch.no_grad():
            y_par = model(x)
            y_str, st = model.forward_streaming(x, return_state=True)
        assert float((y_par - y_str).abs().max().item()) < 1e-4
        if seq_len == 64:
            live = count_flagship_live_state_floats(st)
            assert live == model.state_floats(batch_size=2, seq_len=64)
            if iso_state:
                assert model.state_floats(batch_size=1, seq_len=96) <= gdn.state_floats(batch_size=1, seq_len=96) <= iso_cap

    x1 = torch.randint(0, vocab_size, (2, 32))
    for cut_k in (16, 21):
        x2 = x1.clone()
        x2[:, cut_k:] = (x2[:, cut_k:] + 3) % vocab_size
        with torch.no_grad():
            assert float((model(x1)[:, :cut_k] - model(x2)[:, :cut_k]).abs().max().item()) == 0.0


@pytest.mark.parametrize("use_kalman", [False, True])
def test_fw_moe_exact_algebraic_freeze_bwt_and_bal_bias_anti_collapse(use_kalman: bool) -> None:
    """Verify bit-exact 0.0 freeze of unselected banks (M & Sigma) + aux-loss-free bal_bias load balancing."""
    from ruleshift.phase8.track_a.flagships.minimal_fw_moe import MinimalFastWeightMoELayer

    torch.manual_seed(909)
    layer = MinimalFastWeightMoELayer(64, 4, chunk_size=8, iso_state=True, use_kalman=use_kalman)
    layer.eval()
    st0 = layer.init_state(1, torch.device("cpu"))

    # Phase 1: force all tokens to Expert 0 (W0)
    with torch.no_grad():
        layer.bal_bias.copy_(torch.tensor([100.0, 0.0, 0.0, 0.0]))
        u_w0 = torch.randn(1, 24, 64)
        _, st_w0 = layer.forward_streaming_chunk(u_w0, st0)

    e0_idx = layer.n_shared
    M_w0_snap = st_w0.M[:, e0_idx].clone()
    Sig_w0_snap = None if st_w0.Sigma_tril is None else st_w0.Sigma_tril[:, 0].clone()
    assert float(M_w0_snap.abs().max().item()) > 1e-3

    # Phase 2: route 40 tokens strictly to Experts 1, 2, 3 (W1..W3) — Expert 0 must freeze BIT-EXACTLY!
    st = st_w0
    with torch.no_grad():
        for e_other in (1, 2, 3):
            bias = torch.zeros(4)
            bias[e_other] = 100.0
            layer.bal_bias.copy_(bias)
            _, st = layer.forward_streaming_chunk(torch.randn(1, 16, 64), st)

    assert float((st.M[:, e0_idx] - M_w0_snap).abs().max().item()) == 0.0, "Unselected bank M drifted!"
    if Sig_w0_snap is not None:
        assert st.Sigma_tril is not None
        assert float((st.Sigma_tril[:, 0] - Sig_w0_snap).abs().max().item()) == 0.0, "Unselected bank Sigma drifted!"

    # Eval mode must NOT mutate bal_bias
    bias_before_eval = layer.bal_bias.clone()
    with torch.no_grad():
        _ = layer(torch.randn(2, 16, 64))
    assert torch.equal(layer.bal_bias, bias_before_eval)

    # Train mode bal_bias anti-collapse: recover from heavy initial skew toward Expert 0
    layer.train()
    with torch.no_grad():
        layer.bal_bias.copy_(torch.tensor([1.0, -0.33, -0.33, -0.34]))
    for _ in range(30):
        _ = layer(torch.randn(8, 32, 64))
    layer.eval()
    with torch.no_grad():
        p_eval = layer._route_top1(torch.randn(16, 32, 64))  # [B, E, T]
    shares = p_eval.mean(dim=(0, 2))
    assert int((shares > 0.05).sum().item()) >= 3, f"bal_bias failed to prevent collapse: shares={shares.tolist()}"
    assert float(shares.max().item()) < 0.55, f"Expert still overly dominant: shares={shares.tolist()}"


@pytest.mark.parametrize("arch", FW_MOE_ARMS)
@pytest.mark.parametrize("bf16", [False, True])
def test_fw_moe_step0_zero_dead_params_spd_wd0_and_bf16(arch: str, bf16: bool) -> None:
    from ruleshift.phase8.track_a.flagships.minimal_fw_moe import MinimalFastWeightMoELayer

    torch.manual_seed(919)
    cfg = FlagshipModelConfig(vocab_size=OVERWRITE_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, iso_state=True)
    model = build_flagship_model(arch, cfg)
    model.train()

    groups = split_track_a_weight_decay_params(model, weight_decay=0.05)
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    for name, p in model.named_parameters():
        if p.requires_grad and (sum(s > 1 for s in p.shape) < 2 or any(t in name for t in ("norm", "bias", "tok_emb"))):
            assert id(p) in nodecay_ids, f"{arch} expected WD=0 on {name}"

    batch = generate_nonprefix_overwrite_batch(2, seq_len=128, num_kv_pairs=10, seed=919)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
        logits = model(batch.inputs)
        loss = F.cross_entropy(logits.reshape(-1, OVERWRITE_VOCAB_SIZE), batch.labels.reshape(-1), ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().sum().item()) > 0.0, f"{arch} (bf16={bf16}) DEAD grad on {name}"

    if arch == "kalman_fw_moe" and not bf16:
        lay = model.blocks[1].mixer
        assert isinstance(lay, MinimalFastWeightMoELayer)
        lay.eval()
        for label, u in (("long", torch.randn(2, 128, 64)), ("zeros", torch.zeros(2, 32, 64)), ("huge50", torch.randn(2, 32, 64) * 50.0)):
            st = lay.init_state(2, u.device)
            with torch.no_grad():
                for s in range(0, u.shape[1], 8):
                    out, st = lay.forward_streaming_chunk(u[:, s : s + 8], st)
                    assert torch.isfinite(out).all()
                    assert st.Sigma_tril is not None
                    Sig = _unpack_sym_tril(st.Sigma_tril, lay.d_k, lay._tril_rows, lay._tril_cols)
                    eigs = torch.linalg.eigvalsh(Sig)
                    assert float(eigs.min().item()) > 0.0 and float(eigs.max().item()) <= 1.0 + 1e-5, f"{label} SPD failed"

        # Pure .to(torch.bfloat16) cast keeps fp32 streaming state
        lay_bf = MinimalFastWeightMoELayer(64, 4, chunk_size=8, iso_state=True, use_kalman=True).to(torch.bfloat16)
        st_bf = lay_bf.init_state(2, torch.device("cpu"))
        assert st_bf.M.dtype == torch.float32 and st_bf.Sigma_tril is not None and st_bf.Sigma_tril.dtype == torch.float32
        with torch.no_grad():
            y_bf, st_bf2 = lay_bf.forward_streaming_chunk(torch.randn(2, 16, 64, dtype=torch.bfloat16), st_bf)
        assert torch.isfinite(y_bf).all() and st_bf2.Sigma_tril is not None and st_bf2.Sigma_tril.dtype == torch.float32


def test_fw_moe_wall_clock_speed_near_gdn_hybrid() -> None:
    import statistics

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(929)
        x = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        y = torch.randint(1, CONTINUAL_VOCAB_SIZE, (8, 192))
        ms: dict[str, float] = {}
        for name in ("gdn_hybrid", *FW_MOE_ARMS):
            m = (
                build_track_a_model(name, TrackAModelConfig(vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, iso_state=True))
                if name == "gdn_hybrid"
                else build_flagship_model(name, FlagshipModelConfig(vocab_size=CONTINUAL_VOCAB_SIZE, d_model=64, n_layers=4, n_heads=4, window_size=12, chunk_size=8, iso_state=True))
            )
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
        f"\n[FW-MoE 4L LM B=8 T=192 median-5] gdn={ms['gdn_hybrid']:.1f}ms | "
        + " | ".join(f"{k}={ms[k]:.1f}ms ({ms[k]/ms['gdn_hybrid']:.2f}x gdn)" for k in FW_MOE_ARMS)
    )
    for k in FW_MOE_ARMS:
        assert ms[k] / ms["gdn_hybrid"] <= 1.65, f"{k} too slow: {ms[k]:.1f}ms vs gdn {ms['gdn_hybrid']:.1f}ms"
