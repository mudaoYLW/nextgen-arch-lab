"""Comprehensive unit & mathematical verification suite for Track B v4 (`models_v4.py`).

Covers all Flagship #4 (`MS-PDHG v2 + T-GMRES(m=8, mu=2e-3) + R=1 Proj`), grid-size-agnostic controls
(`AgnosticDualSemiringRecallLoop`, `AgnosticSoftmaxRecallLoop`, `AgnosticStaticIsoParam`,
`AgnosticStaticIsoFlops`, `AgnosticStaticIsoFlopsGlobal`), and strictly open-loop verifiers
(`PDALCEv2Verifier` Lock L6 & `SCBPCv2Verifier`):

  1. `< 5%` non-embedding parameter parity across all iso-param v4 solvers (`~220K`), bit-identical
     param count vs `models_v3.py` recall loops, `N * D` Iso-State, strict `0` auxiliary loss, and
     ZERO forbidden absolute-coordinate / iteration-index parameters or buffers.
  2. Zero-shot `15×15 -> 21×21` (and rectangular `13×19`) forward/eval on every solver & verifier,
     zero boundary ghost leakage in Tropical/Sigmoid semiring attention, and exact translation equivariance.
  3. HOGB spectral constraint `||W||_2 <= 0.98` (50 random/extreme + 10 adversarial AdamW steps, FP32 & BF16),
     local 3×3 Schur `||A_tilde||_2 < 1` & `||K_theta||_2 < 0.98 < 1`, exact adjoint `||K^T - K_adj|| < 1e-6`,
     and cancellation-free FP32 `sigma_16` (vs broken naive BF16) + `sigma_box` exact derivative at `z = 0`.
  4. Moreau prox symmetry (`0 <= J_P <= I`), exact He-Yuan Fejér monotonicity out to `R = 64`
     (both Step-0 and trained-like non-Step-0 weights), and Step-0 spectral radius `rho(J_T) <= 0.560`.
  5. Lock L5 `T-GMRES(m=8, mu=2e-3) + R=1 Proj` backward parity:
     - Hook-order regression (proving post-hook achieves `rel_err < 0.05` vs exact IFT/BPTT while
       buggy pre-hook collapses to JFB with `rel_err > 0.30`);
     - Unconverged `m = 0` exact 2-step BPTT parity (`max_diff < 1e-6`);
     - Mixed batch (`m = [1, 1, 0, 0]`) exact parity;
     - `R=1 Proj` conflict-free cosine `>= 0.970` + restores live `W_u0/W_v0` gradients;
     - Strict `O(1)` saved-tensor memory independent of `R` (`R = 16, 32, 64`).
  6. Step-0 zero dead params in FP32 AND BF16 autocast (`torch.amp.autocast`) + clean `WD = 0` split
     excluding HOGB (`hogb_u/gamma/eta`), scalars, norms, embeddings, `theta_h`, `kappa_tilde`, and biases.
  7. Open-loop verifiers: exact DPI invariance (`z -> 10*z` diff `=== 0.0` on both scalar & 2-class logits),
     overflow-free `E_max` (`E_max(0) === 0.0`, `E_max(M e_i) == M`, FP64 `gradcheck=True`), strict `mu = 0.0`,
     Lock L6 modal `i_ref` sampling (`100%` modal, `0%` unique Start/Goal), exact disjoint parameter grads
     (`grad_theta === 0` under `L_verif`, `grad_phi/psi === 0` under `L_task`), and `SC-BPC v2` `F.unfold`
     `G = 25` (`15×15`) / `G = 49` (`21×21`) translation equivariance (`0.0`) & `225/225` 3-layer light-cone.
  8. 1-step CPU AdamW training smoke on `15×15` + zero-shot evaluation on `21×21` for all solvers & verifiers.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from ruleshift.phase8.track_b.benchmarks import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
)
from ruleshift.phase8.track_b.models import StaticMazeTransformer, TrackBModelConfig
from ruleshift.phase8.track_b.models_v3 import (
    DualSemiringRecallLoopMazeModel,
    TrackBV3Config,
    V3ForwardOutput,
)
from ruleshift.phase8.track_b_v4.models_v4 import (
    MSPD_BACKWARD_MODES,
    TRACK_B_V4_ISO_PARAM_SOLVERS,
    TRACK_B_V4_SOLVERS,
    TRACK_B_V4_VERIFIERS,
    AgnosticDualSemiringRecallLoop,
    AgnosticLocal3x3SemiringAttention,
    AgnosticSoftmaxRecallLoop,
    AgnosticStaticIsoFlops,
    AgnosticStaticIsoFlopsGlobal,
    AgnosticStaticIsoParam,
    MSPDHGv2MazeModel,
    PDALCEv2Verifier,
    SCBPCv2Verifier,
    TrackBV4Config,
    audit_v4_parity,
    build_v4_solver,
    build_v4_verifier,
    generate_pdalce_negatives,
    local_3x3_schur_normalize,
    materialize_hogb,
    overflow_free_emax,
    project_conflict_free_r1_grads,
    sigma_box,
    sigma_sharp_deriv,
    sigma_sharp_fp32,
    split_v4_weight_decay_params,
    t_gmres_solve,
)


def _make_synthetic_maze_batch(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic valid 4-token maze grids `[B, H, W]` with connected L-shaped shortest paths."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    grids = torch.randint(0, 2, (batch_size, grid_h, grid_w), generator=gen, dtype=torch.long)
    masks = torch.zeros((batch_size, grid_h, grid_w), dtype=torch.float32)

    for b in range(batch_size):
        # Carve an unambiguous connected path containing Start(2), repeated Open(1), and Goal(3)
        r0 = 1 + (b % max(1, grid_h // 3))
        c0 = 1 + (b % max(1, grid_w // 4))
        r1 = grid_h - 2 - (b % max(1, grid_h // 4))
        c1 = grid_w - 2 - (b % max(1, grid_w // 4))

        # Horizontal then vertical segment
        for c in range(min(c0, c1), max(c0, c1) + 1):
            grids[b, r0, c] = CELL_OPEN
            masks[b, r0, c] = 1.0
        for r in range(min(r0, r1), max(r0, r1) + 1):
            grids[b, r, c1] = CELL_OPEN
            masks[b, r, c1] = 1.0

        # Ensure walls exist too (all 4 tokens present)
        grids[b, 0, 0] = CELL_WALL
        masks[b, 0, 0] = 0.0
        grids[b, r0, c0] = CELL_START
        grids[b, r1, c1] = CELL_GOAL
        masks[b, r0, c0] = 1.0
        masks[b, r1, c1] = 1.0

    return grids, masks


def _make_small_mspd(
    *,
    step0_init: bool = False,
    use_r1_proj: bool = False,
    dtype: torch.dtype = torch.float32,
) -> MSPDHGv2MazeModel:
    """Compact MS-PDHG v2 instance for exact Jacobian / IFT / Fejér tests on CPU."""
    cfg = TrackBV4Config(
        mspd_d_model=12,
        mspd_n_heads=2,
        mspd_g_prox=2,
        mspd_p_hh=4,
        mspd_train_r_min=8,
        mspd_train_r_max=10,
        mspd_use_r1_proj=use_r1_proj,
    )
    model = MSPDHGv2MazeModel(cfg)
    if not step0_init:
        with torch.no_grad():
            # Trained-like non-Step-0 weights with strong coupling (JFB err ~0.82) and well-posed Tikhonov floor (<0.04)
            model.v_both.hogb_eta.fill_(2.5)
            model.w_u.hogb_eta.fill_(1.5)
            model.w_v.hogb_eta.fill_(1.5)
            for lin in (model.W_lam_u, model.W_lam_v, model.W_s_u, model.W_s_v):
                lin.weight.normal_(0.0, 0.2)
                lin.bias.fill_(1.0)
            for lin in (model.W_Q, model.W_K, model.W_b_u, model.W_b_v, model.W_c_u, model.W_c_v):
                lin.weight.normal_(0.0, 0.2)
    return model.to(dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Parameter Parity (< 5% across iso-param solvers), Iso-State, Zero Aux Loss, Zero Abs PE
# ---------------------------------------------------------------------------


def test_v4_parameter_parity_iso_state_zero_aux_and_zero_abs_coords() -> None:
    cfg = TrackBV4Config()
    audit = audit_v4_parity(cfg)

    solvers = {name: build_v4_solver(name, cfg) for name in TRACK_B_V4_SOLVERS}

    # 1) Exact 0 param diff between AgnosticDualSemiringRecallLoop & AgnosticSoftmaxRecallLoop
    m_dual = solvers["dual_semiring_recall_loop"]
    m_soft = solvers["softmax_recall_loop"]
    assert [(n, tuple(p.shape)) for n, p in m_dual.named_parameters()] == [
        (n, tuple(p.shape)) for n, p in m_soft.named_parameters()
    ]
    assert m_dual.count_params(exclude_embeddings=True) == m_soft.count_params(exclude_embeddings=True)

    # Bit-identical non-emb param count vs frozen models_v3.py recall loop (221,181)
    v3_dual = DualSemiringRecallLoopMazeModel(TrackBV3Config())
    assert m_dual.count_params(exclude_embeddings=True) == v3_dual.count_params(exclude_embeddings=True)
    assert m_dual.count_params(exclude_embeddings=False) == v3_dual.count_params(exclude_embeddings=False)

    # Bit-identical non-emb param count vs frozen models.py StaticMazeTransformer (2L & 8L)
    v2_static_param = StaticMazeTransformer(TrackBModelConfig(), variant="static_iso_param")
    v2_static_flops = StaticMazeTransformer(TrackBModelConfig(), variant="static_iso_flops")
    assert solvers["static_iso_param"].count_params(exclude_embeddings=True) == v2_static_param.count_params(
        exclude_embeddings=True
    )
    assert solvers["static_iso_flops"].count_params(exclude_embeddings=True) == v2_static_flops.count_params(
        exclude_embeddings=True
    )

    # 2) Strict < 5% non-embedding parity across ALL iso-param v4 solvers (~220K)
    iso_counts = {name: solvers[name].count_params(exclude_embeddings=True) for name in TRACK_B_V4_ISO_PARAM_SOLVERS}
    for name, count in iso_counts.items():
        assert 210_000 <= count <= 235_000, f"{name} non_emb={count} outside ~220K band"
    spread = (max(iso_counts.values()) - min(iso_counts.values())) / float(min(iso_counts.values()))
    assert spread < 0.05, f"Iso-param solver spread {spread:.4f} >= 5%: {iso_counts}"
    assert audit["ms_pdhg_v2"]["non_emb_param_ratio_vs_recall"] == pytest.approx(
        iso_counts["ms_pdhg_v2"] / float(iso_counts["dual_semiring_recall_loop"]),
        abs=1e-3,
    )

    # 3) MS-PDHG v2 exact N * D Iso-State & strict 0 auxiliary loss across all solvers
    m_mspd = solvers["ms_pdhg_v2"]
    assert isinstance(m_mspd, MSPDHGv2MazeModel)
    for g_sz in (9, 15, 21):
        assert m_mspd.state_floats(g_sz, g_sz) == g_sz * g_sz * cfg.mspd_d_model
        assert m_mspd.state_floats(g_sz, g_sz) <= m_dual.state_floats(g_sz, g_sz)
    for name, m in solvers.items():
        aux = m.aux_loss()
        assert aux.shape == () and float(aux.item()) == 0.0 and aux.requires_grad is False

    # 4) Zero forbidden absolute row/col or iteration-index params/buffers in all local models & verifiers
    forbidden = (
        "row_emb",
        "col_emb",
        "row_ids",
        "col_ids",
        "pos_emb",
        "step_emb",
        "iter_emb",
        "depth_emb",
        "loop_emb",
        "rope_cos",
        "rope_sin",
    )
    for name, m in solvers.items():
        all_names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
        for pname in all_names:
            assert not any(tok in pname.lower() for tok in forbidden), f"{name} has forbidden param/buffer {pname!r}"
        # Zero oracle arguments in forward signature
        for arg in inspect.signature(m.forward).parameters:
            assert not any(tok in arg.lower() for tok in ("target", "label", "mask", "truth", "oracle", "answer"))

    for vname in TRACK_B_V4_VERIFIERS:
        v = build_v4_verifier(vname, cfg)
        assert v.mu == 0.0
        for pname in [n for n, _ in v.named_parameters()] + [n for n, _ in v.named_buffers()]:
            assert not any(tok in pname.lower() for tok in forbidden), f"{vname} has forbidden param/buffer {pname!r}"


# ---------------------------------------------------------------------------
# 2. Zero-Shot 15x15 -> 21x21 (and Rectangular 13x19) Forward/Eval + Ghost Leakage + Equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver_name", TRACK_B_V4_SOLVERS)
def test_zero_shot_grid_size_extrapolation_all_solvers(solver_name: str) -> None:
    torch.manual_seed(101)
    cfg = TrackBV4Config()
    model = build_v4_solver(solver_name, cfg).eval()

    for gh, gw in ((15, 15), (21, 21), (13, 19)):
        grid, _ = _make_synthetic_maze_batch(2, gh, gw, seed=gh * 31 + gw)
        with torch.no_grad():
            logits = model(grid, num_steps=4, selection_mode="final", return_trace=False)
            assert isinstance(logits, torch.Tensor)
            assert logits.shape == (2, gh, gw)
            assert torch.isfinite(logits).all()

            for mode in ("final", "min_delta", "min_kl"):
                out = model(grid, num_steps=4, selection_mode=mode, return_trace=True)
                assert isinstance(out, V3ForwardOutput)
                assert out.logits.shape == (2, gh, gw)
                assert out.final_logits.shape == (2, gh, gw)
                r_exp = 4 if model.is_recurrent else 1
                assert out.all_logits.shape == (2, r_exp, gh, gw)
                assert out.step_deltas.shape == (2, r_exp)
                assert out.draft_kls.shape == (2, r_exp)
                assert out.h_norms.shape == (2, r_exp)
                assert torch.isfinite(out.logits).all()
                assert torch.isfinite(out.step_deltas).all()
                assert torch.isfinite(out.draft_kls).all()

    # Check zero persistent fixed-grid buffers leaked into state_dict
    sd = model.state_dict()
    assert not any("valid_grid" in k for k in sd)


@pytest.mark.parametrize("verifier_name", TRACK_B_V4_VERIFIERS)
def test_zero_shot_grid_size_extrapolation_all_verifiers(verifier_name: str) -> None:
    torch.manual_seed(102)
    cfg = TrackBV4Config()
    verifier = build_v4_verifier(verifier_name, cfg).eval()

    for gh, gw in ((15, 15), (21, 21), (13, 19)):
        grid, mask = _make_synthetic_maze_batch(2, gh, gw, seed=gh * 17 + gw)
        logits_scalar = torch.randn(2, gh, gw)
        logits_2cls = torch.randn(2, gh, gw, 2)
        with torch.no_grad():
            o1 = verifier(grid, logits_scalar, from_logits=True)
            o2 = verifier(grid, logits_2cls, from_logits=True)
            o3 = verifier(grid, mask, from_logits=False)
        for out in (o1, o2, o3):
            assert out.energy.shape == (2,)
            assert out.phi.shape == (2, gh, gw)
            assert torch.isfinite(out.energy).all()
            assert torch.isfinite(out.phi).all()
            assert (out.energy >= 0.0).all()
            assert (out.phi >= 0.0).all()

    if isinstance(verifier, SCBPCv2Verifier):
        # Verify exact G=25 on 15x15 and G=49 on 21x21
        g15, m15 = _make_synthetic_maze_batch(2, 15, 15, seed=1)
        p15 = F.one_hot(m15.long(), num_classes=2).float()
        x15, _, gh15, gw15, _, _ = verifier.extract_crops(g15, p15)
        assert gh15 == 5 and gw15 == 5 and x15.shape == (2 * 25, 5, 5)

        g21, m21 = _make_synthetic_maze_batch(2, 21, 21, seed=2)
        p21 = F.one_hot(m21.long(), num_classes=2).float()
        x21, _, gh21, gw21, _, _ = verifier.extract_crops(g21, p21)
        assert gh21 == 7 and gw21 == 7 and x21.shape == (2 * 49, 5, 5)


@pytest.mark.parametrize("grid_h,grid_w", [(15, 15), (21, 21)])
def test_agnostic_semiring_zero_boundary_ghost_leakage(grid_h: int, grid_w: int) -> None:
    d_model = 16
    attn = AgnosticLocal3x3SemiringAttention(d_model=d_model, n_heads=4, semiring_mode="dual_semiring").eval()
    with torch.no_grad():
        attn.qkv_proj.weight.zero_()
        attn.qkv_proj.weight[2 * d_model : 3 * d_model, :] = torch.eye(d_model)
        attn.rel_pos_bias.zero_()
        attn.o_proj.weight.copy_(torch.eye(d_model))

    x = torch.zeros((1, grid_h * grid_w, d_model))
    x[:, :, : d_model // 2] = -10.0
    x[:, :, d_model // 2 :] = 1.0
    with torch.no_grad():
        out = attn(x, grid_h, grid_w).view(grid_h, grid_w, d_model)

    trop = out[:, :, : d_model // 2]
    assert torch.allclose(trop, torch.full_like(trop, -10.0), atol=1e-5)

    sig = out[:, :, d_model // 2 :]
    for r, c in ((0, 0), (0, grid_w - 1), (grid_h - 1, 0), (grid_h - 1, grid_w - 1)):
        assert torch.allclose(sig[r, c], torch.full((d_model // 2,), 4 * 0.5), atol=1e-5)
    assert torch.allclose(sig[grid_h // 2, grid_w // 2], torch.full((d_model // 2,), 9 * 0.5), atol=1e-5)


def test_local_solvers_and_verifiers_translation_equivariance() -> None:
    pattern = torch.tensor(
        [
            [CELL_START, CELL_OPEN, CELL_WALL],
            [CELL_WALL, CELL_OPEN, CELL_OPEN],
            [CELL_OPEN, CELL_WALL, CELL_GOAL],
        ],
        dtype=torch.long,
    )
    ga = torch.full((1, 15, 15), CELL_WALL, dtype=torch.long)
    ga[0, 3:6, 3:6] = pattern  # center (4, 4)
    gb = torch.full((1, 15, 15), CELL_WALL, dtype=torch.long)
    gb[0, 6:9, 7:10] = pattern  # shifted (+3, +4) -> center (7, 8)

    cfg = TrackBV4Config()
    for name in ("ms_pdhg_v2", "dual_semiring_recall_loop", "softmax_recall_loop", "static_iso_param"):
        torch.manual_seed(17)
        m = build_v4_solver(name, cfg).eval()
        with torch.no_grad():
            la = m(ga, num_steps=1, return_trace=False)
            lb = m(gb, num_steps=1, return_trace=False)
        assert isinstance(la, torch.Tensor) and isinstance(lb, torch.Tensor)
        assert torch.allclose(la[0, 4, 4], lb[0, 7, 8], atol=1e-5), (
            f"{name} broke interior translation equivariance: {la[0,4,4].item()} vs {lb[0,7,8].item()}"
        )

    # PD-ALCE v2 interior translation equivariance (L_C = 2 -> radius 2, strictly inside 15x15)
    ya = torch.zeros((1, 15, 15), dtype=torch.float32)
    ya[0, 3:6, 3:6] = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    yb = torch.zeros((1, 15, 15), dtype=torch.float32)
    yb[0, 6:9, 7:10] = ya[0, 3:6, 3:6]
    pd_alce = PDALCEv2Verifier(cfg).eval()
    with torch.no_grad():
        va = pd_alce(ga, ya, from_logits=False)
        vb = pd_alce(gb, yb, from_logits=False)
    assert torch.allclose(va.phi[0, 4, 4], vb.phi[0, 7, 8], atol=1e-5)


# ---------------------------------------------------------------------------
# 3. HOGB ||W||_2 <= 0.98, Local Schur ||K_theta||_2 < 1, Exact Adjoint, sigma_16 & sigma_box
# ---------------------------------------------------------------------------


def test_hogb_spectral_bound_random_and_adversarial_adamw_fp32_bf16() -> None:
    torch.manual_seed(42)
    g, p, d = 9, 12, 16
    max_sn_rand = 0.0
    for idx in range(50):
        u_r = torch.zeros(g, p, d) if idx == 0 else torch.randn(g, p, d) * (5.0 if idx == 1 else 1.0)
        gam_r = torch.full((g, d), -50.0) if idx == 3 else torch.randn(g, d) * 4.0
        eta_r = torch.full((d,), 25.0) if idx == 2 else torch.randn(d) * 3.0
        w_r = materialize_hogb(u_r, gam_r, eta_r, sigma_max=0.98)
        sn = float(torch.linalg.matrix_norm(w_r, ord=2).item())
        max_sn_rand = max(max_sn_rand, sn)

    assert max_sn_rand <= 0.98 + 1e-5, f"HOGB random max spectral norm exceeded 0.98: {max_sn_rand}"

    # 10 adversarial unconstrained AdamW steps explicitly maximizing ||W||_F^2
    u_opt = torch.nn.Parameter(torch.randn(g, p, d))
    gam_opt = torch.nn.Parameter(torch.randn(g, d))
    eta_opt = torch.nn.Parameter(torch.full((d,), 5.0))
    opt = torch.optim.AdamW([u_opt, gam_opt, eta_opt], lr=0.5, weight_decay=0.0)
    max_sn_fp32 = 0.0
    max_sn_bf16 = 0.0
    for _ in range(10):
        opt.zero_grad()
        w_o = materialize_hogb(u_opt, gam_opt, eta_opt, sigma_max=0.98)
        loss = -(w_o ** 2).sum()
        loss.backward()
        assert torch.isfinite(u_opt.grad).all() and torch.isfinite(gam_opt.grad).all() and torch.isfinite(eta_opt.grad).all()
        opt.step()
        with torch.no_grad():
            w_chk = materialize_hogb(u_opt, gam_opt, eta_opt, sigma_max=0.98)
            max_sn_fp32 = max(max_sn_fp32, float(torch.linalg.matrix_norm(w_chk, ord=2).item()))
            max_sn_bf16 = max(
                max_sn_bf16,
                float(torch.linalg.matrix_norm(w_chk.to(torch.bfloat16).float(), ord=2).item()),
            )
    assert max_sn_fp32 <= 0.98 + 1e-5
    assert max_sn_bf16 < 1.0


def test_local_schur_coupling_norm_and_exact_adjoint() -> None:
    torch.manual_seed(77)
    model = _make_small_mspd(step0_init=False, dtype=torch.float64)
    gh, gw = 5, 6
    grid, _ = _make_synthetic_maze_batch(1, gh, gw, seed=77)
    cache = model.precompute(grid)

    # 1) Exact Nd x Nd matrix representation of K_theta and K_theta^T
    d = model.d_half
    n_dim = gh * gw * d
    eye = torch.eye(n_dim, dtype=torch.float64)
    k_mat = torch.zeros((n_dim, n_dim), dtype=torch.float64)
    kt_mat = torch.zeros((n_dim, n_dim), dtype=torch.float64)
    for col in range(n_dim):
        e_col = eye[col].view(1, gh, gw, d)
        k_mat[:, col] = model.apply_K(e_col, cache).reshape(-1)
        kt_mat[:, col] = model.apply_KT(e_col, cache).reshape(-1)

    sn_k = float(torch.linalg.matrix_norm(k_mat, ord=2).item())
    adj_err = float((kt_mat - k_mat.T).abs().max().item())
    assert sn_k < 0.98 + 1e-6 and sn_k < 1.0, f"||K_theta||_2 = {sn_k} >= 0.98"
    assert adj_err < 1e-13, f"FP64 ||K^T - K_adj|| = {adj_err}"

    # 2) Full-size FP32 15x15 & 21x21 adjoint inner-product check & power iteration ||K_theta||_2 < 1
    full_model = MSPDHGv2MazeModel(TrackBV4Config()).eval()
    with torch.no_grad():
        full_model.v_both.hogb_eta.fill_(4.0)
        for gh_f, gw_f in ((15, 15), (21, 21)):
            g_f, _ = _make_synthetic_maze_batch(2, gh_f, gw_f, seed=gh_f)
            c_f = full_model.precompute(g_f)
            u = torch.randn(2, gh_f, gw_f, full_model.d_half)
            v = torch.randn(2, gh_f, gw_f, full_model.d_half)
            lhs = (full_model.apply_K(u, c_f) * v).sum()
            rhs = (u * full_model.apply_KT(v, c_f)).sum()
            rel_adj = float(torch.abs(lhs - rhs).item() / (u.norm().item() * v.norm().item() + 1e-12))
            assert rel_adj < 1e-6, f"FP32 adjoint mismatch on {gh_f}x{gw_f}: {rel_adj}"

            # 30-step power iteration for ||K_theta||_2 on 15x15 / 21x21
            vec = F.normalize(torch.randn(1, gh_f, gw_f, full_model.d_half).flatten(1), dim=-1).view(
                1, gh_f, gw_f, full_model.d_half
            )
            c_1 = full_model.precompute(g_f[:1])
            for _ in range(30):
                kv = full_model.apply_K(vec, c_1)
                vec = full_model.apply_KT(kv, c_1)
                vec = vec / vec.norm().clamp(min=1e-12)
            sn_est = float(full_model.apply_K(vec, c_1).norm().item())
            assert sn_est < 0.98 + 1e-4 and sn_est < 1.0

    # 3) Extreme adversarial logit skew on local_3x3_schur_normalize
    s_ext = torch.randn(1, 2, 7, 7, 9, dtype=torch.float64) * 15.0
    vg = full_model._get_valid_grid(7, 7, s_ext.device)
    a_t, _ = local_3x3_schur_normalize(s_ext, vg)
    assert torch.isfinite(a_t).all()
    assert (a_t >= 0.0).all()
    assert (a_t[~vg.expand_as(a_t)] == 0.0).all()


def test_cancellation_free_fp32_sigma16_and_sigma_box() -> None:
    z_grid = torch.linspace(-100.0, 100.0, 4001, dtype=torch.float32)

    # Confirm naive BF16 breaks (0, 1) for z > 20
    z_bf16 = z_grid.to(torch.bfloat16)
    s_naive_bf16 = ((F.softplus(16.0 * (z_bf16 + 0.5)) - F.softplus(16.0 * (z_bf16 - 0.5))) / 16.0).float()
    assert bool((s_naive_bf16[z_grid > 20.0] < 0.5).any() or (s_naive_bf16 > 1.0 + 1e-4).any())

    # Cancellation-free FP32 under BF16 autocast stays exact and strictly in [0, 1]
    z_var = z_grid.clone().detach().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        s_cf = sigma_sharp_fp32(z_var, 16.0)
    assert s_cf.dtype == torch.float32
    d_auto = torch.autograd.grad(s_cf.sum(), z_var)[0]
    s_fp64 = sigma_sharp_fp32(z_grid.double(), 16.0)
    assert float((s_cf.detach().double() - s_fp64).abs().max().item()) < 1e-6
    assert bool((s_cf.detach() >= 0.0).all() and (s_cf.detach() <= 1.0).all())
    assert bool((s_cf.detach()[1:] >= s_cf.detach()[:-1] - 1e-7).all())
    assert bool((d_auto >= 0.0).all() and (d_auto <= 1.0 + 1e-7).all())

    # Exact derivative at z = 0.0
    z0 = torch.tensor([0.0], dtype=torch.float32, requires_grad=True)
    g0 = torch.autograd.grad(sigma_sharp_fp32(z0, 16.0).sum(), z0)[0]
    assert float(g0.item()) == pytest.approx(float(sigma_sharp_deriv(torch.tensor(0.0), 16.0).item()), abs=1e-5)

    # sigma_box: exact identity & exact derivative 1.0 at z = 0.0 and [-32, 32], strictly in (-64, 64)
    zb = torch.tensor([-200.0, -32.0, 0.0, 32.0, 200.0], dtype=torch.float64, requires_grad=True)
    yb = sigma_box(zb, 64.0)
    gb = torch.autograd.grad(yb.sum(), zb)[0]
    assert yb[2].item() == 0.0 and gb[2].item() == pytest.approx(1.0, abs=1e-12)
    assert yb[1].item() == -32.0 and yb[3].item() == 32.0
    assert yb[0].item() > -64.0 and yb[4].item() < 64.0


# ---------------------------------------------------------------------------
# 4. Moreau Prox Symmetry (0 <= J_P <= I), Fejér Monotonicity (R=1..64), Step-0 rho <= 0.560
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step0_init", [True, False])
def test_mspd_moreau_prox_fejer_monotonicity_r64_and_step0_rho(step0_init: bool) -> None:
    torch.manual_seed(202)
    model = _make_small_mspd(step0_init=step0_init, dtype=torch.float64)
    gh, gw = 4, 4
    grid, _ = _make_synthetic_maze_batch(1, gh, gw, seed=202)
    cache = model.precompute(grid)

    # 1) Exact symmetric Moreau prox Jacobian 0 <= J_Pu, J_Pv <= I
    y_test = torch.randn(1, gh, gw, model.d_half, dtype=torch.float64)
    n_u = gh * gw * model.d_half
    j_pu = torch.autograd.functional.jacobian(
        lambda y_: model._prox(
            y_, cache["lam_u"], cache["r_lam_u"], cache["s_u"], cache["b_u"], cache["c_u"], cache["Wu"]
        ),
        y_test,
    ).reshape(n_u, n_u)
    assert float((j_pu - j_pu.T).abs().max().item()) < 1e-12
    eigs_pu = torch.linalg.eigvalsh(0.5 * (j_pu + j_pu.T))
    assert float(eigs_pu.min().item()) >= -1e-12 and float(eigs_pu.max().item()) <= 1.0 + 1e-12

    # 2) Fejér monotonicity in exact M_- norm over r = 0..63 (R = 1..64)
    z_cur = torch.randn(1, gh, gw, model.d_model, dtype=torch.float64)
    traj = [z_cur.clone()]
    with torch.no_grad():
        for _ in range(220):
            z_cur = model.pdhg_step(z_cur, cache)
            traj.append(z_cur.clone())
    z_star = traj[-1]

    max_fejer_viol = -1e9
    with torch.no_grad():
        for r in range(64):
            lhs = float(model.compute_metric_norm_sq(traj[r + 1] - z_star, cache).item())
            rhs = float(model.compute_metric_norm_sq(traj[r] - z_star, cache).item()) - float(
                model.compute_metric_norm_sq(traj[r + 1] - traj[r], cache).item()
            )
            max_fejer_viol = max(max_fejer_viol, lhs - rhs)
    assert max_fejer_viol <= 1e-8, f"Fejér monotonicity violated (step0={step0_init}): {max_fejer_viol}"

    # 3) Exact Step-0 spectral radius rho(J_T) <= 0.560
    if step0_init:
        z0 = torch.zeros(1, gh, gw, model.d_model, dtype=torch.float64)
        n_z = gh * gw * model.d_model
        j_t = torch.autograd.functional.jacobian(lambda z_: model.pdhg_step(z_, cache), z0).reshape(n_z, n_z)
        rho_exact = float(torch.linalg.eigvals(j_t).abs().max().item())
        assert rho_exact <= 0.560 + 1e-6, f"Step-0 spectral radius rho(J_T)={rho_exact:.4f} > 0.560"


# ---------------------------------------------------------------------------
# 5. Lock L5 T-GMRES(m=8, mu=2e-3) Hook-Order Parity, m=0 2-Step Parity, R=1 Proj, O(1) Memory
# ---------------------------------------------------------------------------


def test_lock_l5_tgmres_hook_order_parity_and_m0_2step_exactness() -> None:
    torch.manual_seed(303)
    model = _make_small_mspd(step0_init=False, use_r1_proj=False, dtype=torch.float32)
    gh, gw = 4, 4
    grid, target = _make_synthetic_maze_batch(4, gh, gw, seed=303)
    params = tuple(p for p in model.parameters() if p.requires_grad)

    # Construct mixed batch: samples 0,1 converged at z* (m=1); samples 2,3 far from z* (m=0)
    with torch.no_grad():
        c_ng = model.precompute(grid)
        z_conv = model.init_state(grid, c_ng)
        for _ in range(180):
            z_conv = model.pdhg_step(z_conv, c_ng)
        z_rm2_mix = z_conv.clone()
        z_rm2_mix[2:] = z_conv[2:] + torch.randn_like(z_conv[2:]) * 4.0

    # 1) Verify our production Lock L5 post-hook engine on converged samples (0,1) vs exact long-unroll IFT
    # Compute exact IFT adjoint a_exact = (I - J_T^T)^{-1} g_star on samples (0, 1)
    cache_c = model.precompute(grid[:2])
    z_c1 = z_rm2_mix[:2].detach().requires_grad_(True)
    z_c2 = model.pdhg_step(z_c1, cache_c)
    logits_c = model._decode_logits(z_c2, gh, gw)
    loss_c = F.binary_cross_entropy_with_logits(logits_c, target[:2])
    g_c = torch.autograd.grad(loss_c, z_c2, retain_graph=True)[0].detach()

    dim_z = gh * gw * model.d_model
    a_exact_ift = torch.zeros_like(g_c)
    for b in range(2):
        cb = {
            k: (v[b : b + 1] if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[0] == 2 else v)
            for k, v in cache_c.items()
        }
        jb = torch.autograd.functional.jacobian(
            lambda zb: model.pdhg_step(zb.unsqueeze(0), cb).squeeze(0),
            z_c1[b],
        ).reshape(dim_z, dim_z)
        ab = torch.eye(dim_z) - jb.T
        a_exact_ift[b] = torch.linalg.solve(ab, g_c[b].reshape(-1)).reshape(gh, gw, model.d_model)

    # Confirm buggy PRE-hook collapses T-GMRES into JFB (rel_err > 0.30) while POST-hook clears < 0.05!
    cache_chk = model.precompute(grid[:2])
    z_rm1_chk = model.pdhg_step(z_rm2_mix[:2].detach(), cache_chk)
    z_r_chk = model.pdhg_step(z_rm1_chk, cache_chk)
    m1 = torch.ones((2, 1, 1, 1))

    # Buggy pre-hook
    h_bug = z_rm1_chk.register_hook(lambda g: (1.0 - m1) * g)
    try:
        a_buggy = t_gmres_solve(
            lambda q: q - torch.autograd.grad(z_r_chk, z_rm1_chk, grad_outputs=q, retain_graph=True)[0],
            g_c,
            m=8,
            mu=2e-3,
        )
    finally:
        h_bug.remove()
    err_buggy = float((a_buggy - a_exact_ift).norm().item() / a_exact_ift.norm().item())
    assert err_buggy > 0.30, f"Expected buggy pre-hook to fail (>0.30), got {err_buggy}"

    # Fixed post-hook (no hook registered during T-GMRES!)
    a_fixed = t_gmres_solve(
        lambda q: q - torch.autograd.grad(z_r_chk, z_rm1_chk, grad_outputs=q, retain_graph=True)[0],
        g_c,
        m=8,
        mu=2e-3,
    )
    err_fixed = float((a_fixed - a_exact_ift).norm().item() / a_exact_ift.norm().item())
    assert err_fixed < 0.05, f"Lock L5 post-hook T-GMRES rel_err={err_fixed:.4f} >= 0.05"

    # 2) Verify production `_compute_equilibrium_param_grads` on converged samples matches exact IFT param grads < 0.05
    g_prod_conv = model._compute_equilibrium_param_grads(
        grid=grid[:2],
        target_mask=target[:2],
        z_rm2=z_rm2_mix[:2],
        r_fwd=16,
        backward_mode="tgmres",
        params=params,
    )
    # Exact IFT parameter gradients = dL/dtheta_head + (dT/dtheta_core)^T a_exact_ift
    model.zero_grad(set_to_none=True)
    cache_ref = model.precompute(grid[:2])
    z_ref_in = z_rm2_mix[:2].detach()
    z_ref_out = model.pdhg_step(z_ref_in, cache_ref)
    z_ref_head = z_ref_out.detach().requires_grad_(True)
    loss_ref_h = F.binary_cross_entropy_with_logits(model._decode_logits(z_ref_head, gh, gw), target[:2])
    loss_ref_h.backward()
    z_ref_out.backward(a_exact_ift)
    g_exact_conv = [p.grad.clone() if p.grad is not None else None for p in params]

    num = sum(
        float((ga - gb).pow(2).sum().item())
        for ga, gb in zip(g_prod_conv, g_exact_conv)
        if ga is not None and gb is not None
    )
    den = sum(float(gb.pow(2).sum().item()) for gb in g_exact_conv if gb is not None) + 1e-12
    param_rel_err = math.sqrt(num / den)
    assert param_rel_err < 0.05, f"Production T-GMRES param rel_err={param_rel_err:.4f} >= 0.05"

    # 3) Verify pure unconverged (m=0) samples match exact 2-step BPTT to ~0.0 (< 1e-6)!
    g_prod_unconv = model._compute_equilibrium_param_grads(
        grid=grid[2:],
        target_mask=target[2:],
        z_rm2=z_rm2_mix[2:],
        r_fwd=16,
        backward_mode="tgmres",
        params=params,
    )
    model.zero_grad(set_to_none=True)
    cache_u = model.precompute(grid[2:])
    zu1 = model.pdhg_step(z_rm2_mix[2:].detach(), cache_u)
    zu2 = model.pdhg_step(zu1, cache_u)
    loss_u = F.binary_cross_entropy_with_logits(model._decode_logits(zu2, gh, gw), target[2:])
    loss_u.backward()
    g_exact_2step = [p.grad.clone() if p.grad is not None else None for p in params]

    max_m0_diff = 0.0
    for ga, gb in zip(g_prod_unconv, g_exact_2step):
        if ga is None and gb is None:
            continue
        assert ga is not None and gb is not None
        max_m0_diff = max(max_m0_diff, float((ga - gb).abs().max().item()))
    assert max_m0_diff < 1e-6, f"m=0 2-step BPTT parity diff={max_m0_diff:.3e} >= 1e-6"

    # 4) Mixed batch (m=[1, 1, 0, 0]): combined gradient matches exact 0.5 * (IFT_conv + 2step_unconv) < 0.05!
    g_prod_mixed = model._compute_equilibrium_param_grads(
        grid=grid,
        target_mask=target,
        z_rm2=z_rm2_mix,
        r_fwd=16,
        backward_mode="tgmres",
        params=params,
    )
    g_exact_mixed = [
        (0.5 * (gc + gu)) if (gc is not None and gu is not None) else None
        for gc, gu in zip(g_exact_conv, g_exact_2step)
    ]
    num_mix = sum(
        float((ga - gb).pow(2).sum().item())
        for ga, gb in zip(g_prod_mixed, g_exact_mixed)
        if ga is not None and gb is not None
    )
    den_mix = sum(float(gb.pow(2).sum().item()) for gb in g_exact_mixed if gb is not None) + 1e-12
    mixed_rel_err = math.sqrt(num_mix / den_mix)
    assert mixed_rel_err < 0.05, f"Mixed-batch T-GMRES param rel_err={mixed_rel_err:.4f} >= 0.05"

    # 5) End-to-end compute_loss(backward_mode='tgmres') vs full BPTT at equilibrium (R=120): rel_err < 0.05!
    model.zero_grad(set_to_none=True)
    loss_tg, metrics_tg = model.compute_loss(grid[:2], target[:2], num_steps=120, backward_mode="tgmres")
    assert metrics_tg["unconverged_frac"] == 0.0
    loss_tg.backward()
    g_e2e_tg = [p.grad.clone() if p.grad is not None else None for p in params]

    model.zero_grad(set_to_none=True)
    loss_bp, _ = model.compute_loss(grid[:2], target[:2], num_steps=120, backward_mode="bptt")
    assert abs(float(loss_tg.item()) - float(loss_bp.item())) < 1e-6
    loss_bp.backward()
    g_e2e_bp = [p.grad.clone() if p.grad is not None else None for p in params]

    num_e2e = sum(
        float((ga - gb).pow(2).sum().item())
        for ga, gb in zip(g_e2e_tg, g_e2e_bp)
        if ga is not None and gb is not None
    )
    den_e2e = sum(float(gb.pow(2).sum().item()) for gb in g_e2e_bp if gb is not None) + 1e-12
    e2e_rel_err = math.sqrt(num_e2e / den_e2e)
    assert e2e_rel_err < 0.05, f"End-to-end T-GMRES vs full BPTT(R=120) rel_err={e2e_rel_err:.4f} >= 0.05"


def test_r1_projection_cosine_and_live_wu0_wv0_grads() -> None:
    torch.manual_seed(404)
    # 1) 100 adversarial obtuse conflicts: cos(g_total, g_main) >= 0.970 identically
    min_cos = 1.0
    for _ in range(100):
        gm = torch.randn(128, dtype=torch.float64)
        g1 = -5.0 * gm + torch.randn(128, dtype=torch.float64) * 2.0
        assert float((g1 @ gm).item()) < 0.0
        gtot = project_conflict_free_r1_grads([gm], [g1], alpha_1=0.25)[0]
        assert gtot is not None
        cos_val = float((gtot @ gm).item() / (gtot.norm().item() * gm.norm().item()))
        min_cos = min(min_cos, cos_val)
    assert min_cos >= 0.970, f"R=1 Proj cosine dropped below 0.970: {min_cos}"

    # 2) Pure T-GMRES leaves W_u0/W_v0 grad == None; enabling R=1 Proj restores live grads!
    grid, target = _make_synthetic_maze_batch(2, 6, 6, seed=404)
    m_no_r1 = _make_small_mspd(step0_init=True, use_r1_proj=False)
    m_no_r1.zero_grad(set_to_none=True)
    loss_no, _ = m_no_r1.compute_loss(grid, target, num_steps=16, backward_mode="tgmres")
    loss_no.backward()
    assert m_no_r1.W_u0.weight.grad is None and m_no_r1.W_v0.weight.grad is None

    m_with_r1 = _make_small_mspd(step0_init=True, use_r1_proj=True)
    m_with_r1.zero_grad(set_to_none=True)
    loss_yes, _ = m_with_r1.compute_loss(grid, target, num_steps=16, backward_mode="tgmres")
    loss_yes.backward()
    assert m_with_r1.W_u0.weight.grad is not None and float(m_with_r1.W_u0.weight.grad.norm().item()) > 0.0
    assert m_with_r1.W_v0.weight.grad is not None and float(m_with_r1.W_v0.weight.grad.norm().item()) > 0.0


def test_tgmres_strict_o1_saved_memory_independent_of_r() -> None:
    """Prove T-GMRES saved autograd activation bytes are strictly constant across R = 16, 32, 64."""
    torch.manual_seed(505)
    model = _make_small_mspd(step0_init=True, use_r1_proj=True)
    grid, target = _make_synthetic_maze_batch(2, 9, 9, seed=505)

    def measure_saved_bytes(backward_mode: str, r_steps: int) -> int:
        saved_ids: set[int] = set()
        total_bytes = 0

        def pack(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            if id(t) not in saved_ids:
                saved_ids.add(id(t))
                total_bytes += t.numel() * t.element_size()
            return t

        def unpack(t: torch.Tensor) -> torch.Tensor:
            return t

        model.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            loss, _ = model.compute_loss(grid, target, num_steps=r_steps, backward_mode=backward_mode)
        loss.backward()
        return total_bytes

    tg_16 = measure_saved_bytes("tgmres", 16)
    tg_32 = measure_saved_bytes("tgmres", 32)
    tg_64 = measure_saved_bytes("tgmres", 64)
    assert tg_16 == tg_32 == tg_64, f"T-GMRES saved memory grew with R: R16={tg_16}, R32={tg_32}, R64={tg_64}"

    bptt_8 = measure_saved_bytes("bptt", 8)
    bptt_24 = measure_saved_bytes("bptt", 24)
    assert bptt_24 > 2.2 * bptt_8, f"Expected linear BPTT memory growth: R8={bptt_8}, R24={bptt_24}"
    assert tg_64 < bptt_8, f"Expected T-GMRES(R=64) saved bytes ({tg_64}) << BPTT(R=8) ({bptt_8})"


# ---------------------------------------------------------------------------
# 6. Step-0 Zero Dead Params in FP32 & BF16 Autocast + Clean WD=0 Scalar/HOGB Split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver_name", TRACK_B_V4_SOLVERS)
@pytest.mark.parametrize("use_bf16", [False, True])
def test_step0_zero_dead_params_and_wd0_split_solvers(solver_name: str, use_bf16: bool) -> None:
    torch.manual_seed(606)
    cfg = TrackBV4Config(
        mspd_train_r_min=6,
        mspd_train_r_max=6,
        recall_train_min=4,
        recall_train_max=4,
    )
    model = build_v4_solver(solver_name, cfg).train()

    # 1) Clean WD=0 split: HOGB, embeddings, 1D/scalars, biases (incl. rel_pos_bias), norms, theta_h, kappa_tilde
    groups = split_v4_weight_decay_params(model, weight_decay=0.05)
    assert len(groups) == 2 and groups[0]["weight_decay"] == 0.05 and groups[1]["weight_decay"] == 0.0
    decay_ids = {id(p) for p in groups[0]["params"]}
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    assert decay_ids.isdisjoint(nodecay_ids)
    assert (decay_ids | nodecay_ids) == {id(p) for p in model.parameters() if p.requires_grad}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_1d_or_scalar = sum(s > 1 for s in p.shape) < 2
        must_no_decay = is_1d_or_scalar or any(
            tok in name for tok in ("tok_emb", "norm", "bias", "hogb_", "theta_h", "kappa_tilde")
        )
        if must_no_decay:
            assert id(p) in nodecay_ids, f"{solver_name}: expected WD=0 for {name} (shape={tuple(p.shape)})"

    # 2) Step-0 forward + backward in FP32 and BF16 autocast: zero dead params, zero NaN/Inf
    grid, target = _make_synthetic_maze_batch(2, 9, 9, seed=606)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        loss, _ = model.compute_loss(grid, target)
    assert torch.isfinite(loss), f"{solver_name} (bf16={use_bf16}): non-finite loss"
    loss.backward()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"DEAD (None) grad in {solver_name} (bf16={use_bf16}): {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in {solver_name} (bf16={use_bf16}): {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"DEAD (0.0) grad in {solver_name} (bf16={use_bf16}): {name}"


@pytest.mark.parametrize("mode", MSPD_BACKWARD_MODES)
def test_mspd_all_backward_modes_zero_dead_params(mode: str) -> None:
    torch.manual_seed(617)
    cfg = TrackBV4Config(mspd_backward_mode=mode, mspd_train_r_min=6, mspd_train_r_max=6)
    model = MSPDHGv2MazeModel(cfg).train()
    grid, target = _make_synthetic_maze_batch(2, 9, 9, seed=617)
    model.zero_grad(set_to_none=True)
    loss, metrics = model.compute_loss(grid, target, num_steps=6, backward_mode=mode)
    assert torch.isfinite(loss) and "task_bce" in metrics
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"mode={mode}: bad grad on {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"mode={mode}: dead 0.0 grad on {name}"


@pytest.mark.parametrize("verifier_name", TRACK_B_V4_VERIFIERS)
@pytest.mark.parametrize("use_bf16", [False, True])
def test_step0_zero_dead_params_and_wd0_split_verifiers(verifier_name: str, use_bf16: bool) -> None:
    torch.manual_seed(628)
    cfg = TrackBV4Config()
    verifier = build_v4_verifier(verifier_name, cfg).train()

    groups = split_v4_weight_decay_params(verifier, weight_decay=0.05)
    decay_ids = {id(p) for p in groups[0]["params"]}
    nodecay_ids = {id(p) for p in groups[1]["params"]}
    assert decay_ids.isdisjoint(nodecay_ids)
    assert (decay_ids | nodecay_ids) == {id(p) for p in verifier.parameters() if p.requires_grad}
    assert id(verifier.emb.weight) in nodecay_ids

    grid, target = _make_synthetic_maze_batch(4, 15, 15, seed=628)
    rng = torch.Generator(device="cpu").manual_seed(628)
    verifier.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
        loss, _ = verifier.compute_verifier_loss(grid, target, rng=rng)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in verifier.named_parameters():
        assert p.grad is not None, f"DEAD (None) grad in {verifier_name} (bf16={use_bf16}): {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in {verifier_name} (bf16={use_bf16}): {name}"
        assert float(p.grad.abs().sum().item()) > 0.0, f"DEAD (0.0) grad in {verifier_name} (bf16={use_bf16}): {name}"


# ---------------------------------------------------------------------------
# 7. Open-Loop Verifiers: DPI Invariance, Overflow-Free E_max, Lock L6 Modal i_ref, Disjoint Grads, SC-BPC Light-Cone
# ---------------------------------------------------------------------------


def test_open_loop_verifiers_dpi_emax_lock_l6_and_disjoint_grads() -> None:
    torch.manual_seed(707)
    cfg = TrackBV4Config()
    pd_alce = PDALCEv2Verifier(cfg)
    sc_bpc = SCBPCv2Verifier(cfg)

    # 1) Exact DPI invariance (z -> 10*z gives exact 0.0 diff on BOTH scalar [B,H,W] & 2-class [B,H,W,2] logits)
    for gh, gw in ((15, 15), (21, 21)):
        grid, _ = _make_synthetic_maze_batch(2, gh, gw, seed=gh)
        z_scalar = torch.randn(2, gh, gw)
        z_2cls = torch.randn(2, gh, gw, 2)
        with torch.no_grad():
            assert float((pd_alce.score(grid, z_scalar) - pd_alce.score(grid, 10.0 * z_scalar)).abs().max().item()) == 0.0
            assert float((pd_alce.score(grid, z_2cls) - pd_alce.score(grid, 10.0 * z_2cls)).abs().max().item()) == 0.0
            assert float((sc_bpc.certificate(grid, z_scalar) - sc_bpc.certificate(grid, 10.0 * z_scalar)).abs().max().item()) == 0.0
            assert float((sc_bpc.certificate(grid, z_2cls) - sc_bpc.certificate(grid, 10.0 * z_2cls)).abs().max().item()) == 0.0

    # 2) Overflow-free E_max: E_max(0) === 0.0, E_max(M e_i) == M, FP64 gradcheck=True
    assert float(overflow_free_emax(torch.zeros(2, 225), tau=0.1).abs().max().item()) == 0.0
    for m_val in (1e-3, 1.0, 50.0, 500.0):
        v_one = torch.zeros(1, 441, dtype=torch.float32)
        v_one[0, 137] = m_val
        em = overflow_free_emax(v_one, tau=0.1)
        assert torch.isfinite(em).all()
        assert abs(float(em.item()) - m_val) < 1e-4

    v_gc = (torch.rand(2, 16, dtype=torch.float64) * 5.0 + 0.01).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda v_: overflow_free_emax(v_, tau=0.1), (v_gc,), eps=1e-6, atol=1e-6)

    # 3) Lock L6 modal i_ref sampling: 100% modal Open token, 0% unique Start/Goal tokens
    g15, y15 = _make_synthetic_maze_batch(4, 15, 15, seed=707)
    rng = torch.Generator(device="cpu").manual_seed(707)
    for _ in range(25):
        out_neg = generate_pdalce_negatives(g15, y15, rng=rng)
        # All sampled i_ref tokens MUST be CELL_OPEN (multiplicity >= 2), NEVER unique START or GOAL!
        assert all(tok == CELL_OPEN for tok in out_neg["sampled_ref_tokens"])
        assert len(out_neg["negatives"]) == 4
        for y_neg in out_neg["negatives"]:
            assert bool(((y_neg == 0.0) | (y_neg == 1.0)).all().item())  # strictly crisp H === 0

    # 4) Exact disjoint parameter grads: L_task -> grad_phi/psi === None; L_verif -> grad_theta === None
    solver = MSPDHGv2MazeModel(TrackBV4Config(mspd_d_model=12, mspd_n_heads=2, mspd_g_prox=2, mspd_p_hh=4))
    solver.zero_grad(set_to_none=True)
    pd_alce.zero_grad(set_to_none=True)
    sc_bpc.zero_grad(set_to_none=True)

    loss_task, _ = solver.compute_loss(g15, y15, num_steps=4, backward_mode="bptt")
    loss_task.backward()
    assert all(p.grad is None for p in pd_alce.parameters())
    assert all(p.grad is None for p in sc_bpc.parameters())
    assert any(p.grad is not None and float(p.grad.norm().item()) > 0.0 for p in solver.parameters())

    # Pass LIVE solver logits (requires_grad=True!) into verifiers -> grad_theta MUST STILL BE None!
    solver.zero_grad(set_to_none=True)
    live_logits = solver(g15, num_steps=2, return_trace=False)
    assert isinstance(live_logits, torch.Tensor) and live_logits.requires_grad

    l_pd, _ = pd_alce.compute_verifier_loss(g15, y15, online_drafts=live_logits, rng=rng)
    l_sc, _ = sc_bpc.compute_verifier_loss(g15, y15, rng=rng)
    # Also include direct forward score on live_logits
    l_direct = pd_alce.score(g15, live_logits, from_logits=True).mean() + sc_bpc.certificate(
        g15, live_logits, from_logits=True
    ).mean()
    (l_pd + l_sc + l_direct).backward()

    assert all(p.grad is None for p in solver.parameters()), "Verifier leaked gradient into solver parameters!"
    assert any(p.grad is not None and float(p.grad.norm().item()) > 0.0 for p in pd_alce.parameters())
    assert any(p.grad is not None and float(p.grad.norm().item()) > 0.0 for p in sc_bpc.parameters())


def test_scbpc_unfold_translation_equivariance_and_3layer_chebyshev_lightcone() -> None:
    torch.manual_seed(808)
    sc_bpc = SCBPCv2Verifier(TrackBV4Config()).eval()

    # 1) Exact F.unfold 3x3 -> 5x5 translation equivariance (0.0 diff across shifted tiles on 15x15)
    pat_x = torch.randint(0, 4, (5, 5))
    pat_p = F.one_hot(torch.randint(0, 2, (5, 5)), num_classes=2).float()

    x_a = torch.zeros((1, 15, 15), dtype=torch.long)
    p_a = torch.zeros((1, 15, 15, 2)); p_a[..., 0] = 1.0
    x_a[0, 2:7, 2:7] = pat_x
    p_a[0, 2:7, 2:7] = pat_p  # tile (1, 1)

    x_b = torch.zeros((1, 15, 15), dtype=torch.long)
    p_b = torch.zeros((1, 15, 15, 2)); p_b[..., 0] = 1.0
    x_b[0, 8:13, 5:10] = pat_x
    p_b[0, 8:13, 5:10] = pat_p  # tile (3, 2)

    with torch.no_grad():
        xa_c, pa_c, _, gw_t, _, _ = sc_bpc.extract_crops(x_a, p_a)
        xb_c, pb_c, _, _, _, _ = sc_bpc.extract_crops(x_b, p_b)
        qa = sc_bpc.forward_crops(xa_c, pa_c)[1 * gw_t + 1]
        qb = sc_bpc.forward_crops(xb_c, pb_c)[3 * gw_t + 2]
        assert float((qa - qb).abs().max().item()) < 1e-6

    # 2) Exact 3-layer Chebyshev light-cone: 225/225 in-crop sensitivity, exact 0.0 out-of-crop
    u_grid = torch.randn(1, 15, 15, sc_bpc.d_model, requires_grad=True)
    u_pad = F.pad(u_grid.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)
    u_crops = F.unfold(u_pad, kernel_size=5, stride=3).transpose(1, 2).reshape(25, sc_bpc.d_model, 5, 5).permute(0, 2, 3, 1)
    u_center = u_crops[2 * 5 + 2 : 2 * 5 + 3]  # tile (2, 2) -> exact grid region [5:10, 5:10]
    h = u_center
    for blk in sc_bpc.layers:
        h = blk(h)
    q_center = sc_bpc.head(h)

    in_crop_nonzero = 0
    out_crop_max = 0.0
    for ri in range(1, 4):
        for ci in range(1, 4):
            g_u = torch.autograd.grad(q_center[0, ri, ci, 0], u_grid, retain_graph=True)[0][0]
            gn = g_u.norm(dim=-1)
            in_crop_nonzero += int((gn[5:10, 5:10] > 1e-8).sum().item())
            mask_out = torch.ones((15, 15), dtype=torch.bool)
            mask_out[5:10, 5:10] = False
            out_crop_max = max(out_crop_max, float(gn[mask_out].max().item()))

    assert in_crop_nonzero == 9 * 25
    assert out_crop_max == 0.0


# ---------------------------------------------------------------------------
# 8. 1-Step CPU Training Smoke on 15x15 + Zero-Shot Eval on 21x21 (All Solvers & Verifiers)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver_name", TRACK_B_V4_SOLVERS)
def test_one_step_cpu_train_15x15_and_eval_21x21_solvers(solver_name: str) -> None:
    torch.manual_seed(909)
    cfg = TrackBV4Config(
        mspd_train_r_min=6,
        mspd_train_r_max=6,
        recall_train_min=4,
        recall_train_max=4,
    )
    model = build_v4_solver(solver_name, cfg).train()
    opt = torch.optim.AdamW(split_v4_weight_decay_params(model, weight_decay=0.01), lr=1e-3)

    g15, y15 = _make_synthetic_maze_batch(2, 15, 15, seed=909)
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    opt.zero_grad(set_to_none=True)
    loss, metrics = model.compute_loss(g15, y15)
    assert torch.isfinite(loss) and "task_bce" in metrics
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    # Confirm parameters updated and remained finite
    changed = sum(
        1 for b_p, p in zip(before, (p for p in model.parameters() if p.requires_grad)) if not torch.equal(b_p, p.detach())
    )
    assert changed > 0
    assert all(torch.isfinite(p).all() for p in model.parameters())

    # Post-update HOGB spectral constraint still strictly <= 0.98
    if isinstance(model, MSPDHGv2MazeModel):
        with torch.no_grad():
            for hogb in (model.v_both, model.w_u, model.w_v):
                sn = float(torch.linalg.matrix_norm(hogb.materialize(), ord=2).item())
                assert sn <= 0.98 + 1e-5

    # Zero-shot eval on 21x21 (ood_deep_21)
    model.eval()
    g21, _ = _make_synthetic_maze_batch(2, 21, 21, seed=910)
    with torch.no_grad():
        out21 = model(g21, num_steps=6, selection_mode="final", return_trace=True)
    assert isinstance(out21, V3ForwardOutput)
    assert out21.logits.shape == (2, 21, 21)
    assert torch.isfinite(out21.logits).all()


@pytest.mark.parametrize("verifier_name", TRACK_B_V4_VERIFIERS)
def test_one_step_cpu_train_15x15_and_eval_21x21_verifiers(verifier_name: str) -> None:
    torch.manual_seed(919)
    cfg = TrackBV4Config()
    verifier = build_v4_verifier(verifier_name, cfg).train()
    opt = torch.optim.AdamW(split_v4_weight_decay_params(verifier, weight_decay=0.01), lr=1e-3)

    g15, y15 = _make_synthetic_maze_batch(4, 15, 15, seed=919)
    rng = torch.Generator(device="cpu").manual_seed(919)
    opt.zero_grad(set_to_none=True)
    loss, _ = verifier.compute_verifier_loss(g15, y15, rng=rng)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in verifier.parameters())

    # Zero-shot eval on 21x21
    verifier.eval()
    g21, y21 = _make_synthetic_maze_batch(2, 21, 21, seed=920)
    with torch.no_grad():
        out21 = verifier(g21, y21, from_logits=False)
    assert out21.energy.shape == (2,) and out21.phi.shape == (2, 21, 21)
    assert torch.isfinite(out21.energy).all() and torch.isfinite(out21.phi).all()


def test_agnostic_recall_exact_parity_with_v3_on_9x9() -> None:
    """Grid-size-agnostic v4 recall loops match frozen models_v3.py bit-for-bit on 9x9 under identical weights."""
    from ruleshift.phase8.track_b.models_v3 import SoftmaxRecallLoopMazeModel

    torch.manual_seed(930)
    g9 = torch.randint(0, 4, (3, 9, 9))
    for v3_cls, v4_cls in (
        (DualSemiringRecallLoopMazeModel, AgnosticDualSemiringRecallLoop),
        (SoftmaxRecallLoopMazeModel, AgnosticSoftmaxRecallLoop),
    ):
        m3 = v3_cls(TrackBV3Config(grid_size=9)).eval()
        m4 = v4_cls(TrackBV4Config()).eval()
        m4.load_state_dict(m3.state_dict(), strict=True)
        with torch.no_grad():
            o3 = m3(g9, num_steps=6, return_trace=False)
            o4 = m4(g9, num_steps=6, return_trace=False)
        assert isinstance(o3, torch.Tensor) and isinstance(o4, torch.Tensor)
        assert float((o3 - o4).abs().max().item()) < 1e-6


def test_mspd_global_1_cocoercivity_and_grad_accumulation() -> None:
    """Verify Theorem 2'(1) global 1-co-coercivity spec(A) in D(1/2, 1/2) and exact T-GMRES grad accumulation."""
    torch.manual_seed(940)
    model = _make_small_mspd(step0_init=False, use_r1_proj=True, dtype=torch.float64)
    gh, gw = 4, 4
    grid, target = _make_synthetic_maze_batch(2, gh, gw, seed=940)
    cache = model.precompute(grid[:1])

    z_pt = torch.randn(1, gh, gw, model.d_model, dtype=torch.float64) * 3.0
    nd = gh * gw * model.d_half
    j_raw = torch.autograd.functional.jacobian(lambda z_: model.pdhg_step(z_, cache), z_pt).reshape(2 * nd, 2 * nd)
    d_h = model.d_half
    perm = [i * (2 * d_h) + c for i in range(gh * gw) for c in range(d_h)] + [
        i * (2 * d_h) + d_h + c for i in range(gh * gw) for c in range(d_h)
    ]
    perm_t = torch.tensor(perm, dtype=torch.long)
    j_uv = j_raw[perm_t][:, perm_t]

    k_mat = torch.zeros((nd, nd), dtype=torch.float64)
    eye_nd = torch.eye(nd, dtype=torch.float64)
    for col in range(nd):
        k_mat[:, col] = model.apply_K(eye_nd[col].view(1, gh, gw, d_h), cache).reshape(-1)
    m_mat = torch.zeros((2 * nd, 2 * nd), dtype=torch.float64)
    m_mat[:nd, :nd] = (1.0 / float(cache["tau"].item())) * eye_nd
    m_mat[nd:, nd:] = (1.0 / float(cache["sig"].item())) * eye_nd
    m_mat[:nd, nd:] = -k_mat.T
    m_mat[nd:, :nd] = -k_mat
    evals_m, evecs_m = torch.linalg.eigh(m_mat)
    l_m = evecs_m @ torch.diag(evals_m.sqrt()) @ evecs_m.T
    l_inv = evecs_m @ torch.diag(1.0 / evals_m.sqrt()) @ evecs_m.T
    a_tilde = torch.eye(2 * nd, dtype=torch.float64) - (l_m @ j_uv @ l_inv).T

    w_cplx = torch.complex(
        torch.randn(100, 2 * nd, dtype=torch.float64),
        torch.randn(100, 2 * nd, dtype=torch.float64),
    )
    w_cplx = w_cplx / w_cplx.norm(dim=-1, keepdim=True)
    aw = w_cplx @ a_tilde.to(torch.complex128).T
    min_margin = float(((w_cplx.conj() * aw).sum(dim=-1).real - (aw.abs() ** 2).sum(dim=-1)).min().item())
    max_disk_rad = float((torch.linalg.eigvals(a_tilde) - 0.5).abs().max().item())
    assert min_margin >= -1e-6, f"1-co-coercivity violated: min_margin={min_margin}"
    assert max_disk_rad <= 0.5 + 1e-6, f"spec(A) left D(1/2, 1/2): max_rad={max_disk_rad}"

    # Verify exact gradient accumulation & loss scaling linearity on T-GMRES + R=1 Proj
    m32 = _make_small_mspd(step0_init=True, use_r1_proj=True, dtype=torch.float32)
    m32.zero_grad(set_to_none=True)
    l_full, _ = m32.compute_loss(grid, target, num_steps=16, backward_mode="tgmres")
    l_full.backward()
    g_full = [p.grad.clone() for p in m32.parameters()]

    m32.zero_grad(set_to_none=True)
    l1, _ = m32.compute_loss(grid, target, num_steps=16, backward_mode="tgmres")
    (0.5 * l1).backward()
    l2, _ = m32.compute_loss(grid, target, num_steps=16, backward_mode="tgmres")
    (0.5 * l2).backward()
    g_acc = [p.grad.clone() for p in m32.parameters()]
    assert max(float((a - b).abs().max().item()) for a, b in zip(g_full, g_acc)) < 1e-6

