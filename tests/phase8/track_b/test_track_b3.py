"""Rigorous unit tests for Track B Math v3 (`B3-MathShowdown`):
- Parameter parity (`< 5%` spread across 3 solvers; EXACT `0` diff between softmax & dual_semiring);
- Zero boundary ghost leakage in Tropical `(max, +)` and Unnormalized Sigmoid-Sum at grid corners/edges;
- Strict translation equivariance & zero absolute row/col or iteration-index embeddings;
- ASCPF exact adjointness, strict 2D spatial operator norm `||K_eff x||_2 <= 1.001 ||x||_2`, and 100%
  strict Lyapunov monotone descent `E(h^(r+1)) <= E(h^(r)) + 1e-5` at `use_nesterov=False`;
- Verifier strict output-space grounding, zero oracle leakage, positive `mu` disjoint-cycle separation,
  and PD-RelE exact `0.0` gradient into verifier parameters during solver backward pass;
- End-to-end CPU `--smoke` test covering all 3 solvers, Stage 3a verifier calibration, and shard merge.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from ruleshift.phase8.track_b.benchmarks import (
    CELL_GOAL,
    CELL_OPEN,
    CELL_START,
    CELL_WALL,
    DepthStratifiedMaze,
)
from ruleshift.phase8.track_b.models_v3 import (
    TRACK_B_V3_SOLVERS,
    ASCPFPotentialFlowMazeModel,
    Local3x3SemiringAttention,
    LocalRelationalEnergyVerifier,
    PDRelEClosedLoopWrapper,
    TrackBV3Config,
    V3ForwardOutput,
    audit_v3_parity,
    build_v3_solver,
    split_weight_decay_params,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts" / "phase8" / "track_b"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
import run_b3_probe  # noqa: E402


def test_v3_parameter_parity_and_exact_zero_semiring_diff() -> None:
    cfg = TrackBV3Config()
    audit = audit_v3_parity(cfg)

    m_soft = build_v3_solver("softmax_recall_loop", cfg)
    m_dual = build_v3_solver("dual_semiring_recall_loop", cfg)
    m_ascpf = build_v3_solver("ascpf_potential_flow", cfg)

    # Exact 0 parameter difference (including exact named parameter shapes!) between softmax & dual_semiring
    soft_shapes = [(n, tuple(p.shape)) for n, p in m_soft.named_parameters()]
    dual_shapes = [(n, tuple(p.shape)) for n, p in m_dual.named_parameters()]
    assert soft_shapes == dual_shapes
    assert m_soft.count_params() == m_dual.count_params()
    assert m_soft.count_params(exclude_embeddings=True) == m_dual.count_params(exclude_embeddings=True)

    # Strict < 5% non-embedding parity across all 3 solvers, anchored around ~222K
    non_embs = [m.count_params(exclude_embeddings=True) for m in (m_soft, m_dual, m_ascpf)]
    for ne in non_embs:
        assert 210_000 <= ne <= 235_000, f"Expected ~222K non-emb params, got {ne}"
    spread = (max(non_embs) - min(non_embs)) / float(min(non_embs))
    assert spread < 0.05, f"Solver non-emb param spread {spread:.4f} exceeds 5% parity band"
    assert audit["ascpf_potential_flow"]["non_emb_param_ratio_vs_softmax"] == pytest.approx(
        m_ascpf.count_params(exclude_embeddings=True) / float(m_soft.count_params(exclude_embeddings=True)),
        abs=1e-3,
    )
    # Verify pointwise 1x1 ASCPF encoder & transparent receptive_radius_by_depth reporting
    assert isinstance(m_ascpf, ASCPFPotentialFlowMazeModel)
    assert m_ascpf.enc_proj.kernel_size == (1, 1)
    assert audit["softmax_recall_loop"]["receptive_radius_by_depth"]["8"] == 8
    assert audit["dual_semiring_recall_loop"]["receptive_radius_by_depth"]["8"] == 8
    assert audit["ascpf_potential_flow"]["receptive_radius_by_depth"]["8"] == 17

    # Verify split_weight_decay_params excludes tok_emb & 1D params across all 3 solvers
    for m in (m_soft, m_dual, m_ascpf):
        groups = split_weight_decay_params(m, weight_decay=0.01)
        assert len(groups) == 2
        assert sum(p.numel() for g in groups for p in g["params"]) == m.count_params()
        nodecay_ids = {id(p) for p in groups[1]["params"]}
        assert id(m.tok_emb.weight) in nodecay_ids


def test_exact_zero_boundary_ghost_leakage_tropical_and_sigmoid() -> None:
    """Prove out-of-bounds zero padding NEVER leaks into Tropical (max, +) or Sigmoid-Sum at corners/edges."""
    grid_size = 9
    d_model = 16
    n_heads = 4
    attn = Local3x3SemiringAttention(
        grid_size=grid_size,
        d_model=d_model,
        n_heads=n_heads,
        semiring_mode="dual_semiring",
    )
    attn.eval()

    # Configure Q=0, K=0, rel_pos_bias=0 => s_ij = 0 everywhere; V = x directly; o_proj = I
    with torch.no_grad():
        attn.qkv_proj.weight.zero_()
        # V slice is rows [2*D : 3*D] -> identity mapping from input x
        attn.qkv_proj.weight[2 * d_model : 3 * d_model, :] = torch.eye(d_model)
        attn.rel_pos_bias.zero_()
        attn.o_proj.weight.copy_(torch.eye(d_model))

    # 1) All-negative V = -10.0 on Tropical heads (dims 0..7) and V = +1.0 on Sigmoid-Sum heads (dims 8..15)
    x = torch.zeros((1, grid_size * grid_size, d_model))
    x[:, :, : d_model // 2] = -10.0
    x[:, :, d_model // 2 :] = 1.0

    with torch.no_grad():
        out = attn(x).view(grid_size, grid_size, d_model)

    # Tropical heads (dims 0..7): MUST be -10.0 everywhere including ALL 4 corners and ALL edges!
    # (If zero-padding leaked into max, corners/edges would erroneously output 0.0!)
    trop = out[:, :, : d_model // 2]
    assert torch.allclose(trop, torch.full_like(trop, -10.0), atol=1e-5), (
        f"Tropical boundary ghost leakage detected: corner value = {trop[0, 0, 0].item()}"
    )

    # Sigmoid-Sum heads (dims 8..15): sigmoid(0)=0.5 * V(=1.0) * count_valid_neighbors
    sig = out[:, :, d_model // 2 :]
    for r, c in ((0, 0), (0, 8), (8, 0), (8, 8)):
        assert torch.allclose(sig[r, c], torch.full((d_model // 2,), 4 * 0.5), atol=1e-5)  # 4 valid neighbors
    for r, c in ((0, 4), (8, 4), (4, 0), (4, 8)):
        assert torch.allclose(sig[r, c], torch.full((d_model // 2,), 6 * 0.5), atol=1e-5)  # 6 valid neighbors
    assert torch.allclose(sig[4, 4], torch.full((d_model // 2,), 9 * 0.5), atol=1e-5)      # 9 valid neighbors


def test_v3_translation_equivariance_and_zero_abs_coords() -> None:
    forbidden = (
        "tok_emb_row",
        "tok_emb_col",
        "row_emb",
        "col_emb",
        "row_ids",
        "col_ids",
        "rope_cos",
        "rope_sin",
        "step_emb",
        "iter_emb",
        "depth_emb",
        "loop_emb",
    )
    cfg = TrackBV3Config()
    for name in TRACK_B_V3_SOLVERS:
        m = build_v3_solver(name, cfg)
        all_names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
        for pname in all_names:
            assert not any(tok in pname.lower() for tok in forbidden), f"{name} has forbidden param/buffer {pname!r}"

    verifier = LocalRelationalEnergyVerifier(cfg)
    for pname in [n for n, _ in verifier.named_parameters()] + [n for n, _ in verifier.named_buffers()]:
        assert not any(tok in pname.lower() for tok in forbidden), f"verifier has forbidden param/buffer {pname!r}"

    # 1) Interior translation equivariance for 1L recall arms (R=1 => exact 1-hop radius 1!)
    pattern = torch.tensor(
        [
            [CELL_START, CELL_OPEN, CELL_WALL],
            [CELL_WALL, CELL_OPEN, CELL_OPEN],
            [CELL_OPEN, CELL_WALL, CELL_GOAL],
        ],
        dtype=torch.long,
    )
    ga = torch.full((1, 9, 9), CELL_WALL, dtype=torch.long)
    ga[0, 2:5, 2:5] = pattern  # center (3, 3)
    gb = torch.full((1, 9, 9), CELL_WALL, dtype=torch.long)
    gb[0, 3:6, 4:7] = pattern  # shifted (+1, +2) => center (4, 5)

    for name in ("softmax_recall_loop", "dual_semiring_recall_loop"):
        torch.manual_seed(11)
        m = build_v3_solver(name, cfg).eval()
        with torch.no_grad():
            la = m(ga, num_steps=2, return_trace=False)
            lb = m(gb, num_steps=2, return_trace=False)
        assert isinstance(la, torch.Tensor) and isinstance(lb, torch.Tensor)
        assert torch.allclose(la[0, 3, 3], lb[0, 4, 5], atol=1e-5), (
            f"{name} broke translation equivariance: {la[0,3,3].item()} vs {lb[0,4,5].item()}"
        )

    # 2) Interior translation equivariance for ASCPF on 11x11 grid (radius 4 strictly interior)
    cfg11 = TrackBV3Config(grid_size=11)
    ga11 = torch.full((1, 11, 11), CELL_WALL, dtype=torch.long)
    ga11[0, 3:6, 3:6] = pattern  # center (4, 4)
    gb11 = torch.full((1, 11, 11), CELL_WALL, dtype=torch.long)
    gb11[0, 4:7, 5:8] = pattern  # center (5, 6)
    torch.manual_seed(11)
    m_ascpf = build_v3_solver("ascpf_potential_flow", cfg11).eval()
    with torch.no_grad():
        la11 = m_ascpf(ga11, num_steps=1, return_trace=False)
        lb11 = m_ascpf(gb11, num_steps=1, return_trace=False)
    assert isinstance(la11, torch.Tensor) and isinstance(lb11, torch.Tensor)
    assert torch.allclose(la11[0, 4, 4], lb11[0, 5, 6], atol=1e-5)

    # 3) Interior translation equivariance for LocalRelationalEnergyVerifier
    ya = torch.zeros((1, 9, 9), dtype=torch.float32)
    ya[0, 2:5, 2:5] = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    yb = torch.zeros((1, 9, 9), dtype=torch.float32)
    yb[0, 3:6, 4:7] = ya[0, 2:5, 2:5]
    verifier.eval()
    with torch.no_grad():
        va = verifier(ya, ga)
        vb = verifier(yb, gb)
    assert torch.allclose(va.phi[0, 3, 3], vb.phi[0, 4, 5], atol=1e-5)


def test_ascpf_exact_adjointness_spectral_norm_and_strict_lyapunov_descent() -> None:
    torch.manual_seed(42)
    cfg = TrackBV3Config(ascpf_use_nesterov=False)
    model = ASCPFPotentialFlowMazeModel(cfg, use_nesterov=False)
    # Stress-test with 10x amplified kernel weights to ensure spectral normalization genuinely enforces ||K_eff||_2 <= 1
    with torch.no_grad():
        model.k_weight.mul_(10.0)
    model.eval()

    k_eff = model.get_effective_kernel()

    # 1) Exact adjointness: <K_eff x, y> == <x, K_eff^T y> (fp64 to 1e-10 AND normalized fp32 to 1e-5)
    k_eff_64 = k_eff.detach().double()
    for _ in range(5):
        x = torch.randn(4, cfg.ascpf_d_model, 9, 9)
        y = torch.randn(4, cfg.ascpf_d_ff, 9, 9)
        lhs64 = (model.apply_K(x.double(), k_eff_64) * y.double()).sum()
        rhs64 = (x.double() * model.apply_K_adjoint(y.double(), k_eff_64)).sum()
        assert torch.allclose(lhs64, rhs64, atol=1e-10, rtol=1e-10), f"fp64 adjoint mismatch: {lhs64.item()} vs {rhs64.item()}"
        lhs = (model.apply_K(x, k_eff) * y).sum()
        rhs = (x * model.apply_K_adjoint(y, k_eff)).sum()
        scale = (x.norm() * y.norm()).clamp(min=1.0)
        assert float(torch.abs(lhs - rhs).item() / scale.item()) < 1e-5

    # 2) Strict 2D spatial operator norm ||K_eff x||_2 <= 1.001 ||x||_2 across random AND adversarial 9x9 tensors
    with torch.no_grad():
        xs = torch.randn(100, cfg.ascpf_d_model, 9, 9)
        ys = model.apply_K(xs, k_eff)
        ratios = ys.flatten(1).norm(dim=1) / xs.flatten(1).norm(dim=1)
        assert float(ratios.max().item()) <= 1.001, f"Random 9x9 op norm exceeded 1.001: {ratios.max().item()}"

        # Adversarial top singular vector via 40-step 2D spatial power iteration on 9x9
        v = torch.randn(1, cfg.ascpf_d_model, 9, 9)
        v = v / v.norm()
        for _ in range(40):
            u = model.apply_K(v, k_eff)
            u = u / u.norm()
            v = model.apply_K_adjoint(u, k_eff)
            v = v / v.norm()
        adv_ratio = float(model.apply_K(v, k_eff).norm().item() / v.norm().item())
        assert adv_ratio <= 1.001, f"Adversarial 9x9 op norm exceeded 1.001: {adv_ratio}"

    # 3) Exact strict Lyapunov monotone descent E(h^(r+1)) <= E(h^(r)) + 1e-5 on 100% of 20 steps (use_nesterov=False)
    grid = torch.randint(0, 4, (6, 9, 9))
    with torch.no_grad():
        out = model(grid, num_steps=20, selection_mode="final", return_trace=True)
    assert isinstance(out, V3ForwardOutput) and out.potential_energies is not None
    energies = out.potential_energies  # [6, 20]
    diffs = energies[:, 1:] - energies[:, :-1]  # must be <= +1e-5 everywhere!
    assert float(diffs.max().item()) <= 1e-5, f"Lyapunov descent violated! max(E[r+1]-E[r]) = {diffs.max().item()}"
    # Also verify non-trivial descent occurred
    assert (energies[:, -1] < energies[:, 0]).all(), "Expected strict overall energy decrease across 20 steps"


def test_verifier_output_grounding_parsimony_and_pd_rele_zero_grad() -> None:
    cfg = TrackBV3Config()

    # 1) Zero oracle arguments in solver & verifier forward signatures
    forbidden_args = ("target", "label", "mask", "truth", "oracle", "answer")
    for name in TRACK_B_V3_SOLVERS:
        m = build_v3_solver(name, cfg)
        for p_name in inspect.signature(m.forward).parameters:
            assert not any(tok in p_name.lower() for tok in forbidden_args)

    verifier = LocalRelationalEnergyVerifier(cfg, mu=0.005)
    v_params = list(inspect.signature(verifier.forward).parameters.keys())
    assert v_params == ["y_hat", "grid"], f"Verifier forward must accept strictly (y_hat, grid), got {v_params}"

    # 2) Disjoint-cycle parsimony check: mu=0.005 adds exact +0.005 * |C| separation vs mu=0.0
    g_syn, y_syn, cyc_syn = run_b3_probe._synthetic_disjoint_cycle_probe(9)
    cyc_size = int(cyc_syn.sum())
    assert cyc_size == 8
    g_t = torch.from_numpy(g_syn[None]).long()
    y_t = torch.from_numpy(y_syn[None].astype(np.float32))
    yu_t = torch.from_numpy((y_syn + cyc_syn)[None].astype(np.float32))

    verifier_mu0 = LocalRelationalEnergyVerifier(cfg, mu=0.0)
    verifier_mu0.load_state_dict(verifier.state_dict())
    with torch.no_grad():
        delta_mu005 = (verifier(yu_t, g_t).energy - verifier(y_t, g_t).energy).item()
        delta_mu0 = (verifier_mu0(yu_t, g_t).energy - verifier_mu0(y_t, g_t).energy).item()
    assert delta_mu005 - delta_mu0 == pytest.approx(0.005 * cyc_size, abs=1e-5)

    # 3) PD-RelE exact 0.0 gradient into verifier parameters theta_E during solver backward pass
    grid_b = torch.randint(0, 4, (4, 9, 9))
    mask_b = torch.randint(0, 2, (4, 9, 9)).float()

    for solver_name in ("dual_semiring_recall_loop", "ascpf_potential_flow"):
        torch.manual_seed(7)
        solver = build_v3_solver(solver_name, cfg)
        v_copy = LocalRelationalEnergyVerifier(cfg, mu=0.005)
        wrapper = PDRelEClosedLoopWrapper(solver, v_copy, cfg)
        # Non-zero W_fb so feedback genuinely enters step r+1 during backward test
        with torch.no_grad():
            wrapper.W_fb.weight.fill_(0.05)

        rng = torch.Generator(device="cpu").manual_seed(9)
        loss, _ = wrapper.compute_loss(grid_b, mask_b, rng=rng)
        assert torch.isfinite(loss)
        loss.backward()

        # Verifier parameters MUST have requires_grad=False AND exact None grad!
        for pname, p in wrapper.verifier.named_parameters():
            assert p.requires_grad is False, f"PD-RelE verifier param {pname!r} must be frozen"
            assert p.grad is None, f"PD-RelE leaked non-zero gradient into verifier param {pname!r}"

        # Feedback projection W_fb MUST receive finite non-zero gradients
        assert wrapper.W_fb.weight.grad is not None
        assert torch.isfinite(wrapper.W_fb.weight.grad).all()
        assert float(wrapper.W_fb.weight.grad.abs().sum().item()) > 0.0

        # Best-of-K verifier-guided selection: arbitrary K=6, binarized scoring, & FULL trace consistency!
        wrapper.eval()
        out_k = wrapper.forward_best_of_k(grid_b, num_steps=4, num_restarts=6)
        assert out_k.logits.shape == (4, 9, 9)
        assert torch.isfinite(out_k.logits).all()
        assert out_k.verifier_energies is not None
        idx_sel = out_k.selected_steps - 1
        b_idx = torch.arange(4)
        # Full trace consistency: logits, final_logits, and binarized verifier_energies match selected trajectory!
        assert torch.allclose(out_k.logits, out_k.all_logits[b_idx, idx_sel], atol=1e-6)
        assert torch.allclose(out_k.final_logits, out_k.all_logits[:, -1], atol=1e-6)
        with torch.no_grad():
            bin_sel = (out_k.logits > 0.0).float()
            e_bin_check = wrapper.verifier(bin_sel, grid_b).energy
        assert torch.allclose(out_k.verifier_energies[b_idx, idx_sel], e_bin_check, atol=1e-5)


def test_disjoint_cycle_finder_dilation_and_2x2_exclusion() -> None:
    # 1) Clean synthetic 8-cell hollow cycle strictly separated from y_star (>= 2 rows away) -> FOUND!
    g_syn, y_syn, cyc_syn = run_b3_probe._synthetic_disjoint_cycle_probe(9)
    found = run_b3_probe._find_disjoint_open_cycle(g_syn, y_syn)
    assert found is not None
    assert np.array_equal(found, cyc_syn)

    # 2) Filled 2x2 open square -> REJECTED (locally detectable even at mu=0)!
    g_sq = np.full((9, 9), CELL_WALL, dtype=np.uint8)
    g_sq[1, 1:5] = CELL_OPEN
    g_sq[1, 1] = CELL_START
    g_sq[1, 4] = CELL_GOAL
    y_sq = np.zeros((9, 9), dtype=np.uint8)
    y_sq[1, 1:5] = 1
    g_sq[5:7, 5:7] = CELL_OPEN  # 2x2 filled open square
    assert run_b3_probe._find_disjoint_open_cycle(g_sq, y_sq) is None

    # 3) 8-cell hollow cycle touching y_star diagonally (inside 3x3 dilation) -> REJECTED!
    g_touch = np.full((9, 9), CELL_WALL, dtype=np.uint8)
    g_touch[1, 1:5] = CELL_OPEN
    g_touch[1, 1] = CELL_START
    g_touch[1, 4] = CELL_GOAL
    y_touch = np.zeros((9, 9), dtype=np.uint8)
    y_touch[1, 1:5] = 1
    # Place hollow cycle at rows 2..4, cols 5..7 -> cell (2, 5) touches (1, 4) diagonally!
    for r in range(2, 5):
        for c in range(5, 8):
            if not (r == 3 and c == 6):
                g_touch[r, c] = CELL_OPEN
    assert run_b3_probe._find_disjoint_open_cycle(g_touch, y_touch) is None


def test_v3_training_schedules_and_smoke_probe_end_to_end(tmp_path: Path) -> None:
    cfg = TrackBV3Config()
    # 1) Recall randomized horizon R ~ Unif{6..14} (mean 10.0)
    m_rec = build_v3_solver("dual_semiring_recall_loop", cfg)
    rng = torch.Generator(device="cpu").manual_seed(101)
    rs = [m_rec._sample_train_horizon(rng) for _ in range(500)]  # type: ignore[attr-defined]
    assert min(rs) == 6 and max(rs) == 14
    assert 9.5 <= float(np.mean(rs)) <= 10.5

    # 2) ASCPF 50% (0, 4) + 50% (U[2..8], 4)
    m_ascpf = build_v3_solver("ascpf_potential_flow", cfg)
    rng2 = torch.Generator(device="cpu").manual_seed(202)
    sched = [m_ascpf._sample_ascpf_schedule(rng2) for _ in range(500)]  # type: ignore[attr-defined]
    zero_frac = sum(1 for nw, ks in sched if nw == 0 and ks == 4) / 500.0
    assert 0.42 <= zero_frac <= 0.58
    for nw, ks in sched:
        assert ks == 4
        assert nw == 0 or (2 <= nw <= 8)

    # 3) Gradient flow check on all 3 solvers + verifier
    ds = DepthStratifiedMaze(
        grid_size=9,
        seed=4444,
        split_sizes={"train": 21, "val_id": 7, "ood_med": 5, "ood_deep": 7},
    )
    grid_b = torch.from_numpy(ds.splits["train"].grids[:8]).long()
    mask_b = torch.from_numpy(ds.splits["train"].masks[:8]).float()
    for name in TRACK_B_V3_SOLVERS:
        m = build_v3_solver(name, cfg)
        loss, _ = m.compute_loss(grid_b, mask_b, rng=torch.Generator().manual_seed(5))
        assert torch.isfinite(loss)
        loss.backward()
        for pname, p in m.named_parameters():
            assert p.grad is not None, f"{name}: param {pname!r} received None gradient"
            assert torch.isfinite(p.grad).all(), f"{name}: non-finite gradient on {pname!r}"

    v = LocalRelationalEnergyVerifier(cfg)
    v_loss, _ = v.compute_verifier_loss(mask_b, grid_b, rng=torch.Generator().manual_seed(5))
    assert torch.isfinite(v_loss)
    v_loss.backward()
    for pname, p in v.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Empty rollout negative pool MUST return None (never 1.0!)
    class _PerfectOracleMock(torch.nn.Module):
        def __init__(self, split_masks: np.ndarray) -> None:
            super().__init__()
            self._masks = split_masks

        def forward(self, grid: torch.Tensor, *, num_steps: int = 4, selection_mode: str = "final", return_trace: bool = True) -> V3ForwardOutput:
            bsz = grid.shape[0]
            logits = torch.from_numpy(np.where(self._masks[:bsz] > 0.5, 5.0, -5.0).astype(np.float32))
            all_l = logits.unsqueeze(1).expand(bsz, num_steps, 9, 9).clone()
            zeros = torch.zeros((bsz, num_steps))
            return V3ForwardOutput(
                logits=logits,
                final_logits=logits,
                all_logits=all_l,
                selected_steps=torch.full((bsz,), num_steps, dtype=torch.long),
                step_deltas=zeros,
                draft_kls=zeros,
                h_norms=torch.ones((bsz, num_steps)),
            )

    perfect_eval = run_b3_probe.evaluate_verifier_calibration(
        v,
        ds.splits["ood_deep"],
        seed=42,
        rollout_models=[("perfect_mock", _PerfectOracleMock(ds.splits["ood_deep"].masks))],  # type: ignore[list-item]
        rollout_steps=3,
    )
    assert perfect_eval["rollout_binary_auroc"] is None
    assert perfect_eval["rollout_soft_auroc"] is None
    assert perfect_eval["rollout_by_solver"]["perfect_mock"]["rollout_binary_auroc"] is None

    # 4) End-to-end CLI `--smoke` test (auto-wires all 3 solvers into Stage 3a verifier calibration!)
    smoke_out = tmp_path / "b3_smoke.json"
    run_b3_probe.main(["--smoke", "--threads", "2", "--quiet", "--out", str(smoke_out)])
    assert smoke_out.exists()
    data = json.loads(smoke_out.read_text(encoding="utf-8"))

    def assert_finite(obj: object) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj)
        elif isinstance(obj, dict):
            for val in obj.values():
                assert_finite(val)
        elif isinstance(obj, list):
            for val in obj:
                assert_finite(val)

    assert_finite(data)
    assert set(data["aggregate"].keys()) == set(TRACK_B_V3_SOLVERS)
    assert "mean_potential_energy" in data["aggregate"]["ascpf_potential_flow"]["splits"]["ood_deep"]["modes"]["final"]["8"]
    assert set(data["verifier_cal"]["rollout_sources"]) == {
        "softmax_recall_loop_s42",
        "dual_semiring_recall_loop_s42",
        "ascpf_potential_flow_s42",
    }
    assert set(data["verifier_cal"]["aggregate"].keys()) == {
        "full_crisp_mu005",
        "ablation_no_crisp_flips",
        "ablation_mu_zero",
    }
    vc_od = data["verifier_cal"]["aggregate"]["full_crisp_mu005"]["splits"]["ood_deep"]
    assert 0.0 <= vc_od["synthetic_crisp_auroc"]["mean"] <= 1.0
    assert -1.0 <= vc_od["synthetic_within_maze_hamming_spearman_rho"]["mean"] <= 1.0
    assert vc_od["rollout_evaluated_mazes_per_solver"]["mean"] == pytest.approx(14.0)
    assert 0.0 <= vc_od["rollout_binary_auroc"]["mean"] <= 1.0
    assert 0.0 <= vc_od["rollout_soft_auroc"]["mean"] <= 1.0
    assert -1.0 <= vc_od["rollout_within_maze_hamming_spearman_rho"]["mean"] <= 1.0
    assert -1.0 <= vc_od["rollout_soft_within_maze_bce_spearman_rho"]["mean"] <= 1.0
    assert set(vc_od["rollout_by_solver"].keys()) == set(data["verifier_cal"]["rollout_sources"])

    # 5) Test per-arm sharding, `--merge-shards`, AND duplicate/hyperparam guards!
    shard_a = tmp_path / "shard_soft.json"
    shard_b = tmp_path / "shard_dual.json"
    shard_bad_lr = tmp_path / "shard_bad_lr.json"
    merged_out = tmp_path / "merged.json"
    common = [
        "--stage", "solvers", "--seeds", "42", "--steps", "1", "--batch-size", "8", "--eval-batch-size", "16",
        "--eval-depths", "1,2,4", "--n-train", "14", "--n-val-id", "7", "--n-ood-med", "5", "--n-ood-deep", "7",
        "--cache-dataset", str(tmp_path / "cache.npz"), "--threads", "2", "--quiet",
    ]
    run_b3_probe.main(common + ["--arms", "softmax_recall_loop", "--shard-out", str(shard_a)])
    run_b3_probe.main(common + ["--arms", "dual_semiring_recall_loop", "--shard-out", str(shard_b)])
    run_b3_probe.main(common + ["--arms", "ascpf_potential_flow", "--lr", "3e-3", "--shard-out", str(shard_bad_lr)])

    # Clean merge succeeds
    run_b3_probe.main(
        ["--eval-depths", "1,2,4", "--merge-shards", f"{shard_a},{shard_b}", "--out", str(merged_out), "--quiet"]
    )
    m_data = json.loads(merged_out.read_text(encoding="utf-8"))
    assert list(m_data["aggregate"].keys()) == ["softmax_recall_loop", "dual_semiring_recall_loop"]

    # Duplicate (arm, seed) raises ValueError
    with pytest.raises(ValueError, match="Duplicate"):
        run_b3_probe.merge_solver_shards([str(shard_a), str(shard_a)], eval_depths=(1, 2, 4))

    # Hyperparameter mismatch (lr) raises ValueError
    with pytest.raises(ValueError, match="Hyperparameter mismatch"):
        run_b3_probe.merge_solver_shards([str(shard_a), str(shard_bad_lr)], eval_depths=(1, 2, 4))

    # Mismatched eval_depths raises ValueError
    with pytest.raises(ValueError, match="eval_depths"):
        run_b3_probe.merge_solver_shards([str(shard_a), str(shard_b)], eval_depths=(1, 2, 4, 8))


def test_segmented_resume_bit_identical_to_uninterrupted(tmp_path: Path) -> None:
    """Prove 2 + 2 segmented checkpoint resume produces BIT-IDENTICAL weights, loss, and logits vs uninterrupted 4 steps."""
    cfg = TrackBV3Config()
    ds = DepthStratifiedMaze(
        grid_size=9,
        seed=5555,
        split_sizes={"train": 21, "val_id": 7, "ood_med": 5, "ood_deep": 7},
    )
    eval_depths = (1, 2, 4)

    # 1) Uninterrupted 4-step baseline
    rec_full, model_full = run_b3_probe.train_single_v3_solver(
        "dual_semiring_recall_loop",
        ds,
        cfg=cfg,
        seed=42,
        steps=4,
        total_steps=4,
        stop_at_step=4,
        batch_size=8,
        eval_batch_size=16,
        lr=1.5e-3,
        eval_depths=eval_depths,
        quiet=True,
        return_model=True,
    )

    # 2) Segmented run: steps 0..2 (skip_eval=True) -> save_resume_ckpt -> resume steps 2..4 (full eval)
    resume_file = tmp_path / "dual_s42_step2.pt"
    rec_seg1 = run_b3_probe.train_single_v3_solver(
        "dual_semiring_recall_loop",
        ds,
        cfg=cfg,
        seed=42,
        steps=4,
        total_steps=4,
        stop_at_step=2,
        save_resume_ckpt=resume_file,
        skip_eval=True,
        batch_size=8,
        eval_batch_size=16,
        lr=1.5e-3,
        eval_depths=eval_depths,
        quiet=True,
        return_model=False,
    )
    assert resume_file.exists()
    assert rec_seg1["step"] == 2 and rec_seg1["total_steps"] == 4 and rec_seg1["eval"] == {}

    rec_seg2, model_seg2 = run_b3_probe.train_single_v3_solver(
        "dual_semiring_recall_loop",
        ds,
        cfg=cfg,
        seed=42,
        steps=4,
        total_steps=4,
        stop_at_step=4,
        resume_ckpt=resume_file,
        save_resume_ckpt=tmp_path / "dual_s42_step4.pt",
        skip_eval=False,
        batch_size=8,
        eval_batch_size=16,
        lr=1.5e-3,
        eval_depths=eval_depths,
        quiet=True,
        return_model=True,
    )

    # Bit-for-bit identical weights (`torch.equal`) across EVERY parameter!
    sd_full = model_full.state_dict()
    sd_seg = model_seg2.state_dict()
    assert list(sd_full.keys()) == list(sd_seg.keys())
    for k in sd_full:
        assert torch.equal(sd_full[k], sd_seg[k]), f"Parameter {k!r} drifted after segmented resume!"

    # Bit-for-bit identical final training loss and eval logits!
    assert rec_full["final_train_loss"] == rec_seg2["final_train_loss"]
    assert rec_full["eval"] == rec_seg2["eval"]

    grid_val = torch.from_numpy(ds.splits["val_id"].grids).long()
    model_full.eval()
    model_seg2.eval()
    with torch.no_grad():
        logits_full = model_full(grid_val, num_steps=4, return_trace=False)
        logits_seg = model_seg2(grid_val, num_steps=4, return_trace=False)
    assert isinstance(logits_full, torch.Tensor) and isinstance(logits_seg, torch.Tensor)
    assert torch.equal(logits_full, logits_seg)

    # 3) Verify strict resume mismatch guards (arm, seed, total_steps, lr)
    with pytest.raises(ValueError, match="arm mismatch"):
        run_b3_probe.train_single_v3_solver(
            "softmax_recall_loop", ds, cfg=cfg, seed=42, steps=4, total_steps=4, stop_at_step=4,
            resume_ckpt=resume_file, batch_size=8, lr=1.5e-3, quiet=True,
        )
    with pytest.raises(ValueError, match="seed mismatch"):
        run_b3_probe.train_single_v3_solver(
            "dual_semiring_recall_loop", ds, cfg=cfg, seed=123, steps=4, total_steps=4, stop_at_step=4,
            resume_ckpt=resume_file, batch_size=8, lr=1.5e-3, quiet=True,
        )
    with pytest.raises(ValueError, match="total_steps mismatch"):
        run_b3_probe.train_single_v3_solver(
            "dual_semiring_recall_loop", ds, cfg=cfg, seed=42, steps=8, total_steps=8, stop_at_step=4,
            resume_ckpt=resume_file, batch_size=8, lr=1.5e-3, quiet=True,
        )
    with pytest.raises(ValueError, match="config mismatch"):
        run_b3_probe.train_single_v3_solver(
            "dual_semiring_recall_loop", ds, cfg=cfg, seed=42, steps=4, total_steps=4, stop_at_step=4,
            resume_ckpt=resume_file, batch_size=8, lr=3e-3, quiet=True,
        )

    # 4) Verify CLI round-trip with --total-steps / --stop-at-step / --skip-eval / --resume-ckpt
    cli_cache = tmp_path / "cli_cache.npz"
    cli_r1 = tmp_path / "cli_resume_2.pt"
    cli_shard = tmp_path / "cli_final_shard.json"
    cli_partial_shard = tmp_path / "cli_partial_shard.json"
    cli_common = [
        "--stage", "solvers", "--arms", "dual_semiring_recall_loop", "--seeds", "42",
        "--total-steps", "4", "--batch-size", "8", "--eval-batch-size", "16",
        "--eval-depths", "1,2,4", "--n-train", "14", "--n-val-id", "7", "--n-ood-med", "5", "--n-ood-deep", "7",
        "--cache-dataset", str(cli_cache), "--threads", "2", "--quiet",
    ]
    run_b3_probe.main(
        cli_common + ["--stop-at-step", "2", "--skip-eval", "--save-resume-ckpt", str(cli_r1), "--shard-out", str(cli_partial_shard)]
    )
    run_b3_probe.main(
        cli_common + ["--stop-at-step", "4", "--resume-ckpt", str(cli_r1), "--shard-out", str(cli_shard)]
    )
    # Merging an unevaluated/incomplete shard MUST raise ValueError
    with pytest.raises(ValueError, match="unevaluated|incomplete"):
        run_b3_probe.merge_solver_shards([str(cli_partial_shard)], eval_depths=(1, 2, 4))
    # Merging completed final shard succeeds cleanly
    merged = run_b3_probe.merge_solver_shards([str(cli_shard)], eval_depths=(1, 2, 4))
    assert merged["config"]["steps"] == 4 and merged["config"]["total_steps"] == 4

