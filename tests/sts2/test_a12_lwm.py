"""Comprehensive Verification Suite for A12 Paradigm I (`LatentBeamWorldModel`).

Verifies:
  1. Parameter budget (`75K–92K` at `dim=96, head_hidden=72, phys_dim=23`), exact breakdown sum,
     initial scale calibrations (`phys_scale ≈ 0.05`, `gamma_imag ≈ 0.95`, `plan_scale = 0.25`),
     non-persistent `plan_override` checkpoint hygiene, and ablation controls.
  2. Exact shapes, finiteness, autocast fp32 safety, `FakeTensorMode` tracing, valid-mask
     invariants, `A_valid = 1`, all-masked dummy rows, and `A = 1` edge cases across
     `R in {0, 1, 2, 3, 4, 6}` for both single-step `[B, ...]` and chunked `[B, L, ...]`.
  3. Frozen-weight test-time compute scaling: `R = 0` gives exact zero `plan_bonus`;
     `R = 1, 2, 4, 6` produce distinct multi-step lookahead values while keeping all slow
     parameters 100% SHA-256 unchanged — plus strict `no-SL` `PRIV` invariance on real `sts2_rs`.
  4. Synthetic 2-step deterministic combo MDP proof: Action A sets up a 2x combo paying `+10` on
     step 2 while Action B pays `+2` immediately and `0` on step 2 under a suboptimal behavior
     policy (`V^pi` makes `R = 1` prefer Action B). After training via `compute_multistep_losses`,
     frozen-weight `R = 2` discovers the combo and flips `argmax(q_imag)` from Action B to Action A!
  5. Complete gradient flow across 100% of parameters (zero dead parameters in `T_act`, `T_cont`,
     `update_options`, `latent_policy`, `v_combat_net`, `v_run_net`, `phys_val_w`,
     `phys_scale_logit`, `gamma_imag_logit`, `plan_scale`), strict stop-grad isolation of critic
     and encoder inputs, strict episode-boundary isolation, and `L = 1` / all-done safety.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("STS2_GAME_VERSION", "v0.111.0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_ROOT = Path(__file__).resolve().parents[1]
_MENTOR_PY = _ROOT.parent / "spire-mentor" / "sts2-pycli" / "python"
_LV7_DIR = _ROOT / "src"
for _p in (str(_MENTOR_PY), str(_LV7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from ppo.e2e import net as e2e_net

from ruleshift.sts2.a12_lwm_search import A12LwmPlanOut, LatentBeamWorldModel
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.phys_obs import PHYS_DIM, PHYS_IDX, extract_phys_dense


def _sha256_params(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _rms_unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()


# =============================================================================
# 1. Parameter Budget, Breakdown & Initial Scale Calibration
# =============================================================================


def test_param_budget_and_calibration_at_d96() -> None:
    lwm = LatentBeamWorldModel(dim=96, head_hidden=72, phys_dim=PHYS_DIM)
    n_params = lwm.num_parameters()
    bd = lwm.param_breakdown()

    assert bd["total"] == n_params
    sub_sum = sum(v for k, v in bd.items() if k != "total")
    assert sub_sum == n_params, f"param_breakdown sub-keys sum {sub_sum} != total {n_params}"
    assert 75_000 <= n_params <= 92_000, f"Expected 75K–92K params at d=96, got {n_params} ({bd})"

    # Calibration init checks
    assert abs(float(lwm.eff_phys_scale().item()) - 0.05) < 1e-5
    assert abs(float(lwm.eff_gamma().item()) - 0.95) < 1e-5
    assert abs(lwm.gamma_imag - 0.95) < 1e-5
    expected_ps = 2.0 * math.tanh(0.5 * 0.25)
    assert abs(float(lwm.eff_plan_scale().item()) - expected_ps) < 1e-5

    # Non-persistent plan_override must NOT pollute state_dict()
    sd = lwm.state_dict()
    assert "plan_mult" in sd
    assert "plan_override" not in sd

    # Test-time controls must never mutate learned slow weights
    sha0 = _sha256_params(lwm)
    lwm.set_eval_steps(0)
    assert lwm.eval_steps == 0
    lwm.set_eval_steps(6)
    assert lwm.eval_steps == 6
    with pytest.raises(ValueError):
        lwm.set_eval_steps(-1)

    lwm.set_plan_scale(0.0)
    assert float(lwm.eff_plan_scale().item()) == 0.0
    lwm.set_plan_override(0.75)
    assert abs(float(lwm.eff_plan_scale().item()) - 0.75) < 1e-6
    lwm.set_plan_override(None)
    assert float(lwm.eff_plan_scale().item()) == 0.0
    lwm.set_plan_scale(1.0)
    assert abs(float(lwm.eff_plan_scale().item()) - expected_ps) < 1e-5
    assert _sha256_params(lwm) == sha0


# =============================================================================
# 2. Shapes, Finiteness, Edge Cases, Autocast & FakeTensorMode Across R
# =============================================================================


@pytest.mark.parametrize("R", [0, 1, 2, 3, 4, 6])
@pytest.mark.parametrize("chunked", [False, True])
def test_shapes_finiteness_and_edge_cases_across_R(R: int, chunked: bool) -> None:
    torch.manual_seed(101 + R * 13 + int(chunked))
    D, A = 96, 8
    lwm = LatentBeamWorldModel(dim=D, head_hidden=72, phys_dim=PHYS_DIM)
    lwm.eval()

    if chunked:
        lead = (3, 4)
        h_state = _rms_unit(torch.randn(*lead, D))
        h_opts = _rms_unit(torch.randn(*lead, A, D))
        e_kind = _rms_unit(torch.randn(*lead, A, D))
        opt_mask = torch.zeros(*lead, A, dtype=torch.bool)
        opt_mask[:, :, :5] = True
        # Edge case 1: single valid action (A_valid == 1)
        opt_mask[0, 0, :] = False
        opt_mask[0, 0, 2] = True
        # Edge case 2: all-masked dummy row (A_valid == 0)
        opt_mask[2, 3, :] = False
        is_combat = torch.tensor(
            [[True, True, False, True], [False, True, True, False], [True, False, True, True]]
        )
    else:
        lead = (6,)
        h_state = _rms_unit(torch.randn(*lead, D))
        h_opts = _rms_unit(torch.randn(*lead, A, D))
        e_kind = _rms_unit(torch.randn(*lead, A, D))
        opt_mask = torch.zeros(*lead, A, dtype=torch.bool)
        opt_mask[:, :6] = True
        # Edge case 1: A_valid == 1
        opt_mask[1, :] = False
        opt_mask[1, 3] = True
        # Edge case 2: all-masked dummy row (A_valid == 0)
        opt_mask[4, :] = False
        is_combat = torch.tensor([True, True, False, True, False, True])

    # Include -inf on masked slots in prior_logits (exact model.py behavior!)
    prior_logits = torch.randn(*lead, A).masked_fill(~opt_mask, float("-inf"))

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = lwm.imagine_action_values(
            h_state.to(torch.bfloat16),
            h_opts.to(torch.bfloat16),
            e_kind.to(torch.bfloat16),
            opt_mask,
            is_combat,
            prior_logits=prior_logits,
            search_steps=R,
        )

    assert isinstance(out, A12LwmPlanOut)
    expected_shapes = {
        "q_imag": (*lead, A),
        "q_adv": (*lead, A),
        "plan_bonus": (*lead, A),
        "q1_raw": (*lead, A),
        "pred_dz": (*lead, A, D),
        "pred_dp": (*lead, A, PHYS_DIM),
        "pred_r": (*lead, A),
        "pred_end_logit": (*lead, A),
        "v_imag_cur_c": (*lead,),
        "v_imag_cur_r": (*lead,),
        "lat_logits": (*lead, A),
    }
    for fname, t in zip(A12LwmPlanOut._fields, out, strict=True):
        assert t.shape == expected_shapes[fname], f"R={R} {fname}: {t.shape} != {expected_shapes[fname]}"
        assert t.dtype == torch.float32, f"R={R} {fname} dtype={t.dtype}, expected fp32"
        assert torch.isfinite(t).all(), f"Non-finite values in {fname} at R={R}"

    # Off-mask entries must be exact zero in q_adv and plan_bonus
    assert float(out.q_adv[~opt_mask].abs().max().item()) == 0.0
    assert float(out.plan_bonus[~opt_mask].abs().max().item()) == 0.0

    # A_valid == 1 and all-masked dummy rows must have exact zero advantage & plan_bonus
    if chunked:
        assert float(out.q_adv[0, 0].abs().max().item()) == 0.0
        assert float(out.plan_bonus[0, 0].abs().max().item()) == 0.0
        assert float(out.q_adv[2, 3].abs().max().item()) == 0.0
        assert float(out.plan_bonus[2, 3].abs().max().item()) == 0.0
        assert float(out.q_imag[2, 3].abs().max().item()) == 0.0
    else:
        assert float(out.q_adv[1].abs().max().item()) == 0.0
        assert float(out.plan_bonus[1].abs().max().item()) == 0.0
        assert float(out.q_adv[4].abs().max().item()) == 0.0
        assert float(out.plan_bonus[4].abs().max().item()) == 0.0
        assert float(out.q_imag[4].abs().max().item()) == 0.0

    # R == 0 must guarantee exact zero plan_bonus everywhere
    if R == 0:
        assert float(out.plan_bonus.abs().max().item()) == 0.0
        assert float(out.q_adv.abs().max().item()) == 0.0

    # argmax(q_imag) must NEVER pick an invalid slot on any non-empty row (even when all q < 0!)
    has_any = opt_mask.any(dim=-1)
    with torch.no_grad():
        lwm.head_r.bias.fill_(-5.0)
        out_neg = lwm(h_state, h_opts, e_kind, opt_mask, is_combat, search_steps=R)
        best_a = out_neg.q_imag.argmax(dim=-1)
        picked_valid = torch.gather(opt_mask, -1, best_a.unsqueeze(-1)).squeeze(-1)
        assert bool(picked_valid[has_any].all()), f"R={R}: argmax(q_imag) picked invalid slot!"
        lwm.head_r.bias.zero_()


def test_single_action_axis_and_fake_tensor_compile_safety() -> None:
    torch.manual_seed(7)
    D = 96
    lwm = LatentBeamWorldModel(dim=D, head_hidden=72, phys_dim=PHYS_DIM)
    lwm.eval()

    # A == 1 tensor shape (A < beam_width and A < branch_top_m)
    B = 4
    h_state = _rms_unit(torch.randn(B, D))
    h_opts = _rms_unit(torch.randn(B, 1, D))
    e_kind = _rms_unit(torch.randn(B, 1, D))
    opt_mask = torch.ones(B, 1, dtype=torch.bool)
    is_combat = torch.tensor([True, False, True, True])
    with torch.no_grad():
        for R in (0, 1, 2, 4):
            out = lwm(h_state, h_opts, e_kind, opt_mask, is_combat, search_steps=R)
            assert out.q_imag.shape == (B, 1)
            assert torch.isfinite(out.q_imag).all()
            assert float(out.q_adv.abs().max().item()) == 0.0
            assert float(out.plan_bonus.abs().max().item()) == 0.0

    # FakeTensorMode tracing compatibility (torch.compile safety)
    h_opts6 = _rms_unit(torch.randn(B, 6, D))
    e_kind6 = _rms_unit(torch.randn(B, 6, D))
    opt_mask6 = torch.ones(B, 6, dtype=torch.bool)
    with FakeTensorMode() as fm:
        f_lwm = LatentBeamWorldModel(dim=D, head_hidden=72, phys_dim=PHYS_DIM)
        f_lwm.eval()
        fh = fm.from_tensor(h_state)
        fho = fm.from_tensor(h_opts6)
        fek = fm.from_tensor(e_kind6)
        fom = fm.from_tensor(opt_mask6)
        fcm = fm.from_tensor(is_combat)
        with torch.no_grad():
            for R in (0, 1, 2, 4):
                fout = f_lwm(fh, fho, fek, fom, fcm, search_steps=R)
                assert fout.q_imag.shape == (B, 6)
                assert fout.plan_bonus.shape == (B, 6)


# =============================================================================
# 3. Frozen-Weight Scaling (R=0 vs R=1 vs R=2 vs R=4 vs R=6) & Strict no-SL
# =============================================================================


def test_frozen_weights_R_progression_and_no_sl_contract() -> None:
    torch.manual_seed(2026)
    D, A, B = 96, 6, 8
    lwm = LatentBeamWorldModel(dim=D, head_hidden=72, phys_dim=PHYS_DIM)
    # Give non-tiny random weights to heads so multi-step dynamics have strong distinct signal
    with torch.no_grad():
        for p in (
            lwm.head_dz.weight,
            lwm.head_dp.weight,
            lwm.head_r.weight,
            lwm.cont_dz.weight,
            lwm.cont_dp.weight,
            lwm.cont_r.weight,
            lwm.v_combat_net[-1].weight,
            lwm.v_run_net[-1].weight,
        ):
            p.normal_(0.0, 0.25)

    lwm.eval()
    sha_before = _sha256_params(lwm)

    h_state = _rms_unit(torch.randn(B, D))
    h_opts = _rms_unit(torch.randn(B, A, D))
    e_kind = _rms_unit(torch.randn(B, A, D))
    opt_mask = torch.ones(B, A, dtype=torch.bool)
    opt_mask[:, -1] = False
    is_combat = torch.tensor([True, True, True, True, False, False, True, True])

    outs: dict[int, A12LwmPlanOut] = {}
    with torch.no_grad():
        for R in (0, 1, 2, 4, 6):
            lwm.set_eval_steps(R)
            outs[R] = lwm(h_state, h_opts, e_kind, opt_mask, is_combat)

    # Also verify R == 0 in training mode gives exact zero plan_bonus while populating pred_*
    lwm.train()
    lwm.set_eval_steps(0)
    out0_train = lwm(h_state, h_opts, e_kind, opt_mask, is_combat)
    assert float(out0_train.plan_bonus.abs().max().item()) == 0.0
    assert float(out0_train.pred_dz.abs().max().item()) > 0.0
    lwm.eval()

    # R == 0 eval gives exact zero plan_bonus; R >= 1 gives non-zero plan_bonus
    assert float(outs[0].plan_bonus.abs().max().item()) == 0.0
    assert float(outs[1].plan_bonus.abs().max().item()) > 1e-3

    # q1_raw invariant across R >= 1
    for R in (2, 4, 6):
        assert torch.allclose(outs[1].q1_raw, outs[R].q1_raw, atol=1e-6)

    # Distinct multi-step lookahead values across R = 1, 2, 4, 6
    assert float((outs[2].q_imag - outs[1].q_imag).abs().max().item()) > 1e-3
    assert float((outs[4].q_imag - outs[2].q_imag).abs().max().item()) > 1e-3
    assert float((outs[6].q_imag - outs[4].q_imag).abs().max().item()) > 1e-3

    # 100% SHA-256 frozen slow weights
    assert _sha256_params(lwm) == sha_before

    # Strict `no-SL` contract on real sts2_rs states: corrupting ALL PRIV tensors changes nothing!
    vec = SpireVecEnv(2, character="Ironclad", ascension=0, seed_base=52000, n_workers=0)
    try:
        toks, _ = vec.reset()
        rng = np.random.default_rng(19)
        collected = []
        for _ in range(10):
            collected.extend(toks)
            acts = np.asarray([int(rng.integers(0, t.n_classes)) for t in toks], dtype=np.int64)
            toks, _, _, _, _, _ = vec.step(acts)
    finally:
        vec.close()

    rb = toks_to_row_batch(collected)
    tb = e2e_net.to_batch(rb, "cpu")
    tb_corrupt = e2e_net.TokenBatch(
        **{
            **tb.__dict__,
            "pcat": torch.full_like(tb.pcat, 777),
            "pcont": torch.full_like(tb.pcont, -9876.5),
            "psec": torch.full_like(tb.psec, 49),
            "ppad": torch.zeros_like(tb.ppad),
            "ppool_cnt": torch.full_like(tb.ppool_cnt, 55.0),
        }
    )
    trunk = build_spire_model("lv6", dim=96, head_hidden=72, ffn=128, num_hidden=128)
    trunk.eval()
    with torch.no_grad():
        _, hs_clean, ho_clean = trunk._entity_trunk(tb)
        _, hs_corrupt, ho_corrupt = trunk._entity_trunk(tb_corrupt)
        ek_clean = trunk.kind(tb.cls_kind)
        ek_corrupt = trunk.kind(tb_corrupt.cls_kind)
        phys_clean = extract_phys_dense(tb)
        phys_corrupt = extract_phys_dense(tb_corrupt)
        assert float((phys_clean - phys_corrupt).abs().max().item()) == 0.0

        plan_clean = lwm(hs_clean, ho_clean, ek_clean, tb.opt_mask, tb.is_combat, search_steps=4)
        plan_corrupt = lwm(
            hs_corrupt, ho_corrupt, ek_corrupt, tb_corrupt.opt_mask, tb_corrupt.is_combat, search_steps=4
        )
        for fname, a_t, b_t in zip(
            A12LwmPlanOut._fields, plan_clean, plan_corrupt, strict=True
        ):
            assert float((a_t - b_t).abs().max().item()) == 0.0, f"PRIV leaked into {fname}!"


# =============================================================================
# 4. Synthetic 2-Step Combo MDP Verification: R=2 Solves Combo That R=1 Misses!
# =============================================================================


def test_synthetic_2step_combo_R2_solves_lookahead_over_R1() -> None:
    """Prove `LatentBeamWorldModel` genuinely solves 2-step lookahead via `compute_multistep_losses`.

    Deterministic 2-step combat MDP:
      - Step 0 (state `h_0`, same combat round, 3 legal actions: 0=Setup A, 1=Greedy B, 2=Finisher C):
          * Action 0 (Setup A, e.g. Bash): r_0 = 0.0 -> state `h_1A` (Enemy Vulnerable!), updates
            Finisher C's option embedding `e_C0 -> e_C1A`, same turn (`end_turn = False`).
          * Action 1 (Greedy Trap B): r_0 = +2.0 -> state `h_1B` (No Vulnerable), updates Finisher C
            embedding `e_C0 -> e_C1B`, same turn (`end_turn = False`).
          * Action 2 (Raw Finisher C without setup): r_0 = +0.5 -> state `h_1B`, same turn.
      - Step 1 (transitions to post-combat OOC state `h_post` with V = 0.0, `end_turn = True`):
          * From `h_1A`: Action 2 (Finisher C) pays **`+10.0`**; Action 1 (Dud) pays `0.0`.
          * From `h_1B`: Any remaining action pays `0.0`.
      - Behavior policy `pi` at `h_1A` is suboptimal (plays Dud 85%, Finisher C 15%), so the true
        on-policy critic has `V^pi(h_1A) = 0.15 * 10 = +1.5`, `V^pi(h_1B) = 0.0`, `V^pi(h_post) = 0.0`:
          * 1-step `R = 1`: `Q^(1)(A) = 0 + 0.95 * 1.5 = +1.425` < `Q^(1)(B) = +2.0` -> prefers B!
          * 2-step `R = 2`: discovers `T_act(h_1A, Finisher C) = +10.0`, yielding
            `Q^(2)(A) ≈ +9.50` >> `Q^(2)(B) ≈ +2.00` -> FLIPS choice to Action A on frozen weights!
    """
    torch.manual_seed(42)
    D, H, A = 48, 48, 3
    gamma_true = 0.95
    lwm = LatentBeamWorldModel(
        dim=D,
        head_hidden=H,
        phys_dim=PHYS_DIM,
        beam_width=3,
        branch_top_m=3,
        search_tau=0.25,
        gamma_imag=gamma_true,
    )

    # Distinct unit-RMS latent states & option embeddings (like RMSNorm-ed trunk representations)
    h_0 = _rms_unit(torch.randn(D))
    h_1A = _rms_unit(torch.randn(D))
    h_1B = _rms_unit(torch.randn(D))
    h_post = _rms_unit(torch.randn(D))

    e_A0 = _rms_unit(torch.randn(D))
    e_B0 = _rms_unit(torch.randn(D))
    e_C0 = _rms_unit(torch.randn(D))
    # State-adapted step-1 option embeddings (simulating post-Bash Vulnerable board context!)
    e_B1A = _rms_unit(e_B0 + 0.35 * torch.randn(D))
    e_C1A = _rms_unit(e_C0 + 0.35 * torch.randn(D))
    e_A1B = _rms_unit(e_A0 + 0.35 * torch.randn(D))
    e_C1B = _rms_unit(e_C0 + 0.35 * torch.randn(D))
    e_B1C = _rms_unit(e_B0 + 0.35 * torch.randn(D))

    ek_0 = _rms_unit(torch.randn(D))
    ek_1 = _rms_unit(torch.randn(D))
    ek_2 = _rms_unit(torch.randn(D))
    e_kind_all = torch.stack([ek_0, ek_1, ek_2], dim=0)  # [A, D]

    # Observable physical vectors (strictly valid phys_obs semantics!)
    p_0 = torch.zeros(PHYS_DIM)
    p_0[PHYS_IDX["R_IN_COMBAT"]] = 1.0
    p_0[PHYS_IDX["ROUND"]] = 0.1
    p_0[PHYS_IDX["ENERGY"]] = 0.6
    p_0[PHYS_IDX["SUM_E_HP"]] = 1.0

    p_1A = p_0.clone()
    p_1A[PHYS_IDX["ENERGY"]] = 0.3  # Spent energy on Setup A, same round, enemy still alive

    p_1B = p_0.clone()
    p_1B[PHYS_IDX["ENERGY"]] = 0.3
    p_1B[PHYS_IDX["SUM_E_HP"]] = 0.85  # Quick Strike dealt small damage

    p_post = torch.zeros(PHYS_DIM)
    p_post[PHYS_IDX["R_IN_COMBAT"]] = 0.0  # Combat ended -> context transition!
    p_post[PHYS_IDX["ROUND"]] = 0.0
    p_post[PHYS_IDX["SUM_E_HP"]] = 0.0

    # Assemble deterministic 2-step trajectory batch matching the suboptimal 15%/85% behavior policy
    # Trajectory types:
    #   (A -> C): r=[0.0, 10.0]  weight 3 copies  (15% of A branches!)
    #   (A -> B): r=[0.0,  0.0]  weight 17 copies (85% of A branches -> E[V^pi(h_1A)] = 1.5!)
    #   (B -> C): r=[2.0,  0.0]  weight 8 copies
    #   (B -> A): r=[2.0,  0.0]  weight 8 copies
    #   (C -> B): r=[0.5,  0.0]  weight 4 copies
    v_h1A = 1.5
    v_h1B = 0.0
    v_h0 = 0.5 * (gamma_true * v_h1A) + 0.4 * 2.0 + 0.1 * 0.5

    def _make_traj(a0: int, a1: int) -> dict[str, torch.Tensor]:
        ho_t0 = torch.stack([e_A0, e_B0, e_C0], dim=0)
        mask_t0 = torch.tensor([True, True, True])
        pi_t0 = torch.tensor([0.0, 0.0, -0.5])

        if a0 == 0:
            h1, p1, r0, v1 = h_1A, p_1A, 0.0, v_h1A
            ho_t1 = torch.stack([e_A0, e_B1A, e_C1A], dim=0)
            mask_t1 = torch.tensor([False, True, True])
            # Suboptimal behavior policy prefers Dud (slot 1, 85%) over Finisher C (slot 2, 15%)
            pi_t1 = torch.tensor([-1e9, math.log(0.85), math.log(0.15)])
            r1 = 10.0 if a1 == 2 else 0.0
        elif a0 == 1:
            h1, p1, r0, v1 = h_1B, p_1B, 2.0, v_h1B
            ho_t1 = torch.stack([e_A1B, e_B0, e_C1B], dim=0)
            mask_t1 = torch.tensor([True, False, True])
            pi_t1 = torch.tensor([0.0, -1e9, 0.0])
            r1 = 0.0
        else:
            h1, p1, r0, v1 = h_1B, p_1B, 0.5, v_h1B
            ho_t1 = torch.stack([e_A1B, e_B1C, e_C0], dim=0)
            mask_t1 = torch.tensor([True, True, False])
            pi_t1 = torch.tensor([0.0, 0.0, -1e9])
            r1 = 0.0

        return {
            "h": torch.stack([h_0, h1], dim=0),
            "ho": torch.stack([ho_t0, ho_t1], dim=0),
            "ek": torch.stack([e_kind_all, e_kind_all], dim=0),
            "mask": torch.stack([mask_t0, mask_t1], dim=0),
            "cm": torch.tensor([True, True]),
            "act": torch.tensor([a0, a1], dtype=torch.long),
            "phys": torch.stack([p_0, p1], dim=0),
            "next_phys": p_post,
            "next_h": h_post,
            "rew": torch.tensor([r0, r1], dtype=torch.float32),
            "done": torch.tensor([False, False]),  # Non-done transition into post-combat OOC!
            "vc": torch.tensor([v_h0, v1], dtype=torch.float32),
            "vr": torch.tensor([0.0, 0.0], dtype=torch.float32),
            "ret": torch.tensor([r0 + gamma_true * r1, r1], dtype=torch.float32),
            "pi": torch.stack([pi_t0, pi_t1], dim=0),
        }

    specs = (
        [(0, 2)] * 3
        + [(0, 1)] * 17
        + [(1, 2)] * 8
        + [(1, 0)] * 8
        + [(2, 1)] * 4
    )
    trajs = [_make_traj(a0, a1) for a0, a1 in specs]
    batch = {k: torch.stack([tr[k] for tr in trajs], dim=0) for k in trajs[0]}

    # Also anchor V_imag(h_post) = 0.0 by adding 4 post-combat OOC steps (matching real STS2!)
    h_seq = torch.cat([batch["h"], h_post[None, None, :].expand(len(trajs), 1, D)], dim=1)  # L=3
    ho_seq = torch.cat([batch["ho"], batch["ho"][:, 1:2, :, :]], dim=1)
    ek_seq = torch.cat([batch["ek"], batch["ek"][:, 1:2, :, :]], dim=1)
    mask_seq = torch.cat([batch["mask"], torch.ones(len(trajs), 1, A, dtype=torch.bool)], dim=1)
    cm_seq = torch.cat([batch["cm"], torch.zeros(len(trajs), 1, dtype=torch.bool)], dim=1)
    act_seq = torch.cat([batch["act"], torch.zeros(len(trajs), 1, dtype=torch.long)], dim=1)
    phys_seq = torch.cat([batch["phys"], p_post[None, None, :].expand(len(trajs), 1, PHYS_DIM)], dim=1)
    rew_seq = torch.cat([batch["rew"], torch.zeros(len(trajs), 1)], dim=1)
    done_seq = torch.cat([batch["done"], torch.ones(len(trajs), 1, dtype=torch.bool)], dim=1)
    vc_seq = torch.cat([batch["vc"], torch.zeros(len(trajs), 1)], dim=1)
    vr_seq = torch.cat([batch["vr"], torch.zeros(len(trajs), 1)], dim=1)
    ret_seq = torch.cat([batch["ret"], torch.zeros(len(trajs), 1)], dim=1)
    pi_seq = torch.cat([batch["pi"], torch.zeros(len(trajs), 1, A)], dim=1)

    opt = torch.optim.Adam(lwm.parameters(), lr=4e-3)
    last_losses: dict[str, torch.Tensor] = {}
    for _ in range(180):
        opt.zero_grad()
        last_losses = lwm.compute_multistep_losses(
            h_seq=h_seq,
            h_opts_seq=ho_seq,
            e_kind_seq=ek_seq,
            opt_mask_seq=mask_seq,
            is_combat_seq=cm_seq,
            actions=act_seq,
            phys_seq=phys_seq,
            next_phys=p_post.unsqueeze(0).expand(len(trajs), PHYS_DIM),
            next_h=h_post.unsqueeze(0).expand(len(trajs), D),
            rewards=rew_seq,
            dones=done_seq,
            v_combat_critic=vc_seq,
            v_run_critic=vr_seq,
            returns=ret_seq,
            policy_logits=pi_seq,
            unroll_k=2,
            w_r=2.0,
            w_unroll=1.5,
            w_film=1.0,
            w_q_cal=0.25,
        )
        last_losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(lwm.parameters(), 5.0)
        opt.step()

    assert float(last_losses["end_acc"].item()) > 0.95
    assert float(last_losses["dz_cos_k1"].item()) > 0.90

    # Freeze slow weights and evaluate state h_0 at R = 0, R = 1, R = 2!
    lwm.eval()
    sha_frozen = _sha256_params(lwm)

    h_eval = h_0.unsqueeze(0)                              # [1, D]
    ho_eval = torch.stack([e_A0, e_B0, e_C0], dim=0).unsqueeze(0)  # [1, 3, D]
    ek_eval = e_kind_all.unsqueeze(0)                      # [1, 3, D]
    mask_eval = torch.ones(1, 3, dtype=torch.bool)
    cm_eval = torch.tensor([True])

    with torch.no_grad():
        out_r0 = lwm(h_eval, ho_eval, ek_eval, mask_eval, cm_eval, search_steps=0)
        out_r1 = lwm(h_eval, ho_eval, ek_eval, mask_eval, cm_eval, search_steps=1)
        out_r2 = lwm(h_eval, ho_eval, ek_eval, mask_eval, cm_eval, search_steps=2)

    assert _sha256_params(lwm) == sha_frozen
    assert float(out_r0.plan_bonus.abs().max().item()) == 0.0

    q1_A, q1_B = float(out_r1.q_imag[0, 0].item()), float(out_r1.q_imag[0, 1].item())
    q2_A, q2_B = float(out_r2.q_imag[0, 0].item()), float(out_r2.q_imag[0, 1].item())

    # Under suboptimal V^pi, R = 1 prefers Greedy Trap B (r=2.0) over Setup A (0 + 0.95*1.5 = 1.425)
    assert q1_B > q1_A, f"Expected R=1 to prefer Greedy B over Setup A, got Q1(A)={q1_A:.3f}, Q1(B)={q1_B:.3f}"

    # Pure-neural 2-step lookahead (R = 2) discovers the +10 combo and FLIPS decision to Setup A!
    assert q2_A > q2_B + 3.0, (
        f"Expected R=2 to strongly prefer Setup A over Greedy B, got Q2(A)={q2_A:.3f}, Q2(B)={q2_B:.3f}"
    )
    assert int(out_r2.q_imag[0].argmax().item()) == 0, f"R=2 argmax != Action A: {out_r2.q_imag[0]}"
    assert float(out_r2.plan_bonus[0, 0].item()) > float(out_r2.plan_bonus[0, 1].item())


# =============================================================================
# 5. Complete Gradient Flow, Stop-Grad Isolation & Episode-Boundary Safety
# =============================================================================


def test_all_param_gradients_stopgrad_isolation_and_boundary_safety() -> None:
    torch.manual_seed(99)
    B, L, A, D = 4, 8, 6, 96
    lwm = LatentBeamWorldModel(dim=D, head_hidden=72, phys_dim=PHYS_DIM)

    # External tensors with requires_grad=True to PROVE strict stop-grad isolation
    h_seq = _rms_unit(torch.randn(B, L, D)).detach().requires_grad_(True)
    h_opts_seq = _rms_unit(torch.randn(B, L, A, D)).detach().requires_grad_(True)
    e_kind_seq = _rms_unit(torch.randn(B, L, A, D)).detach().requires_grad_(True)
    next_h = _rms_unit(torch.randn(B, D)).detach().requires_grad_(True)
    v_combat_critic = torch.randn(B, L, requires_grad=True)
    v_run_critic = torch.randn(B, L, requires_grad=True)
    returns = torch.randn(B, L, requires_grad=True)
    policy_logits = torch.randn(B, L, A, requires_grad=True)

    opt_mask_seq = torch.zeros(B, L, A, dtype=torch.bool)
    opt_mask_seq[:, :, :4] = True
    # Include an A_valid == 1 step to verify NaN-free KL distillation backward
    opt_mask_seq[0, 0, :] = False
    opt_mask_seq[0, 0, 0] = True
    policy_logits_masked = policy_logits.masked_fill(~opt_mask_seq, float("-inf"))

    # Mix combat same-turn spans, turn changes, OOC transitions, and mid-chunk dones
    is_combat_seq = torch.tensor(
        [
            [True, True, True, True, False, False, True, True],
            [True, True, False, True, True, True, False, False],
            [False, True, True, True, True, False, True, True],
            [True, True, True, False, True, True, True, False],
        ]
    )
    phys_seq = torch.randn(B, L, PHYS_DIM) * 0.2
    next_phys = torch.randn(B, PHYS_DIM) * 0.2
    # Set exact R_IN_COMBAT and constant ROUND on same-turn spans so loss_film is active!
    phys_seq[:, :, PHYS_IDX["R_IN_COMBAT"]] = is_combat_seq.float()
    next_phys[:, PHYS_IDX["R_IN_COMBAT"]] = 1.0
    phys_seq[:, :, PHYS_IDX["ROUND"]] = 0.1
    # Trigger a round change at t=2 -> t=3 so end_turn_tgt has both True and False in combat!
    phys_seq[:, 3:, PHYS_IDX["ROUND"]] = 0.2
    next_phys[:, PHYS_IDX["ROUND"]] = 0.2

    actions = torch.randint(0, 4, (B, L))
    actions[0, 0] = 0
    rewards = torch.randn(B, L) * 0.2
    dones = torch.zeros(B, L, dtype=torch.bool)
    dones[1, 4] = True
    dones[3, 7] = True

    losses = lwm.compute_multistep_losses(
        h_seq=h_seq,
        h_opts_seq=h_opts_seq,
        e_kind_seq=e_kind_seq,
        opt_mask_seq=opt_mask_seq,
        is_combat_seq=is_combat_seq,
        actions=actions,
        phys_seq=phys_seq,
        next_phys=next_phys,
        next_h=next_h,
        rewards=rewards,
        dones=dones,
        v_combat_critic=v_combat_critic,
        v_run_critic=v_run_critic,
        returns=returns,
        policy_logits=policy_logits_masked,
        unroll_k=4,
    )

    required_keys = (
        "loss_total",
        "loss_dp_1",
        "loss_dz_1",
        "loss_r_1",
        "loss_end_1",
        "loss_v_imag",
        "loss_q_cal",
        "loss_lat_pi",
        "loss_unroll_act",
        "loss_unroll_cont",
        "loss_film",
        "dp_r2_k1",
        "dp_r2_k4",
        "dz_cos_k1",
        "dz_cos_k4",
        "end_acc",
        "q_cal_mae",
        "v_imag_mae",
        "valid_frac",
    )
    for k in required_keys:
        assert k in losses, f"Missing loss/telemetry key {k}"
        assert torch.isfinite(losses[k]).all(), f"Non-finite {k}: {losses[k]}"

    # Combine world-model multi-step loss with surrogate PPO gradient through plan_bonus
    plan_out = lwm.imagine_action_values(
        h_seq.detach(),
        h_opts_seq.detach(),
        e_kind_seq.detach(),
        opt_mask_seq,
        is_combat_seq,
        search_steps=1,
        detach_plan_inputs=True,
    )
    total = losses["loss_total"] + (plan_out.plan_bonus * torch.randn_like(plan_out.plan_bonus)).mean()
    total.backward()

    # Strict stop-grad isolation on all external inputs/targets
    assert h_seq.grad is None
    assert h_opts_seq.grad is None
    assert e_kind_seq.grad is None
    assert next_h.grad is None
    assert v_combat_critic.grad is None
    assert v_run_critic.grad is None
    assert returns.grad is None
    assert policy_logits.grad is None

    # ZERO dead parameters across the entire module!
    dead = []
    for name, p in lwm.named_parameters():
        assert p.grad is not None, f"Missing grad on parameter {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on parameter {name}"
        if float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"Dead parameters with exact-zero gradient: {dead}"

    # Episode-boundary isolation: injecting massive jumps right after dones must NOT leak!
    phys_jump = phys_seq.clone()
    next_phys_jump = next_phys.clone()
    h_jump = h_seq.detach().clone()
    next_h_jump = next_h.detach().clone()
    # Episode 1 ended at t=4 -> corrupt state at t=5 (start of new episode)
    # Wait: t=5..7 are a new valid episode; isolate specifically the cross-boundary delta 4->5
    # by putting done at t=L-1 for env 3 and corrupting next_phys[3] and next_h[3]!
    next_phys_jump[3] = 1e5
    next_h_jump[3] = -1e5

    with torch.no_grad():
        base_d = lwm.compute_multistep_losses(
            h_seq.detach(),
            h_opts_seq.detach(),
            e_kind_seq.detach(),
            opt_mask_seq,
            is_combat_seq,
            actions,
            phys_seq,
            next_phys,
            next_h.detach(),
            rewards,
            dones,
            v_combat_critic.detach(),
            v_run_critic.detach(),
            returns.detach(),
            policy_logits_masked.detach(),
            unroll_k=4,
        )
        jump_d = lwm.compute_multistep_losses(
            h_jump,
            h_opts_seq.detach(),
            e_kind_seq.detach(),
            opt_mask_seq,
            is_combat_seq,
            actions,
            phys_jump,
            next_phys_jump,
            next_h_jump,
            rewards,
            dones,
            v_combat_critic.detach(),
            v_run_critic.detach(),
            returns.detach(),
            policy_logits_masked.detach(),
            unroll_k=4,
        )
        for k in ("loss_dp_1", "loss_dz_1", "loss_unroll_act", "loss_unroll_cont", "loss_film"):
            diff = float((base_d[k] - jump_d[k]).abs().item())
            assert diff < 1e-6, f"Cross-episode leak detected in {k}: diff={diff}"

    # All-done & L=1 edge cases must remain strictly finite in both forward and backward
    for L_edge, all_done in ((L, True), (1, False), (2, False)):
        lwm.zero_grad(set_to_none=True)
        d_edge = (
            torch.ones(B, L_edge, dtype=torch.bool)
            if all_done
            else torch.zeros(B, L_edge, dtype=torch.bool)
        )
        out_edge = lwm.compute_multistep_losses(
            h_seq[:, :L_edge].detach(),
            h_opts_seq[:, :L_edge].detach(),
            e_kind_seq[:, :L_edge].detach(),
            opt_mask_seq[:, :L_edge],
            is_combat_seq[:, :L_edge],
            actions[:, :L_edge],
            phys_seq[:, :L_edge],
            next_phys,
            next_h.detach(),
            rewards[:, :L_edge],
            d_edge,
            v_combat_critic[:, :L_edge].detach(),
            v_run_critic[:, :L_edge].detach(),
            returns[:, :L_edge].detach(),
            policy_logits_masked[:, :L_edge].detach(),
            unroll_k=4,
        )
        for k, v in out_edge.items():
            assert torch.isfinite(v).all(), f"L={L_edge}, all_done={all_done}: non-finite {k}={v}"
        out_edge["loss_total"].backward()
        for name, p in lwm.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} (L={L_edge})"
