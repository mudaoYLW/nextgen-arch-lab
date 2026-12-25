"""Comprehensive Verification Suite for A11 World Model (`phys_obs.py` & `a11_world_model.py`).

Verifies:
  1. `extract_phys_packed` vs `extract_phys_dense` exact parity (`< 1e-6`) on real `sts2_rs`
     combat & OOC decisions, dummy-tail isolation, `FakeTensorMode` support, and strict `no-SL`
     `PRIV` invariance (`0.00e+00`).
  2. `compute_phys_deltas` exact transition deltas and strict episode-done boundary masking.
  3. `EntityWorldModelPlanner` parameter budget (`<= 110K` at `d=96` for both `imag_steps=1` and
     `imag_steps=2`), small-init stability, valid-mask normalization (including `n_valid=1`),
     ablation knobs (`fast_scale`, `plan_scale`), and finite gradients on all world-model &
     distillation losses with strict stop-grad PRIV critic & JEPA target isolation.
  4. Online 1-shot & multi-step rule-flip override with ALL slow weights frozen (verified via
     SHA256 digest): captures high surprise, reduces physical delta error by `> 70%`, and flips
     `argmax(q_imag)` from Action 0 to Action 1 with ZERO backprop — plus surprise-threshold
     anti-dilution verification.
  5. 2,000-step long-horizon numerical stability (no NaN/Inf, strictly bounded weights/slots),
     exact episode-boundary isolation for both `reset_memory=True` and `reset_memory=False`
     (Zero-Backprop Cross-Episode TTA), and `inplace=True` vs `False` bit-exact parity.
  6. End-to-end real `sts2_rs` + `SpireE2EModel` trunk integration smoke test.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import time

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

from ruleshift.sts2.a11_world_model import (
    A11PlanOut,
    EntityWorldModelPlanner,
    FastDynamicsMemoryState,
)
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.packed_types import (
    SparsePackedBatch,
    compact_packed_to_gpu,
    row_batch_to_compact_packed,
)
from ruleshift.sts2.phys_obs import (
    PHYS_DIM,
    PHYS_ENEMY_NAMES,
    PHYS_IDX,
    PHYS_NAMES,
    PHYS_STATE_NAMES,
    compute_phys_deltas,
    extract_phys_dense,
    extract_phys_packed,
)


def _sha256_params(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _collect_real_mixed_toks(n_envs: int = 4, steps: int = 16, seed_base: int = 51000):
    """Step real `sts2_rs` runs enough decisions to guarantee BOTH OOC and combat rows."""
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, _ = vec.reset()
        all_toks = []
        rng = np.random.default_rng(77)
        for _ in range(steps):
            all_toks.extend(toks)
            acts = np.asarray(
                [int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)],
                dtype=np.int64,
            )
            toks, _, _, _, _, _ = vec.step(acts)
        return all_toks
    finally:
        vec.close()


# =============================================================================
# 1. `phys_obs.py`: Real `sts2_rs` Parity, Semantics, Dummy-Tail & PRIV Invariance
# =============================================================================


def test_phys_obs_packed_dense_parity_and_priv_invariance_real_sts2() -> None:
    assert PHYS_DIM == 23
    assert len(PHYS_NAMES) == 23

    toks = _collect_real_mixed_toks(n_envs=4, steps=16, seed_base=51000)
    rb = toks_to_row_batch(toks)
    is_combat = np.asarray(rb["is_combat"], dtype=bool)
    assert is_combat.any(), "Expected at least one real sts2_rs combat decision"
    assert (~is_combat).any(), "Expected at least one real sts2_rs OOC decision"

    tb = e2e_net.to_batch(rb, "cpu")
    tb_padded = e2e_net.to_batch(rb, "cpu", n_rows=len(toks) + 3)
    cph = row_batch_to_compact_packed(rb)
    pb = compact_packed_to_gpu(cph, "cpu", pin=False)

    phys_p = extract_phys_packed(pb)
    phys_d = extract_phys_dense(tb)
    phys_d_pad = extract_phys_dense(tb_padded)

    B = len(toks)
    assert phys_p.shape == (B, PHYS_DIM)
    assert phys_d.shape == (B, PHYS_DIM)
    assert phys_d_pad.shape == (B + 3, PHYS_DIM)
    assert phys_p.dtype == torch.float32
    assert phys_d.dtype == torch.float32
    assert torch.isfinite(phys_p).all()
    assert torch.isfinite(phys_d).all()

    # Exact packed vs dense parity (< 1e-6)
    max_diff = float((phys_p - phys_d).abs().max().item())
    assert max_diff < 1e-6, f"Packed vs dense phys_obs diff = {max_diff}"

    # Padded trailing rows in TokenBatch must be exact zeros; real rows identical
    assert float((phys_d_pad[:B] - phys_p).abs().max().item()) < 1e-6
    assert float(phys_d_pad[B:].abs().max().item()) == 0.0

    # Domain semantics sanity checks on real sts2_rs rows
    cm_t = torch.from_numpy(is_combat)
    ooc_t = ~cm_t
    state_sl = slice(10, 19)
    enemy_sl = slice(19, 23)
    assert len(PHYS_STATE_NAMES) == 9 and len(PHYS_ENEMY_NAMES) == 4

    # OOC rows: R_IN_COMBAT == 0 and all STATE / ENEMY dims exact 0.0
    assert torch.all(phys_p[ooc_t, PHYS_IDX["R_IN_COMBAT"]] == 0.0)
    assert float(phys_p[ooc_t, state_sl].abs().max().item()) == 0.0
    assert float(phys_p[ooc_t, enemy_sl].abs().max().item()) == 0.0
    assert torch.all(phys_p[ooc_t, PHYS_IDX["R_MAXHP"]] > 0.0)

    # Combat rows: R_IN_COMBAT == 1, alive enemies > 0, positive enemy HP
    assert torch.all(phys_p[cm_t, PHYS_IDX["R_IN_COMBAT"]] == 1.0)
    assert torch.all(phys_p[cm_t, PHYS_IDX["SUM_E_ALIVE_NORM"]] > 0.0)
    assert torch.all(phys_p[cm_t, PHYS_IDX["SUM_E_HP"]] > 0.0)
    assert torch.all(phys_p[cm_t, PHYS_IDX["ENERGY"]] >= 0.0)

    # Strict `no-SL` PRIV invariance (0.00e+00 exact diff when corrupting ALL PRIV tensors!)
    pb_corrupt = SparsePackedBatch(
        **{
            **pb.__dict__,
            "pcat": torch.full_like(pb.pcat, 777),
            "pcont": torch.full_like(pb.pcont, 1234.5),
            "psec": torch.full_like(pb.psec, 48),
            "ppool_w": torch.full_like(pb.ppool_w, 999.0),
        }
    )
    phys_p_corrupt = extract_phys_packed(pb_corrupt)
    assert float((phys_p_corrupt - phys_p).abs().max().item()) == 0.0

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
    phys_d_corrupt = extract_phys_dense(tb_corrupt)
    assert float((phys_d_corrupt - phys_d).abs().max().item()) == 0.0

    # Dummy-tail bucketed padding isolation (simulates CudaGraphRolloutRunner trailing dummy tokens!)
    n_dummy = 17
    pb_tail = SparsePackedBatch(
        **{
            **pb.__dict__,
            "cat": torch.cat([pb.cat, torch.zeros((n_dummy, pb.cat.shape[1]), dtype=pb.cat.dtype)]),
            "cont": torch.cat([pb.cont, torch.full((n_dummy, pb.cont.shape[1]), 999.0)]),
            "sec": torch.cat([pb.sec, torch.full((n_dummy,), 11, dtype=pb.sec.dtype)]),
            "cu": torch.cat([pb.cu, torch.tensor([int(pb.cu[-1]) + n_dummy], dtype=pb.cu.dtype)]),
        }
    )
    phys_p_tail = extract_phys_packed(pb_tail)
    assert float((phys_p_tail - phys_p).abs().max().item()) == 0.0

    # FakeTensorMode compatibility (ensures torch.compile tracing safety)
    with FakeTensorMode() as fake_mode:
        fake_pb = SparsePackedBatch(
            **{
                k: (fake_mode.from_tensor(v) if isinstance(v, torch.Tensor) else v)
                for k, v in pb.__dict__.items()
            }
        )
        fake_out = extract_phys_packed(fake_pb)
        assert fake_out.shape == (B, PHYS_DIM)
        fake_tb = e2e_net.TokenBatch(
            **{
                k: (fake_mode.from_tensor(v) if isinstance(v, torch.Tensor) else v)
                for k, v in tb.__dict__.items()
            }
        )
        fake_out_d = extract_phys_dense(fake_tb)
        assert fake_out_d.shape == (B, PHYS_DIM)


def test_compute_phys_deltas_boundary_masking() -> None:
    torch.manual_seed(3)
    B, L = 3, 5
    phys_t = torch.randn(B, L, PHYS_DIM)
    next_phys = torch.randn(B, PHYS_DIM)
    dones = torch.zeros(B, L, dtype=torch.bool)
    dones[0, 2] = True   # mid-chunk episode done
    dones[1, 4] = True   # end-of-chunk episode done
    dones[2, 0] = True   # step-0 episode done

    # Inject extreme cross-episode jump right after done steps to ensure zero leakage!
    phys_t[0, 3] = 1e4
    next_phys[1] = -1e4
    phys_t[2, 1] = 5e4

    delta_phys, valid_mask = compute_phys_deltas(phys_t, next_phys, dones)
    assert delta_phys.shape == (B, L, PHYS_DIM)
    assert valid_mask.shape == (B, L)
    assert torch.equal(valid_mask, ~dones)

    # Done transitions must be identically zero
    assert float(delta_phys[dones].abs().max().item()) == 0.0

    # Non-done transitions must match exact next - cur
    for b in range(B):
        for t in range(L):
            if not dones[b, t]:
                nxt = phys_t[b, t + 1] if t < L - 1 else next_phys[b]
                expected = nxt - phys_t[b, t]
                assert float((delta_phys[b, t] - expected).abs().max().item()) < 1e-6

    # Empty L=0 edge case
    d0, m0 = compute_phys_deltas(
        torch.zeros(B, 0, PHYS_DIM), next_phys, torch.zeros(B, 0, dtype=torch.bool)
    )
    assert d0.shape == (B, 0, PHYS_DIM) and m0.shape == (B, 0)


# =============================================================================
# 2. Parameter Budget, Init Stability & Finite Gradients on All Losses
# =============================================================================


@pytest.mark.parametrize("imag_steps", [1, 2])
def test_planner_param_budget_init_stability_and_all_gradients(imag_steps: int) -> None:
    torch.manual_seed(11)
    planner = EntityWorldModelPlanner(
        dim=96,
        head_hidden=80,
        phys_dim=PHYS_DIM,
        key_dim=32,
        fast_dim=32,
        kv_slots=64,
        imag_steps=imag_steps,
    )
    n_params = planner.num_parameters()
    breakdown = planner.param_breakdown()
    assert breakdown["total"] == n_params
    assert n_params <= 110_000, f"imag_steps={imag_steps} exceeded 110K budget: {n_params}"

    B, L, A, D = 4, 6, 8, 96
    h_state = torch.randn(B, L, D, requires_grad=True)
    h_opts = torch.randn(B, L, A, D, requires_grad=True)
    e_kind = torch.randn(B, L, A, D, requires_grad=True)
    opt_mask = torch.zeros(B, L, A, dtype=torch.bool)
    opt_mask[:, :, :5] = True
    # Include a single-option decision (n_valid == 1) to verify NaN-free backward!
    opt_mask[0, 0, :] = False
    opt_mask[0, 0, 0] = True
    is_combat = torch.tensor([[True, True, False, True, False, True]] * B)

    # Pass an active fast memory state so fast readout parameters also participate in backward
    mem = planner.init_memory(B, "cpu")
    mem.W_p.normal_(0.0, 0.05)
    mem.W_z.normal_(0.0, 0.05)
    mem.epi_k[:, 0] = torch.nn.functional.normalize(torch.randn(B, 32), dim=-1)
    mem.epi_ep[:, 0].normal_(0.0, 0.05)
    mem.epi_ez[:, 0].normal_(0.0, 0.05)
    mem.epi_w[:, 0] = 1.0

    # Small-init stability check (with empty memory)
    plan_init = planner.imagine_action_values(h_state, h_opts, e_kind, opt_mask, is_combat, None)
    assert isinstance(plan_init, A11PlanOut)
    assert plan_init.q_imag.shape == (B, L, A)
    assert plan_init.q_adv.shape == (B, L, A)
    assert plan_init.plan_bonus.shape == (B, L, A)
    assert plan_init.pred_dz.shape == (B, L, A, D)
    assert plan_init.pred_dp.shape == (B, L, A, PHYS_DIM)
    assert plan_init.pred_r.shape == (B, L, A)
    assert plan_init.v_imag_cur_c.shape == (B, L)
    assert plan_init.v_imag_cur_r.shape == (B, L)
    assert plan_init.key.shape == (B, L, A, 32)
    assert plan_init.surprise.shape == (B, L)

    for field_name, tensor in zip(A11PlanOut._fields, plan_init):
        assert torch.isfinite(tensor).all(), f"Non-finite in {field_name}"

    assert float(plan_init.pred_dp.abs().max().item()) < 0.5
    assert float(plan_init.pred_dz.abs().max().item()) < 0.5
    assert float(plan_init.pred_r.abs().max().item()) < 0.2
    assert float(plan_init.plan_bonus.abs().max().item()) < 0.25

    # Valid-mask advantage properties: exact 0 off-mask, ~0 mean on-mask, exact 0 for n_valid=1
    assert float(plan_init.q_adv[~opt_mask].abs().max().item()) == 0.0
    assert float(plan_init.plan_bonus[~opt_mask].abs().max().item()) == 0.0
    assert float(plan_init.q_adv[0, 0].abs().max().item()) == 0.0
    valid_means = (plan_init.q_adv * opt_mask.float()).sum(-1) / opt_mask.float().sum(-1)
    assert float(valid_means.abs().max().item()) < 1e-5

    # argmax(q_imag) must NEVER select an invalid slot, even when all valid q_imag are negative!
    with torch.no_grad():
        planner.head_r.bias.fill_(-5.0)
        plan_neg = planner.imagine_action_values(h_state, h_opts, e_kind, opt_mask, is_combat, None)
        best_a = plan_neg.q_imag.argmax(dim=-1)
        picked_valid = torch.gather(opt_mask, -1, best_a.unsqueeze(-1)).squeeze(-1)
        assert bool(picked_valid.all()), "argmax(q_imag) picked a masked-out action!"
        planner.head_r.bias.zero_()

    # Ablation knobs: fast_scale=0.0 & plan_scale=0.0
    corr_dp_0, corr_dz_0 = planner.read_fast_residual(plan_init.key, mem, fast_scale=0.0)
    assert float(corr_dp_0.abs().max().item()) == 0.0
    assert float(corr_dz_0.abs().max().item()) == 0.0
    planner.set_plan_scale(0.0)
    plan_no_bonus = planner.imagine_action_values(h_state, h_opts, e_kind, opt_mask, is_combat, mem)
    assert float(plan_no_bonus.plan_bonus.abs().max().item()) == 0.0
    planner.set_plan_scale(1.0)

    # Full forward + world-model losses + policy plan_bonus backward check
    plan_out = planner.imagine_action_values(h_state, h_opts, e_kind, opt_mask, is_combat, mem)
    actions = torch.zeros(B, L, dtype=torch.long)
    actions[:, 1:] = torch.randint(0, 5, (B, L - 1))
    delta_phys = torch.randn(B, L, PHYS_DIM) * 0.2
    valid_mask = torch.ones(B, L, dtype=torch.bool)
    valid_mask[1, 3] = False
    rewards = torch.randn(B, L) * 0.1

    # Critic targets & EMA trunk targets with requires_grad=True to PROVE stop-grad isolation!
    v_combat_critic = torch.randn(B, L, requires_grad=True)
    v_run_critic = torch.randn(B, L, requires_grad=True)
    h_cur_ema = torch.randn(B, L, D, requires_grad=True)
    h_next_ema = torch.randn(B, L, D, requires_grad=True)

    losses = planner.compute_world_model_losses(
        plan_out,
        actions,
        delta_phys,
        valid_mask,
        rewards,
        v_combat_critic,
        v_run_critic,
        is_combat=is_combat,
        h_cur_ema=h_cur_ema,
        h_next_ema=h_next_ema,
    )
    for k in (
        "loss_total",
        "loss_dp",
        "loss_dz",
        "loss_r",
        "loss_v_imag",
        "dp_mse",
        "dp_mae",
        "dp_r2",
        "dz_cos",
        "r_mae",
        "v_imag_mae",
        "valid_frac",
    ):
        assert k in losses, f"Missing key {k}"
        assert torch.isfinite(losses[k]).all(), f"Non-finite metric {k}: {losses[k]}"

    # Combine world-model loss + surrogate policy gradient on plan_bonus
    total = losses["loss_total"] + (plan_out.plan_bonus * torch.randn_like(plan_out.plan_bonus)).mean()
    total.backward()

    # Critic and EMA targets MUST NEVER receive gradients (strict stop-grad isolation!)
    assert v_combat_critic.grad is None
    assert v_run_critic.grad is None
    assert h_cur_ema.grad is None
    assert h_next_ema.grad is None

    # Every planner parameter must have finite gradient (and slow world-model params non-zero!)
    for name, p in planner.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if name not in ("kv_tau_raw",):  # kv_tau_raw grad is 0 if random key sim < kv_sim_thresh
            assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, (
                f"Expected non-zero grad on {name}"
            )

    # All-False valid_mask edge case: must stay finite with zero NaN in forward & backward
    planner.zero_grad(set_to_none=True)
    plan_out2 = planner.imagine_action_values(h_state.detach(), h_opts.detach(), e_kind.detach(), opt_mask, is_combat, None)
    losses_empty = planner.compute_world_model_losses(
        plan_out2,
        actions,
        delta_phys,
        torch.zeros_like(valid_mask),
        rewards,
        v_combat_critic.detach(),
        v_run_critic.detach(),
        is_combat=is_combat,
        h_cur_ema=h_cur_ema.detach(),
        h_next_ema=h_next_ema.detach(),
    )
    assert torch.isfinite(losses_empty["loss_total"])
    losses_empty["loss_total"].backward()
    for name, p in planner.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"All-done mask produced NaN grad on {name}"


# =============================================================================
# 3. Online 1-Shot & Multi-Step Rule-Flip Override (ZERO Backprop, Frozen SHA256!)
# =============================================================================


def _make_physical_deltas(device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build realistic STS2 combat physical deltas: good (+block, -enemy_hp), bad (-hp, +unblocked), neutral."""
    dp_good = torch.zeros(PHYS_DIM, dtype=torch.float32, device=device)
    dp_good[PHYS_IDX["BLOCK"]] = 0.30          # +9 block
    dp_good[PHYS_IDX["UNBLOCKED"]] = -0.20     # -10 unblocked damage
    dp_good[PHYS_IDX["SUM_E_HP"]] = -0.25      # -50 enemy HP
    dp_good[PHYS_IDX["ENERGY"]] = -0.20        # -1 energy

    dp_bad = torch.zeros(PHYS_DIM, dtype=torch.float32, device=device)
    dp_bad[PHYS_IDX["R_HP_FRAC"]] = -0.25      # -25% HP
    dp_bad[PHYS_IDX["R_HP"]] = -0.20           # -20 HP
    dp_bad[PHYS_IDX["UNBLOCKED"]] = 0.35       # +17.5 unblocked incoming
    dp_bad[PHYS_IDX["ENERGY"]] = -0.20         # -1 energy

    dp_neutral = torch.zeros(PHYS_DIM, dtype=torch.float32, device=device)
    dp_neutral[PHYS_IDX["ENERGY"]] = -0.20
    return dp_good, dp_bad, dp_neutral


@pytest.mark.parametrize("imag_steps", [1, 2])
def test_online_rule_flip_override_zero_backprop_frozen_sha256(imag_steps: int) -> None:
    torch.manual_seed(42)
    D, A = 96, 3
    planner = EntityWorldModelPlanner(
        dim=D,
        head_hidden=80,
        phys_dim=PHYS_DIM,
        key_dim=32,
        fast_dim=32,
        kv_slots=64,
        imag_steps=imag_steps,
    )

    # Fixed combat scenario with 3 distinct legal options (Action 0, Action 1, Action 2)
    h_cur = torch.nn.functional.normalize(torch.randn(1, D), dim=-1) * (D ** 0.5)
    h_good = torch.nn.functional.normalize(torch.randn(1, D), dim=-1) * (D ** 0.5)
    h_bad = torch.nn.functional.normalize(torch.randn(1, D), dim=-1) * (D ** 0.5)
    h_opts = torch.randn(1, A, D)
    e_kind = torch.randn(1, A, D)
    opt_mask = torch.ones(1, A, dtype=torch.bool)
    is_combat = torch.ones(1, dtype=torch.bool)

    dp_good, dp_bad, dp_neutral = _make_physical_deltas()

    # ── Phase A: Train slow world model on ORIGINAL rule (Action 0 = GOOD, Action 1 = BAD) ──
    # Batch of 3 rows corresponding to taking actions 0, 1, 2 from h_cur
    h_tr = h_cur.expand(3, D)
    ho_tr = h_opts.expand(3, A, D)
    ek_tr = e_kind.expand(3, A, D)
    om_tr = opt_mask.expand(3, A)
    cm_tr = is_combat.expand(3)
    act_tr = torch.tensor([0, 1, 2], dtype=torch.long)
    dp_tr = torch.stack([dp_good, dp_bad, dp_neutral], dim=0)
    dz_tr = torch.cat([h_good - h_cur, h_bad - h_cur, torch.zeros_like(h_cur)], dim=0)
    r_tr = torch.tensor([0.05, -0.05, 0.0], dtype=torch.float32)
    vm_tr = torch.ones(3, dtype=torch.bool)

    # Value targets for distillation on h_cur, h_good, h_bad
    h_val_batch = torch.cat([h_cur, h_good, h_bad], dim=0)
    v_val_tgt = torch.tensor([0.0, 0.6, -0.6], dtype=torch.float32)

    opt = torch.optim.Adam(planner.parameters(), lr=3e-3)
    for _ in range(140):
        opt.zero_grad()
        p_out = planner.imagine_action_values(h_tr, ho_tr, ek_tr, om_tr, cm_tr, None)
        losses = planner.compute_world_model_losses(
            p_out,
            act_tr,
            dp_tr,
            vm_tr,
            r_tr,
            torch.zeros(3),
            torch.zeros(3),
            is_combat=cm_tr,
            target_dz=dz_tr,
        )
        vc_v, _ = planner.eval_imag_value(h_val_batch)
        loss_v = torch.nn.functional.smooth_l1_loss(vc_v, v_val_tgt, beta=0.25)
        (losses["loss_dp"] + losses["loss_dz"] + losses["loss_r"] + loss_v).backward()
        opt.step()

    # Freeze ALL slow weights and record exact SHA256 digest!
    planner.eval()
    for p in planner.parameters():
        p.requires_grad_(False)
    sha_before = _sha256_params(planner)

    # Verify original slow policy strongly prefers Action 0 over Action 1!
    with torch.no_grad():
        p_orig = planner.imagine_action_values(h_cur, h_opts, e_kind, opt_mask, is_combat, None)
        assert int(p_orig.q_imag[0].argmax().item()) == 0, f"Slow model failed to prefer A0: {p_orig.q_imag}"
        assert float(p_orig.q_imag[0, 0] - p_orig.q_imag[0, 1]) > 0.5

    # ── Phase B: Anti-dilution check — normal transitions must NOT write to episodic KV! ──
    phys_base = torch.zeros(1, PHYS_DIM)
    phys_base[0, PHYS_IDX["R_HP_FRAC"]] = 0.8
    phys_base[0, PHYS_IDX["R_HP"]] = 0.64
    phys_base[0, PHYS_IDX["SUM_E_HP"]] = 0.5
    phys_base[0, PHYS_IDX["UNBLOCKED"]] = 0.3

    mem_norm = planner.init_memory(1, "cpu")
    p_step = planner.imagine_action_values(h_cur, h_opts, e_kind, opt_mask, is_combat, mem_norm)
    mem_norm = planner.record_action(mem_norm, phys_base, h_cur, p_step, torch.tensor([0]))
    mem_norm, surp_norm = planner.update_fast_memory(
        mem_norm, phys_base + dp_good.unsqueeze(0), h_good, reset=torch.tensor([False])
    )
    assert float(surp_norm.item()) < planner.surprise_thresh
    assert int(mem_norm.epi_ptr.item()) == 0
    assert int((mem_norm.epi_w > 0).sum().item()) == 0

    # ── Phase C: RULE FLIP! Action 0 -> BAD (-HP / +unblocked), Action 1 -> GOOD (-E_HP / +block) ──
    # 1. Exact 1-shot override (1 observation of A0 + 1 observation of A1, ZERO backprop!)
    mem_1shot = planner.init_memory(1, "cpu")

    # Slow error BEFORE adaptation on flipped rule:
    dp_flipped_gt = torch.stack([dp_bad, dp_good], dim=0)  # [2, 23] for [A0, A1]
    err_before = float((p_orig.pred_dp[0, :2] - dp_flipped_gt).pow(2).mean().sqrt().item())
    assert err_before > 0.08

    # Observe Action 0 -> dp_bad, h_bad
    p_a0 = planner.imagine_action_values(h_cur, h_opts, e_kind, opt_mask, is_combat, mem_1shot)
    mem_1shot = planner.record_action(mem_1shot, phys_base, h_cur, p_a0, torch.tensor([0]))
    mem_1shot, surp_a0 = planner.update_fast_memory(
        mem_1shot, phys_base + dp_bad.unsqueeze(0), h_bad, reset=torch.tensor([False])
    )
    assert float(surp_a0.item()) > planner.surprise_thresh, f"Low surprise on flipped A0: {surp_a0}"

    # Observe Action 1 -> dp_good, h_good
    p_a1 = planner.imagine_action_values(h_cur, h_opts, e_kind, opt_mask, is_combat, mem_1shot)
    mem_1shot = planner.record_action(mem_1shot, phys_base, h_cur, p_a1, torch.tensor([1]))
    mem_1shot, surp_a1 = planner.update_fast_memory(
        mem_1shot, phys_base + dp_good.unsqueeze(0), h_good, reset=torch.tensor([False])
    )
    assert float(surp_a1.item()) > planner.surprise_thresh, f"Low surprise on flipped A1: {surp_a1}"
    assert int((mem_1shot.epi_w > 0).sum().item()) == 2

    # Evaluate 1-shot corrected predictions & imagined action values!
    p_after_1shot = planner.imagine_action_values(
        h_cur, h_opts, e_kind, opt_mask, is_combat, mem_1shot
    )
    dp_eff_1shot, _ = planner.predict_effective_deltas(p_after_1shot, mem_1shot)
    err_after_1shot = float((dp_eff_1shot[0, :2] - dp_flipped_gt).pow(2).mean().sqrt().item())
    reduction_1shot = 1.0 - err_after_1shot / err_before
    assert reduction_1shot > 0.70, (
        f"1-shot pred_dp error reduction too small: {reduction_1shot:.3f} "
        f"(before={err_before:.4f}, after={err_after_1shot:.4f})"
    )
    assert int(p_after_1shot.q_imag[0].argmax().item()) == 1, (
        f"1-shot failed to flip argmax(q_imag) from 0 to 1: {p_after_1shot.q_imag[0]}"
    )

    # Causal ablation check: setting fast_scale=0.0 must revert argmax(q_imag) back to 0!
    p_ablated = planner.imagine_action_values(
        h_cur, h_opts, e_kind, opt_mask, is_combat, mem_1shot, fast_scale=0.0
    )
    assert int(p_ablated.q_imag[0].argmax().item()) == 0

    # 2. Multi-step (5 transitions) rule-flip override with state jitter (exercises BOTH LMS W_p & KV!)
    mem_multi = planner.init_memory(1, "cpu")
    gen = torch.Generator().manual_seed(123)
    for step in range(5):
        act_id = step % 2  # alternates A0 (bad), A1 (good), A0 (bad), A1 (good), A0 (bad)
        jitter = torch.randn((1, D), generator=gen) * 0.15
        h_j = h_cur + jitter
        p_m = planner.imagine_action_values(h_j, h_opts, e_kind, opt_mask, is_combat, mem_multi)
        mem_multi = planner.record_action(mem_multi, phys_base, h_j, p_m, torch.tensor([act_id]))
        next_phys = phys_base + (dp_bad if act_id == 0 else dp_good).unsqueeze(0)
        next_h = h_bad if act_id == 0 else h_good
        mem_multi, s_m = planner.update_fast_memory(
            mem_multi, next_phys, next_h, reset=torch.tensor([False])
        )
        assert float(s_m.item()) > planner.surprise_thresh

    # Evaluate on an unseen jittered state!
    h_test = h_cur + torch.randn((1, D), generator=gen) * 0.15
    p_after_multi = planner.imagine_action_values(
        h_test, h_opts, e_kind, opt_mask, is_combat, mem_multi
    )
    dp_eff_multi, _ = planner.predict_effective_deltas(p_after_multi, mem_multi)
    err_before_test = float((p_after_multi.pred_dp[0, :2] - dp_flipped_gt).pow(2).mean().sqrt().item())
    err_after_multi = float((dp_eff_multi[0, :2] - dp_flipped_gt).pow(2).mean().sqrt().item())
    reduction_multi = 1.0 - err_after_multi / err_before_test
    assert reduction_multi > 0.90, (
        f"Multi-step pred_dp error reduction too small: {reduction_multi:.3f} "
        f"(before={err_before_test:.4f}, after={err_after_multi:.4f})"
    )
    assert int(p_after_multi.q_imag[0].argmax().item()) == 1, (
        f"Multi-step failed to flip argmax(q_imag) from 0 to 1: {p_after_multi.q_imag[0]}"
    )

    # Also verify pure-LMS linear generalization (clear epi_w to 0 and check W_p alone!)
    mem_lms_only = mem_multi.clone()
    mem_lms_only.epi_w.zero_()
    p_lms_only = planner.imagine_action_values(
        h_test, h_opts, e_kind, opt_mask, is_combat, mem_lms_only
    )
    dp_eff_lms, _ = planner.predict_effective_deltas(p_lms_only, mem_lms_only)
    err_lms = float((dp_eff_lms[0, :2] - dp_flipped_gt).pow(2).mean().sqrt().item())
    assert 1.0 - err_lms / err_before_test > 0.70
    assert int(p_lms_only.q_imag[0].argmax().item()) == 1

    # Verify ZERO slow-weight drift via exact SHA256 digest!
    sha_after = _sha256_params(planner)
    assert sha_before == sha_after, "Slow weights mutated during zero-backprop online adaptation!"


# =============================================================================
# 4. 2,000-Step Stability, Episode-Boundary Isolation & Inplace Parity
# =============================================================================


def test_long_horizon_2000_steps_stability_and_reset_isolation() -> None:
    torch.manual_seed(99)
    B, A, D = 4, 6, 96
    planner = EntityWorldModelPlanner(
        dim=D,
        head_hidden=80,
        phys_dim=PHYS_DIM,
        key_dim=32,
        fast_dim=32,
        kv_slots=64,
        imag_steps=2,
    ).eval()

    mem = planner.init_memory(B, "cpu")
    opt_mask = torch.ones(B, A, dtype=torch.bool)
    is_combat = torch.ones(B, dtype=torch.bool)
    cur_phys = torch.zeros(B, PHYS_DIM)
    cur_h = torch.randn(B, D)

    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(2000):
            # Mix normal dynamics, huge outlier spikes every 37 steps, and staggered resets
            reset = torch.zeros(B, dtype=torch.bool)
            if step > 0 and step % 150 == 0:
                reset[step % B] = True

            mem, surp = planner.update_fast_memory(
                mem, cur_phys, cur_h, reset=reset, reset_memory=(step % 300 == 0), inplace=True
            )
            h_opts = torch.randn(B, A, D)
            e_kind = torch.randn(B, A, D)
            plan = planner.imagine_action_values(
                cur_h, h_opts, e_kind, opt_mask, is_combat, mem, surprise=surp
            )
            acts = plan.q_imag.argmax(dim=-1)
            mem = planner.record_action(mem, cur_phys, cur_h, plan, acts, inplace=True)

            # Advance synthetic state with occasional huge outlier shocks
            scale = 12.0 if (step % 37 == 0) else 0.25
            cur_phys = (cur_phys + torch.randn(B, PHYS_DIM) * scale).clamp(-20.0, 20.0)
            cur_h = torch.randn(B, D) * (3.0 if step % 53 == 0 else 1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 30_000.0  # sanity check

    # Verify ZERO NaN/Inf and strictly bounded norms across ALL 14 state tensors
    for fname, val in mem.__dict__.items():
        if val.is_floating_point():
            assert torch.isfinite(val).all(), f"Non-finite in mem.{fname} after 2000 steps"
    assert float(mem.W_p.abs().max().item()) <= planner.w_clip + 1e-6
    assert float(mem.W_z.abs().max().item()) <= planner.w_clip + 1e-6
    assert float(mem.epi_ep.abs().max().item()) <= planner.err_clip + 1e-6
    assert float(mem.epi_ez.abs().max().item()) <= planner.err_clip + 1e-6
    assert float(mem.ema_surprise.max().item()) < 50.0
    for fname, val in zip(A11PlanOut._fields, plan):
        assert torch.isfinite(val).all(), f"Non-finite in plan.{fname} after 2000 steps"


def test_episode_boundary_reset_isolation_and_inplace_parity() -> None:
    torch.manual_seed(7)
    B, A, D = 2, 4, 96
    planner = EntityWorldModelPlanner(dim=D, head_hidden=80, imag_steps=1).eval()

    # Populate non-zero memory on BOTH env 0 and env 1
    mem = planner.init_memory(B, "cpu")
    h0 = torch.randn(B, D)
    ho = torch.randn(B, A, D)
    ek = torch.randn(B, A, D)
    om = torch.ones(B, A, dtype=torch.bool)
    cm = torch.ones(B, dtype=torch.bool)
    phys0 = torch.zeros(B, PHYS_DIM)
    acts = torch.tensor([0, 1], dtype=torch.long)

    with torch.no_grad():
        plan0 = planner.imagine_action_values(h0, ho, ek, om, cm, mem)
        mem = planner.record_action(mem, phys0, h0, plan0, acts)
        # Apply a real high-surprise step on both envs so W_p, W_z, epi_* are all non-zero
        phys1 = phys0 + 0.5
        h1 = torch.randn(B, D)
        mem, s1 = planner.update_fast_memory(mem, phys1, h1, reset=torch.tensor([False, False]))
        assert bool((s1 > planner.surprise_thresh).all())
        assert float(mem.W_p[0].abs().max().item()) > 0.0
        assert float(mem.epi_w[0].max().item()) > 0.0

        # Record next action on both envs before env 0 ends its episode!
        plan1 = planner.imagine_action_values(h1, ho, ek, om, cm, mem)
        mem_pre_reset = planner.record_action(mem, phys1, h1, plan1, acts)

        # Next obs: env 0 resets with a HUGE cross-episode jump (+50.0), env 1 continues normally
        phys_next = phys1.clone()
        phys_next[0] = 50.0
        phys_next[1] = phys1[1] + 0.3
        h_next = torch.randn(B, D)
        rst = torch.tensor([True, False], dtype=torch.bool)

        # Case 1: reset_memory=True -> env 0 completely wiped, env 1 unaffected
        mem_wiped, s_wiped = planner.update_fast_memory(
            mem_pre_reset, phys_next, h_next, reset=rst, reset_memory=True, inplace=False
        )
        assert float(s_wiped[0].item()) == 0.0
        assert float(s_wiped[1].item()) > 0.0
        assert not bool(mem_wiped.has_prev[0].item())
        assert float(mem_wiped.W_p[0].abs().max().item()) == 0.0
        assert float(mem_wiped.W_z[0].abs().max().item()) == 0.0
        assert float(mem_wiped.epi_w[0].abs().max().item()) == 0.0
        assert int(mem_wiped.epi_ptr[0].item()) == 0
        assert float(mem_wiped.ema_surprise[0].item()) == 0.0

        # Case 2: reset_memory=False (Zero-Backprop Cross-Episode TTA!)
        # Env 0 MUST preserve W_p, W_z, epi_*, ema_surprise bit-for-bit AND block the +50 jump!
        mem_tta, s_tta = planner.update_fast_memory(
            mem_pre_reset, phys_next, h_next, reset=rst, reset_memory=False, inplace=False
        )
        assert float(s_tta[0].item()) == 0.0
        assert not bool(mem_tta.has_prev[0].item())
        assert torch.equal(mem_tta.W_p[0], mem_pre_reset.W_p[0])
        assert torch.equal(mem_tta.W_z[0], mem_pre_reset.W_z[0])
        assert torch.equal(mem_tta.epi_k[0], mem_pre_reset.epi_k[0])
        assert torch.equal(mem_tta.epi_ep[0], mem_pre_reset.epi_ep[0])
        assert torch.equal(mem_tta.epi_ez[0], mem_pre_reset.epi_ez[0])
        assert torch.equal(mem_tta.epi_w[0], mem_pre_reset.epi_w[0])
        assert torch.equal(mem_tta.epi_ptr[0], mem_pre_reset.epi_ptr[0])
        assert torch.equal(mem_tta.ema_surprise[0], mem_pre_reset.ema_surprise[0])
        # Env 1 in both modes must be bit-identical
        assert torch.equal(mem_tta.W_p[1], mem_wiped.W_p[1])
        assert torch.equal(mem_tta.epi_ep[1], mem_wiped.epi_ep[1])

        # Case 3: inplace=True vs inplace=False bit-exact parity (0.00e+00)
        mem_ip = mem_pre_reset.clone()
        mem_ip, s_ip = planner.update_fast_memory(
            mem_ip, phys_next, h_next, reset=rst, reset_memory=False, inplace=True
        )
        assert torch.equal(s_ip, s_tta)
        for fname in mem_tta.__dict__:
            assert torch.equal(getattr(mem_ip, fname), getattr(mem_tta, fname)), (
                f"Inplace mismatch on {fname}"
            )

        mem_rec_oo = planner.record_action(mem_tta, phys_next, h_next, plan1, acts, inplace=False)
        mem_rec_ip = planner.record_action(mem_ip, phys_next, h_next, plan1, acts, inplace=True)
        for fname in mem_rec_oo.__dict__:
            assert torch.equal(getattr(mem_rec_ip, fname), getattr(mem_rec_oo, fname)), (
                f"Inplace record_action mismatch on {fname}"
            )


# =============================================================================
# 5. Real `sts2_rs` + `SpireE2EModel` Trunk End-to-End Integration Smoke Test
# =============================================================================


def test_real_sts2_spire_trunk_to_a11_planner_end_to_end() -> None:
    torch.manual_seed(17)
    B, L = 2, 6
    vec = SpireVecEnv(B, character="Ironclad", ascension=0, seed_base=61000, n_workers=0)
    try:
        model = build_spire_model(
            "lv6",
            seed=17,
            dim=96,
            n_heads=3,
            n_layers=4,
            ffn=192,
            num_hidden=128,
            head_hidden=80,
            epi_bank_size=16,
        ).eval()
        planner = EntityWorldModelPlanner(dim=96, head_hidden=80, imag_steps=2)
        mem = planner.init_memory(B, "cpu")

        toks, _ = vec.reset()
        reset = torch.ones(B, dtype=torch.bool)
        phys_seq, rew_seq, done_seq, act_seq, cm_seq = [], [], [], [], []
        h_seq, ho_seq, ek_seq, om_seq, vc_seq, vr_seq = [], [], [], [], [], []

        with torch.no_grad():
            for _ in range(L):
                rb = toks_to_row_batch(toks)
                tb = e2e_net.to_batch(rb, "cpu")
                pb = compact_packed_to_gpu(row_batch_to_compact_packed(rb), "cpu", pin=False)

                phys_p = extract_phys_packed(pb)
                phys_d = extract_phys_dense(tb)
                assert float((phys_p - phys_d).abs().max().item()) < 1e-6

                step_out, _ = model.forward_step(tb, compute_value=True)
                e_kind = model.kind(tb.cls_kind)

                mem, surp = planner.update_fast_memory(
                    mem, phys_p, step_out.h_state_raw, reset=reset, reset_memory=True
                )
                plan_out = planner.imagine_action_values(
                    step_out.h_state_raw,
                    step_out.h_opts_raw,
                    e_kind,
                    tb.opt_mask,
                    tb.is_combat,
                    mem,
                    surprise=surp,
                )
                combined_logits = step_out.logits + plan_out.plan_bonus
                acts = combined_logits.argmax(dim=-1)
                mem = planner.record_action(mem, phys_p, step_out.h_state_raw, plan_out, acts)

                phys_seq.append(phys_p)
                h_seq.append(step_out.h_state_raw)
                ho_seq.append(step_out.h_opts_raw)
                ek_seq.append(e_kind)
                om_seq.append(tb.opt_mask)
                cm_seq.append(tb.is_combat)
                vc_seq.append(step_out.v_combat)
                vr_seq.append(step_out.v_run)
                act_seq.append(acts)

                toks, rews, dones, _, _, _ = vec.step(acts.numpy())
                rew_seq.append(torch.from_numpy(rews).float())
                done_seq.append(torch.from_numpy(dones).bool())
                reset = torch.from_numpy(dones).bool()

            # Bootstrap next_phys & next_h at t = L
            rb_next = toks_to_row_batch(toks)
            tb_next = e2e_net.to_batch(rb_next, "cpu")
            next_phys = extract_phys_dense(tb_next)
            next_out, _ = model.forward_step(tb_next, compute_value=False)

        # Stack to [B, L, ...] (pad option width to max A across steps)
        max_a = max(t.shape[1] for t in ho_seq)

        def _pad_a(seq: list[torch.Tensor], fill: float | bool = 0.0) -> torch.Tensor:
            out = []
            for x in seq:
                if x.shape[1] < max_a:
                    pad_shape = (x.shape[0], max_a - x.shape[1], *x.shape[2:])
                    pad_t = torch.full(pad_shape, fill, dtype=x.dtype, device=x.device)
                    x = torch.cat([x, pad_t], dim=1)
                out.append(x)
            return torch.stack(out, dim=1)

        phys_t = torch.stack(phys_seq, dim=1)             # [B, L, 23]
        dones_t = torch.stack(done_seq, dim=1)            # [B, L]
        delta_phys, valid_mask = compute_phys_deltas(phys_t, next_phys, dones_t)

        h_t = torch.stack(h_seq, dim=1)                   # [B, L, D]
        h_next_t = torch.cat([h_t[:, 1:], next_out.h_state_raw.unsqueeze(1)], dim=1)
        ho_t = _pad_a(ho_seq, 0.0)
        ek_t = _pad_a(ek_seq, 0.0)
        om_t = _pad_a(om_seq, False)
        cm_t = torch.stack(cm_seq, dim=1)
        act_t = torch.stack(act_seq, dim=1)
        rew_t = torch.stack(rew_seq, dim=1)
        vc_t = torch.stack(vc_seq, dim=1)
        vr_t = torch.stack(vr_seq, dim=1)

        # Differentiable chunked world-model training step on real sts2_rs trajectory!
        planner.train()
        chunk_plan = planner.imagine_action_values(h_t, ho_t, ek_t, om_t, cm_t, None)
        losses = planner.compute_world_model_losses(
            chunk_plan,
            act_t,
            delta_phys,
            valid_mask,
            rew_t,
            vc_t,
            vr_t,
            is_combat=cm_t,
            h_cur_ema=h_t,
            h_next_ema=h_next_t,
        )
        losses["loss_total"].backward()
        assert torch.isfinite(losses["loss_total"])
        for name, p in planner.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite real-sts2 grad on {name}"
    finally:
        vec.close()
