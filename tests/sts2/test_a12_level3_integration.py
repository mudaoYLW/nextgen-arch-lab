"""End-to-End Integration & Zero-KL Verification Suite for A12 Level-3 Paradigms (`a12_lwm` & `a12_tcr`).

Verifies:
  1. Exact `1m` parameter parity for `a12_lwm` (~1.080M) and `a12_tcr` (~1.071M) vs `lv6` (1.069M, ±1.5%),
     clean `param_breakdown()` sums, exports from `ruleshift.sts2`, and non-persistent `plan_override` hygiene.
  2. Exact Dense vs Packed parity (`< 1e-4` in FP32) on REAL `sts2_rs` batches for:
       - `a12_lwm` across `R in {0, 1, 2, 4}` (`forward_step` & `forward_chunk`)
       - `a12_tcr` across `R in {1, 2, 3, 4}` with `return_all_steps=False` & `True` (`forward_step` & `forward_chunk`)
     plus strict `no-SL` `PRIV` zero-leakage invariance (`0.0`).
  3. `CompiledPackedRolloutStep` and `_PackedLwmStep1Module` parity (`< 1e-4` in FP32) against eager
     `forward_step_packed` for both `a12_lwm` (`R in {0, 1, 2, 4}`) and `a12_tcr` (`R in {1, 2, 3, 4}`).
  4. CRITICAL: Exact zero-KL on-policy check at `lr = 0.0` (`approx_kl < 1e-5`) inside
     `train_fast_spire_arm` (Rust `a10_rs_vec` backend) for BOTH `a12_lwm` and `a12_tcr`.
  5. 2-iteration real `sts2_rs` training (Rust `a10_rs_vec` backend) for both `a12_lwm` and `a12_tcr`,
     verifying finite non-zero gradients / parameter updates, clean loss telemetry, checkpoint save/load,
     `evaluate_depth_scaling` (`R = 0,1,2,4` for `a12_lwm` with `vs_r0` & `vs_r1`; `R = 1,2,3,4` for `a12_tcr`
     with `vs_r1`) with `weight_sha256_unchanged == True`, and `run_litmus_suite(..., level3_only=True)`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("STS2_GAME_VERSION", "v0.111.0")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_ROOT = Path(__file__).resolve().parents[1]
_MENTOR_PY = _ROOT.parent / "spire-mentor" / "sts2-pycli" / "python"
_LV7_DIR = _ROOT / "src"
for _p in (str(_MENTOR_PY), str(_LV7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest
import torch

from ppo.e2e import net as e2e_net

import ruleshift.sts2 as sts2_pkg
from ruleshift.sts2.env_pool import _open_rs_env, toks_to_row_batch
from ruleshift.sts2.fast_trainer import FastTrainConfig, PRESET_1M, train_fast_spire_arm
from ruleshift.sts2.model import FEEDBACK_DIM, build_spire_model
from ruleshift.sts2.nextgen_eval import evaluate_depth_scaling, model_weights_sha256
from ruleshift.sts2.packed_model import (
    CompiledPackedRolloutStep,
    _PackedLwmStep1Module,
    forward_chunk_packed,
    forward_step_packed,
)
from ruleshift.sts2.packed_types import compact_packed_to_gpu, row_batch_to_compact_packed
from ruleshift.sts2.run_nextgen_litmus import _load_ckpt_model, run_litmus_suite


def _sample_real_batches(seeds: list[int]) -> tuple[e2e_net.TokenBatch, object]:
    toks = []
    for idx, s in enumerate(seeds):
        env, d = _open_rs_env(s, "Ironclad", 0)
        # Advance varying steps so batches include both combat and OOC decisions
        cur = d
        for _ in range((idx % 3) + 1):
            nxt = env.step(0)
            if hasattr(nxt, "tok"):
                cur = nxt
            else:
                break
        toks.append(cur.tok)
    rb = toks_to_row_batch(toks)
    tb = e2e_net.to_batch(rb, device=torch.device("cpu"))
    pb = compact_packed_to_gpu(row_batch_to_compact_packed(rb), torch.device("cpu"), pin=False)
    return tb, pb


# =============================================================================
# 1. Exact 1M Parameter Parity, Breakdown, Exports & Control Hygiene
# =============================================================================


def test_1m_parameter_parity_and_exports() -> None:
    for sym in (
        "LatentBeamWorldModel",
        "A12LwmPlanOut",
        "ThinkCritiqueRefineTrunk",
        "TCRConfig",
        "TCRCritiqueOut",
        "TCRStepSnapshot",
    ):
        assert hasattr(sts2_pkg, sym), f"Missing export {sym} from ruleshift.sts2"

    m_lv6 = build_spire_model("lv6", **PRESET_1M)
    m_lwm = build_spire_model("a12_lwm", **PRESET_1M)
    m_tcr = build_spire_model("a12_tcr", **PRESET_1M)

    p_lv6 = m_lv6.num_parameters()
    p_lwm = m_lwm.num_parameters()
    p_tcr = m_tcr.num_parameters()

    assert abs(p_lwm - p_lv6) / p_lv6 < 0.015, f"a12_lwm params={p_lwm:,} vs lv6={p_lv6:,}"
    assert abs(p_tcr - p_lv6) / p_lv6 < 0.015, f"a12_tcr params={p_tcr:,} vs lv6={p_lv6:,}"

    for name, m in (("a12_lwm", m_lwm), ("a12_tcr", m_tcr)):
        bd = m.param_breakdown()
        assert bd["total"] == m.num_parameters()
        sub_sum = sum(v for k, v in bd.items() if k != "total")
        assert sub_sum == bd["total"], f"{name} param_breakdown mismatch: {bd}"
        sd = m.state_dict()
        assert not any("plan_override" in k for k in sd), f"{name} leaked plan_override into state_dict"

        sha0 = model_weights_sha256(m)
        m.set_plan_scale(0.0)
        m.set_plan_override(0.75)
        m.set_plan_override(None)
        m.set_plan_scale(1.0)
        m.set_eval_steps(4)
        assert model_weights_sha256(m) == sha0

    assert "lwm_planner" in m_lwm.param_breakdown()
    assert m_lwm.cfg.use_lwm_search is True and m_lwm.cfg.use_tcr is False
    assert m_tcr.cfg.use_tcr is True and m_tcr.cfg.use_lwm_search is False
    assert len(m_tcr.blocks) == 0


# =============================================================================
# 2. Exact Dense vs Packed Parity & Strict PRIV Zero-Leakage on Real `sts2_rs`
# =============================================================================


@pytest.mark.parametrize("R", (0, 1, 2, 4))
def test_a12_lwm_dense_vs_packed_parity_real_sts2(R: int) -> None:
    torch.manual_seed(2026 + R)
    m = build_spire_model("a12_lwm", **PRESET_1M).eval()
    B = 4
    tb, pb = _sample_real_batches([9800 + i for i in range(B)])
    valid = tb.opt_mask

    with torch.no_grad():
        out_d, st_d = m.forward_step(tb, n_steps=R)
        out_p, st_p = forward_step_packed(
            m, pb, use_triton_step=False, attn_mode="pad", n_steps=R
        )
        assert st_d is None and st_p is None
        assert out_d.plan_out is not None and out_p.plan_out is not None
        assert out_d.logits_base is not None and out_p.logits_base is not None

        assert float((out_d.logits[valid] - out_p.logits[valid]).abs().max().item()) < 1e-4
        assert float((out_d.logits_base[valid] - out_p.logits_base[valid]).abs().max().item()) < 1e-4
        assert float((out_d.value - out_p.value).abs().max().item()) < 1e-4
        assert float((out_d.plan_out.plan_bonus[valid] - out_p.plan_out.plan_bonus[valid]).abs().max().item()) < 1e-4
        assert float((out_d.plan_out.q_imag[valid] - out_p.plan_out.q_imag[valid]).abs().max().item()) < 1e-4
        if R == 0:
            assert float(out_d.plan_out.plan_bonus.abs().max().item()) == 0.0
            assert float(out_p.plan_out.plan_bonus.abs().max().item()) == 0.0
            assert float((out_d.logits[valid] - out_d.logits_base[valid]).abs().max().item()) == 0.0

        # Chunk parity (B=2, L=2, time_major=True)
        B_c, L_c = 2, 2
        acts_c = torch.zeros((B_c, L_c), dtype=torch.long)
        fb_c = torch.zeros((B_c, L_c, FEEDBACK_DIM), dtype=torch.float32)
        rst_c = torch.zeros((B_c, L_c), dtype=torch.bool)
        out_cd, _ = m.forward_chunk(tb, B_c, L_c, acts_c, fb_c, rst_c, None, time_major=True, n_steps=R)
        out_cp, _ = forward_chunk_packed(
            m, pb, B_c, L_c, acts_c, fb_c, rst_c, None, time_major=True, attn_mode="pad", n_steps=R
        )
        assert float((out_cd.logits[valid] - out_cp.logits[valid]).abs().max().item()) < 1e-4
        assert float((out_cd.value - out_cp.value).abs().max().item()) < 1e-4


@pytest.mark.parametrize("R", (1, 2, 3, 4))
@pytest.mark.parametrize("return_all_steps", (False, True))
def test_a12_tcr_dense_vs_packed_parity_real_sts2(R: int, return_all_steps: bool) -> None:
    torch.manual_seed(3030 + R * 7 + int(return_all_steps))
    m = build_spire_model("a12_tcr", **PRESET_1M).eval()
    B = 4
    tb, pb = _sample_real_batches([9850 + i for i in range(B)])
    valid = tb.opt_mask

    with torch.no_grad():
        out_d, _ = m.forward_step(tb, n_steps=R, return_all_steps=return_all_steps)
        out_p, _ = forward_step_packed(
            m,
            pb,
            use_triton_step=False,
            attn_mode="pad",
            n_steps=R,
            return_all_steps=return_all_steps,
        )
        assert out_d.plan_out is not None and out_p.plan_out is not None
        assert out_d.logits_base is not None and out_p.logits_base is not None
        assert float((out_d.logits[valid] - out_p.logits[valid]).abs().max().item()) < 1e-4
        assert float((out_d.logits_base[valid] - out_p.logits_base[valid]).abs().max().item()) < 1e-4
        assert float((out_d.value - out_p.value).abs().max().item()) < 1e-4
        assert float((out_d.plan_out.plan_bonus[valid] - out_p.plan_out.plan_bonus[valid]).abs().max().item()) < 1e-4

        if return_all_steps:
            assert out_d.tcr_snapshots is not None and out_p.tcr_snapshots is not None
            assert len(out_d.tcr_snapshots) == R and len(out_p.tcr_snapshots) == R
            for sd_r, sp_r in zip(out_d.tcr_snapshots, out_p.tcr_snapshots, strict=True):
                assert float((sd_r.h_state - sp_r.h_state).abs().max().item()) < 1e-4
                assert float((sd_r.h_opts[valid] - sp_r.h_opts[valid]).abs().max().item()) < 1e-4
                assert float((sd_r.critique.pred_dp[valid] - sp_r.critique.pred_dp[valid]).abs().max().item()) < 1e-4
                assert float((sd_r.step_delta_norm - sp_r.step_delta_norm).abs().item()) < 1e-4
        else:
            assert out_d.tcr_snapshots is None and out_p.tcr_snapshots is None

        # Chunk parity (B=2, L=2, time_major=True)
        B_c, L_c = 2, 2
        acts_c = torch.zeros((B_c, L_c), dtype=torch.long)
        fb_c = torch.zeros((B_c, L_c, FEEDBACK_DIM), dtype=torch.float32)
        rst_c = torch.zeros((B_c, L_c), dtype=torch.bool)
        out_cd, _ = m.forward_chunk(
            tb,
            B_c,
            L_c,
            acts_c,
            fb_c,
            rst_c,
            None,
            time_major=True,
            n_steps=R,
            bptt_steps=R,
            return_all_steps=return_all_steps,
        )
        out_cp, _ = forward_chunk_packed(
            m,
            pb,
            B_c,
            L_c,
            acts_c,
            fb_c,
            rst_c,
            None,
            time_major=True,
            attn_mode="pad",
            n_steps=R,
            bptt_steps=R,
            return_all_steps=return_all_steps,
        )
        assert float((out_cd.logits[valid] - out_cp.logits[valid]).abs().max().item()) < 1e-4
        assert float((out_cd.value - out_cp.value).abs().max().item()) < 1e-4
        if return_all_steps:
            assert out_cd.tcr_snapshots is not None and out_cp.tcr_snapshots is not None
            assert len(out_cd.tcr_snapshots) == R and len(out_cp.tcr_snapshots) == R


@pytest.mark.parametrize("arch", ("a12_lwm", "a12_tcr"))
def test_level3_strict_priv_zero_leakage(arch: str) -> None:
    torch.manual_seed(77)
    m = build_spire_model(arch, **PRESET_1M).eval()
    _, pb = _sample_real_batches([9900 + i for i in range(4)])
    pb_scr = type(pb)(
        **{
            f.name: (
                getattr(pb, f.name).clone()
                if isinstance(getattr(pb, f.name), torch.Tensor)
                else getattr(pb, f.name)
            )
            for f in pb.__dataclass_fields__.values()
        }
    )
    if pb_scr.pcat.numel() > 0:
        pb_scr.pcat.zero_()
    if pb_scr.pcont.numel() > 0:
        pb_scr.pcont.fill_(77.0)
    if pb_scr.ppool_w.numel() > 0:
        pb_scr.ppool_w.zero_()

    r_eval = 4 if arch == "a12_lwm" else 3
    with torch.no_grad():
        o1, _ = forward_step_packed(m, pb, use_triton_step=False, attn_mode="pad", n_steps=r_eval)
        o2, _ = forward_step_packed(m, pb_scr, use_triton_step=False, attn_mode="pad", n_steps=r_eval)

    valid = pb.opt_mask
    assert float((o1.logits[valid] - o2.logits[valid]).abs().max().item()) == 0.0
    assert o1.plan_out is not None and o2.plan_out is not None
    assert float((o1.plan_out.plan_bonus[valid] - o2.plan_out.plan_bonus[valid]).abs().max().item()) == 0.0
    assert float((o1.plan_out.v_imag_cur_c - o2.plan_out.v_imag_cur_c).abs().max().item()) == 0.0
    assert float((o1.plan_out.v_imag_cur_r - o2.plan_out.v_imag_cur_r).abs().max().item()) == 0.0


# =============================================================================
# 3. `CompiledPackedRolloutStep` & `_PackedLwmStep1Module` Parity
# =============================================================================


@pytest.mark.parametrize(
    "arch,depths",
    [
        ("a12_lwm", (0, 1, 2, 4)),
        ("a12_tcr", (1, 2, 3, 4)),
    ],
)
def test_compiled_packed_rollout_step_level3_parity(arch: str, depths: tuple[int, ...]) -> None:
    torch.manual_seed(404)
    m = build_spire_model(arch, **PRESET_1M).eval()
    B = 4
    _, pb = _sample_real_batches([9950 + i for i in range(B)])
    fb = torch.zeros(B, FEEDBACK_DIM)
    rst = torch.zeros(B, dtype=torch.bool)
    valid = pb.opt_mask

    runner = CompiledPackedRolloutStep(
        m, compute_value=True, use_triton_step=False, attn_mode="pad", use_compile=False
    )
    with torch.no_grad():
        for r in depths:
            out_ref, _ = forward_step_packed(
                m,
                pb,
                fb,
                rst,
                None,
                compute_value=True,
                compute_aux=False,
                use_triton_step=False,
                attn_mode="pad",
                n_steps=r,
            )
            out_run, _ = runner.forward_only(pb, fb, rst, None, inplace=False, n_steps=r)
            diff_lg = float((out_ref.logits[valid] - out_run.logits[valid]).abs().max().item())
            diff_v = float((out_ref.value - out_run.value).abs().max().item())
            assert diff_lg < 1e-4, f"{arch} R={r} CompiledPackedRolloutStep logits diff={diff_lg}"
            assert diff_v < 1e-4, f"{arch} R={r} CompiledPackedRolloutStep value diff={diff_v}"

            act_t, logp_t, val_t, _ = runner.step_and_sample(pb, fb, rst, None, n_steps=r)
            assert act_t.shape == (B,) and logp_t.shape == (B,)
            assert val_t is not None and val_t.shape == (B,)
            assert torch.isfinite(logp_t).all() and torch.isfinite(val_t).all()

        if arch == "a12_lwm":
            assert m.lwm_planner is not None
            mod_s1 = _PackedLwmStep1Module(m.lwm_planner)
            out_s1, _ = forward_step_packed(
                m, pb, fb, rst, None, compute_value=False, compute_aux=False, attn_mode="pad", n_steps=1
            )
            ek_p = m.kind(pb.cls_kind)
            ek_d = torch.zeros((B * pb.n_opt, m.cfg.dim), dtype=ek_p.dtype)
            ek_d[pb.cls_dst] = ek_p
            ek_d = ek_d.view(B, pb.n_opt, m.cfg.dim)
            tup = mod_s1(
                out_s1.h_state_raw,
                out_s1.h_opts_raw,
                ek_d,
                pb.opt_mask,
                pb.is_combat,
                out_s1.logits_base.detach(),
            )
            assert out_s1.plan_out is not None
            for t_mod, t_ref in zip(tup, out_s1.plan_out, strict=True):
                assert float((t_mod - t_ref).abs().max().item()) < 1e-5


# =============================================================================
# 4. CRITICAL: Exact Zero-KL On-Policy Check (`lr = 0.0`) via Rust Backend
# =============================================================================


@pytest.mark.parametrize("arch", ("a12_lwm", "a12_tcr"))
def test_level3_exact_on_policy_zero_kl(arch: str) -> None:
    """With lr=0, rollout and PPO minibatches must use identical depth -> approx_kl < 1e-5."""
    cfg = FastTrainConfig(
        arch=arch,
        env_backend="rust",
        total_decisions=256,
        n_envs=8,
        n_threads=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=2,
        lr_trunk=0.0,
        lr_value=0.0,
        kl_adaptive=False,
        value_only_iters=0,
        **PRESET_1M,
        eval_n_seeds=0,
        eval_every_decisions=10_000,
        use_bf16=False,
        use_compile=False,
        use_cuda_graph=False,
        use_full_compile=False,
        use_triton_step=False,
        deferred_value=True,
        tcr_train_steps=3,
        lwm_unroll_k=4,
        lwm_loss_coef=0.5,
        tcr_loss_coef=0.5,
        seed=88,
    )
    _, _, summary = train_fast_spire_arm(cfg, device="cpu")
    assert summary["env_backend"] == "rust"
    assert len(summary["history"]) >= 2
    for row in summary["history"]:
        assert abs(float(row["kl"])) < 1e-5, f"{arch} on-policy KL leak: {row}"


# =============================================================================
# 5. 2-Iter Rust Training, Gradients, Checkpoints & Depth Scaling Evaluation
# =============================================================================


@pytest.mark.parametrize("arch", ("a12_lwm", "a12_tcr"))
def test_level3_rust_training_checkpoint_and_depth_scaling(tmp_path: Path, arch: str) -> None:
    ckpt_best = tmp_path / f"{arch}_best.pt"
    ckpt_latest = tmp_path / f"{arch}_latest.pt"
    prog_json = tmp_path / f"{arch}_progress.json"

    init_model = build_spire_model(arch, seed=42, **PRESET_1M)
    init_sha = model_weights_sha256(init_model)
    init_sub_params = {
        k: v.detach().clone()
        for k, v in init_model.named_parameters()
        if ("lwm_planner." in k or "tcr_trunk." in k)
    }
    del init_model

    cfg = FastTrainConfig(
        arch=arch,
        env_backend="rust",
        total_decisions=256,  # 2 iterations of 8 envs x 16 steps
        n_envs=8,
        n_threads=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        value_only_iters=0,
        **PRESET_1M,
        eval_n_seeds=2,
        eval_every_decisions=256,
        use_bf16=False,
        use_compile=False,
        use_cuda_graph=False,
        use_full_compile=False,
        use_triton_step=False,
        deferred_value=True,
        tcr_train_steps=3,
        lwm_unroll_k=4,
        lwm_loss_coef=0.5,
        tcr_loss_coef=0.5,
        track_ema_0999=True,
        seed=42,
        save_best_path=str(ckpt_best),
        save_latest_path=str(ckpt_latest),
        progress_json_path=str(prog_json),
    )

    model, ema_model, summary = train_fast_spire_arm(cfg, device="cpu")
    assert summary["env_backend"] == "rust"
    assert summary["total_decisions"] == 256
    assert ckpt_best.exists() and ckpt_latest.exists() and prog_json.exists()

    # Verify finite non-zero gradients moved slow & Level-3 module parameters
    assert model_weights_sha256(model) != init_sha
    moved = 0
    for k, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter {k} after training {arch}"
        if k in init_sub_params:
            if float((p.detach().cpu() - init_sub_params[k]).abs().max().item()) > 0.0:
                moved += 1
    assert moved >= int(0.8 * len(init_sub_params)), (
        f"Too few {arch} module params updated ({moved}/{len(init_sub_params)})"
    )

    # Verify rich loss telemetry in history
    assert len(summary["history"]) >= 1
    last_row = summary["history"][-1]
    if arch == "a12_lwm":
        for key in (
            "lwm_loss",
            "lwm_dp_r2_k1",
            "lwm_dp_r2_k4",
            "lwm_dz_cos_k4",
            "lwm_end_acc",
            "lwm_q_cal_mae",
            "plan_scale",
        ):
            assert key in last_row and np.isfinite(last_row[key]), f"Missing/bad {key} in {last_row}"
    else:
        for key in (
            "tcr_loss",
            "tcr_dp_r2_r1",
            "tcr_dp_r2_final",
            "tcr_v_refine_gain",
            "tcr_delta_ratio",
            "tcr_dz_cos_final",
            "plan_scale",
        ):
            assert key in last_row and np.isfinite(last_row[key]), f"Missing/bad {key} in {last_row}"

    # Verify strict checkpoint reload (both ema and ema_0999)
    ck = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
    assert "ema_state_dict" in ck and "ema_0999_state_dict" in ck
    reloaded, _ = _load_ckpt_model(arch, ckpt_best, weight_key="ema_state_dict", device=torch.device("cpu"))
    assert model_weights_sha256(reloaded) == model_weights_sha256(ema_model)

    # Verify evaluate_depth_scaling with strict SHA-256 frozen-weight check
    depths = (0, 1, 2, 4) if arch == "a12_lwm" else (1, 2, 3, 4)
    ds = evaluate_depth_scaling(
        reloaded,
        seeds=[9601, 9602],
        depths=depths,
        device="cpu",
        batch_size=2,
        use_bf16=False,
        use_triton_step=False,
        attn_mode="pad",
    )
    assert ds["weight_sha256_unchanged"] is True
    assert ds["slow_weights_invariant"] is True
    assert ds["weights_sha256_before"] == ds["weights_sha256_after"]
    assert set(ds["by_depth"].keys()) == set(depths)
    if arch == "a12_lwm":
        assert ds["base_depth"] == 0
        assert set(ds["vs_r0"].keys()) == {1, 2, 4}
        assert set(ds["vs_r1"].keys()) == {0, 2, 4}
    else:
        assert ds["base_depth"] == 1
        assert set(ds["vs_r1"].keys()) == {2, 3, 4}

    # Verify run_litmus_suite(..., level3_only=True) end-to-end
    litmus_out = tmp_path / f"{arch}_litmus.json"
    rep = run_litmus_suite(
        [(arch, arch, str(ckpt_best))],
        device=torch.device("cpu"),
        a0_n_seeds=2,
        tta_n_seeds=2,
        tta_rounds=1,
        seed_start=9601,
        batch_size=2,
        depths=(1, 2, 4),
        use_bf16=False,
        level3_only=True,
        out_path=litmus_out,
    )
    assert litmus_out.exists()
    assert arch in rep["litmus1_a0_paired"]
    assert arch in rep["litmus1_a0_ema0999"]
    assert arch in rep["litmus2_depth_scaling"]
    assert rep["litmus2_depth_scaling"][arch]["weight_sha256_unchanged"] is True
    assert arch in rep["litmus4_causal_ablations"]
    assert rep["litmus4_causal_ablations"][arch]["weight_sha256_unchanged"] is True
    assert rep["litmus3a_a10_tta"] == {}
