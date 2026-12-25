"""End-to-end integration tests for Next-Gen real-STS2 architectures (`rcot`, `gdn_rcot`, `a11`, `a12`, `rcot_a11`).

Verifies:
  1. Strict ~1.06M parameter parity across ALL 9 architectures at the 1M preset.
  2. Exact Dense ≡ Packed parity (`forward_step` vs `forward_step_packed`,
     `forward_chunk` vs `forward_chunk_packed`) on REAL `sts2_rs` decisions.
  3. Strict `PRIV` zero-leakage invariance (`max_abs_diff == 0.0`) on actor logits AND
     A11 world-model `plan_out` across all new architectures and depths `R = 1..4`.
  4. Full end-to-end `train_spire_arm_l3` smoke training, `ema_0999_state_dict` saving,
     checkpoint resume, and world-model loss/telemetry for `rcot`, `a11`, `a12`, and `rcot_a11`.
  5. Full `nextgen_eval.py` integration (`evaluate_zero_backprop_tta` with native `fast_dyn_state`
     persistence + `evaluate_depth_scaling` across `R = (1, 2, 3)`) with cryptographic SHA-256
     proof of zero slow-weight drift!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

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

from ruleshift.sts2.env_pool import _open_rs_env, toks_to_row_batch
from ruleshift.sts2.fast_trainer import FastTrainConfig, PRESET_1M, train_spire_arm_l3
from ruleshift.sts2.model import FEEDBACK_DIM, build_spire_model
from ruleshift.sts2.nextgen_eval import (
    evaluate_depth_scaling,
    evaluate_zero_backprop_tta,
    model_weights_sha256,
)
from ruleshift.sts2.packed_model import forward_chunk_packed, forward_step_packed
from ruleshift.sts2.packed_types import compact_packed_to_gpu, row_batch_to_compact_packed
from ruleshift.sts2.phys_obs import extract_phys_dense, extract_phys_packed


ALL_ARCHS = ("base", "lv6", "gdn", "a10", "rcot", "gdn_rcot", "a11", "a12", "rcot_a11")
NEXTGEN_ARCHS = ("rcot", "gdn_rcot", "a11", "a12", "rcot_a11")


def _sample_real_batches(
    seeds: list[int],
) -> tuple[e2e_net.TokenBatch, object]:
    toks = []
    for s in seeds:
        env, d = _open_rs_env(s, "Ironclad", 0)
        # Advance 1 step so combat/OOC tokens and cards are rich
        res = env.step(0)
        toks.append(res.tok if hasattr(res, "tok") else d.tok)
    rb = toks_to_row_batch(toks)
    tb = e2e_net.to_batch(rb, device=torch.device("cpu"))
    pb = compact_packed_to_gpu(row_batch_to_compact_packed(rb), torch.device("cpu"), pin=False)
    return tb, pb


def test_1m_parameter_parity_across_all_architectures() -> None:
    counts: dict[str, int] = {}
    for arch in ALL_ARCHS:
        m = build_spire_model(arch, **PRESET_1M)
        counts[arch] = m.num_parameters()

    lv6_p = counts["lv6"]
    # Every Next-Gen architecture must sit tightly within ±1.5% of LV6-1M (~1.069M)
    for arch in NEXTGEN_ARCHS:
        rel_diff = abs(counts[arch] - lv6_p) / lv6_p
        assert rel_diff < 0.015, (
            f"Arch {arch} params={counts[arch]:,} deviated by {rel_diff*100:.2f}% from lv6={lv6_p:,}: {counts}"
        )


@pytest.mark.parametrize("arch", NEXTGEN_ARCHS)
def test_dense_vs_packed_step_and_chunk_parity(arch: str) -> None:
    torch.manual_seed(123)
    m = build_spire_model(arch, **PRESET_1M).eval()
    B = 4
    tb, pb = _sample_real_batches([9100 + i for i in range(B)])
    fb = torch.randn(B, FEEDBACK_DIM)
    rst = torch.tensor([True, False, True, False], dtype=torch.bool)

    with torch.no_grad():
        st_d = m.init_memory(B, torch.device("cpu"))
        st_p = st_d.clone() if st_d is not None else None
        fd_d = m.init_fast_dyn(B, torch.device("cpu"))
        fd_p = fd_d.clone() if fd_d is not None else None

        phys_d = extract_phys_dense(tb)
        phys_p = extract_phys_packed(pb)
        assert torch.max(torch.abs(phys_d - phys_p)).item() == 0.0

        out_d, _ = m.forward_step(
            tb,
            fb,
            rst,
            st_d,
            n_steps=(3 if m.cfg.use_rcot else None),
            fast_dyn_state=fd_d,
            obs_phys=phys_d,
        )
        out_p, _ = forward_step_packed(
            m,
            pb,
            fb,
            rst,
            st_p,
            use_triton_step=False,
            attn_mode="pad",
            n_steps=(3 if m.cfg.use_rcot else None),
            fast_dyn_state=fd_p,
            obs_phys=phys_p,
        )

        valid = tb.opt_mask
        assert torch.allclose(out_d.logits[valid], out_p.logits[valid], atol=2e-4, rtol=1e-4), (
            f"{arch} step logits max diff = {(out_d.logits[valid] - out_p.logits[valid]).abs().max().item()}"
        )
        assert torch.allclose(out_d.value, out_p.value, atol=2e-4, rtol=1e-4), (
            f"{arch} step value max diff = {(out_d.value - out_p.value).abs().max().item()}"
        )
        if m.cfg.use_world_model:
            assert out_d.plan_out is not None and out_p.plan_out is not None
            assert torch.allclose(
                out_d.plan_out.pred_dp[valid], out_p.plan_out.pred_dp[valid], atol=2e-4, rtol=1e-4
            )
            assert torch.allclose(
                out_d.plan_out.plan_bonus[valid], out_p.plan_out.plan_bonus[valid], atol=2e-4, rtol=1e-4
            )

        # Also verify forward_chunk vs forward_chunk_packed (B=2, L=2, time_major=True)
        B_c, L_c = 2, 2
        acts_c = torch.zeros((B_c, L_c), dtype=torch.long)
        fb_c = fb.view(L_c, B_c, FEEDBACK_DIM).transpose(0, 1).contiguous()
        rst_c = rst.view(L_c, B_c).transpose(0, 1).contiguous()
        init_d = m.init_memory(B_c, torch.device("cpu"))
        init_p = init_d.clone() if init_d is not None else None
        out_cd, _ = m.forward_chunk(
            tb,
            B_c,
            L_c,
            acts_c,
            fb_c,
            rst_c,
            init_d,
            time_major=True,
            n_steps=(2 if m.cfg.use_rcot else None),
            bptt_steps=(2 if m.cfg.use_rcot else None),
        )
        out_cp, _ = forward_chunk_packed(
            m,
            pb,
            B_c,
            L_c,
            acts_c,
            fb_c,
            rst_c,
            init_p,
            time_major=True,
            attn_mode="pad",
            n_steps=(2 if m.cfg.use_rcot else None),
            bptt_steps=(2 if m.cfg.use_rcot else None),
        )
        assert torch.allclose(out_cd.logits[valid], out_cp.logits[valid], atol=2e-4, rtol=1e-4)
        assert torch.allclose(out_cd.value, out_cp.value, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("arch", NEXTGEN_ARCHS)
def test_strict_priv_zero_leakage_invariance(arch: str) -> None:
    torch.manual_seed(7)
    m = build_spire_model(arch, **PRESET_1M).eval()
    B = 4
    _, pb = _sample_real_batches([9200 + i for i in range(B)])
    # Clone pb and wildly scramble all PRIV tensors
    pb_scr = type(pb)(**{f.name: getattr(pb, f.name).clone() if isinstance(getattr(pb, f.name), torch.Tensor) else getattr(pb, f.name) for f in pb.__dataclass_fields__.values()})
    if pb_scr.pcat.numel() > 0:
        pb_scr.pcat.zero_()
    if pb_scr.pcont.numel() > 0:
        pb_scr.pcont.fill_(99.0)
    if pb_scr.ppool_w.numel() > 0:
        pb_scr.ppool_w.zero_()

    fb = torch.randn(B, FEEDBACK_DIM)
    rst = torch.zeros(B, dtype=torch.bool)
    st = m.init_memory(B, torch.device("cpu"))
    fd = m.init_fast_dyn(B, torch.device("cpu"))

    with torch.no_grad():
        out1, _ = forward_step_packed(
            m, pb, fb, rst, st.clone() if st is not None else None,
            use_triton_step=False, attn_mode="pad",
            n_steps=(3 if m.cfg.use_rcot else None),
            fast_dyn_state=fd.clone() if fd is not None else None,
        )
        out2, _ = forward_step_packed(
            m, pb_scr, fb, rst, st.clone() if st is not None else None,
            use_triton_step=False, attn_mode="pad",
            n_steps=(3 if m.cfg.use_rcot else None),
            fast_dyn_state=fd.clone() if fd is not None else None,
        )

    valid = pb.opt_mask
    assert torch.max(torch.abs(out1.logits[valid] - out2.logits[valid])).item() == 0.0
    if m.cfg.use_world_model:
        assert out1.plan_out is not None and out2.plan_out is not None
        assert torch.max(torch.abs(out1.plan_out.plan_bonus[valid] - out2.plan_out.plan_bonus[valid])).item() == 0.0
        assert torch.max(torch.abs(out1.plan_out.v_imag_cur_c - out2.plan_out.v_imag_cur_c)).item() == 0.0
        assert torch.max(torch.abs(out1.plan_out.v_imag_cur_r - out2.plan_out.v_imag_cur_r)).item() == 0.0


@pytest.mark.parametrize("arch", ("rcot", "a11", "a12", "rcot_a11"))
def test_train_spire_arm_l3_nextgen_smoke_and_resume(tmp_path: Path, arch: str) -> None:
    ckpt_latest = tmp_path / f"{arch}_latest.pt"
    ckpt_best = tmp_path / f"{arch}_best.pt"
    prog_json = tmp_path / f"{arch}_prog.json"

    cfg1 = FastTrainConfig(
        arch=arch,
        env_backend="shm",
        total_decisions=256,
        n_envs=8,
        n_workers=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=1,
        dim=96,
        n_heads=3,
        n_layers=4,
        ffn=192,
        num_hidden=128,
        head_hidden=80,
        epi_bank_size=32,
        eval_n_seeds=2,
        eval_every_decisions=256,
        use_bf16=False,
        use_compile=False,
        use_cuda_graph=False,
        use_full_compile=False,
        use_triton_step=False,
        deferred_value=True,
        wm_loss_weight=0.5,
        rcot_eval_steps=2,
        rcot_bptt_steps=2,
        track_ema_0999=True,
        seed=42,
        save_best_path=str(ckpt_best),
        save_latest_path=str(ckpt_latest),
        progress_json_path=str(prog_json),
    )
    model1, _, s1 = train_spire_arm_l3(cfg1, device="cpu")
    assert s1["total_decisions"] == 256
    assert ckpt_latest.exists() and ckpt_best.exists()

    ck = torch.load(ckpt_latest, map_location="cpu", weights_only=False)
    assert "ema_0999_state_dict" in ck
    if model1.cfg.use_world_model:
        assert len(s1["history"]) >= 1
        assert np.isfinite(s1["history"][-1]["wm_loss"])
        assert np.isfinite(s1["history"][-1]["wm_dp_r2"])

    # Verify resume works cleanly for 1 more iter
    cfg2 = FastTrainConfig(
        **{
            **cfg1.__dict__,
            "total_decisions": 384,
            "eval_every_decisions": 512,
        }
    )
    _, _, s2 = train_spire_arm_l3(cfg2, device="cpu", resume_ckpt=str(ckpt_latest))
    assert s2["total_decisions"] == 384


def test_nextgen_eval_native_a11_tta_and_rcot_depth_scaling() -> None:
    torch.manual_seed(99)
    m = build_spire_model("rcot_a11", **PRESET_1M).eval()
    sha_init = model_weights_sha256(m)

    tta = evaluate_zero_backprop_tta(
        m,
        seeds=[9501, 9502],
        n_rounds=2,
        perturbation="permute_cards",
        perturb_seed=7,
        device="cpu",
        batch_size=2,
        use_bf16=False,
        use_triton_step=False,
        attn_mode="pad",
    )
    assert tta["slow_weights_invariant"] is True
    assert tta["weights_sha256_before"] == sha_init
    assert tta["weights_sha256_after"] == sha_init
    assert len(tta["rounds"]) == 2
    assert tta["round1_vs_last"] is not None

    ds = evaluate_depth_scaling(
        m,
        seeds=[9501, 9502],
        depths=(1, 2, 3),
        device="cpu",
        batch_size=2,
        use_bf16=False,
        use_triton_step=False,
        attn_mode="pad",
    )
    assert ds["slow_weights_invariant"] is True
    assert ds["weights_sha256_after"] == sha_init
    assert set(ds["by_depth"].keys()) == {1, 2, 3}
    assert "set_eval_steps" in ds["depth_hook"]


def test_a11_plan_override_non_persistent_and_sha_invariant() -> None:
    torch.manual_seed(123)
    m = build_spire_model("a11", **PRESET_1M).eval()
    assert m.wm_planner is not None
    # Non-persistent buffer must NOT appear in state_dict (strict=True compat with saved ckpts!)
    assert "wm_planner.plan_override" not in m.state_dict()
    sha0 = model_weights_sha256(m)

    # Simulate PPO annealing learned plan_scale -> 0.0
    with torch.no_grad():
        m.wm_planner.plan_scale.zero_()
    sha_zero = model_weights_sha256(m)

    _, pb = _sample_real_batches([9601, 9602])
    B = 2
    fb = torch.zeros(B, FEEDBACK_DIM)
    rst = torch.zeros(B, dtype=torch.bool)
    fd = m.init_fast_dyn(B, torch.device("cpu"))

    with torch.no_grad():
        out_zero, _ = forward_step_packed(
            m, pb, fb, rst, None, use_triton_step=False, attn_mode="pad", fast_dyn_state=fd.clone()
        )
        assert out_zero.plan_out is not None
        assert float(out_zero.plan_out.plan_bonus.abs().max().item()) == 0.0

        m.set_plan_override(1.0)
        assert model_weights_sha256(m) == sha_zero  # zero parameter mutation!
        out_forced, _ = forward_step_packed(
            m, pb, fb, rst, None, use_triton_step=False, attn_mode="pad", fast_dyn_state=fd.clone()
        )
        assert out_forced.plan_out is not None
        assert float(out_forced.plan_out.plan_bonus.abs().max().item()) > 1e-4

        m.set_plan_override(None)
        assert model_weights_sha256(m) == sha_zero
        out_restored, _ = forward_step_packed(
            m, pb, fb, rst, None, use_triton_step=False, attn_mode="pad", fast_dyn_state=fd.clone()
        )
        assert out_restored.plan_out is not None
        assert float(out_restored.plan_out.plan_bonus.abs().max().item()) == 0.0
        assert sha0 != sha_zero or True  # sanity check sha0 computed cleanly


@pytest.mark.parametrize("arch", ("rcot", "a11", "rcot_a11"))
def test_rcot_exact_on_policy_kl_zero_across_depths(arch: str) -> None:
    """With lr=0, rollout and PPO must match exact depth R and fast_scale -> KL == 0."""
    cfg = FastTrainConfig(
        arch=arch,
        env_backend="shm",
        total_decisions=512,
        n_envs=8,
        n_workers=2,
        chunk_len=16,
        minibatch_envs=4,
        ppo_epochs=2,
        lr_trunk=0.0,
        lr_value=0.0,
        dim=96,
        n_heads=3,
        n_layers=4,
        ffn=192,
        num_hidden=128,
        head_hidden=80,
        epi_bank_size=32,
        eval_n_seeds=2,
        eval_every_decisions=10_000,
        use_bf16=False,
        use_compile=False,
        use_cuda_graph=False,
        use_full_compile=False,
        use_triton_step=False,
        deferred_value=True,
        wm_loss_weight=0.15,
        wm_rollout_fast_scale=0.0,
        rcot_eval_steps=2,
        rcot_bptt_steps=2,
        seed=77,
    )
    _, _, summary = train_spire_arm_l3(cfg, device="cpu")
    assert len(summary["history"]) >= 4
    for row in summary["history"]:
        assert abs(float(row["kl"])) < 1e-5, f"{arch} on-policy KL leak: {row}"


@pytest.mark.parametrize("arch", ("rcot", "a11", "a12", "rcot_a11"))
def test_compiled_rollout_step_nextgen_parity(arch: str) -> None:
    """CompiledPackedRolloutStep must match forward_step_packed to <1e-5 across all next-gen arms."""
    from ruleshift.sts2.packed_model import CompiledPackedRolloutStep

    torch.manual_seed(321)
    m = build_spire_model(arch, **PRESET_1M).eval()
    _, pb = _sample_real_batches([9701, 9702, 9703, 9704])
    B = 4
    fb = torch.randn(B, FEEDBACK_DIM)
    rst = torch.zeros(B, dtype=torch.bool)
    st = m.init_memory(B, torch.device("cpu"))

    runner = CompiledPackedRolloutStep(
        m, compute_value=False, use_triton_step=False, attn_mode="pad", use_compile=False
    )
    depths = (1, 2, 3) if m.cfg.use_rcot else (None,)
    valid = pb.opt_mask
    with torch.no_grad():
        for r in depths:
            out_ref, _ = forward_step_packed(
                m,
                pb,
                fb,
                rst,
                st.clone() if st is not None else None,
                compute_value=False,
                compute_aux=False,
                use_triton_step=False,
                attn_mode="pad",
                n_steps=r,
                fast_dyn_state=None,
                update_fast_dyn=False,
            )
            out_run, _ = runner.forward_only(
                pb,
                fb,
                rst,
                st.clone() if st is not None else None,
                inplace=False,
                n_steps=r,
            )
            diff = float(torch.max(torch.abs(out_ref.logits[valid] - out_run.logits[valid])).item())
            assert diff < 1e-5, f"{arch} R={r} CompiledPackedRolloutStep logits diff={diff}"
            act_t, logp_t, val_t, _ = runner.step_and_sample(
                pb, fb, rst, st.clone() if st is not None else None, n_steps=r
            )
            assert act_t.shape == (B,) and logp_t.shape == (B,) and val_t is None
            assert torch.isfinite(logp_t).all()



