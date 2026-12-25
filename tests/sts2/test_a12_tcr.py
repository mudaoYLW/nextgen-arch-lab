"""Comprehensive Verification Suite for Paradigm II `ThinkCritiqueRefineTrunk` (`a12_tcr.py`).

Verifies:
  1. Exact parameter budget (`395K-425K` at `dim=96, n_heads=3, n_core=2, ffn=288`) and
     `±2%` parameter parity with `LV6-1M = 1,069,289` when paired with `SpireE2EModel` fixed
     components, plus zero-parameter depth scaling across `R = 1, 2, 3, 4, 6, 8`.
  2. Exact `forward_dense` vs `forward_packed_tensors` numerical parity (`< 1e-4` in FP32)
     across `R = 1, 2, 3, 4, 6` with `k_think=4` (and `k_think=0`), variable sequence lengths,
     multiple options per row, `return_all_steps=False` & `True`, packed/dense `e_kind`, and
     custom `policy_head_fn`.
  3. Real `sts2_rs` mixed combat+OOC forward & backward gradient parity (`< 1e-4`), strict
     `no-SL` `PRIV` isolation (`0.00e+00`), and exact `x_res` / `pb.h_dst` `ValueModule` alignment.
  4. `bf16` autocast numerical safety (zero NaNs/Infs even at `R = 8`, both forward & backward),
     plus dummy-tail `BucketedPackedBatch` isolation and single-option edge cases.
  5. SHA-256 frozen-weight invariance across `R = 1, 2, 3, 4, 6` eval sweep and `set_plan_scale` /
     `set_plan_override` ablation knobs.
  6. Zero-host-sync `torch._dynamo.explain` cleanliness on `forward_packed_tensors`.
  7. Synthetic multi-option physics + value refinement & Banach contraction training (~80 steps):
     every parameter receives finite non-zero gradients, loss drops cleanly, `v_mae_final <= v_mae_r1`,
     and contraction `delta_norm(r=4) < delta_norm(r=1)` holds even when extrapolating to `R = 6`!
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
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
import torch.nn as nn

from ppo.e2e import net as e2e_net

from ruleshift.sts2.a12_tcr import (
    TCRConfig,
    TCRCritiqueOut,
    TCRStepSnapshot,
    ThinkCritiqueRefineTrunk,
    compute_tcr_deep_supervision_losses,
)
from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_row_batch
from ruleshift.sts2.fast_trainer import PRESET_1M
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.packed_model import embed_packed_sparse, value_forward_packed
from ruleshift.sts2.packed_types import compact_packed_to_gpu, row_batch_to_compact_packed
from ruleshift.sts2.phys_obs import PHYS_DIM


# =============================================================================
# Test Helpers
# =============================================================================


def _sha256_params(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _make_synthetic_dense_and_packed(
    lengths: list[int],
    n_opts_per_row: list[int],
    dim: int = 96,
    *,
    seed: int = 123,
    is_combat_list: list[bool] | None = None,
) -> dict[str, torch.Tensor | int]:
    """Build exact paired dense + packed tensors with variable sequence lengths & option counts."""
    g = torch.Generator().manual_seed(seed)
    B = len(lengths)
    assert len(n_opts_per_row) == B
    T = max(lengths)
    A = max(n_opts_per_row)

    x_dense = torch.zeros((B, T, dim), dtype=torch.float32)
    keep_2d = torch.zeros((B, T), dtype=torch.bool)
    cls_pos = torch.zeros((B, A), dtype=torch.long)
    opt_mask = torch.zeros((B, A), dtype=torch.bool)
    e_kind_dense = torch.zeros((B, A, dim), dtype=torch.float32)

    cu_list = [0]
    x_packed_parts: list[torch.Tensor] = []
    cls_tok_list: list[int] = []
    cls_dst_list: list[int] = []
    e_kind_packed_parts: list[torch.Tensor] = []

    offset = 0
    for i in range(B):
        li = lengths[i]
        oi = n_opts_per_row[i]
        assert 1 <= oi <= li - 1, f"Need at least 1 state token + {oi} option tokens in row {i}"

        xi = torch.randn((li, dim), generator=g) * 0.6
        x_dense[i, :li] = xi
        keep_2d[i, :li] = True
        x_packed_parts.append(xi)

        # Place options on distinct non-zero token positions within [1, li)
        perm = torch.randperm(li - 1, generator=g)[:oi] + 1
        perm = perm.sort().values
        for a_idx in range(oi):
            pos = int(perm[a_idx].item())
            cls_pos[i, a_idx] = pos
            opt_mask[i, a_idx] = True
            cls_tok_list.append(offset + pos)
            cls_dst_list.append(i * A + a_idx)
            ek = torch.randn((dim,), generator=g) * 0.4
            e_kind_dense[i, a_idx] = ek
            e_kind_packed_parts.append(ek)

        offset += li
        cu_list.append(offset)

    if is_combat_list is None:
        is_combat = torch.tensor([(i % 2) == 0 for i in range(B)], dtype=torch.bool)
    else:
        is_combat = torch.tensor(is_combat_list, dtype=torch.bool)

    return {
        "B": B,
        "T": T,
        "A": A,
        "max_len": T,
        "x_dense": x_dense,
        "keep_2d": keep_2d,
        "cls_pos": cls_pos,
        "opt_mask": opt_mask,
        "e_kind_dense": e_kind_dense,
        "x_packed": torch.cat(x_packed_parts, dim=0),
        "cu": torch.tensor(cu_list, dtype=torch.int32),
        "cls_tok": torch.tensor(cls_tok_list, dtype=torch.long),
        "cls_dst": torch.tensor(cls_dst_list, dtype=torch.long),
        "e_kind_packed": torch.stack(e_kind_packed_parts, dim=0),
        "is_combat": is_combat,
    }


def _collect_mixed_real_toks(n_envs: int = 4, steps: int = 8, seed_base: int = 61000) -> list:
    """Collect real `sts2_rs` decisions guaranteed to contain BOTH combat and OOC rows."""
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, _ = vec.reset()
        rng = np.random.default_rng(77)
        combat_toks = []
        ooc_toks = []
        for _ in range(steps + 20):
            for tk in toks:
                if tk.is_combat:
                    combat_toks.append(tk)
                else:
                    ooc_toks.append(tk)
            if len(combat_toks) >= 4 and len(ooc_toks) >= 4:
                break
            acts = np.asarray(
                [int(rng.integers(0, tk.n_classes)) for tk in toks],
                dtype=np.int64,
            )
            toks, _, _, _, _, _ = vec.step(acts)
        assert len(combat_toks) >= 2 and len(ooc_toks) >= 2
        return combat_toks[:4] + ooc_toks[:4]
    finally:
        vec.close()


def _assert_critique_parity(
    c_dense: TCRCritiqueOut,
    c_packed: TCRCritiqueOut,
    opt_mask: torch.Tensor,
    tol: float = 1e-4,
    label: str = "",
) -> None:
    mask = opt_mask.bool()
    for field in (
        "pred_dz",
        "pred_dp",
        "pred_r",
        "v_c",
        "v_r",
        "v_next",
        "q_imag",
        "q_adv",
        "plan_bonus",
        "draft_probs",
    ):
        td = getattr(c_dense, field)
        tp = getattr(c_packed, field)
        assert td.shape == tp.shape, f"{label} {field} shape mismatch: {td.shape} vs {tp.shape}"
        err = float((td - tp).abs().max().item())
        assert err < tol, f"{label} {field} max diff {err:.3e} >= {tol}"

    dl_err = float((c_dense.draft_logits[mask] - c_packed.draft_logits[mask]).abs().max().item())
    assert dl_err < tol, f"{label} draft_logits max diff {dl_err:.3e} >= {tol}"
    assert torch.isneginf(c_dense.draft_logits[~mask]).all()
    assert torch.isneginf(c_packed.draft_logits[~mask]).all()


# =============================================================================
# 1. Parameter Budget & Exact LV6-1M Parity
# =============================================================================


def test_parameter_budget_and_lv6_parity() -> None:
    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4)
    n_params = trunk.num_parameters()
    bd = trunk.param_breakdown()

    # 0-layer prelude (`in_norm`) and 0-layer coda (`out_norm is norm`)
    assert trunk.out_norm is trunk.norm
    assert not hasattr(trunk, "prelude")
    assert not hasattr(trunk, "coda")
    assert len(trunk.core) == 2

    # Required trunk parameter window: ~395K-425K
    assert 395_000 <= n_params <= 425_000, f"Trunk params {n_params:,} outside [395K, 425K]: {bd}"
    assert bd["total"] == n_params
    assert (
        bd["core"]
        + bd["norms_and_think"]
        + bd["contract_gate"]
        + bd["critique_feedback"]
        + bd["world_model_critique"]
        == n_params
    )

    # Verify full SpireE2EModel parity vs LV6-1M = 1,069,289 (strictly within ±2%)
    lv6 = build_spire_model("lv6", seed=42, **PRESET_1M)
    lv6_bd = lv6.param_breakdown()
    fixed_non_trunk = lv6_bd["total"] - lv6_bd["entity_trunk"]
    tcr_total_est = fixed_non_trunk + n_params
    rel_diff = abs(tcr_total_est - lv6_bd["total"]) / lv6_bd["total"]
    assert 1_060_000 <= tcr_total_est <= 1_090_000, (
        f"Estimated full a12_tcr params {tcr_total_est:,} outside [1.06M, 1.09M]"
    )
    assert rel_diff < 0.02, (
        f"Full a12_tcr parity exceeded ±2%: est={tcr_total_est:,}, lv6={lv6_bd['total']:,}, "
        f"rel={rel_diff:.4%}"
    )

    # Depth scaling adds ZERO parameters!
    sd_keys = list(trunk.state_dict().keys())
    for r in (1, 2, 3, 4, 6, 8):
        trunk.set_eval_steps(r)
        assert trunk.num_parameters() == n_params
        assert list(trunk.state_dict().keys()) == sd_keys


# =============================================================================
# 2. Dense vs Packed Exact Parity (< 1e-4 in FP32) Across R = 1, 2, 3, 4, 6
# =============================================================================


@pytest.mark.parametrize("n_steps", (1, 2, 3, 4, 6))
@pytest.mark.parametrize("return_all_steps", (False, True))
def test_dense_vs_packed_parity_across_depths(n_steps: int, return_all_steps: bool) -> None:
    torch.manual_seed(100 + n_steps * 19 + int(return_all_steps))
    batch = _make_synthetic_dense_and_packed(
        lengths=[7, 13, 5, 11, 9, 15],
        n_opts_per_row=[3, 6, 1, 4, 2, 5],
        dim=96,
        seed=2026 + n_steps,
        is_combat_list=[True, False, True, False, True, False],
    )

    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).eval()
    # Non-zero think_proj so thinking-token residual path is actively verified too
    assert isinstance(trunk.think_proj, nn.Linear)
    with torch.no_grad():
        trunk.think_proj.weight.normal_(0.0, 0.05)

    x_dense = batch["x_dense"]
    keep_2d = batch["keep_2d"]
    cls_pos = batch["cls_pos"]
    opt_mask = batch["opt_mask"]
    e_kind_dense = batch["e_kind_dense"]
    x_packed = batch["x_packed"]
    cu = batch["cu"]
    cls_tok = batch["cls_tok"]
    cls_dst = batch["cls_dst"]
    e_kind_packed = batch["e_kind_packed"]
    is_combat = batch["is_combat"]
    max_len = batch["max_len"]
    assert isinstance(x_dense, torch.Tensor)
    assert isinstance(keep_2d, torch.Tensor)
    assert isinstance(cls_pos, torch.Tensor)
    assert isinstance(opt_mask, torch.Tensor)
    assert isinstance(e_kind_dense, torch.Tensor)
    assert isinstance(x_packed, torch.Tensor)
    assert isinstance(cu, torch.Tensor)
    assert isinstance(cls_tok, torch.Tensor)
    assert isinstance(cls_dst, torch.Tensor)
    assert isinstance(e_kind_packed, torch.Tensor)
    assert isinstance(is_combat, torch.Tensor)
    assert isinstance(max_len, int)

    with torch.no_grad():
        out_d = trunk.forward_dense(
            x_dense,
            keep_2d,
            cls_pos,
            e_kind_dense,
            opt_mask,
            is_combat,
            n_steps=n_steps,
            return_all_steps=return_all_steps,
        )
        out_p = trunk.forward_packed_tensors(
            x_packed,
            cu,
            cls_tok,
            cls_dst,
            e_kind_packed,
            opt_mask,
            is_combat,
            max_len,
            n_steps=n_steps,
            attn_mode="auto",
            return_all_steps=return_all_steps,
        )
        # Also verify packed path accepts dense [B, A, D] e_kind identically
        out_p_ekd = trunk.forward_packed_tensors(
            x_packed,
            cu,
            cls_tok,
            cls_dst,
            e_kind_dense,
            opt_mask,
            is_combat,
            max_len,
            n_steps=n_steps,
            attn_mode="auto",
            return_all_steps=return_all_steps,
        )

    if return_all_steps:
        assert len(out_d) == 5 and len(out_p) == 5
        x_d, hs_d, ho_d, crit_d, snaps_d = out_d
        x_p, hs_p, ho_p, crit_p, snaps_p = out_p
        assert len(snaps_d) == n_steps and len(snaps_p) == n_steps
    else:
        assert len(out_d) == 4 and len(out_p) == 4
        x_d, hs_d, ho_d, crit_d = out_d
        x_p, hs_p, ho_p, crit_p = out_p
        snaps_d, snaps_p = [], []

    # Exact shapes (thinking tokens cleanly stripped from x_res!)
    assert x_d.shape == x_dense.shape
    assert x_p.shape == x_packed.shape
    assert hs_d.shape == hs_p.shape == (6, 96)
    assert ho_d.shape == ho_p.shape == (6, 6, 96)

    assert float((x_d[keep_2d] - x_p).abs().max().item()) < 1e-4
    assert float((hs_d - hs_p).abs().max().item()) < 1e-4
    assert float((ho_d - ho_p).abs().max().item()) < 1e-4
    _assert_critique_parity(crit_d, crit_p, opt_mask, tol=1e-4, label=f"R={n_steps} final")

    # Packed with dense e_kind matches packed with packed e_kind bit-for-bit
    assert float((x_p - out_p_ekd[0]).abs().max().item()) == 0.0
    assert float((hs_p - out_p_ekd[1]).abs().max().item()) == 0.0

    # Intermediate snapshots parity for every r = 0 .. R-1
    for r, (sd, sp) in enumerate(zip(snaps_d, snaps_p, strict=True)):
        assert isinstance(sd, TCRStepSnapshot) and isinstance(sp, TCRStepSnapshot)
        assert float((sd.h_state - sp.h_state).abs().max().item()) < 1e-4
        assert float((sd.h_opts - sp.h_opts).abs().max().item()) < 1e-4
        delta_err = float((sd.step_delta_norm - sp.step_delta_norm).abs().item())
        assert delta_err < 1e-4, f"R={n_steps} step {r} step_delta_norm diff={delta_err}"
        _assert_critique_parity(
            sd.critique, sp.critique, opt_mask, tol=1e-4, label=f"R={n_steps} snap[{r}]"
        )


def test_dense_vs_packed_k_think_zero_and_bucketed_dummy_tail() -> None:
    torch.manual_seed(404)
    batch = _make_synthetic_dense_and_packed(
        lengths=[6, 10, 4],
        n_opts_per_row=[2, 4, 1],
        dim=96,
        seed=404,
    )
    # 1. k_think = 0 parity at R = 3
    trunk0 = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=0).eval()
    with torch.no_grad():
        xd, hsd, hod, cd, snd = trunk0.forward_dense(
            batch["x_dense"],
            batch["keep_2d"][:, None, None, :],  # 4D mask format
            batch["cls_pos"],
            batch["e_kind_dense"],
            batch["opt_mask"],
            batch["is_combat"],
            n_steps=3,
            return_all_steps=True,
        )
        xp, hsp, hop, cp, snp = trunk0.forward_packed_tensors(
            batch["x_packed"],
            batch["cu"],
            batch["cls_tok"],
            batch["cls_dst"],
            batch["e_kind_packed"],
            batch["opt_mask"],
            batch["is_combat"],
            batch["max_len"],
            n_steps=3,
            return_all_steps=True,
        )
    assert float((xd[batch["keep_2d"]] - xp).abs().max().item()) < 1e-4
    assert float((hsd - hsp).abs().max().item()) < 1e-4
    assert float((hod - hop).abs().max().item()) < 1e-4
    _assert_critique_parity(cd, cp, batch["opt_mask"], tol=1e-4, label="k_think=0")
    for r in range(3):
        assert float((snd[r].step_delta_norm - snp[r].step_delta_norm).abs().item()) < 1e-4

    # 2. Bucketed dummy-tail row isolation (`b_cu > n_real`)
    trunk4 = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).eval()
    x_p = batch["x_packed"]
    cu = batch["cu"]
    dummy_toks = torch.randn((5, 96)) * 3.0
    x_p_pad = torch.cat([x_p, dummy_toks], dim=0)
    cu_pad = torch.cat([cu, torch.tensor([int(cu[-1]) + 5, int(cu[-1]) + 5], dtype=torch.int32)])
    with torch.no_grad():
        xp1, hsp1, hop1, cp1, snp1 = trunk4.forward_packed_tensors(
            x_p,
            cu,
            batch["cls_tok"],
            batch["cls_dst"],
            batch["e_kind_packed"],
            batch["opt_mask"],
            batch["is_combat"],
            batch["max_len"],
            n_real=3,
            n_steps=3,
            return_all_steps=True,
        )
        xp2, hsp2, hop2, cp2, snp2 = trunk4.forward_packed_tensors(
            x_p_pad,
            cu_pad,
            batch["cls_tok"],
            batch["cls_dst"],
            batch["e_kind_packed"],
            batch["opt_mask"],
            batch["is_combat"],
            max(batch["max_len"], 5),
            n_real=3,
            n_steps=3,
            return_all_steps=True,
        )
    assert float((xp1 - xp2[: x_p.shape[0]]).abs().max().item()) < 1e-5
    assert float((hsp1 - hsp2).abs().max().item()) < 1e-5
    assert float((hop1 - hop2).abs().max().item()) < 1e-5
    _assert_critique_parity(cp1, cp2, batch["opt_mask"], tol=1e-5, label="bucketed_dummy_tail")
    for r in range(3):
        assert float((snp1[r].step_delta_norm - snp2[r].step_delta_norm).abs().item()) < 1e-5


# =============================================================================
# 3. Real `sts2_rs` Parity, Backward Gradients, `policy_head_fn` & PRIV Isolation
# =============================================================================


def test_real_sts2_forward_backward_parity_and_priv_isolation() -> None:
    torch.manual_seed(515)
    mixed_toks = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=61000)
    rb = toks_to_row_batch(mixed_toks)
    tb = e2e_net.to_batch(rb, "cpu")
    cph = row_batch_to_compact_packed(rb)
    pb = compact_packed_to_gpu(cph, "cpu", opt_buckets=e2e_net.OPT_BUCKETS, pin=False)
    assert pb.is_combat.any() and (~pb.is_combat).any()
    assert pb.pcat.shape[0] > 0

    embed_model = build_spire_model("lv6", seed=17, **PRESET_1M).eval()
    with torch.no_grad():
        x_d0 = embed_model.embed(
            tb.cat, tb.cont, tb.sec, tb.pool_t, tb.pool_ok, tb.pool_cnt, priv=False
        )
        x_p0 = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        ek_d = embed_model.kind(tb.cls_kind)
        ek_p = embed_model.kind(pb.cls_kind)

    trunk_d = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).train()
    assert isinstance(trunk_d.think_proj, nn.Linear)
    with torch.no_grad():
        trunk_d.think_proj.weight.normal_(0.0, 0.04)
    trunk_p = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).train()
    trunk_p.load_state_dict(trunk_d.state_dict())

    def policy_head_fn(h_s, h_o, ek, mask, cm):
        zc = embed_model.head_combat(h_o.to(ek.dtype), h_s.to(ek.dtype), ek)
        zo = embed_model.head_ooc(h_o.to(ek.dtype), h_s.to(ek.dtype), ek)
        return torch.where(cm[:, None], zc, zo)

    keep_2d = ~tb.pad
    xd_in = x_d0.clone().requires_grad_(True)
    xp_in = x_p0.clone().requires_grad_(True)

    xd, hsd, hod, cd, snd = trunk_d.forward_dense(
        xd_in,
        keep_2d,
        tb.cls_pos,
        ek_d,
        tb.opt_mask,
        tb.is_combat,
        n_steps=3,
        policy_head_fn=policy_head_fn,
        return_all_steps=True,
    )
    xp, hsp, hop, cp, snp = trunk_p.forward_packed(
        xp_in,
        pb,
        ek_p,
        n_steps=3,
        policy_head_fn=policy_head_fn,
        return_all_steps=True,
    )

    assert float((xd[keep_2d] - xp).abs().max().item()) < 1e-4
    assert float((hsd - hsp).abs().max().item()) < 1e-4
    assert float((hod - hop).abs().max().item()) < 1e-4
    _assert_critique_parity(cd, cp, pb.opt_mask, tol=1e-4, label="real_sts2_R3")

    # Backward gradient parity across ALL parameters and inputs
    w_x = torch.randn_like(xp)
    w_hs = torch.randn_like(hsp)
    w_dp = torch.randn_like(cp.pred_dp)
    w_vc = torch.randn_like(cp.v_c)
    w_vr = torch.randn_like(cp.v_r)

    loss_d = (
        (xd[keep_2d] * w_x).mean()
        + (hsd * w_hs).mean()
        + (cd.pred_dp * w_dp).mean()
        + (cd.v_c * w_vc).mean()
        + (cd.v_r * w_vr).mean()
        + sum(s.step_delta_norm for s in snd) * 0.1
    )
    loss_p = (
        (xp * w_x).mean()
        + (hsp * w_hs).mean()
        + (cp.pred_dp * w_dp).mean()
        + (cp.v_c * w_vc).mean()
        + (cp.v_r * w_vr).mean()
        + sum(s.step_delta_norm for s in snp) * 0.1
    )
    loss_d.backward()
    loss_p.backward()

    assert xd_in.grad is not None and xp_in.grad is not None
    assert float((xd_in.grad[keep_2d] - xp_in.grad).abs().max().item()) < 1e-4

    for (name, pd), (_, pp) in zip(
        trunk_d.named_parameters(), trunk_p.named_parameters(), strict=True
    ):
        if pd.grad is None and pp.grad is None:
            continue
        assert pd.grad is not None and pp.grad is not None, f"Grad None mismatch on {name}"
        g_err = float((pd.grad - pp.grad).abs().max().item())
        assert g_err < 1e-4, f"Param grad parity mismatch on {name}: {g_err:.3e}"

    # Strict PRIV isolation (`0.00e+00`) + ValueModule alignment via pb.h_dst
    trunk_p.eval()
    pb_corrupt = replace(
        pb,
        pcat=torch.zeros_like(pb.pcat),
        pcont=torch.randn_like(pb.pcont) * 40.0 + 9.0,
        psec=torch.zeros_like(pb.psec),
        ppool_vid=torch.zeros_like(pb.ppool_vid),
        ppool_w=torch.zeros_like(pb.ppool_w),
    )
    with torch.no_grad():
        x_res_a, hs_a, ho_a, c_a = trunk_p.forward_packed(x_p0, pb, ek_p, n_steps=3)
        x_res_b, hs_b, ho_b, c_b = trunk_p.forward_packed(x_p0, pb_corrupt, ek_p, n_steps=3)
        assert x_res_a.shape == (pb.cat.shape[0], 96)
        assert pb.h_dst.shape == (x_res_a.shape[0],)
        assert float((x_res_a - x_res_b).abs().max().item()) == 0.0
        assert float((hs_a - hs_b).abs().max().item()) == 0.0
        assert float((ho_a - ho_b).abs().max().item()) == 0.0
        assert float((c_a.plan_bonus - c_b.plan_bonus).abs().max().item()) == 0.0

        # ValueModule consumes x_res cleanly using pb.h_dst and DOES depend on PRIV
        embed_model.value.v_combat.weight.normal_(0.0, 0.1)
        embed_model.value.v_run.weight.normal_(0.0, 0.1)
        e_priv_a = embed_packed_sparse(
            embed_model, pb.pcat, pb.pcont, pb.psec, pb.ppool_tok, pb.ppool_vid, pb.ppool_w, priv=True
        )
        e_priv_b = embed_packed_sparse(
            embed_model,
            pb_corrupt.pcat,
            pb_corrupt.pcont,
            pb_corrupt.psec,
            pb_corrupt.ppool_tok,
            pb_corrupt.ppool_vid,
            pb_corrupt.ppool_w,
            priv=True,
        )
        vc_a, vr_a = value_forward_packed(embed_model.value, x_res_a, e_priv_a, pb)
        vc_b, vr_b = value_forward_packed(embed_model.value, x_res_b, e_priv_b, pb_corrupt)
        assert torch.isfinite(vc_a).all() and torch.isfinite(vr_a).all()
        assert float(((vc_a - vc_b).abs().max() + (vr_a - vr_b).abs().max()).item()) > 1e-4


# =============================================================================
# 4. `bf16` Autocast Numerical Safety (Up to R = 8, Forward & Backward)
# =============================================================================


@pytest.mark.parametrize("input_dtype", (torch.float32, torch.bfloat16))
def test_bf16_autocast_safety_up_to_r8(input_dtype: torch.dtype) -> None:
    torch.manual_seed(808)
    batch = _make_synthetic_dense_and_packed(
        lengths=[8, 14, 6, 10],
        n_opts_per_row=[3, 5, 1, 4],
        dim=96,
        seed=808,
    )
    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).train()

    for r in (1, 2, 4, 6, 8):
        trunk.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            xd, hsd, hod, cd, snd = trunk.forward_dense(
                batch["x_dense"].to(input_dtype),
                batch["keep_2d"],
                batch["cls_pos"],
                batch["e_kind_dense"].to(input_dtype),
                batch["opt_mask"],
                batch["is_combat"],
                n_steps=r,
                return_all_steps=True,
            )
            xp, hsp, hop, cp, snp = trunk.forward_packed_tensors(
                batch["x_packed"].to(input_dtype),
                batch["cu"],
                batch["cls_tok"],
                batch["cls_dst"],
                batch["e_kind_packed"].to(input_dtype),
                batch["opt_mask"],
                batch["is_combat"],
                batch["max_len"],
                n_steps=r,
                return_all_steps=True,
            )

        for name, t in (
            ("xd", xd),
            ("hsd", hsd),
            ("hod", hod),
            ("xp", xp),
            ("hsp", hsp),
            ("hop", hop),
            ("cd.pred_dp", cd.pred_dp),
            ("cd.q_adv", cd.q_adv),
            ("cd.plan_bonus", cd.plan_bonus),
            ("cd.draft_probs", cd.draft_probs),
            ("cp.pred_dp", cp.pred_dp),
            ("cp.q_adv", cp.q_adv),
            ("cp.plan_bonus", cp.plan_bonus),
            ("cp.draft_probs", cp.draft_probs),
        ):
            assert torch.isfinite(t).all(), f"Non-finite {name} at R={r} dtype={input_dtype}"

        rms_p = float(xp.detach().float().pow(2).mean().sqrt().item())
        assert 0.1 < rms_p < 10.0, f"Unbounded packed RMS={rms_p} at R={r}"

        if r == 8:
            # Verify full backward under bf16 autocast at R = 8 has zero NaNs/Infs!
            loss = (
                xp.float().pow(2).mean()
                + cp.pred_dp.float().pow(2).mean()
                + cp.v_c.float().pow(2).mean()
                + cp.v_r.float().pow(2).mean()
                + sum(s.step_delta_norm for s in snp) * 0.1
            )
            loss.backward()
            for pname, p in trunk.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite bf16 grad in {pname} at R=8"


# =============================================================================
# 5. SHA-256 Frozen-Weight Invariance & Ablation Knobs Across R = 1, 2, 3, 4, 6
# =============================================================================


def test_sha256_weight_invariance_and_ablation_knobs_across_r_sweep() -> None:
    torch.manual_seed(909)
    batch = _make_synthetic_dense_and_packed(
        lengths=[9, 12, 7, 10],
        n_opts_per_row=[3, 5, 2, 4],
        dim=96,
        seed=909,
    )
    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).eval()
    sha_before = _sha256_params(trunk)

    states_by_r: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for r in (1, 2, 3, 4, 6):
            trunk.set_eval_steps(r)
            assert trunk.eval_steps == r
            _, hs, _, crit = trunk.forward_packed_tensors(
                batch["x_packed"],
                batch["cu"],
                batch["cls_tok"],
                batch["cls_dst"],
                batch["e_kind_packed"],
                batch["opt_mask"],
                batch["is_combat"],
                batch["max_len"],
            )
            assert torch.isfinite(hs).all()
            assert torch.isfinite(crit.plan_bonus).all()
            states_by_r[r] = hs.clone()

        # R = 2..6 genuinely refine representations compared to shallow R = 1
        for r in (2, 3, 4, 6):
            diff = float((states_by_r[r] - states_by_r[1]).abs().max().item())
            assert diff > 1e-4, f"Expected R={r} to refine beyond R=1, got diff={diff}"

        # Ablation knobs: set_plan_scale & set_plan_override
        trunk.set_plan_scale(0.0)
        _, _, _, c_zero = trunk.forward_packed_tensors(
            batch["x_packed"],
            batch["cu"],
            batch["cls_tok"],
            batch["cls_dst"],
            batch["e_kind_packed"],
            batch["opt_mask"],
            batch["is_combat"],
            batch["max_len"],
            n_steps=2,
        )
        assert float(c_zero.plan_bonus.abs().max().item()) == 0.0

        trunk.set_plan_override(0.5)
        _, _, _, c_ovr = trunk.forward_packed_tensors(
            batch["x_packed"],
            batch["cu"],
            batch["cls_tok"],
            batch["cls_dst"],
            batch["e_kind_packed"],
            batch["opt_mask"],
            batch["is_combat"],
            batch["max_len"],
            n_steps=2,
        )
        assert float((c_ovr.plan_bonus - 0.5 * c_ovr.q_adv).abs().max().item()) < 1e-6

        trunk.set_plan_override(None)
        trunk.set_plan_scale(1.0)

    sha_after = _sha256_params(trunk)
    assert sha_before == sha_after, "Slow weights mutated during R sweep / ablation controls!"


# =============================================================================
# 6. Zero-Host-Sync `torch._dynamo.explain` Readiness
# =============================================================================


def test_forward_packed_tensors_dynamo_zero_graph_breaks() -> None:
    torch.manual_seed(1111)
    batch = _make_synthetic_dense_and_packed(
        lengths=[8, 12, 6, 9],
        n_opts_per_row=[3, 4, 2, 3],
        dim=96,
        seed=1111,
    )
    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).eval()

    def _fn(x, cu, cls_tok, cls_dst, ek, om, cm):
        x_res, hs, ho, crit, snaps = trunk.forward_packed_tensors(
            x,
            cu,
            cls_tok,
            cls_dst,
            ek,
            om,
            cm,
            batch["max_len"],
            n_steps=3,
            attn_mode="pad",
            return_all_steps=True,
        )
        return x_res, hs, ho, crit.plan_bonus, snaps[-1].step_delta_norm

    explanation = torch._dynamo.explain(_fn)(
        batch["x_packed"],
        batch["cu"],
        batch["cls_tok"],
        batch["cls_dst"],
        batch["e_kind_packed"],
        batch["opt_mask"],
        batch["is_combat"],
    )
    assert explanation.graph_break_count == 0, (
        f"Expected 0 graph breaks in forward_packed_tensors, got {explanation.graph_break_count}: "
        f"{explanation.break_reasons}"
    )
    assert explanation.graph_count == 1


def test_bf16_varlen_flash_attn_contract_and_exact_block_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate Ampere+ CUDA bf16 `varlen_attn`: verify exact 2*R calls (0 prelude, 0 coda) & bf16 Q/K/V."""
    from ruleshift.sts2 import recurrent_cot as rcot

    torch.manual_seed(1212)
    batch = _make_synthetic_dense_and_packed(
        lengths=[8, 12, 6, 9],
        n_opts_per_row=[3, 4, 2, 3],
        dim=96,
        seed=1212,
    )
    trunk = ThinkCritiqueRefineTrunk(dim=96, n_heads=3, n_core=2, ffn=288, k_think=4).eval()
    calls: list[tuple[torch.dtype, int, int, int]] = []

    def _mock_varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k):
        assert q.dtype == torch.bfloat16, f"varlen q must be bf16, got {q.dtype}"
        assert k.dtype == torch.bfloat16, f"varlen k must be bf16, got {k.dtype}"
        assert v.dtype == torch.bfloat16, f"varlen v must be bf16, got {v.dtype}"
        assert cu_q.dtype == torch.int32 and cu_k.dtype == torch.int32
        assert int(cu_q[0].item()) == 0 and int(cu_q[-1].item()) == q.shape[0]
        assert int(cu_q.diff().max().item()) <= int(max_q)
        assert max_q == max_k and torch.equal(cu_q, cu_k)
        calls.append((q.dtype, int(q.shape[0]), int(cu_q.shape[0] - 1), int(max_q)))
        row, col, keep = rcot._pad_self_attn_indices_safe(cu_q, max_q, q.shape[0])
        return rcot._pad_self_attn_run(q, k, v, row, col, keep, cu_q.shape[0] - 1, max_q)

    monkeypatch.setattr(rcot, "_varlen_attn", _mock_varlen_attn)

    n_orig = int(batch["x_packed"].shape[0])
    n_aug = n_orig + int(batch["B"]) * 4
    max_len_aug = int(batch["max_len"]) + 4

    for r in (1, 3):
        calls.clear()
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            xp_pad, hsp_pad, hop_pad, cp_pad = trunk.forward_packed_tensors(
                batch["x_packed"],
                batch["cu"],
                batch["cls_tok"],
                batch["cls_dst"],
                batch["e_kind_packed"],
                batch["opt_mask"],
                batch["is_combat"],
                batch["max_len"],
                n_steps=r,
                attn_mode="pad",
            )
            xp_var, hsp_var, hop_var, cp_var = trunk.forward_packed_tensors(
                batch["x_packed"],
                batch["cu"],
                batch["cls_tok"],
                batch["cls_dst"],
                batch["e_kind_packed"],
                batch["opt_mask"],
                batch["is_combat"],
                batch["max_len"],
                n_steps=r,
                attn_mode="varlen",
            )
        # 0 prelude + 2 * R core + 0 coda == exact 2 * R Transformer blocks!
        assert len(calls) == 2 * r, f"At R={r}, expected {2 * r} varlen calls, got {len(calls)}"
        for c in calls:
            assert c[1] == n_aug and c[3] == max_len_aug
        assert float((xp_pad.float() - xp_var.float()).abs().max().item()) == 0.0
        assert float((hsp_pad.float() - hsp_var.float()).abs().max().item()) == 0.0
        assert float((hop_pad.float() - hop_var.float()).abs().max().item()) == 0.0
        assert float((cp_pad.plan_bonus - cp_var.plan_bonus).abs().max().item()) == 0.0


# =============================================================================
# 7. Synthetic Multi-Option Physics + Value Refinement & Contraction Training
# =============================================================================


def test_synthetic_refinement_and_contraction_training() -> None:
    """Train `ThinkCritiqueRefineTrunk` with `compute_tcr_deep_supervision_losses` for 80 steps.

    Verifies:
      (a) EVERY parameter receives a finite, strictly non-zero gradient on step 1.
      (b) Loss drops cleanly and `v_mae_final <= v_mae_r1` (monotone value refinement!).
      (c) Banach contraction `delta_norm(r=4) < delta_norm(r=1)` holds at training depth `R = 4`
          AND holds cleanly when extrapolating on frozen slow weights to unseen `R = 6`!
      (d) Stop-grad isolation on PRIV critic targets and chunked `[B, L, ...]` shape compatibility.
    """
    torch.manual_seed(2026)
    D = 96
    B = 16
    lengths = [6 + (i % 5) * 2 for i in range(B)]
    n_opts = [2 + (i % 4) for i in range(B)]
    is_combat_list = [(i % 2) == 0 for i in range(B)]

    batch = _make_synthetic_dense_and_packed(
        lengths=lengths,
        n_opts_per_row=n_opts,
        dim=D,
        seed=2026,
        is_combat_list=is_combat_list,
    )
    x_packed = batch["x_packed"]
    cu = batch["cu"]
    cls_tok = batch["cls_tok"]
    cls_dst = batch["cls_dst"]
    ek_packed = batch["e_kind_packed"]
    opt_mask = batch["opt_mask"]
    is_combat = batch["is_combat"]
    max_len = batch["max_len"]
    A = batch["A"]
    assert isinstance(x_packed, torch.Tensor)
    assert isinstance(cu, torch.Tensor)
    assert isinstance(cls_tok, torch.Tensor)
    assert isinstance(cls_dst, torch.Tensor)
    assert isinstance(ek_packed, torch.Tensor)
    assert isinstance(opt_mask, torch.Tensor)
    assert isinstance(is_combat, torch.Tensor)
    assert isinstance(max_len, int)
    assert isinstance(A, int)

    # Build deterministic nonlinear physics + value + latent-delta ground truth from scene tokens
    g = torch.Generator().manual_seed(7777)
    W_phys = torch.randn((2 * D, PHYS_DIM), generator=g) / (2.0 * D) ** 0.5
    W_dz = torch.randn((2 * D, D), generator=g) / (2.0 * D) ** 0.5
    W_rew = torch.randn((2 * D, 1), generator=g) / (2.0 * D) ** 0.5
    W_vc = torch.randn((D, 1), generator=g) / D**0.5
    W_vr = torch.randn((D, 1), generator=g) / D**0.5

    # Chosen valid action per row
    actions = torch.tensor([i % n_opts[i] for i in range(B)], dtype=torch.long)
    state_toks = x_packed[cu[:-1].long()]  # [B, D]
    # Use cls_tok & cls_dst cleanly to pull chosen option raw embedding
    opt_raw_dense = torch.zeros((B * A, D))
    opt_raw_dense[cls_dst] = x_packed[cls_tok]
    opt_raw_dense = opt_raw_dense.view(B, A, D)
    chosen_opt_raw = opt_raw_dense[torch.arange(B), actions]  # [B, D]

    pair_feat = torch.tanh(torch.cat([state_toks, chosen_opt_raw], dim=-1))
    delta_phys_tgt = torch.tanh(pair_feat @ W_phys) * 1.5
    target_dz = torch.tanh(pair_feat @ W_dz) * 0.5
    rewards_tgt = (pair_feat @ W_rew).squeeze(-1)
    # Scene-level mean token drives value targets so attention across tokens matters!
    scene_mean = torch.stack(
        [x_packed[int(cu[i]) : int(cu[i + 1])].mean(dim=0) for i in range(B)], dim=0
    )
    v_combat_tgt = (torch.tanh(scene_mean + state_toks) @ W_vc).squeeze(-1) * 1.5
    v_run_tgt = (torch.tanh(scene_mean - 0.5 * state_toks) @ W_vr).squeeze(-1) * 1.5
    valid_mask = torch.ones((B,), dtype=torch.bool)
    valid_mask[-1] = False  # Include an episode-done transition to verify done-masking too

    trunk = ThinkCritiqueRefineTrunk(
        dim=D,
        n_heads=3,
        n_core=2,
        ffn=288,
        k_think=4,
        stochastic_train_depth=False,
        eval_steps=4,
    ).train()
    opt = torch.optim.AdamW(trunk.parameters(), lr=3e-3, weight_decay=1e-4)

    # First check: stop-grad isolation on PRIV critic targets + chunked [B=4, L=4] shape parity
    vc_req = v_combat_tgt.clone().requires_grad_(True)
    vr_req = v_run_tgt.clone().requires_grad_(True)
    _, _, _, _, snaps0 = trunk.forward_packed_tensors(
        x_packed,
        cu,
        cls_tok,
        cls_dst,
        ek_packed,
        opt_mask,
        is_combat,
        max_len,
        n_steps=4,
        return_all_steps=True,
    )
    step_logits0 = [s.critique.draft_logits for s in snaps0]
    loss_d_flat = trunk.compute_tcr_deep_supervision_losses(
        snaps0,
        actions,
        delta_phys_tgt,
        valid_mask,
        rewards_tgt,
        vc_req,
        vr_req,
        is_combat=is_combat,
        target_dz=target_dz,
        step_logits=step_logits0,
        opt_mask=opt_mask,
    )
    # Also verify [B=4, L=4] reshaped targets produce identical loss!
    loss_d_chunked = compute_tcr_deep_supervision_losses(
        snaps0,
        actions.view(4, 4),
        delta_phys_tgt.view(4, 4, PHYS_DIM),
        valid_mask.view(4, 4),
        rewards_tgt.view(4, 4),
        vc_req.view(4, 4),
        vr_req.view(4, 4),
        is_combat=is_combat.view(4, 4),
        target_dz=target_dz.view(4, 4, D),
        step_logits=[lg.view(4, 4, A) for lg in step_logits0],
        opt_mask=opt_mask.view(4, 4, A),
    )
    assert float((loss_d_flat["loss_total"] - loss_d_chunked["loss_total"]).abs().item()) < 1e-6

    # Check required telemetry keys exist and are detached finite tensors
    required_keys = (
        "loss_total",
        "loss_dp",
        "loss_dz",
        "loss_r",
        "loss_v_imag",
        "loss_mono",
        "loss_contract",
        "loss_draft_kl",
        "dp_r2_r1",
        "dp_r2_final",
        "v_mae_r1",
        "v_mae_final",
        "v_refine_gain",
        "delta_ratio",
        "dz_cos_final",
    )
    for k in required_keys:
        assert k in loss_d_flat, f"Missing key {k}"
        assert torch.isfinite(loss_d_flat[k]).all(), f"Non-finite {k}"

    # Step 1 backward: assert EVERY parameter receives finite non-zero gradient & zero leak to PRIV critic
    opt.zero_grad(set_to_none=True)
    loss_d_flat["loss_total"].backward()
    assert vc_req.grad is None, "Critic combat target must be strictly stop-grad!"
    assert vr_req.grad is None, "Critic run target must be strictly stop-grad!"

    zero_grad_params = []
    for pname, p in trunk.named_parameters():
        assert p.grad is not None, f"Missing gradient on step 1 for {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on step 1 for {pname}"
        if float(p.grad.abs().max().item()) == 0.0:
            zero_grad_params.append(pname)
    assert not zero_grad_params, f"Zero gradients on step 1 for parameters: {zero_grad_params}"

    loss_start = float(loss_d_flat["loss_total"].item())
    torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
    opt.step()

    # Train remaining 79 steps (80 steps total)
    last_out = loss_d_flat
    for _ in range(79):
        opt.zero_grad(set_to_none=True)
        _, _, _, _, snaps = trunk.forward_packed_tensors(
            x_packed,
            cu,
            cls_tok,
            cls_dst,
            ek_packed,
            opt_mask,
            is_combat,
            max_len,
            n_steps=4,
            return_all_steps=True,
        )
        last_out = compute_tcr_deep_supervision_losses(
            snaps,
            actions,
            delta_phys_tgt,
            valid_mask,
            rewards_tgt,
            v_combat_tgt,
            v_run_tgt,
            is_combat=is_combat,
            target_dz=target_dz,
            step_logits=[s.critique.draft_logits for s in snaps],
            opt_mask=opt_mask,
            w_mono=0.8,
            w_contract=0.6,
            contract_ratio=0.80,
        )
        last_out["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()

    loss_end = float(last_out["loss_total"].item())
    v_mae_r1 = float(last_out["v_mae_r1"].item())
    v_mae_final = float(last_out["v_mae_final"].item())
    dp_r2_final = float(last_out["dp_r2_final"].item())

    assert loss_end < 0.35 * loss_start, (
        f"Expected strong loss drop: start={loss_start:.4f}, end={loss_end:.4f}"
    )
    assert dp_r2_final > 0.5, f"Expected strong physical delta R², got {dp_r2_final:.4f}"
    assert v_mae_final <= v_mae_r1 + 1e-4, (
        f"Expected monotone value refinement (v_mae_final <= v_mae_r1): "
        f"v_mae_r1={v_mae_r1:.4f}, v_mae_final={v_mae_final:.4f}"
    )

    # Evaluate on frozen weights at training depth R = 4 AND unseen extrapolation depth R = 6!
    trunk.eval()
    sha_frozen = _sha256_params(trunk)
    with torch.no_grad():
        _, _, _, _, snaps_r4 = trunk.forward_packed_tensors(
            x_packed,
            cu,
            cls_tok,
            cls_dst,
            ek_packed,
            opt_mask,
            is_combat,
            max_len,
            n_steps=4,
            return_all_steps=True,
        )
        d1_r4 = float(snaps_r4[0].step_delta_norm.item())
        d4_r4 = float(snaps_r4[3].step_delta_norm.item())
        assert d4_r4 < d1_r4, (
            f"Expected Banach contraction at R=4: delta(r=4)={d4_r4:.5f} >= delta(r=1)={d1_r4:.5f}"
        )

        x_r6, hs_r6, ho_r6, crit_r6, snaps_r6 = trunk.forward_packed_tensors(
            x_packed,
            cu,
            cls_tok,
            cls_dst,
            ek_packed,
            opt_mask,
            is_combat,
            max_len,
            n_steps=6,
            return_all_steps=True,
        )
        assert torch.isfinite(x_r6).all()
        assert torch.isfinite(hs_r6).all()
        assert torch.isfinite(ho_r6).all()
        assert torch.isfinite(crit_r6.pred_dp).all()
        d1_r6 = float(snaps_r6[0].step_delta_norm.item())
        d4_r6 = float(snaps_r6[3].step_delta_norm.item())
        d6_r6 = float(snaps_r6[5].step_delta_norm.item())
        assert d4_r6 < d1_r6 and d6_r6 < d1_r6, (
            f"Expected smooth Banach contraction when extrapolating to R=6: "
            f"d1={d1_r6:.5f}, d4={d4_r6:.5f}, d6={d6_r6:.5f}"
        )
        rms_r6 = float(x_r6.float().pow(2).mean().sqrt().item())
        assert 0.1 < rms_r6 < 10.0, f"Unbounded RMS at extrapolated R=6: {rms_r6}"

    assert _sha256_params(trunk) == sha_frozen
