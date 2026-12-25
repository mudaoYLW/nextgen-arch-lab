"""Unit & Verification Tests for Recurrent-Depth / Latent CoT Entity Trunk (`RecurrentDepthEntityTrunk`).

Verifies:
  1. Parameter budget parity (`RecurrentDepthEntityTrunk` vs 4 standard `GatedEntityBlock`s + `RMSNorm`
     within `< 2%` on both `PRESET_1M` and `PRESET_2M`, plus 3-block `n_core=1` budget for `TriMemory`
     pairing, and ZERO extra parameters across `R = 1, 2, 3, 4, 6, 8`).
  2. Exact `forward_dense` == `forward_packed` parity (`< 1e-4` in FP32, forward AND backward grads!)
     across `R = 1, 2, 3, 4` with `K_think = 4` (and `K_think = 0`, non-zero `think_proj`, both
     `[B, T]` and `[B, 1, 1, T]` masks) on real `sts2_rs` mixed combat + OOC batches.
  3. Strict `no-SL` `PRIV` isolation (`0.00e+00` exact diff on trunk & policy logits when corrupting
     all PRIV tensors) and exact `x_res` `[N, D]` alignment with `pb.h_dst` for `ValueModule`.
  4. Gradient flow into `prelude`, `core[0]`, `core[1]`, `coda`, `norm`, `core_in_norm`,
     `think_tokens`, `anchor_alpha`, and `think_proj` under BOTH full BPTT and truncated BPTT
     (`R = 4, bptt_steps = 2`), plus exact truncation semantics check.
  5. Extrapolation stability up to `R = 8` (and `R = 12`): finite outputs, tightly bounded RMS norms,
     well-formed `forward_packed_with_trace` `delta_r` convergence dynamics, and stochastic depth
     sampler distribution accuracy across Torch/NumPy/stdlib RNGs.
  6. `bf16` autocast safety (QK-Norm `.to(v.dtype)` + `index_copy` dtype parity) and strict Varlen
     FlashAttention contract verification via mocked `varlen_attn`.
  7. `torch.compile(fullgraph=False)` and `torch._dynamo.explain` graph-break cleanliness
     (`graph_count == 1`, zero breaks!) and bounded `dynamic=True` recompilations on `forward_packed`.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import random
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
import torch.nn.functional as F

from ppo.e2e import net as e2e_net

from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_batch, toks_to_row_batch
from ruleshift.sts2.fast_trainer import PRESET_1M, PRESET_2M
from ruleshift.sts2.model import GatedEntityBlock, build_spire_model
from ruleshift.sts2.packed_model import embed_packed_sparse, value_forward_packed
from ruleshift.sts2.packed_types import compact_packed_to_gpu, row_batch_to_compact_packed
from ruleshift.sts2 import recurrent_cot as rcot
from ruleshift.sts2.recurrent_cot import (
    RecurrentDepthConfig,
    RecurrentDepthEntityTrunk,
    compute_packed_think_indices,
    scatter_packed_opts,
)


def _collect_mixed_real_toks(
    n_envs: int = 4,
    steps: int = 8,
    seed_base: int = 31415,
) -> tuple[list, list[list]]:
    """Collect real `sts2_rs` decisions guaranteed to contain BOTH combat and OOC rows."""
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, _ = vec.reset()
        rng = np.random.default_rng(77)
        per_step: list[list] = []
        combat_toks = []
        ooc_toks = []
        for _ in range(steps):
            step_list = [toks[i] for i in range(n_envs)]
            per_step.append(step_list)
            for tk in step_list:
                if tk.is_combat:
                    combat_toks.append(tk)
                else:
                    ooc_toks.append(tk)
            acts = np.asarray(
                [int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)],
                dtype=np.int64,
            )
            toks, _, _, _, _, _ = vec.step(acts)

        # Keep stepping if needed until we have both combat and OOC samples
        extra = 0
        while (len(combat_toks) < 4 or len(ooc_toks) < 4) and extra < 20:
            step_list = [toks[i] for i in range(n_envs)]
            for tk in step_list:
                if tk.is_combat:
                    combat_toks.append(tk)
                else:
                    ooc_toks.append(tk)
            acts = np.asarray(
                [int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)],
                dtype=np.int64,
            )
            toks, _, _, _, _, _ = vec.step(acts)
            extra += 1

        assert len(combat_toks) >= 2 and len(ooc_toks) >= 2, (
            f"Expected mixed combat+OOC tokens, got combat={len(combat_toks)}, ooc={len(ooc_toks)}"
        )
        mixed = combat_toks[:4] + ooc_toks[:4]
        return mixed, per_step
    finally:
        vec.close()


def _toks_to_dense_and_packed(toks: list, device: str = "cpu"):
    rb = toks_to_row_batch(toks)
    tb = e2e_net.to_batch(rb, device)
    cph = row_batch_to_compact_packed(rb)
    pb = compact_packed_to_gpu(cph, device, opt_buckets=e2e_net.OPT_BUCKETS, pin=False)
    return rb, tb, pb


def _build_1m_embed_model(seed: int = 42):
    return build_spire_model("lv6", seed=seed, **PRESET_1M).eval()


# =============================================================================
# Test 1: Parameter Budget Parity & Zero-Param Depth Scaling
# =============================================================================


@pytest.mark.parametrize(
    "preset_name,preset",
    [("1m", PRESET_1M), ("2m", PRESET_2M)],
)
def test_parameter_budget_parity_vs_4_static_blocks(preset_name: str, preset: dict[str, int]) -> None:
    d = preset["dim"]
    h = preset["n_heads"]
    ffn = preset["ffn"]

    static_blocks = nn.ModuleList(
        GatedEntityBlock(d, h, ffn, qk_norm=True, attn_gate=True) for _ in range(4)
    )
    static_norm = nn.RMSNorm(d)
    n_static_4 = sum(p.numel() for p in static_blocks.parameters()) + sum(
        p.numel() for p in static_norm.parameters()
    )

    trunk_4 = RecurrentDepthEntityTrunk(
        dim=d, n_heads=h, ffn=ffn, qk_norm=True, attn_gate=True, n_core=2, k_think=4
    )
    n_rec_4 = trunk_4.num_parameters()
    rel_diff_4 = abs(n_rec_4 - n_static_4) / n_static_4
    assert rel_diff_4 < 0.02, (
        f"[{preset_name}] 4-block parity exceeded 2%: rec={n_rec_4}, static={n_static_4}, "
        f"rel={rel_diff_4:.4%}"
    )

    # Breakdown sums identically to total
    bd = trunk_4.param_breakdown()
    assert bd["total"] == n_rec_4
    assert bd["prelude"] + bd["core"] + bd["coda"] + bd["norm"] + bd["recurrent_adapters"] == n_rec_4

    # Also check 3-block (n_core=1) variant for pairing with TriMemoryRunLayer (~305K-325K on 1M!)
    static_3 = nn.ModuleList(
        GatedEntityBlock(d, h, ffn, qk_norm=True, attn_gate=True) for _ in range(3)
    )
    n_static_3 = sum(p.numel() for p in static_3.parameters()) + sum(
        p.numel() for p in static_norm.parameters()
    )
    trunk_3 = RecurrentDepthEntityTrunk(
        dim=d, n_heads=h, ffn=ffn, qk_norm=True, attn_gate=True, n_core=1, k_think=4
    )
    n_rec_3 = trunk_3.num_parameters()
    rel_diff_3 = abs(n_rec_3 - n_static_3) / n_static_3
    assert rel_diff_3 < 0.02, (
        f"[{preset_name}] 3-block parity exceeded 2%: rec={n_rec_3}, static={n_static_3}, "
        f"rel={rel_diff_3:.4%}"
    )
    if preset_name == "1m":
        assert 305_000 <= n_rec_3 <= 325_000, f"1M 3-block trunk {n_rec_3} outside 305K-325K"

    # Changing thinking depth R adds ZERO parameters!
    sd_keys = list(trunk_4.state_dict().keys())
    for r in (1, 2, 3, 4, 6, 8):
        trunk_4.set_eval_steps(r)
        assert trunk_4.num_parameters() == n_rec_4
        assert list(trunk_4.state_dict().keys()) == sd_keys


# =============================================================================
# Test 2: Exact `forward_dense` == `forward_packed` Parity (`< 1e-4`, FP32)
# =============================================================================


@pytest.mark.parametrize("n_steps", (1, 2, 3, 4))
@pytest.mark.parametrize("k_think", (4, 0))
def test_dense_vs_packed_exact_parity_real_sts2_mixed(n_steps: int, k_think: int) -> None:
    torch.manual_seed(123 + n_steps * 17 + k_think)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=41000)
    _, tb, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    assert pb.is_combat.any() and (~pb.is_combat).any(), "Batch must mix combat and OOC!"

    embed_model = _build_1m_embed_model(seed=11)
    with torch.no_grad():
        x_dense_in = embed_model.embed(
            tb.cat, tb.cont, tb.sec, tb.pool_t, tb.pool_ok, tb.pool_cnt, priv=False
        )
        x_packed_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
    assert float((x_dense_in[~tb.pad] - x_packed_in).abs().max().item()) < 1e-5

    trunk = RecurrentDepthEntityTrunk(
        dim=PRESET_1M["dim"],
        n_heads=PRESET_1M["n_heads"],
        ffn=PRESET_1M["ffn"],
        qk_norm=True,
        attn_gate=True,
        n_core=2,
        k_think=k_think,
    ).eval()
    # Non-zero think_proj weights so we verify the residual projection path too!
    if trunk.think_proj is not None:
        with torch.no_grad():
            trunk.think_proj.normal_(0.0, 0.05)

    # Test both 2D (~tb.pad) and 4D ((~tb.pad)[:, None, None, :]) keep_mask formats
    keep_2d = ~tb.pad
    keep_4d = keep_2d[:, None, None, :]

    with torch.no_grad():
        x_d, hs_d, ho_d, ht_d = trunk.forward_dense(
            x_dense_in, keep_4d, tb.cls_pos, n_steps=n_steps, return_think=True
        )
        x_d2, hs_d2, ho_d2 = trunk.forward_dense(
            x_dense_in, keep_2d, tb.cls_pos, n_steps=n_steps, return_think=False
        )
        assert float((x_d - x_d2).abs().max().item()) == 0.0
        assert float((hs_d - hs_d2).abs().max().item()) == 0.0
        assert float((ho_d - ho_d2).abs().max().item()) == 0.0

        x_p, hs_p, ho_p, ht_p = trunk.forward_packed(
            x_packed_in, pb, n_steps=n_steps, attn_mode="auto", return_think=True
        )
        x_tr, hs_tr, ho_tr, trace = trunk.forward_packed_with_trace(
            x_packed_in, pb, n_steps=n_steps, attn_mode="auto"
        )

    # Exact shapes
    assert x_p.shape == (pb.cat.shape[0], PRESET_1M["dim"])
    assert hs_p.shape == (pb.n_real, PRESET_1M["dim"])
    assert ho_p.shape == (pb.cls_tok.shape[0], PRESET_1M["dim"])
    assert ht_p.shape == (pb.n_real, PRESET_1M["dim"])

    # Dense vs Packed numerical parity (< 1e-4 in FP32)
    err_x = float((x_d[keep_2d] - x_p).abs().max().item())
    err_hs = float((hs_d - hs_p).abs().max().item())
    err_ho = float((ho_d[tb.opt_mask] - ho_p).abs().max().item())
    err_ho_dense = float((ho_d[tb.opt_mask] - scatter_packed_opts(ho_p, pb)[tb.opt_mask]).abs().max().item())
    err_ht = float((ht_d - ht_p).abs().max().item())

    assert err_x < 1e-4, f"R={n_steps} K={k_think} x_res diff={err_x}"
    assert err_hs < 1e-4, f"R={n_steps} K={k_think} h_state diff={err_hs}"
    assert err_ho < 1e-4, f"R={n_steps} K={k_think} h_opts diff={err_ho}"
    assert err_ho_dense < 1e-4, f"R={n_steps} K={k_think} scatter h_opts diff={err_ho_dense}"
    assert err_ht < 1e-4, f"R={n_steps} K={k_think} h_think diff={err_ht}"

    # forward_packed_with_trace is bit-identical to forward_packed
    assert float((x_p - x_tr).abs().max().item()) == 0.0
    assert float((hs_p - hs_tr).abs().max().item()) == 0.0
    assert float((ho_p - ho_tr).abs().max().item()) == 0.0
    assert float((ht_p - trace["h_think"]).abs().max().item()) == 0.0


def test_dense_vs_packed_backward_grad_parity() -> None:
    torch.manual_seed(321)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=41100)
    _, tb, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=17)

    with torch.no_grad():
        x_d0 = embed_model.embed(
            tb.cat, tb.cont, tb.sec, tb.pool_t, tb.pool_ok, tb.pool_cnt, priv=False
        )
        x_p0 = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )

    trunk_d = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).train()
    if trunk_d.think_proj is not None:
        with torch.no_grad():
            trunk_d.think_proj.normal_(0.0, 0.05)
    trunk_p = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).train()
    trunk_p.load_state_dict(trunk_d.state_dict())

    keep_2d = ~tb.pad
    w_x = torch.randn_like(x_p0)
    w_hs = torch.randn((pb.n_real, 96))
    w_ho = torch.randn((pb.cls_tok.shape[0], 96))

    # Truncated BPTT (R=4, bptt_steps=2) gradient parity!
    xd_in = x_d0.clone().requires_grad_(True)
    xp_in = x_p0.clone().requires_grad_(True)

    x_d, hs_d, ho_d = trunk_d.forward_dense(xd_in, keep_2d, tb.cls_pos, n_steps=4, bptt_steps=2)
    x_p, hs_p, ho_p = trunk_p.forward_packed(xp_in, pb, n_steps=4, bptt_steps=2)

    loss_d = (x_d[keep_2d] * w_x).mean() + (hs_d * w_hs).mean() + (ho_d[tb.opt_mask] * w_ho).mean()
    loss_p = (x_p * w_x).mean() + (hs_p * w_hs).mean() + (ho_p * w_ho).mean()
    loss_d.backward()
    loss_p.backward()

    assert xd_in.grad is not None and xp_in.grad is not None
    in_grad_err = float((xd_in.grad[keep_2d] - xp_in.grad).abs().max().item())
    assert in_grad_err < 1e-4, f"Input grad parity err={in_grad_err}"

    for (name, pd), (_, pp) in zip(
        trunk_d.named_parameters(), trunk_p.named_parameters(), strict=True
    ):
        assert pd.grad is not None and pp.grad is not None, f"Missing grad for {name}"
        g_err = float((pd.grad - pp.grad).abs().max().item())
        assert g_err < 1e-4, f"Param grad parity mismatch on {name}: {g_err}"


# =============================================================================
# Test 3: Strict `PRIV` Isolation (`0.00e+00`) & `x_res` / `pb.h_dst` Alignment
# =============================================================================


def test_strict_priv_isolation_and_value_module_alignment() -> None:
    torch.manual_seed(777)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=10, seed_base=42000)
    _, _, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    assert pb.is_combat.any() and (~pb.is_combat).any()
    assert pb.pcat.shape[0] > 0, "Expected non-empty PRIV tokens in real sts2_rs batch"

    model = _build_1m_embed_model(seed=23)
    trunk = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).eval()
    if trunk.think_proj is not None:
        with torch.no_grad():
            trunk.think_proj.normal_(0.0, 0.05)

    # Corrupt EVERY PRIV field dramatically while keeping honest fields untouched
    pb_corrupt = replace(
        pb,
        pcat=torch.zeros_like(pb.pcat),
        pcont=torch.randn_like(pb.pcont) * 50.0 + 17.0,
        psec=torch.zeros_like(pb.psec),
        ppool_vid=torch.zeros_like(pb.ppool_vid),
        ppool_w=torch.zeros_like(pb.ppool_w),
    )

    with torch.no_grad():
        for r in (1, 2, 4):
            x_emb_a = embed_packed_sparse(
                model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
            )
            x_emb_b = embed_packed_sparse(
                model,
                pb_corrupt.cat,
                pb_corrupt.cont,
                pb_corrupt.sec,
                pb_corrupt.pool_tok,
                pb_corrupt.pool_vid,
                pb_corrupt.pool_w,
                priv=False,
            )
            x_res_a, hs_a, ho_a = trunk.forward_packed(x_emb_a, pb, n_steps=r)
            x_res_b, hs_b, ho_b = trunk.forward_packed(x_emb_b, pb_corrupt, n_steps=r)

            # Exact shape & pb.h_dst alignment (thinking tokens stripped!)
            assert x_res_a.shape == (pb.cat.shape[0], 96)
            assert pb.h_dst.shape == (x_res_a.shape[0],)

            # Exact 0.00e+00 PRIV isolation on trunk outputs
            assert float((x_res_a - x_res_b).abs().max().item()) == 0.0
            assert float((hs_a - hs_b).abs().max().item()) == 0.0
            assert float((ho_a - ho_b).abs().max().item()) == 0.0

            # Exact 0.00e+00 PRIV isolation through downstream PolicyHeads
            e_kind = model.kind(pb.cls_kind)
            row = pb.cls_row
            zc_a = model.head_combat.forward_packed(ho_a, hs_a, e_kind, row)
            zo_a = model.head_ooc.forward_packed(ho_a, hs_a, e_kind, row)
            logits_a = torch.where(pb.is_combat[row], zc_a, zo_a)

            zc_b = model.head_combat.forward_packed(ho_b, hs_b, e_kind, row)
            zo_b = model.head_ooc.forward_packed(ho_b, hs_b, e_kind, row)
            logits_b = torch.where(pb_corrupt.is_combat[row], zc_b, zo_b)
            assert float((logits_a - logits_b).abs().max().item()) == 0.0

        # Verify ValueModule consumes x_res cleanly using pb.h_dst and DOES see PRIV!
        # Give value heads non-zero weights (default spire-mentor value heads are zero-init)
        model.value.v_combat.weight.normal_(0.0, 0.1)
        model.value.v_run.weight.normal_(0.0, 0.1)
        e_priv_a = embed_packed_sparse(
            model, pb.pcat, pb.pcont, pb.psec, pb.ppool_tok, pb.ppool_vid, pb.ppool_w, priv=True
        )
        e_priv_b = embed_packed_sparse(
            model,
            pb_corrupt.pcat,
            pb_corrupt.pcont,
            pb_corrupt.psec,
            pb_corrupt.ppool_tok,
            pb_corrupt.ppool_vid,
            pb_corrupt.ppool_w,
            priv=True,
        )
        vc_a, vr_a = value_forward_packed(model.value, x_res_a, e_priv_a, pb)
        vc_b, vr_b = value_forward_packed(model.value, x_res_b, e_priv_b, pb_corrupt)
        assert torch.isfinite(vc_a).all() and torch.isfinite(vr_a).all()
        assert torch.isfinite(vc_b).all() and torch.isfinite(vr_b).all()
        val_diff = float(((vc_a - vc_b).abs().max() + (vr_a - vr_b).abs().max()).item())
        assert val_diff > 1e-4, f"ValueModule should depend on PRIV, got diff={val_diff}"


def test_compute_packed_think_indices_including_zero_length_dummy_row() -> None:
    cu = torch.tensor([0, 2, 2, 5, 6], dtype=torch.int32)
    cu_aug, orig_idx, think_idx = compute_packed_think_indices(cu, n_tok=6, k_think=4)
    assert cu_aug.dtype == torch.int32
    assert torch.equal(cu_aug, torch.tensor([0, 6, 10, 17, 22], dtype=torch.int32))
    assert torch.equal(orig_idx, torch.tensor([0, 1, 10, 11, 12, 17], dtype=torch.long))
    assert think_idx.shape == (4, 4)
    # Union of orig_idx and think_idx must be an exact disjoint permutation of [0, 22)
    all_idx = torch.cat([orig_idx, think_idx.reshape(-1)], dim=0)
    assert torch.equal(all_idx.sort().values, torch.arange(22, dtype=torch.long))


# =============================================================================
# Test 4: Gradient Flow Under Full BPTT AND Truncated BPTT (`R=4, bptt_steps=2`)
# =============================================================================


@pytest.mark.parametrize("bptt_steps", (None, 4, 2))
def test_gradient_flow_full_and_truncated_bptt(bptt_steps: int | None) -> None:
    torch.manual_seed(555)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=43000)
    _, _, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=31)
    with torch.no_grad():
        x_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )

    trunk = RecurrentDepthEntityTrunk(
        dim=96, n_heads=3, ffn=192, n_core=2, k_think=4, bptt_steps=bptt_steps
    ).train()

    x_emb = x_in.clone().requires_grad_(True)
    x_res, h_state, h_opts = trunk.forward_packed(x_emb, pb, n_steps=4, bptt_steps=bptt_steps)
    loss = (x_res.pow(2).mean()) + (h_state.pow(2).mean()) + (h_opts.pow(2).mean())
    loss.backward()

    assert x_emb.grad is not None and torch.isfinite(x_emb.grad).all()
    assert float(x_emb.grad.abs().max().item()) > 0.0

    # Verify EVERY key component gets finite, strictly non-zero gradients on step 1!
    component_checks = {
        "prelude": list(trunk.prelude.parameters()),
        "core[0]": list(trunk.core[0].parameters()),
        "core[1]": list(trunk.core[1].parameters()),
        "coda": list(trunk.coda.parameters()),
        "norm": list(trunk.norm.parameters()),
        "core_in_norm": list(trunk.core_in_norm.parameters()),
        "think_tokens": [trunk.think_tokens],
        "anchor_alpha": [trunk.anchor_alpha],
        "think_proj": [trunk.think_proj],
    }
    for comp_name, params in component_checks.items():
        for p in params:
            assert p is not None and p.grad is not None, f"Missing grad in {comp_name} (bptt={bptt_steps})"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {comp_name} (bptt={bptt_steps})"
        max_g = max(float(p.grad.abs().max().item()) for p in params if p is not None and p.grad is not None)
        assert max_g > 0.0, f"Zero grad in {comp_name} (bptt={bptt_steps})"


def test_truncated_bptt_semantics_exact_forward_and_actual_truncation() -> None:
    torch.manual_seed(666)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=43500)
    _, _, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=37)
    with torch.no_grad():
        x_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )

    trunk_full = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4, bptt_steps=None).train()
    trunk_trunc = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4, bptt_steps=2).train()
    trunk_trunc.load_state_dict(trunk_full.state_dict())

    w_hs = torch.randn((pb.n_real, 96))
    w_ho = torch.randn((pb.cls_tok.shape[0], 96))

    # At R=4: forward outputs must be bit-identical, while core grads must differ (proof of truncation!)
    x_f, hs_f, ho_f = trunk_full.forward_packed(x_in, pb, n_steps=4, bptt_steps=None)
    x_t, hs_t, ho_t = trunk_trunc.forward_packed(x_in, pb, n_steps=4, bptt_steps=2)
    assert float((x_f - x_t).abs().max().item()) == 0.0
    assert float((hs_f - hs_t).abs().max().item()) == 0.0
    assert float((ho_f - ho_t).abs().max().item()) == 0.0

    ((hs_f * w_hs).mean() + (ho_f * w_ho).mean()).backward()
    ((hs_t * w_hs).mean() + (ho_t * w_ho).mean()).backward()
    assert trunk_full.core[0].qkv.weight.grad is not None and trunk_trunc.core[0].qkv.weight.grad is not None
    core_grad_diff = float(
        (trunk_full.core[0].qkv.weight.grad - trunk_trunc.core[0].qkv.weight.grad).abs().max().item()
    )
    assert core_grad_diff > 1e-6, "Truncated BPTT (R=4, bptt=2) should truncate earlier loops' core gradients"

    # At R=2: bptt_steps=2 == full BPTT bit-for-bit!
    trunk_full.zero_grad(set_to_none=True)
    trunk_trunc.zero_grad(set_to_none=True)
    _, hs_f2, ho_f2 = trunk_full.forward_packed(x_in, pb, n_steps=2, bptt_steps=None)
    _, hs_t2, ho_t2 = trunk_trunc.forward_packed(x_in, pb, n_steps=2, bptt_steps=2)
    ((hs_f2 * w_hs).mean() + (ho_f2 * w_ho).mean()).backward()
    ((hs_t2 * w_hs).mean() + (ho_t2 * w_ho).mean()).backward()
    for (name, pf), (_, pt) in zip(
        trunk_full.named_parameters(), trunk_trunc.named_parameters(), strict=True
    ):
        assert pf.grad is not None and pt.grad is not None
        assert float((pf.grad - pt.grad).abs().max().item()) == 0.0, f"Mismatch at R=2 on {name}"


# =============================================================================
# Test 5: Extrapolation Stability (`R = 1..8, 12`), Trace Deltas & Depth Sampler
# =============================================================================


def test_extrapolation_stability_and_convergence_trace_up_to_r12() -> None:
    torch.manual_seed(888)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=44000)
    _, _, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=41)
    with torch.no_grad():
        x_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )

    trunk = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).eval()
    rms_by_r: dict[int, float] = {}

    with torch.no_grad():
        for r in (1, 2, 3, 4, 6, 8, 12):
            x_res, h_state, h_opts, trace = trunk.forward_packed_with_trace(x_in, pb, n_steps=r)
            assert torch.isfinite(x_res).all(), f"Non-finite x_res at R={r}"
            assert torch.isfinite(h_state).all(), f"Non-finite h_state at R={r}"
            assert torch.isfinite(h_opts).all(), f"Non-finite h_opts at R={r}"
            assert torch.isfinite(trace["h_think"]).all(), f"Non-finite h_think at R={r}"

            assert trace["n_steps"] == r
            assert trace["k_think"] == 4
            assert len(trace["deltas"]) == r
            assert set(trace["delta_r"].keys()) == set(range(1, r + 1))
            assert len(trace["rms_norms"]) == r + 1
            assert all(np.isfinite(d) and d >= 0.0 for d in trace["deltas"])
            assert all(0.2 < nrm < 10.0 for nrm in trace["rms_norms"]), (
                f"Unbounded internal RMS norms at R={r}: {trace['rms_norms']}"
            )
            rms_out = float(x_res.float().pow(2).mean().sqrt().item())
            assert 0.2 < rms_out < 10.0, f"Unbounded x_res RMS={rms_out} at R={r}"
            rms_by_r[r] = rms_out

            if r == 8:
                # Input-anchored step-invariant recurrence should contract smoothly with depth!
                assert trace["deltas"][-1] < trace["deltas"][0], (
                    f"Expected contracting deltas at R=8, got {trace['deltas']}"
                )

    # Norms stay tightly bounded across 12x depth sweep (zero explosion / zero collapse!)
    ratio = max(rms_by_r.values()) / min(rms_by_r.values())
    assert ratio < 2.5, f"Output RMS drifted too much across R=1..12: {rms_by_r}"


def test_stochastic_depth_sampler_all_rng_types() -> None:
    trunk = RecurrentDepthEntityTrunk(
        dim=96,
        n_heads=3,
        ffn=192,
        train_steps_choices=(1, 2, 3),
        train_steps_probs=(0.25, 0.50, 0.25),
    )
    # 1. Torch Generator
    g_torch = torch.Generator().manual_seed(2026)
    samples_t = [trunk.sample_train_steps(g_torch) for _ in range(2000)]
    assert set(samples_t) == {1, 2, 3}
    assert abs(samples_t.count(2) / 2000 - 0.50) < 0.05
    assert abs(samples_t.count(1) / 2000 - 0.25) < 0.05

    # 2. NumPy Generator
    g_np = np.random.default_rng(2026)
    samples_np = [trunk.sample_train_steps(g_np) for _ in range(2000)]
    assert set(samples_np) == {1, 2, 3}
    assert abs(samples_np.count(2) / 2000 - 0.50) < 0.05

    # 3. Stdlib random.Random
    g_py = random.Random(2026)
    samples_py = [trunk.sample_train_steps(g_py) for _ in range(400)]
    assert set(samples_py) == {1, 2, 3}

    # 4. Default None RNG
    torch.manual_seed(99)
    assert trunk.sample_train_steps() in (1, 2, 3)


# =============================================================================
# Test 6: `bf16` Autocast Safety & Varlen FlashAttention Contract Verification
# =============================================================================


def test_bf16_autocast_and_varlen_flash_attn_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(909)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=45000)
    _, tb, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=43)

    trunk = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).train()
    if trunk.think_proj is not None:
        with torch.no_grad():
            trunk.think_proj.normal_(0.0, 0.05)

    # 6a. Real CPU bf16 autocast forward + backward on BOTH dense and packed
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        x_d_in = embed_model.embed(
            tb.cat, tb.cont, tb.sec, tb.pool_t, tb.pool_ok, tb.pool_cnt, priv=False
        )
        x_p_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        x_d, hs_d, ho_d = trunk.forward_dense(x_d_in, ~tb.pad, tb.cls_pos, n_steps=3, bptt_steps=2)
        x_p, hs_p, ho_p = trunk.forward_packed(x_p_in, pb, n_steps=3, bptt_steps=2, attn_mode="pad")

    assert torch.isfinite(x_d).all() and torch.isfinite(hs_d).all() and torch.isfinite(ho_d).all()
    assert torch.isfinite(x_p).all() and torch.isfinite(hs_p).all() and torch.isfinite(ho_p).all()
    # BF16 rounding tolerance (< 3e-2) between dense and packed
    assert float((hs_d.float() - hs_p.float()).abs().max().item()) < 3e-2
    assert float((ho_d[tb.opt_mask].float() - ho_p.float()).abs().max().item()) < 3e-2
    (hs_p.float().pow(2).mean() + ho_p.float().pow(2).mean()).backward()
    assert trunk.think_tokens is not None and trunk.think_tokens.grad is not None
    assert torch.isfinite(trunk.think_tokens.grad).all()

    # 6b. Strict Varlen FlashAttention contract check (simulates Ampere+ CUDA bf16 varlen_attn!)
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
        # Compute exact padded SDPA reference for those packed rows
        row, col, keep = rcot._pad_self_attn_indices_safe(cu_q, max_q, q.shape[0])
        return rcot._pad_self_attn_run(q, k, v, row, col, keep, cu_q.shape[0] - 1, max_q)

    monkeypatch.setattr(rcot, "_varlen_attn", _mock_varlen_attn)
    trunk.eval()
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        x_p_in = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        x_pad, hs_pad, ho_pad = trunk.forward_packed(x_p_in, pb, n_steps=3, attn_mode="pad")
        x_var, hs_var, ho_var = trunk.forward_packed(x_p_in, pb, n_steps=3, attn_mode="varlen")

    # 1 prelude + 3 * 2 core + 1 coda = 8 varlen calls!
    assert len(calls) == 8, f"Expected 8 varlen_attn calls (1 + 2*3 + 1), got {len(calls)}"
    # Prelude sees N tokens; Core+Coda see N + B * K_think tokens
    n_orig = int(pb.cat.shape[0])
    n_aug = n_orig + pb.n_real * 4
    assert calls[0][1] == n_orig and calls[0][3] == pb.max_len
    for c in calls[1:]:
        assert c[1] == n_aug and c[3] == pb.max_len + 4
    assert float((x_pad.float() - x_var.float()).abs().max().item()) == 0.0
    assert float((hs_pad.float() - hs_var.float()).abs().max().item()) == 0.0
    assert float((ho_pad.float() - ho_var.float()).abs().max().item()) == 0.0


# =============================================================================
# Test 7: `torch.compile(fullgraph=False)` & `torch._dynamo.explain` Cleanliness
# =============================================================================


def test_dynamo_explain_and_torch_compile_cleanliness_on_forward_packed() -> None:
    torch.manual_seed(1024)
    _, per_step = _collect_mixed_real_toks(n_envs=4, steps=6, seed_base=46000)
    embed_model = _build_1m_embed_model(seed=53)
    trunk = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).eval()
    if trunk.think_proj is not None:
        with torch.no_grad():
            trunk.think_proj.normal_(0.0, 0.05)

    pbs = []
    xs = []
    with torch.no_grad():
        for step_toks in per_step:
            _, _, pb = _toks_to_dense_and_packed(step_toks, "cpu")
            x_in = embed_packed_sparse(
                embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
            )
            pbs.append(pb)
            xs.append(x_in)

    # 7a. ZERO Dynamo graph breaks on forward_packed (eval R=2, attn_mode="auto" AND train T-BPTT R=4, bptt=2!)
    def _eval_fn(x_emb, pb):
        return trunk.forward_packed(x_emb, pb, n_steps=2, attn_mode="auto")

    torch._dynamo.reset()
    expl_eval = torch._dynamo.explain(_eval_fn)(xs[0], pbs[0])
    assert expl_eval.graph_count == 1, (
        f"Expected 1 clean graph in eval forward_packed, got {expl_eval.graph_count}: "
        f"{expl_eval.break_reasons}"
    )
    assert len(expl_eval.break_reasons) == 0, f"Unexpected Dynamo breaks: {expl_eval.break_reasons}"

    trunk.train()

    def _train_tbptt_fn(x_emb, pb):
        return trunk.forward_packed(x_emb, pb, n_steps=4, bptt_steps=2, attn_mode="auto")

    torch._dynamo.reset()
    expl_train = torch._dynamo.explain(_train_tbptt_fn)(xs[0], pbs[0])
    assert expl_train.graph_count == 1, (
        f"Expected 1 clean graph in train T-BPTT forward_packed, got {expl_train.graph_count}: "
        f"{expl_train.break_reasons}"
    )
    assert len(expl_train.break_reasons) == 0, f"Unexpected train Dynamo breaks: {expl_train.break_reasons}"

    # 7b. `torch.compile(fullgraph=False, dynamic=True)` across 6 real varying-shape STS2 steps!
    trunk.eval()
    compile_calls = [0]

    def _counting_backend(gm, example_inputs):
        compile_calls[0] += 1
        return gm.forward

    torch._dynamo.reset()
    compiled_fn = torch.compile(
        _eval_fn, fullgraph=False, dynamic=True, backend=_counting_backend
    )
    with torch.no_grad():
        for step_idx, (x_in, pb) in enumerate(zip(xs, pbs, strict=True)):
            x_ref, hs_ref, ho_ref = _eval_fn(x_in, pb)
            x_cmp, hs_cmp, ho_cmp = compiled_fn(x_in, pb)
            assert float((x_ref - x_cmp).abs().max().item()) < 1e-5, f"step {step_idx} x_res diff"
            assert float((hs_ref - hs_cmp).abs().max().item()) < 1e-5, f"step {step_idx} h_state diff"
            assert float((ho_ref - ho_cmp).abs().max().item()) < 1e-5, f"step {step_idx} h_opts diff"

    # Dynamic compilation stays bounded across varying N, C, max_len shapes
    assert compile_calls[0] <= 3, f"Too many recompilations ({compile_calls[0]}) over {len(xs)} steps"


def test_bucketed_dummy_tail_cuda_graph_isolation() -> None:
    """Verify `forward_packed_tensors` matches unpadded `forward_packed` under extreme dummy-tail padding."""
    from ruleshift.sts2.cuda_graph_rollout import pad_sparse_packed_to_bucket

    torch.manual_seed(2048)
    mixed_toks, _ = _collect_mixed_real_toks(n_envs=4, steps=8, seed_base=47000)
    _, _, pb = _toks_to_dense_and_packed(mixed_toks, "cpu")
    embed_model = _build_1m_embed_model(seed=59)
    trunk = RecurrentDepthEntityTrunk(dim=96, n_heads=3, ffn=192, n_core=2, k_think=4).eval()
    if trunk.think_proj is not None:
        with torch.no_grad():
            trunk.think_proj.normal_(0.0, 0.05)

    n_real_tok = int(pb.cat.shape[0])
    c_real = int(pb.cls_tok.shape[0])
    bpb = pad_sparse_packed_to_bucket(pb, N_b=1024, C_b=256, P_b=512, A_b=32, max_len_b=128)

    with torch.no_grad():
        x_in_ref = embed_packed_sparse(
            embed_model, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        x_in_b = embed_packed_sparse(
            embed_model,
            bpb.cat,
            bpb.cont,
            bpb.sec,
            bpb.pool_tok,
            bpb.pool_vid,
            bpb.pool_w,
            priv=False,
        )
        for r in (1, 3):
            x_ref, hs_ref, ho_ref = trunk.forward_packed(x_in_ref, pb, n_steps=r)
            x_b, hs_b, ho_b = trunk.forward_packed_tensors(
                x_in_b, bpb.cu, bpb.cls_tok, bpb.max_len, n_real=bpb.n_real, n_steps=r
            )
            assert float((x_ref - x_b[:n_real_tok]).abs().max().item()) < 1e-5
            assert float((hs_ref - hs_b).abs().max().item()) < 1e-5
            assert float((ho_ref - ho_b[:c_real]).abs().max().item()) < 1e-5

