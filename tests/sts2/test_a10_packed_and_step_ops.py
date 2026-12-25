"""Unit & Verification Tests for Pad-Free Sparse-Packed Model & Fused Triton Step Ops.

Verifies:
  1. `embed_packed_sparse` equals `SpireE2EModel.embed` (`< 1e-5`, forward + backward grads!)
     on both honest tokens and PRIV tokens (including sparse pools & zero-PRIV edge case).
  2. `forward_step_packed` (both `use_triton_step=False` and `True`, `inplace=True` and `False`)
     equals `SpireE2EModel.forward_step` (`< 1e-4` logits, value, `M_lin`, `epi_haz`) across all
     4 arms (`base`, `lv6`, `gdn`, `a10`) on real `sts2_rs` decisions with resets & non-empty state.
  3. `forward_chunk_packed` (`time_major=True` AND `False`) equals `SpireE2EModel.forward_chunk`
     (`< 1e-4` logits, value, aux, aux_epi, final memory, AND parameter gradients `< 1e-3`!)
     across all 4 arms on real `sts2_rs` decisions with mid-chunk resets & ring-buffer wrap.
  4. Strict `no-SL` PRIV invariance (`0.0` exact logit diff when corrupting all PRIV tensors in
     `SparsePackedBatch`) for both `forward_step_packed` and `forward_chunk_packed`.
  5. Exact CPU parity (`< 1e-5`) of `trimem_step_read`, `trimem_step_write_inplace`,
     `trimem_step_update_state`, and `trimem_forward_step_fused` vs `TriMemoryRunLayer.forward_step`,
     plus `FakeTensorMode` (`register_fake`) verification and offline CUDA PTX compilation check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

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

from ruleshift.sts2.env_pool import SpireVecEnv, toks_to_batch, toks_to_row_batch
from ruleshift.sts2.model import build_spire_model
from ruleshift.sts2.packed_model import (
    compile_packed_trunk,
    embed_packed_sparse,
    forward_chunk_packed,
    forward_step_packed,
)
from ruleshift.sts2.packed_types import (
    compact_packed_to_gpu,
    concat_compact_packed,
    row_batch_to_compact_packed,
    slice_compact_packed,
)
from ruleshift.sts2.triton_step_ops import (
    HAS_TRITON,
    trimem_forward_step_fused,
    trimem_step_read,
    trimem_step_read_op,
    trimem_step_update_state,
    trimem_step_write_inplace,
    trimem_step_write_inplace_op,
)


def _collect_real_toks(n_envs: int, steps: int, seed_base: int = 23456):
    vec = SpireVecEnv(n_envs, character="Ironclad", ascension=0, seed_base=seed_base, n_workers=0)
    try:
        toks, fb = vec.reset()
        rst = np.ones(n_envs, dtype=bool)
        grid = [[] for _ in range(n_envs)]
        fbs, rsts, acts = [], [], []
        rng = np.random.default_rng(13)
        for _ in range(steps):
            for i in range(n_envs):
                grid[i].append(toks[i])
            fbs.append(fb.copy())
            rsts.append(rst.copy())
            a = np.asarray(
                [int(rng.integers(0, toks[i].n_classes)) for i in range(n_envs)],
                dtype=np.int64,
            )
            acts.append(a)
            toks, _, dones, fb, _, _ = vec.step(a)
            rst = dones
        return (
            grid,
            np.stack(fbs, axis=1),
            np.stack(rsts, axis=1),
            np.stack(acts, axis=1),
        )
    finally:
        vec.close()


def _toks_to_sparse_packed(toks, device: str = "cpu", opt_buckets=e2e_net.OPT_BUCKETS):
    rb = toks_to_row_batch(toks)
    cph = row_batch_to_compact_packed(rb)
    return compact_packed_to_gpu(cph, device, opt_buckets=opt_buckets, pin=False)


def _small_kw(seed: int = 42, epi_bank_size: int = 16) -> dict:
    return dict(
        seed=seed,
        dim=96,
        n_heads=3,
        n_layers=4,
        ffn=192,
        num_hidden=128,
        head_hidden=80,
        epi_bank_size=epi_bank_size,
    )


# =============================================================================
# Test 1: `embed_packed_sparse` equals `model.embed` (forward + backward grads!)
# =============================================================================


def test_embed_packed_sparse_matches_dense_forward_and_backward() -> None:
    torch.manual_seed(1)
    # Mix real sts2_rs tokens + synthetic rows with PRIV pools (`ppool=True`) to exercise BOTH paths!
    grid, _, _, _ = _collect_real_toks(n_envs=4, steps=3, seed_base=4100)
    real_toks = [grid[b][t] for b in range(4) for t in range(3)]
    rb_real = toks_to_row_batch(real_toks)
    rb_syn = e2e_net.synthetic_row_batch(6, seed=99, combat_share=0.5, ppool=True)

    for label, rb in (("real_sts2", rb_real), ("synthetic_ppool", rb_syn)):
        tb = e2e_net.to_batch(rb, "cpu")
        cph = row_batch_to_compact_packed(rb)
        pb = compact_packed_to_gpu(cph, "cpu", pin=False)

        m_ref = build_spire_model("a10", **_small_kw(seed=7)).train()
        m_spk = build_spire_model("a10", **_small_kw(seed=7)).train()

        # 1a. Honest embeddings: forward + backward
        x_ref = m_ref.embed(tb.cat, tb.cont, tb.sec, tb.pool_t, tb.pool_ok, tb.pool_cnt, priv=False)
        x_ref_vis = x_ref[~tb.pad]
        x_spk = embed_packed_sparse(
            m_spk, pb.cat, pb.cont, pb.sec, pb.pool_tok, pb.pool_vid, pb.pool_w, priv=False
        )
        assert x_ref_vis.shape == x_spk.shape
        fwd_err = float((x_ref_vis - x_spk).abs().max().item())
        assert fwd_err < 1e-5, f"{label} honest embed fwd diff = {fwd_err}"

        w_loss = torch.randn_like(x_spk)
        (x_ref_vis * w_loss).mean().backward()
        (x_spk * w_loss).mean().backward()
        for pname in (
            "ids.weight",
            "id_gain",
            "pool_gain",
            "small.weight",
            "sec.weight",
            "num.inp.weight",
            "num.inp.bias",
            "num.out.weight",
            "num.out.bias",
        ):
            p_r = dict(m_ref.named_parameters())[pname]
            p_s = dict(m_spk.named_parameters())[pname]
            assert p_r.grad is not None and p_s.grad is not None, f"Missing grad for {pname}"
            g_err = float((p_r.grad - p_s.grad).abs().max().item())
            assert g_err < 1e-5, f"{label} honest embed grad diff on {pname}: {g_err}"

        # 1b. PRIV embeddings: forward + backward
        m_ref.zero_grad(set_to_none=True)
        m_spk.zero_grad(set_to_none=True)
        p_ref = m_ref.embed(
            tb.pcat, tb.pcont, tb.psec, tb.ppool_t, tb.ppool_ok, tb.ppool_cnt, priv=True
        )
        p_ref_vis = p_ref[~tb.ppad]
        p_spk = embed_packed_sparse(
            m_spk, pb.pcat, pb.pcont, pb.psec, pb.ppool_tok, pb.ppool_vid, pb.ppool_w, priv=True
        )
        assert p_ref_vis.shape == p_spk.shape
        if p_spk.shape[0] > 0:
            pfwd_err = float((p_ref_vis - p_spk).abs().max().item())
            assert pfwd_err < 1e-5, f"{label} PRIV embed fwd diff = {pfwd_err}"

            wp_loss = torch.randn_like(p_spk)
            (p_ref_vis * wp_loss).mean().backward()
            (p_spk * wp_loss).mean().backward()
            for pname in ("ids.weight", "priv_id_gain", "small.weight", "sec.weight", "num.inp.weight"):
                p_r = dict(m_ref.named_parameters())[pname]
                p_s = dict(m_spk.named_parameters())[pname]
                assert p_r.grad is not None and p_s.grad is not None
                g_err = float((p_r.grad - p_s.grad).abs().max().item())
                assert g_err < 1e-5, f"{label} PRIV embed grad diff on {pname}: {g_err}"

    # 1c. Zero-PRIV edge case (Np == 0)
    m = build_spire_model("base", **_small_kw(seed=5)).eval()
    empty_out = embed_packed_sparse(
        m,
        torch.zeros((0, m.layout.n_cat), dtype=torch.long),
        torch.zeros((0, m.layout.n_cont), dtype=torch.float32),
        torch.zeros((0,), dtype=torch.long),
        torch.zeros((0,), dtype=torch.long),
        torch.zeros((0,), dtype=torch.long),
        torch.zeros((0,), dtype=torch.float32),
        priv=True,
    )
    assert empty_out.shape == (0, m.cfg.dim)


# =============================================================================
# Test 2: `forward_step_packed` equals `model.forward_step` across all 4 arms
# =============================================================================


@pytest.mark.parametrize("arch", ("base", "lv6", "gdn", "a10"))
def test_forward_step_packed_matches_dense_all_arms(arch: str) -> None:
    torch.manual_seed(22)
    B, L = 3, 12
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=5200)
    # Inject mid-run reset on env 1 at step 6 (after non-empty memory builds up!)
    rsts[1, 6] = True

    m = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=8)).eval()
    # Verify compile_packed_trunk is a safe no-op on CPU and adds ZERO parameters
    n_params_before = m.num_parameters()
    sd_keys_before = list(m.state_dict().keys())
    compile_packed_trunk(m)
    assert m.num_parameters() == n_params_before
    assert list(m.state_dict().keys()) == sd_keys_before

    for s3_val in (1.0, 0.4, 0.0) if arch == "a10" else (1.0,):
        m.set_s3_scale(s3_val)
        st_ref = m.init_memory(B, "cpu")
        st_pk_py = st_ref.clone() if st_ref is not None else None
        st_pk_tr = st_ref.clone() if st_ref is not None else None
        st_pk_oop = st_ref.clone() if st_ref is not None else None

        with torch.no_grad():
            for t in range(L):
                step_toks = [grid[b][t] for b in range(B)]
                tb = toks_to_batch(step_toks, "cpu")
                pb = _toks_to_sparse_packed(step_toks, "cpu")
                fb_t = torch.from_numpy(fbs[:, t])
                rst_t = torch.from_numpy(rsts[:, t])
                act_t = torch.from_numpy(acts[:, t])

                o_ref, st_ref = m.forward_step(tb, fb_t, rst_t, st_ref, compute_value=True, inplace=False)
                st_ref = m.record_step_action(st_ref, o_ref, act_t)

                o_py, st_pk_py = forward_step_packed(
                    m, pb, fb_t, rst_t, st_pk_py, compute_value=True, inplace=True, use_triton_step=False
                )
                st_pk_py = m.record_step_action(st_pk_py, o_py, act_t)

                o_tr, st_pk_tr = forward_step_packed(
                    m, pb, fb_t, rst_t, st_pk_tr, compute_value=True, inplace=True, use_triton_step=True
                )
                st_pk_tr = m.record_step_action(st_pk_tr, o_tr, act_t)

                # Also verify inplace=False does NOT mutate caller state
                snap_M = st_pk_oop.M_lin.clone() if st_pk_oop is not None else None
                o_oop, st_pk_oop_next = forward_step_packed(
                    m, pb, fb_t, rst_t, st_pk_oop, compute_value=True, inplace=False, use_triton_step=True
                )
                if st_pk_oop is not None and snap_M is not None:
                    assert torch.equal(st_pk_oop.M_lin, snap_M), "inplace=False mutated input state!"
                st_pk_oop = m.record_step_action(st_pk_oop_next, o_oop, act_t)

                valid = tb.opt_mask
                assert torch.equal(valid, pb.opt_mask)
                for tag, o_p, st_p in (
                    ("py", o_py, st_pk_py),
                    ("triton", o_tr, st_pk_tr),
                    ("triton_oop", o_oop, st_pk_oop),
                ):
                    logit_err = float((o_ref.logits[valid] - o_p.logits[valid]).abs().max().item())
                    logp_err = float((o_ref.logp[valid] - o_p.logp[valid]).abs().max().item())
                    val_err = float((o_ref.value - o_p.value).abs().max().item())
                    aux_err = float((o_ref.aux_pred[valid] - o_p.aux_pred[valid]).abs().max().item())
                    assert logit_err < 1e-4, f"{arch}/{tag}/s3={s3_val}/t={t} logit diff={logit_err}"
                    assert logp_err < 1e-4, f"{arch}/{tag}/s3={s3_val}/t={t} logp diff={logp_err}"
                    assert val_err < 1e-4, f"{arch}/{tag}/s3={s3_val}/t={t} value diff={val_err}"
                    assert aux_err < 1e-4, f"{arch}/{tag}/s3={s3_val}/t={t} aux diff={aux_err}"
                    if st_ref is not None and st_p is not None:
                        m_err = float((st_ref.M_lin - st_p.M_lin).abs().max().item())
                        assert m_err < 1e-4, f"{arch}/{tag}/t={t} M_lin diff={m_err}"
                        assert torch.equal(st_ref.cur_rid, st_p.cur_rid)
                        if arch == "a10":
                            haz_err = float((st_ref.epi_haz - st_p.epi_haz).abs().max().item())
                            assert haz_err < 1e-4, f"{arch}/{tag}/t={t} epi_haz diff={haz_err}"
                            assert torch.equal(st_ref.epi_rid, st_p.epi_rid)
                            assert torch.equal(st_ref.epi_ptr, st_p.epi_ptr)


# =============================================================================
# Test 3: `forward_chunk_packed` (`time_major=True` & `False`) equals `model.forward_chunk`
#         (forward outputs, final memory, AND parameter gradients `< 1e-3`!)
# =============================================================================


@pytest.mark.parametrize("arch", ("base", "lv6", "gdn", "a10"))
@pytest.mark.parametrize("time_major", (True, False))
def test_forward_chunk_packed_matches_dense_forward_and_backward_all_arms(
    arch: str, time_major: bool
) -> None:
    torch.manual_seed(33)
    B, L = 3, 8
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L + 6, seed_base=6300)

    # Warm up a non-empty init_state over first 6 steps (bank=10 -> wraps mid-chunk!)
    m_warm = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=10)).eval()
    st_init = m_warm.init_memory(B, "cpu")
    with torch.no_grad():
        for t in range(6):
            tb_w = toks_to_batch([grid[b][t] for b in range(B)], "cpu")
            o_w, st_init = m_warm.forward_step(
                tb_w, torch.from_numpy(fbs[:, t]), torch.from_numpy(rsts[:, t]), st_init, compute_value=False
            )
            st_init = m_warm.record_step_action(st_init, o_w, torch.from_numpy(acts[:, t]))

    # Slice next L steps for the chunk, keeping envs 0 & 2 live from warm state and resetting env 1 mid-chunk!
    chunk_grid = [[grid[b][6 + t] for t in range(L)] for b in range(B)]
    chunk_fbs = fbs[:, 6 : 6 + L].copy()
    chunk_rsts = rsts[:, 6 : 6 + L].copy()
    chunk_rsts[:, 0] = False
    chunk_rsts[1, 4] = True
    chunk_acts = acts[:, 6 : 6 + L].copy()

    # Build matching TokenBatch and SparsePackedBatch (exercising concat_compact_packed & slice_compact_packed!)
    if time_major:
        flat_toks = [chunk_grid[b][t] for t in range(L) for b in range(B)]
        step_cphs = [row_batch_to_compact_packed(toks_to_row_batch([chunk_grid[b][t] for b in range(B)])) for t in range(L)]
        cph = concat_compact_packed(step_cphs)
    else:
        flat_toks = [chunk_grid[b][t] for b in range(B) for t in range(L)]
        cph_full = row_batch_to_compact_packed(toks_to_row_batch(flat_toks))
        # Exercise slice_compact_packed + concat_compact_packed round-trip
        cph = concat_compact_packed([slice_compact_packed(cph_full, 0, L), slice_compact_packed(cph_full, L, B * L)])

    tb_flat = toks_to_batch(flat_toks, "cpu")
    pb_flat = compact_packed_to_gpu(cph, "cpu", pin=False)
    assert torch.equal(tb_flat.opt_mask, pb_flat.opt_mask)

    act_t = torch.from_numpy(chunk_acts)
    fb_t = torch.from_numpy(chunk_fbs)
    rst_t = torch.from_numpy(chunk_rsts)

    m_ref = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=10)).train()
    m_spk = build_spire_model(arch, **_small_kw(seed=42, epi_bank_size=10)).train()

    st_r0 = st_init.detach().clone() if st_init is not None else None
    st_s0 = st_init.detach().clone() if st_init is not None else None

    o_ref, st_ref_end = m_ref.forward_chunk(
        tb_flat, B, L, act_t, fb_t, rst_t, st_r0, time_major=time_major
    )
    o_spk, st_spk_end = forward_chunk_packed(
        m_spk, pb_flat, B, L, act_t, fb_t, rst_t, st_s0, time_major=time_major
    )

    valid = tb_flat.opt_mask
    assert float((o_ref.logits[valid] - o_spk.logits[valid]).abs().max().item()) < 1e-4
    assert float((o_ref.logp[valid] - o_spk.logp[valid]).abs().max().item()) < 1e-4
    assert float((o_ref.value - o_spk.value).abs().max().item()) < 1e-4
    assert float((o_ref.v_combat - o_spk.v_combat).abs().max().item()) < 1e-4
    assert float((o_ref.v_run - o_spk.v_run).abs().max().item()) < 1e-4
    assert float((o_ref.aux_pred[valid] - o_spk.aux_pred[valid]).abs().max().item()) < 1e-4
    if arch == "a10":
        assert o_ref.aux_epi_pred is not None and o_spk.aux_epi_pred is not None
        epi_err = float((o_ref.aux_epi_pred[valid] - o_spk.aux_epi_pred[valid]).abs().max().item())
        assert epi_err < 1e-4, f"aux_epi_pred diff={epi_err}"
    else:
        assert o_ref.aux_epi_pred is None and o_spk.aux_epi_pred is None

    if st_ref_end is not None and st_spk_end is not None:
        assert float((st_ref_end.M_lin - st_spk_end.M_lin).abs().max().item()) < 1e-4
        assert torch.equal(st_ref_end.cur_rid, st_spk_end.cur_rid)
        if arch == "a10":
            assert float((st_ref_end.epi_haz - st_spk_end.epi_haz).abs().max().item()) < 1e-4
            assert float((st_ref_end.epi_k - st_spk_end.epi_k).abs().max().item()) < 1e-4
            assert float((st_ref_end.epi_v - st_spk_end.epi_v).abs().max().item()) < 1e-4
            assert float((st_ref_end.epi_w - st_spk_end.epi_w).abs().max().item()) < 1e-4
            assert torch.equal(st_ref_end.epi_rid, st_spk_end.epi_rid)
            assert torch.equal(st_ref_end.epi_ptr, st_spk_end.epi_ptr)

    # Exact backward parameter gradient parity across ALL parameters!
    def _loss(o):
        total = (
            o.logits[valid].pow(2).mean()
            + o.logp[valid].mean() * 0.1
            + o.v_combat.pow(2).mean()
            + o.v_run.pow(2).mean()
            + o.aux_pred[valid].pow(2).mean()
        )
        if o.aux_epi_pred is not None:
            total = total + o.aux_epi_pred[valid].pow(2).mean()
        return total

    _loss(o_ref).backward()
    _loss(o_spk).backward()

    max_grad_err = 0.0
    worst_name = ""
    for (name, p_r), (_, p_s) in zip(
        m_ref.named_parameters(), m_spk.named_parameters(), strict=True
    ):
        if p_r.grad is None and p_s.grad is None:
            continue
        assert p_r.grad is not None and p_s.grad is not None, f"Grad None mismatch on {name}"
        assert torch.isfinite(p_s.grad).all(), f"Non-finite packed grad on {name}"
        err = float((p_r.grad - p_s.grad).abs().max().item())
        if err > max_grad_err:
            max_grad_err = err
            worst_name = name
    assert max_grad_err < 1e-3, (
        f"{arch} (time_major={time_major}) max param grad diff {max_grad_err:.3e} on {worst_name}"
    )


# =============================================================================
# Test 4: Strict `no-SL` PRIV Invariance (EXACT `0.0` logit diff!)
# =============================================================================


def test_strict_no_sl_priv_invariance_packed() -> None:
    torch.manual_seed(44)
    B, L = 3, 4
    grid, fbs, rsts, acts = _collect_real_toks(n_envs=B, steps=L, seed_base=7400)

    # Step batch
    step_toks = [grid[b][0] for b in range(B)]
    pb1 = _toks_to_sparse_packed(step_toks, "cpu")
    pb2 = _toks_to_sparse_packed(step_toks, "cpu")
    pb2.pcat = torch.zeros_like(pb2.pcat)
    pb2.pcont = torch.randn_like(pb2.pcont) * 75.0
    pb2.psec = torch.zeros_like(pb2.psec)
    pb2.ppool_tok = torch.zeros_like(pb2.ppool_tok)
    pb2.ppool_vid = torch.ones_like(pb2.ppool_vid)
    pb2.ppool_w = torch.randn_like(pb2.ppool_w).abs() * 10.0

    # Chunk batch (time-major)
    chunk_toks = [grid[b][t] for t in range(L) for b in range(B)]
    pbc1 = _toks_to_sparse_packed(chunk_toks, "cpu")
    pbc2 = _toks_to_sparse_packed(chunk_toks, "cpu")
    pbc2.pcat = torch.zeros_like(pbc2.pcat)
    pbc2.pcont = torch.randn_like(pbc2.pcont) * 75.0
    pbc2.psec = torch.zeros_like(pbc2.psec)
    pbc2.ppool_tok = torch.zeros_like(pbc2.ppool_tok)
    pbc2.ppool_vid = torch.ones_like(pbc2.ppool_vid)
    pbc2.ppool_w = torch.randn_like(pbc2.ppool_w).abs() * 10.0

    fb0 = torch.from_numpy(fbs[:, 0])
    rst0 = torch.from_numpy(rsts[:, 0])
    act_c = torch.from_numpy(acts)
    fb_c = torch.from_numpy(fbs)
    rst_c = torch.from_numpy(rsts)

    for arch in ("base", "lv6", "gdn", "a10"):
        m = build_spire_model(arch, **_small_kw(seed=42)).eval()
        with torch.no_grad():
            o1, _ = forward_step_packed(m, pb1, fb0, rst0, m.init_memory(B, "cpu"), use_triton_step=True)
            o2, _ = forward_step_packed(m, pb2, fb0, rst0, m.init_memory(B, "cpu"), use_triton_step=True)
            diff_step = float((o1.logits[pb1.opt_mask] - o2.logits[pb1.opt_mask]).abs().max().item())
            assert diff_step == 0.0, f"{arch} step leaked PRIV into policy logits! diff={diff_step}"

            oc1, _ = forward_chunk_packed(
                m, pbc1, B, L, act_c, fb_c, rst_c, m.init_memory(B, "cpu"), time_major=True
            )
            oc2, _ = forward_chunk_packed(
                m, pbc2, B, L, act_c, fb_c, rst_c, m.init_memory(B, "cpu"), time_major=True
            )
            diff_chunk = float((oc1.logits[pbc1.opt_mask] - oc2.logits[pbc1.opt_mask]).abs().max().item())
            assert diff_chunk == 0.0, f"{arch} chunk leaked PRIV into policy logits! diff={diff_chunk}"


# =============================================================================
# Test 5: Exact Parity of `trimem_step_read` & `trimem_step_write` vs `TriMemoryRunLayer.forward_step`
#         + `FakeTensorMode` (`register_fake`) + Offline CUDA PTX Compilation
# =============================================================================


def test_trimem_step_ops_exact_parity_and_fake_tensors() -> None:
    torch.manual_seed(55)
    B, A, D, H, M = 4, 9, 64, 4, 10
    dh = D // H

    for enable_epi in (True, False):
        m = build_spire_model(
            "a10" if enable_epi else "gdn",
            seed=19,
            dim=D,
            n_heads=H,
            n_layers=4,
            ffn=128,
            num_hidden=64,
            head_hidden=64,
            epi_bank_size=M,
        ).eval()
        assert m.run_mem is not None
        rm = m.run_mem

        for s3_val in (1.0, 0.35, 0.0) if enable_epi else (1.0,):
            rm.set_s3_scale(s3_val)
            st_ref = rm.init_state(B, "cpu")
            st_fus = st_ref.clone()
            st_fus_oop = st_ref.clone()

            # Run 15 steps (> M=10 so ring-buffer wraps around!) with scattered resets
            with torch.no_grad():
                for step in range(15):
                    hs = torch.randn(B, D)
                    ho = torch.randn(B, A, D)
                    fb = torch.randn(B, 8)
                    rst = torch.zeros(B, dtype=torch.bool)
                    if step == 0:
                        rst[:] = True
                    elif step == 5:
                        rst[1] = True
                    elif step == 11:
                        rst[0] = True
                        rst[3] = True
                    chosen_idx = torch.randint(0, A, (B,))

                    hs_ref, ho_ref, st_ref = rm.forward_step(hs, ho, fb, rst, st_ref, inplace=False)
                    hs_fus, ho_fus, st_fus = trimem_forward_step_fused(
                        rm, hs, ho, fb, rst, st_fus, inplace=True, use_custom_op=True
                    )
                    hs_oop, ho_oop, st_fus_oop = trimem_forward_step_fused(
                        rm, hs, ho, fb, rst, st_fus_oop, inplace=False, use_custom_op=True
                    )

                    assert float((hs_ref - hs_fus).abs().max().item()) < 1e-5
                    assert float((ho_ref - ho_fus).abs().max().item()) < 1e-5
                    assert float((hs_ref - hs_oop).abs().max().item()) < 1e-5
                    assert float((ho_ref - ho_oop).abs().max().item()) < 1e-5

                    assert float((st_ref.M_lin - st_fus.M_lin).abs().max().item()) < 1e-5
                    assert torch.equal(st_ref.cur_rid, st_fus.cur_rid)
                    if enable_epi:
                        assert float((st_ref.epi_k - st_fus.epi_k).abs().max().item()) < 1e-5
                        assert float((st_ref.epi_v - st_fus.epi_v).abs().max().item()) < 1e-5
                        assert float((st_ref.epi_w - st_fus.epi_w).abs().max().item()) < 1e-5
                        assert float((st_ref.epi_haz - st_fus.epi_haz).abs().max().item()) < 1e-5
                        assert torch.equal(st_ref.epi_rid, st_fus.epi_rid)
                        assert torch.equal(st_ref.epi_ptr, st_fus.epi_ptr)

                    # Feed same chosen action embedding to next step
                    act_h = ho[torch.arange(B), chosen_idx]
                    st_ref.prev_act_h = act_h.clone()
                    st_fus.prev_act_h = act_h.clone()
                    st_fus_oop.prev_act_h = act_h.clone()

    # Verify direct low-level API (`trimem_step_read`, `trimem_step_write_inplace`, `trimem_step_update_state`)
    st = m.run_mem.init_state(B, "cpu")
    q_all = torch.nn.functional.normalize(torch.randn(B, H, 1 + A, dh), dim=-1)
    k_t = torch.nn.functional.normalize(torch.randn(B, H, dh), dim=-1)
    v_t = torch.randn(B, H, dh)
    w_lin = torch.sigmoid(torch.randn(B, H))
    g_eff = torch.sigmoid(torch.randn(B, H))
    w_epi = torch.sigmoid(torch.randn(B, H))
    rst = torch.tensor([False, True, False, False], dtype=torch.bool)
    beta = torch.full((H,), 3.5)
    ridge = torch.full((H,), 0.5)
    ow = torch.full((H,), 4.0)

    st_a = trimem_step_update_state(
        st, k_t, v_t, w_lin, g_eff, w_epi, rst, beta, ow, enable_episodic=True, inplace=False
    )
    st_b = st.clone()
    trimem_step_write_inplace(
        st_b.M_lin, st_b.epi_k, st_b.epi_v, st_b.epi_w, st_b.epi_haz, st_b.epi_rid, st_b.epi_ptr,
        st_b.cur_rid, k_t, v_t, w_lin, g_eff, w_epi, rst, beta, ow, enable_episodic=True
    )
    assert float((st_a.M_lin - st_b.M_lin).abs().max().item()) == 0.0
    assert float((st_a.epi_haz - st_b.epi_haz).abs().max().item()) == 0.0
    assert torch.equal(st_a.epi_ptr, st_b.epi_ptr)
    assert torch.equal(st_a.cur_rid, st_b.cur_rid)

    out_1, alpha_1 = trimem_step_read(
        q_all, st_a.M_lin, st_a.epi_k, st_a.epi_v, st_a.epi_w, st_a.epi_haz,
        st_a.epi_rid, st_a.cur_rid, beta, ridge, 1.0, enable_episodic=True, use_custom_op=True
    )
    out_2, alpha_2 = trimem_step_read(
        q_all, st_a.M_lin, st_a.epi_k, st_a.epi_v, st_a.epi_w, st_a.epi_haz,
        st_a.epi_rid, st_a.cur_rid, beta, ridge, 1.0, enable_episodic=True, use_custom_op=False
    )
    assert out_1.shape == q_all.shape and alpha_1.ndim == 0
    assert float((out_1 - out_2).abs().max().item()) < 1e-6
    assert float((alpha_1 - alpha_2).abs().item()) < 1e-6

    # Verify `register_fake` under FakeTensorMode (`torch.compile` compatibility!)
    with FakeTensorMode():
        fq = torch.empty((B, H, 1 + A, dh), dtype=torch.float32)
        fM = torch.empty((B, H, dh, dh), dtype=torch.float32)
        fk = torch.empty((B, H, M, dh), dtype=torch.float32)
        fv = torch.empty((B, H, M, dh), dtype=torch.float32)
        fw = torch.empty((B, H, M), dtype=torch.float32)
        fh = torch.empty((B, H, M), dtype=torch.float32)
        frid = torch.empty((B, M), dtype=torch.int64)
        fptr = torch.empty((B,), dtype=torch.int64)
        fcrid = torch.empty((B,), dtype=torch.int64)
        fbeta = torch.empty((H,), dtype=torch.float32)
        fridge = torch.empty((H,), dtype=torch.float32)
        fow = torch.empty((H,), dtype=torch.float32)
        fs3 = torch.empty((), dtype=torch.float32)
        fkt = torch.empty((B, H, dh), dtype=torch.float32)
        fvt = torch.empty((B, H, dh), dtype=torch.float32)
        fwl = torch.empty((B, H), dtype=torch.float32)
        fge = torch.empty((B, H), dtype=torch.float32)
        fwe = torch.empty((B, H), dtype=torch.float32)
        frst = torch.empty((B,), dtype=torch.bool)

        fout, falpha = trimem_step_read_op(
            fq, fM, fk, fv, fw, fh, frid, fcrid, fbeta, fridge, fs3, True
        )
        assert fout.shape == fq.shape and falpha.shape == ()
        trimem_step_write_inplace_op(
            fM, fk, fv, fw, fh, frid, fptr, fcrid, fkt, fvt, fwl, fge, fwe, frst, fbeta, fow, True
        )


@pytest.mark.skipif(not HAS_TRITON, reason="Triton not installed")
def test_triton_step_kernels_compile_to_cuda_ptx() -> None:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from ruleshift.sts2.triton_step_ops import _trimem_step_read_kernel, _trimem_step_write_kernel

    for sm in (75, 89):  # T4 (Turing sm_75) and L4 (Ada sm_89)
        for enable_epi in (True, False):
            src_r = ASTSource(
                fn=_trimem_step_read_kernel,
                signature={
                    "Q_ptr": "*fp32",
                    "M_lin_ptr": "*fp32",
                    "Epi_k_ptr": "*fp32",
                    "Epi_v_ptr": "*fp32",
                    "Epi_w_ptr": "*fp32",
                    "Epi_haz_ptr": "*fp32",
                    "Epi_rid_ptr": "*i64",
                    "Cur_rid_ptr": "*i64",
                    "Beta_ptr": "*fp32",
                    "Ridge_ptr": "*fp32",
                    "S3_scale_ptr": "*fp32",
                    "Out_ptr": "*fp32",
                    "Alpha_mean_ptr": "*fp32",
                    "NQ": "i32",
                    "inv_total_q": "fp32",
                },
                constexprs={
                    "H": 4,
                    "M": 384,
                    "D": 32,
                    "BLOCK_Q": 32,
                    "BLOCK_M": 64,
                    "BLOCK_D": 32,
                    "ENABLE_EPISODIC": enable_epi,
                },
            )
            res_r = triton.compile(src_r, target=GPUTarget("cuda", sm, 32))
            assert len(res_r.asm["ptx"]) > 0

            src_w = ASTSource(
                fn=_trimem_step_write_kernel,
                signature={
                    "M_lin_ptr": "*fp32",
                    "Epi_k_ptr": "*fp32",
                    "Epi_v_ptr": "*fp32",
                    "Epi_w_ptr": "*fp32",
                    "Epi_haz_ptr": "*fp32",
                    "Epi_rid_ptr": "*i64",
                    "Epi_ptr_ptr": "*i64",
                    "Cur_rid_ptr": "*i64",
                    "K_t_ptr": "*fp32",
                    "V_t_ptr": "*fp32",
                    "W_lin_ptr": "*fp32",
                    "Gamma_eff_ptr": "*fp32",
                    "W_epi_ptr": "*fp32",
                    "Reset_u8_ptr": "*u8",
                    "Beta_ptr": "*fp32",
                    "Ow_ptr": "*fp32",
                },
                constexprs={
                    "H": 4,
                    "M": 384,
                    "D": 32,
                    "BLOCK_M": 64,
                    "BLOCK_D": 32,
                    "ENABLE_EPISODIC": enable_epi,
                },
            )
            res_w = triton.compile(src_w, target=GPUTarget("cuda", sm, 32))
            assert len(res_w.asm["ptx"]) > 0
