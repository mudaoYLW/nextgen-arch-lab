"""Unit tests for A9 (DeltaWorldTransformerAgent) and Domain 4 (RuleShift-Scale)."""

from __future__ import annotations

import numpy as np
import torch

from ruleshift.domains import (
    SCALE_HELD_OUT_WORLDS,
    SCALE_TIERS,
    RuleShiftGridEnv,
    RuleShiftScaleEnv,
    RuleShiftSeqEnv,
    make_scale_slot_parser,
    scale_slot_edges,
)
from ruleshift.env import RuleShiftEnv
from ruleshift.eval_suite import run_episode
from ruleshift.models import (
    ContinuousActionRebinder,
    DeltaWorldConfig,
    DeltaWorldTransformerAgent,
    EpisodicAttentionMemory,
    KalmanDeltaMemory,
    card_obs_to_slots,
    card_slot_edges,
    grid_obs_to_slots,
    grid_slot_edges,
    seq_obs_to_slots,
    seq_slot_edges,
)
from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token


def _make_a9(domain: str, *, scale: str = "tiny", fast_rule_mode: str = "kalman", seed: int = 7) -> DeltaWorldTransformerAgent:
    if domain == "card":
        return DeltaWorldTransformerAgent(
            action_dim=ACTION_TOKEN_DIM,
            action_encoder=extract_option_token,
            slot_parser=card_obs_to_slots,
            rel_edges=card_slot_edges(),
            g_dim=16,
            x_dim=11,
            c_dim=0,
            p_dim=3,
            gamma=0.99,
            scale=scale,
            fast_rule_mode=fast_rule_mode,
            seed=seed,
        )
    if domain == "grid":
        return DeltaWorldTransformerAgent(
            slot_parser=grid_obs_to_slots,
            rel_edges=grid_slot_edges(),
            g_dim=16,
            x_dim=6,
            c_dim=0,
            p_dim=3,
            gamma=0.96,
            scale=scale,
            fast_rule_mode=fast_rule_mode,
            seed=seed,
        )
    if domain == "seq":
        return DeltaWorldTransformerAgent(
            slot_parser=seq_obs_to_slots,
            rel_edges=seq_slot_edges(),
            g_dim=5,
            x_dim=5,
            c_dim=5,
            p_dim=4,
            gamma=0.96,
            scale=scale,
            fast_rule_mode=fast_rule_mode,
            seed=seed,
        )
    if domain == "scale_s2":
        spec = SCALE_TIERS["S2"]
        return DeltaWorldTransformerAgent(
            obs_dim=spec.obs_dim,
            num_actions=spec.num_actions,
            action_dim=spec.num_actions,
            slot_parser=make_scale_slot_parser("S2"),
            rel_edges=scale_slot_edges("S2"),
            g_dim=spec.g_dim,
            x_dim=spec.x_dim,
            c_dim=spec.c_dim,
            p_dim=spec.p_dim,
            gamma=0.96,
            scale=scale,
            fast_rule_mode=fast_rule_mode,
            seed=seed,
        )
    raise ValueError(domain)


def test_a9_tiny_strict_parameter_parity_classic_domains() -> None:
    """A9 (scale='tiny') must stay strictly under B2 GatedDeltaNet's 24,606 param cap on Card, Grid, Seq."""
    for domain in ("card", "grid", "seq"):
        ag = _make_a9(domain, scale="tiny", seed=1)
        assert ag.num_parameters() < 24_606, f"{domain} exceeded 24,606: {ag.num_parameters()}"


def test_a9_monotonic_scaling_ladder_and_zero_kronecker_memory() -> None:
    """Verify slow params scale smoothly from ~25K -> ~9M while fast memory beats A8 Kronecker drastically."""
    spec = SCALE_TIERS["S2"]
    prev_params = 0
    for sc in ("tiny", "small", "medium", "large", "xl"):
        ag = _make_a9("scale_s2", scale=sc, seed=1)
        p = ag.num_parameters()
        assert p > prev_params
        prev_params = p
        cfg = DeltaWorldConfig.from_scale(sc)
        k_kron = cfg.num_rel_gates * spec.num_actions * cfg.slot_dim
        kron_btok_floats = 2 * (k_kron * cfg.slot_dim + k_kron * k_kron)
        if sc in ("medium", "large", "xl"):
            assert ag.fast_memory_floats() < kron_btok_floats, f"Expected A9 fast memory < Kronecker on {sc}"


def test_kalman_delta_block_woodbury_permutation_equivariance() -> None:
    """Exact Block-Woodbury multi-entity update must be strictly permutation-equivariant across entity order."""
    torch.manual_seed(0)
    N, H, dk, dv = 6, 3, 12, 8
    K = torch.randn(N, H, dk)
    V = torch.randn(N, dv)
    perm = torch.tensor([4, 1, 5, 0, 3, 2])

    m1 = KalmanDeltaMemory(num_heads=H, key_dim=dk, val_dim=dv, lam=0.25, gamma=0.99)
    m2 = KalmanDeltaMemory(num_heads=H, key_dim=dk, val_dim=dv, lam=0.25, gamma=0.99)
    m1.update(K, V)
    m2.update(K[perm], V[perm])

    assert torch.allclose(m1.M, m2.M, atol=1e-5, rtol=1e-4)
    assert torch.allclose(m1.P, m2.P, atol=1e-5, rtol=1e-4)
    # SPD stability check
    eigs = torch.linalg.eigvalsh(m1.P)
    assert float(eigs.min()) > 0.0


def test_continuous_action_rebinder_and_episodic_attention_1shot() -> None:
    """ContinuousActionRebinder must invert a permutation cleanly and EpisodicAttentionMemory must recall in 1 shot."""
    eye = torch.eye(6)
    rb = ContinuousActionRebinder(eye, prior_p0=0.90, decay=0.96)
    perm = [2, 3, 4, 5, 0, 1]
    for _ in range(3):
        for i, j in enumerate(perm):
            log_ev = torch.full((6,), -4.0)
            log_ev[j] = 0.0
            rb.update(eye[i], log_ev)
    mapped = rb.transform(eye)
    for i, j in enumerate(perm):
        assert int(mapped[i].argmax()) == j
        assert float(mapped[i].max()) > 0.99

    kv = EpisodicAttentionMemory(key_dim=10, val_dim=4, capacity=32, beta=24.0, ridge=0.02, sim_thresh=0.75)
    k1 = torch.nn.functional.normalize(torch.randn(1, 10), dim=-1)
    v1 = torch.tensor([[1.0, -0.5, 0.25, 0.8]])
    kv.observe(k1, v1)
    pred = kv.query(k1)
    assert torch.allclose(pred, v1, atol=0.05)


def test_scale_env_oracle_100pct_and_parser_shapes() -> None:
    """RuleShiftScaleEnv S1/S2/S3 must be 100% Oracle-solvable on all worlds and expose valid pure slots."""
    for tier in ("S1", "S2", "S3"):
        spec = SCALE_TIERS[tier]
        parser = make_scale_slot_parser(tier)
        edges = scale_slot_edges(tier)
        assert edges.shape == (spec.num_entities, spec.num_entities, 6)
        for wn in ("standard",) + SCALE_HELD_OUT_WORLDS:
            env = RuleShiftScaleEnv(tier=tier, world=wn)
            for ep in range(5):
                obs, mask = env.reset(seed=ep)
                assert obs.shape == (spec.obs_dim,)
                assert mask.shape == (spec.num_actions,)
                g, x, c, p = parser(obs)
                assert g.shape == (spec.g_dim,)
                assert x.shape == (spec.num_entities, spec.x_dim)
                assert c.shape == (spec.num_entities, spec.c_dim)
                assert p.shape == (spec.num_entities, spec.p_dim)
                won = False
                for a in env._oracle_plan:
                    res = env.step(a)
                    if res.done:
                        won = res.won
                        break
                assert won, f"Oracle failed on {tier}/{wn} ep={ep}"


def test_a9_invariants_nan_deltas_both_modes_and_zero_slow_drift_all_domains() -> None:
    """Verify training, NaN-delta immunity, kalman & gdn_1st modes, and exact 0.0 slow drift across ALL 4 domains."""
    domain_specs = [
        ("card", "kalman", RuleShiftEnv(world="standard"), RuleShiftEnv(world="mirror_curse")),
        ("grid", "kalman", RuleShiftGridEnv(world="standard"), RuleShiftGridEnv(world="lava_swap")),
        ("seq", "kalman", RuleShiftSeqEnv(world="standard"), RuleShiftSeqEnv(world="mod_multiply")),
        ("scale_s2", "gdn_1st", RuleShiftScaleEnv(tier="S2", world="standard"), RuleShiftScaleEnv(tier="S2", world="galois_nonlinear")),
    ]
    for domain, mode, train_env, test_env in domain_specs:
        ag = _make_a9(domain, scale="tiny", fast_rule_mode=mode, seed=7)
        ag.set_training_mode(True)
        for ep in range(5):
            run_episode(train_env, ag, seed=10 + ep, allow_adapt=True)

        cl = ag.clone()
        snap = [p.detach().clone() for p in cl.net.parameters()]
        for init_l in (-5.0, 0.0, 5.0):
            cl.reset_fast_state()
            cl.path_bma_logit = init_l
            obs, mask = test_env.reset(seed=100)
            for _ in range(5):
                a = cl.act(obs, mask, deterministic=False)
                res = test_env.step(a)
                cl.observe_transition(
                    obs, a, res.reward, res.obs, res.done,
                    np.full_like(res.deltas, np.nan),
                    mask, res.legal_mask, allow_adapt=True,
                )
                obs, mask = res.obs, res.legal_mask
                if res.done:
                    break
            assert np.isfinite(cl.path_bma_logit) and np.isfinite(cl.bma_logit)
            assert torch.isfinite(cl.ent_lin_id.M).all()
            assert torch.isfinite(cl.hol_mem_id.M).all()

        for before, after in zip(snap, cl.net.parameters()):
            assert torch.equal(before, after), f"Slow weights drifted on {domain} ({mode})!"


def test_a9_act_batch_exact_parity() -> None:
    """GPU/CPU vectorized act_batch must match serial act(..., deterministic=True) across all path_b regimes."""
    spec = SCALE_TIERS["S2"]
    env = RuleShiftScaleEnv(tier="S2", world="galois_nonlinear")
    ag = _make_a9("scale_s2", scale="tiny", seed=11)
    ag.beam_per_branch = 2
    ag.set_training_mode(False)

    obs, mask = env.reset(seed=5)
    for t in range(6):
        a = t % spec.num_actions
        res = env.step(a)
        ag.observe_transition(obs, a, res.reward, res.obs, res.done, res.deltas, mask, res.legal_mask, allow_adapt=True)
        obs, mask = res.obs, res.legal_mask

    obs_batch = [env.reset(seed=50 + i)[0] for i in range(6)]
    all_legal = np.ones(spec.num_actions, dtype=bool)
    for wb_logit in (-5.0, 0.0, 5.0):
        ag.path_bma_logit = wb_logit
        batched = ag.act_batch(obs_batch, deterministic=True)
        serial = [ag.act(o, all_legal, deterministic=True) for o in obs_batch]
        assert batched == serial, f"act_batch mismatch at wb_logit={wb_logit}: {batched} vs {serial}"


def test_gdn_1st_large_chunk_contraction_stability() -> None:
    """Chunk-trace-normalized 1st-order Gated DeltaNet must stay strictly finite & bounded on N=192 correlated chunks."""
    torch.manual_seed(0)
    mem = KalmanDeltaMemory(num_heads=1, key_dim=16, val_dim=1, mode="gdn_1st", gdn_beta=0.45, gamma=0.996)
    base_k = torch.randn(1, 1, 16)
    K = base_k.expand(192, 1, 16) + 0.05 * torch.randn(192, 1, 16)
    V = torch.ones(192, 1)
    for _ in range(50):
        mem.update(K, V)
    assert torch.isfinite(mem.M).all()
    pred = mem.predict(base_k)[0, 0].item()
    assert 0.5 < pred < 1.5, f"Expected converged prediction near 1.0, got {pred}"


