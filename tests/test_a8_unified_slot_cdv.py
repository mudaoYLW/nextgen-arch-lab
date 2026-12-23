"""Unit tests for unified A8 (EquivariantSlotCDVAgent) across all 3 orthogonal domains (Card, Grid, Seq)."""

from __future__ import annotations

import numpy as np
import torch

from ruleshift.domains import RuleShiftGridEnv, RuleShiftSeqEnv
from ruleshift.env import RuleShiftEnv
from ruleshift.eval_suite import run_episode
from ruleshift.models import (
    EquivariantSlotCDVAgent,
    card_obs_to_slots,
    card_slot_edges,
    grid_obs_to_slots,
    grid_slot_edges,
    seq_obs_to_slots,
    seq_slot_edges,
)
from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token


def _make_a8_for_domain(domain: str, seed: int = 7) -> EquivariantSlotCDVAgent:
    if domain == "card":
        return EquivariantSlotCDVAgent(
            action_dim=ACTION_TOKEN_DIM,
            action_encoder=extract_option_token,
            slot_parser=card_obs_to_slots,
            rel_edges=card_slot_edges(),
            g_dim=16,
            x_dim=11,
            c_dim=0,
            p_dim=3,
            gamma=0.99,
            seed=seed,
            name="A8_card_test",
        )
    if domain == "grid":
        return EquivariantSlotCDVAgent(
            slot_parser=grid_obs_to_slots,
            rel_edges=grid_slot_edges(),
            g_dim=16,
            x_dim=6,
            c_dim=0,
            p_dim=3,
            gamma=0.96,
            seed=seed,
            name="A8_grid_test",
        )
    if domain == "seq":
        return EquivariantSlotCDVAgent(
            slot_parser=seq_obs_to_slots,
            rel_edges=seq_slot_edges(),
            g_dim=5,
            x_dim=5,
            c_dim=5,
            p_dim=4,
            gamma=0.96,
            seed=seed,
            name="A8_seq_test",
        )
    raise ValueError(domain)


def test_a8_strict_parameter_parity_all_three_domains() -> None:
    """A8 must stay strictly under B2 GatedDeltaNet's 24,606 slow-parameter cap on ALL 3 domains."""
    for domain in ("card", "grid", "seq"):
        agent = _make_a8_for_domain(domain, seed=1)
        assert agent.num_parameters() < 24_606, f"{domain} exceeded cap: {agent.num_parameters()}"


def test_a8_seq_slot_parser_zero_shortcut_leakage() -> None:
    """seq_obs_to_slots must completely ignore precomputed match_frac / circular distance obs[4..9], obs[12..15]."""
    env = RuleShiftSeqEnv(world="standard")
    obs, _ = env.reset(seed=42)
    poisoned = obs.copy()
    poisoned[4:10] = 999.0
    poisoned[12:16] = -999.0

    g1, x1, c1, p1 = seq_obs_to_slots(obs)
    g2, x2, c2, p2 = seq_obs_to_slots(poisoned)
    assert g1.shape == (5,) and x1.shape == (4, 5) and c1.shape == (4, 5) and p1.shape == (4, 4)
    assert np.array_equal(g1, g2)
    assert np.array_equal(x1, x2)
    assert np.array_equal(c1, c2)
    assert np.array_equal(p1, p2)


def test_a8_invariants_nan_deltas_and_zero_slow_drift_all_three_domains() -> None:
    """Verify training, NaN-delta immunity, Path A / blended / Path B routing, and exact 0.0 slow-weight drift."""
    domain_specs = [
        ("card", RuleShiftEnv(world="standard"), RuleShiftEnv(world="mirror_curse")),
        ("grid", RuleShiftGridEnv(world="standard"), RuleShiftGridEnv(world="lava_swap")),
        ("seq", RuleShiftSeqEnv(world="standard"), RuleShiftSeqEnv(world="mod_multiply")),
    ]

    for domain, train_env, test_env in domain_specs:
        agent = _make_a8_for_domain(domain, seed=7)
        agent.set_training_mode(True)
        for ep in range(6):
            run_episode(train_env, agent, seed=10 + ep, allow_adapt=True)

        cloned = agent.clone()
        slow_snapshot = [p.detach().clone() for p in cloned.net.parameters()]

        # Exercise all 3 pathway routing regimes: pure Path A, blended, pure Path B (H=3)
        for init_logit in (-5.0, 0.0, 5.0):
            cloned.reset_fast_state()
            cloned.path_bma_logit = init_logit
            obs, mask = test_env.reset(seed=100)
            for _ in range(5):
                action = cloned.act(obs, mask, deterministic=False)
                res = test_env.step(action)
                cloned.observe_transition(
                    obs,
                    action,
                    res.reward,
                    res.obs,
                    res.done,
                    np.full_like(res.deltas, np.nan),  # poisoned deltas MUST be strictly ignored!
                    mask,
                    res.legal_mask,
                    allow_adapt=True,
                )
                obs, mask = res.obs, res.legal_mask
                if res.done:
                    break

            for rls in (
                cloned.a_rls_id,
                cloned.a_rls_rb,
                cloned.a_lat2_id,
                cloned.b_tok_id,
                cloned.b_copy_id,
                cloned.b_pcopy_id,
                cloned.b_glob_id,
                cloned.b_out_id,
            ):
                assert np.isfinite(rls.S).all(), f"Non-finite fast weights on {domain}"
                assert np.isfinite(rls.P).all(), f"Non-finite covariance on {domain}"
            assert np.isfinite(cloned.path_bma_logit)
            assert np.isfinite(cloned.bma_logit)

        # Exact 0.0 slow-weight drift check
        for before, after in zip(slow_snapshot, cloned.net.parameters()):
            assert torch.equal(before, after), f"Slow weights drifted at test time on {domain}!"
