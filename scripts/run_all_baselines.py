"""Head-to-head benchmark of all 5 baseline architectures on RuleShift-Card.

Every architecture receives the EXACT same meta-pretraining budget on the
strictly disjoint training world pool, then is cloned and evaluated on the
4-Exam Evaluation Suite (held-out unseen worlds, zero forgetting, forward
transfer, and stochastic noise robustness).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import torch

from ruleshift.baselines import PurePPOAgent
from ruleshift.eval_suite import FourExamReport, run_four_exams
from ruleshift.models import (
    CausalDeltaValueAgent,
    CausalImaginationV2Agent,
    DeltaWorldTransformerAgent,
    DualFastLatentCDVAgent,
    EntityTripleFastCDVAgent,
    EquivariantSlotCDVAgent,
    FastSlowLoRAAgent,
    GatedDeltaNetAgent,
    GatedTripleFastCDVAgent,
    LatentCDVAgent,
    TitansMemoryAgent,
    TTTWorldModelAgent,
    card_obs_to_entities,
    card_obs_to_slots,
    card_slot_edges,
)
from ruleshift.models.latent_cdv import ACTION_TOKEN_DIM, extract_option_token
from ruleshift.pretrain import meta_pretrain


def build_contenders(seed: int = 42) -> list[tuple[str, object]]:
    """Build all parameter-comparable (~20K-24.5K params) contenders."""
    return [
        ("B0", PurePPOAgent(hidden_dim=112, lr=1.5e-3, update_every_episodes=4, ppo_epochs=3, seed=seed, name="B0_pure_ppo")),
        ("B1", FastSlowLoRAAgent(hidden_dim=104, rank=8, slow_lr=1.5e-3, fast_lr=8e-3, ppo_epochs=3, seed=seed, name="B1_fast_slow_lora")),
        ("B2", GatedDeltaNetAgent(hidden_dim=64, num_heads=4, head_dim=16, lr=1.5e-3, update_every=4, ppo_epochs=3, seed=seed, name="B2_gated_deltanet")),
        ("B3", TitansMemoryAgent(hidden_dim=64, key_dim=16, mem_hidden=32, val_dim=16, lr=1.5e-3, seed=seed, name="B3_titans_memory")),
        ("B4", TTTWorldModelAgent(hidden_dim=64, latent_dim=16, wm_lr=2e-3, policy_lr=1.5e-3, fast_lr=6e-3, ppo_epochs=3, seed=seed, name="B4_ttt_world_model")),
        ("A1", CausalDeltaValueAgent(phys_hidden=64, value_hidden=96, learned_basis_dim=16, lr=1.5e-3, seed=seed, name="A1_causal_delta_val")),
        ("A2", CausalImaginationV2Agent(phys_hidden=64, value_hidden=96, learned_basis_dim=16, lr=1.5e-3, seed=seed, name="A2_cdv_v2")),
        ("A3", LatentCDVAgent(latent_dim=24, hidden_dim=72, nl_basis_dim=24, lr=1.5e-3, seed=seed, name="A3_latent_cdv")),
        (
            "A4",
            DualFastLatentCDVAgent(
                action_dim=ACTION_TOKEN_DIM,
                action_encoder=extract_option_token,
                latent_dim=20,
                hidden_dim=64,
                nl_basis_dim=24,
                gamma=0.99,
                lr=1.5e-3,
                seed=seed,
                name="A4_dual_fast_cdv",
            ),
        ),
        (
            "A5",
            GatedTripleFastCDVAgent(
                action_dim=ACTION_TOKEN_DIM,
                action_encoder=extract_option_token,
                gamma=0.99,
                lr=1.5e-3,
                seed=seed,
                name="A5_gated_triple_fast",
            ),
        ),
        (
            "A6",
            EntityTripleFastCDVAgent(
                action_dim=ACTION_TOKEN_DIM,
                action_encoder=extract_option_token,
                entity_parser=card_obs_to_entities,
                global_dim=16,
                content_in_dim=11,
                pos_dim=3,
                gamma=0.99,
                lr=1.5e-3,
                seed=seed,
                name="A6_entity_triple_fast",
            ),
        ),
        (
            "A8",
            EquivariantSlotCDVAgent(
                action_dim=ACTION_TOKEN_DIM,
                action_encoder=extract_option_token,
                slot_parser=card_obs_to_slots,
                rel_edges=card_slot_edges(),
                g_dim=16,
                x_dim=11,
                c_dim=0,
                p_dim=3,
                gamma=0.99,
                lr=1.5e-3,
                seed=seed,
                name="A8_equivariant_slot",
            ),
        ),
        (
            "A9",
            DeltaWorldTransformerAgent(
                action_dim=ACTION_TOKEN_DIM,
                action_encoder=extract_option_token,
                slot_parser=card_obs_to_slots,
                rel_edges=card_slot_edges(),
                g_dim=16,
                x_dim=11,
                c_dim=0,
                p_dim=3,
                gamma=0.99,
                lr=1.5e-3,
                scale="tiny",
                seed=seed,
                name="A9_delta_world",
            ),
        ),
    ]


def _run_one_contender(args_tuple: tuple[str, int, int, int, int]) -> dict:
    tag, cycles, eps_per_world, eval_eps, seed = args_tuple
    torch.set_num_threads(1)

    contenders = dict(build_contenders(seed=seed))
    agent = contenders[tag]

    t0 = time.perf_counter()
    stats = meta_pretrain(
        agent,
        num_world_cycles=cycles,
        episodes_per_world=eps_per_world,
        tier=2,
        seed=seed,
        verbose=False,
    )
    pt_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    report = run_four_exams(
        agent.clone,
        tier=2,
        eval_episodes=eval_eps,
        checkpoints=(1, 5, 10, 25),
        num_transfer_worlds=8,
        seed=seed,
    )
    ev_sec = time.perf_counter() - t1

    return {
        "tag": tag,
        "agent_name": report.agent_name,
        "params": report.params,
        "pretrain_sec": pt_sec,
        "eval_sec": ev_sec,
        "pretrain_overall_wr": stats["overall_wr"],
        "pretrain_recent100_wr": stats["recent100_wr"],
        "exam1_few_shot": report.exam1_few_shot,
        "exam1_per_world_ep10": report.exam1_per_world_ep10,
        "exam2_w0_before": report.exam2_w0_before,
        "exam2_w0_after": report.exam2_w0_after,
        "exam2_forgetting_pp": report.exam2_forgetting_pp,
        "exam3_early_worlds_ep10": report.exam3_early_worlds_ep10,
        "exam3_late_worlds_ep10": report.exam3_late_worlds_ep10,
        "exam4_noisy_ep10": report.exam4_noisy_ep10,
        "step_ms": report.step_ms,
        "summary": report.summary_table(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RuleShift-Card architecture benchmark")
    parser.add_argument("--cycles", type=int, default=100, help="Meta-pretraining world cycles per model")
    parser.add_argument("--eps-per-world", type=int, default=10, help="Pretraining episodes per world cycle")
    parser.add_argument("--eval-eps", type=int, default=50, help="Frozen eval episodes per checkpoint")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of IDs (e.g. A1 or B0,A1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="", help="Optional path to dump JSON results")
    args = parser.parse_args()

    all_tags = ["B0", "B1", "B2", "B3", "B4", "A1", "A2", "A3", "A4", "A5", "A6", "A8", "A9"]
    tags = [t.strip() for t in args.only.split(",") if t.strip()] if args.only else all_tags
    print(
        f"=== RuleShift-Card Head-to-Head Benchmark ({len(tags)} models) ===\n"
        f"Meta-pretraining: {args.cycles} world cycles x {args.eps_per_world} eps = "
        f"{args.cycles * args.eps_per_world} episodes/model | eval_eps={args.eval_eps} | workers={args.workers}\n",
        flush=True,
    )

    t_all = time.perf_counter()
    jobs = [(t, args.cycles, args.eps_per_world, args.eval_eps, args.seed) for t in tags]

    results: list[dict] = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_run_one_contender, jobs):
                print(
                    f"[{res['tag']}] Done (pretrain={res['pretrain_sec']:.1f}s, eval={res['eval_sec']:.1f}s, "
                    f"recent100={res['pretrain_recent100_wr']*100:.1f}%)\n{res['summary']}",
                    flush=True,
                )
                results.append(res)
    else:
        for job in jobs:
            res = _run_one_contender(job)
            print(
                f"[{res['tag']}] Done (pretrain={res['pretrain_sec']:.1f}s, eval={res['eval_sec']:.1f}s, "
                f"recent100={res['pretrain_recent100_wr']*100:.1f}%)\n{res['summary']}",
                flush=True,
            )
            results.append(res)

    print(f"\n================ FINAL 5-MODEL LEADERBOARD (wall={time.perf_counter()-t_all:.1f}s) ================")
    header = (
        f"{'ID':<4} {'Model':<19} {'Params':>7} {'PreWR':>6} "
        f"{'E1@1':>6} {'E1@5':>6} {'E1@10':>6} {'E1@25':>6} "
        f"{'E2(W0->W0)':>13} {'Fgt':>7} {'E3(E->L)':>13} {'E4(Nse)':>8} {'ms/st':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        e1 = r["exam1_few_shot"]
        print(
            f"{r['tag']:<4} {r['agent_name']:<19} {r['params']:>7,} {r['pretrain_recent100_wr']*100:5.1f}% "
            f"{e1[1]*100:5.1f}% {e1[5]*100:5.1f}% {e1[10]*100:5.1f}% {e1[25]*100:5.1f}% "
            f"{r['exam2_w0_before']*100:5.1f}->{r['exam2_w0_after']*100:5.1f}% "
            f"{r['exam2_forgetting_pp']:+6.1f}p "
            f"{r['exam3_early_worlds_ep10']*100:5.1f}->{r['exam3_late_worlds_ep10']*100:4.1f}% "
            f"{r['exam4_noisy_ep10']*100:7.1f}% {r['step_ms']:6.3f}"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
