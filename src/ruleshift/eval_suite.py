"""Standardized 4-Exam Evaluation Suite for Few-Shot Rule Induction & Continual Learning.

Exams:
  1. Few-Shot Adaptation: Win rate on unseen worlds after only 1, 5, 10, 25 episodes.
  2. Zero Forgetting (Continual): Sequential adaptation W0 -> W1 -> W2 -> W3 -> W4,
     then immediate zero-retraining re-evaluation on W0.
  3. Forward Transfer (Meta-Learning): Compare adaptation speed on unseen World #N+1
     after experiencing prior worlds vs fresh adaptation.
  4. Noise Robustness: Few-shot adaptation under stochastic intent & damage jitter.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ruleshift.agent import BaseAgent
from ruleshift.env import RuleShiftEnv
from ruleshift.worlds import WorldLaw, get_world, sample_procedural_world


@dataclass(slots=True)
class EpisodeOutcome:
    won: bool
    turns: int
    player_hp: int
    reward: float


def run_episode(
    env: RuleShiftEnv,
    agent: BaseAgent,
    *,
    seed: int,
    allow_adapt: bool = True,
    deterministic: bool = False,
) -> EpisodeOutcome:
    """Run a single episode and notify agent hooks."""
    obs, mask = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    won = False
    turns = 1
    player_hp = int(getattr(env, "player_hp", 0))

    while not done:
        action = agent.act(obs, mask, deterministic=deterministic)
        res = env.step(action)
        agent.observe_transition(
            obs=obs,
            action=action,
            reward=res.reward,
            next_obs=res.obs,
            done=res.done,
            deltas=res.deltas,
            legal_mask=mask,
            next_legal_mask=res.legal_mask,
            allow_adapt=allow_adapt,
        )
        obs = res.obs
        mask = res.legal_mask
        done = res.done
        won = res.won
        total_reward += res.reward
        turns = int(res.info["turn"])
        player_hp = int(res.info["player_hp"])

    agent.on_episode_end(won=won, allow_adapt=allow_adapt)
    return EpisodeOutcome(won=won, turns=turns, player_hp=player_hp, reward=total_reward)


def evaluate_frozen(
    agent: BaseAgent,
    world: WorldLaw | str,
    *,
    episodes: int = 50,
    tier: int = 2,
    noise_level: float = 0.0,
    base_seed: int = 10_000,
    deterministic: bool = True,
) -> float:
    """Evaluate agent on a world with adaptation disabled (allow_adapt=False)."""
    env = RuleShiftEnv(world=world, tier=tier, noise_level=noise_level)
    wins = 0
    for ep in range(episodes):
        out = run_episode(
            env,
            agent,
            seed=base_seed + ep,
            allow_adapt=False,
            deterministic=deterministic,
        )
        wins += int(out.won)
    return wins / float(episodes)


TRAIN_NAMED_WORLDS: tuple[str, ...] = ("standard", "vampiric_vuln", "glass_cannon", "combo_surge")
HELD_OUT_TEST_WORLDS: tuple[str, ...] = ("thorns", "iron_shell", "shield_master", "mirror_curse")


@dataclass(slots=True)
class FourExamReport:
    agent_name: str
    params: int
    exam1_few_shot: dict[int, float]          # checkpoint episode -> mean win rate across held-out unseen worlds
    exam1_per_world_ep10: dict[str, float]    # per held-out world win rate at ep10
    exam2_w0_before: float                    # W0 win rate before sequential shift
    exam2_w0_after: float                     # W0 win rate after sequential shift (zero retrain)
    exam2_forgetting_pp: float                # (before - after) * 100
    exam3_early_worlds_ep10: float            # mean ep-10 win rate on early held-out procedural worlds
    exam3_late_worlds_ep10: float             # mean ep-10 win rate on late held-out procedural worlds
    exam4_noisy_ep10: float                   # ep-10 win rate under noise_level=0.5
    step_ms: float                            # average inference+adapt step time in milliseconds

    def summary_table(self) -> str:
        e1 = " | ".join(f"ep{k}={v*100:5.1f}%" for k, v in sorted(self.exam1_few_shot.items()))
        pw = " ".join(f"{k[:4]}={v*100:4.0f}%" for k, v in self.exam1_per_world_ep10.items())
        return (
            f"=== 4-Exam Report: {self.agent_name} (params={self.params:,}, {self.step_ms:.3f} ms/step) ===\n"
            f"  Exam 1 [Few-Shot Unseen]:   {e1}\n"
            f"         [Per-World @ ep10]:  {pw}\n"
            f"  Exam 2 [Zero Forgetting]:   W0 {self.exam2_w0_before*100:5.1f}% -> {self.exam2_w0_after*100:5.1f}% "
            f"(forgetting={self.exam2_forgetting_pp:+5.1f}pp)\n"
            f"  Exam 3 [Forward Transfer]:  early={self.exam3_early_worlds_ep10*100:5.1f}% -> "
            f"late={self.exam3_late_worlds_ep10*100:5.1f}%\n"
            f"  Exam 4 [Noise Robustness]:  ep10 noisy={self.exam4_noisy_ep10*100:5.1f}%\n"
        )


def run_four_exams(
    agent_factory,
    *,
    tier: int = 2,
    eval_episodes: int = 40,
    checkpoints: tuple[int, ...] = (1, 5, 10, 25),
    num_transfer_worlds: int = 8,
    seed: int = 42,
) -> FourExamReport:
    """Run all 4 standardized RuleShift exams using fresh clones from agent_factory.

    agent_factory() should return an independent clone of the (optionally pre-trained) agent
    so each exam and each unseen world starts from the exact same initial slow weights.
    """
    import time

    unseen_worlds = list(HELD_OUT_TEST_WORLDS)
    exam1_scores: dict[int, list[float]] = {k: [] for k in checkpoints}
    exam1_per_world_ep10: dict[str, float] = {}
    max_ep = max(checkpoints)

    probe_agent = agent_factory()
    agent_name = probe_agent.name
    params = probe_agent.num_parameters()

    # Measure average step latency during Exam 1 adaptation
    adapt_steps = 0
    adapt_t0 = time.perf_counter()

    # --- Exam 1: Few-Shot Adaptation on 4 strictly held-out contrasting worlds ---
    for w_idx, w_name in enumerate(unseen_worlds):
        agent = agent_factory()
        agent.reset_fast_state()
        env = RuleShiftEnv(world=w_name, tier=tier)
        for ep in range(1, max_ep + 1):
            out = run_episode(env, agent, seed=seed + w_idx * 1000 + ep, allow_adapt=True)
            adapt_steps += max(1, out.turns * 3)
            if ep in exam1_scores:
                wr = evaluate_frozen(
                    agent,
                    w_name,
                    episodes=eval_episodes,
                    tier=tier,
                    base_seed=50_000 + w_idx * 1000,
                )
                exam1_scores[ep].append(wr)
                if ep == 10 or (10 not in checkpoints and ep == max_ep):
                    exam1_per_world_ep10[w_name] = wr

    adapt_dt = time.perf_counter() - adapt_t0
    step_ms = (adapt_dt * 1000.0) / max(1, adapt_steps)
    exam1_mean = {k: float(np.mean(v)) for k, v in exam1_scores.items()}

    # --- Exam 2: Zero Forgetting (W0 baseline -> sequential unseen shifts -> re-test W0) ---
    agent_c = agent_factory()
    agent_c.reset_fast_state()
    env_c = RuleShiftEnv(world="standard", tier=tier)
    # Give 5 quick episodes on standard so fast-memory agents orient cleanly, then measure W0_before
    for ep in range(1, 6):
        run_episode(env_c, agent_c, seed=seed + 10_000 + ep, allow_adapt=True)
    w0_before = evaluate_frozen(agent_c, "standard", episodes=eval_episodes, tier=tier, base_seed=60_000)

    # Sequential adaptation through all 4 sharply conflicting held-out worlds
    for w_idx, w_name in enumerate(unseen_worlds, start=1):
        agent_c.reset_fast_state()
        env_c.set_world(w_name)
        for ep in range(1, 21):
            run_episode(env_c, agent_c, seed=seed + 10_000 + w_idx * 500 + ep, allow_adapt=True)

    # Immediately return to standard (fresh fast state, ZERO slow-weight retraining)
    agent_c.reset_fast_state()
    w0_after = evaluate_frozen(agent_c, "standard", episodes=eval_episodes, tier=tier, base_seed=60_000)
    forgetting_pp = (w0_before - w0_after) * 100.0

    # --- Exam 3: Forward Transfer across sequential held-out procedural worlds ---
    agent_t = agent_factory()
    transfer_ep10: list[float] = []
    for p_idx in range(num_transfer_worlds):
        w = sample_procedural_world(seed=900 + p_idx)
        agent_t.reset_fast_state()
        env_t = RuleShiftEnv(world=w, tier=tier)
        for ep in range(1, 11):
            run_episode(env_t, agent_t, seed=seed + 20_000 + p_idx * 200 + ep, allow_adapt=True)
        wr = evaluate_frozen(agent_t, w, episodes=eval_episodes, tier=tier, base_seed=70_000 + p_idx * 200)
        transfer_ep10.append(wr)

    k_slice = max(1, min(3, num_transfer_worlds // 2))
    early_wr = float(np.mean(transfer_ep10[:k_slice]))
    late_wr = float(np.mean(transfer_ep10[-k_slice:]))

    # --- Exam 4: Noise Robustness (stochastic intent + crit jitter on held-out worlds) ---
    noisy_scores: list[float] = []
    for w_idx, w_name in enumerate(["thorns", "iron_shell", "mirror_curse"]):
        agent_n = agent_factory()
        agent_n.reset_fast_state()
        env_n = RuleShiftEnv(world=w_name, tier=tier, noise_level=0.5)
        for ep in range(1, 11):
            run_episode(env_n, agent_n, seed=seed + 30_000 + w_idx * 500 + ep, allow_adapt=True)
        wr = evaluate_frozen(
            agent_n,
            w_name,
            episodes=eval_episodes,
            tier=tier,
            noise_level=0.5,
            base_seed=80_000 + w_idx * 500,
        )
        noisy_scores.append(wr)

    return FourExamReport(
        agent_name=agent_name,
        params=params,
        exam1_few_shot=exam1_mean,
        exam1_per_world_ep10=exam1_per_world_ep10,
        exam2_w0_before=w0_before,
        exam2_w0_after=w0_after,
        exam2_forgetting_pp=forgetting_pp,
        exam3_early_worlds_ep10=early_wr,
        exam3_late_worlds_ep10=late_wr,
        exam4_noisy_ep10=float(np.mean(noisy_scores)),
        step_ms=step_ms,
    )
