"""End-to-end smoke tests for the 4-Exam Evaluation Suite and baselines."""

from __future__ import annotations

from ruleshift.baselines import PurePPOAgent, RandomAgent
from ruleshift.eval_suite import run_four_exams


def test_four_exams_runs_on_random_agent() -> None:
    report = run_four_exams(
        lambda: RandomAgent(seed=1),
        tier=1,
        eval_episodes=6,
        checkpoints=(1, 5),
        num_transfer_worlds=4,
        seed=7,
    )
    assert set(report.exam1_few_shot.keys()) == {1, 5}
    assert 0.0 <= report.exam2_w0_before <= 1.0
    assert 0.0 <= report.exam2_w0_after <= 1.0
    assert 0.0 <= report.exam4_noisy_ep10 <= 1.0


def test_four_exams_runs_on_pure_ppo() -> None:
    report = run_four_exams(
        lambda: PurePPOAgent(hidden_dim=32, update_every_episodes=3, ppo_epochs=2, seed=0),
        tier=1,
        eval_episodes=6,
        checkpoints=(1, 5),
        num_transfer_worlds=4,
        seed=7,
    )
    assert report.params > 0
    text = report.summary_table()
    assert "Exam 1" in text and "Exam 4" in text
