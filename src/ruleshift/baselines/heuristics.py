"""Diagnostic heuristic baselines (Random, Standard-Locked, and World-Aware Oracle).

Used to verify sandbox calibration:
1. Random should score low (~5-25%).
2. Standard-Locked (optimal for World 0) should win big on `standard`,
   yet COLLAPSE on rule-shifted worlds like `thorns`, `iron_shell`, `mirror_curse`.
3. World-Aware Oracle (cheating upper bound that sees WorldLaw) should score high
   across all worlds, proving every world is genuinely solvable once its law is inferred.
"""

from __future__ import annotations

import numpy as np

from ruleshift.agent import BaseAgent
from ruleshift.cards import CARD_SPECS, CardId, NUM_CARD_TYPES
from ruleshift.env import END_TURN_ACTION, GLOBAL_OBS_DIM, HAND_SIZE
from ruleshift.worlds import WorldLaw, get_world


def _decode_hand(obs: np.ndarray) -> list[CardId | None]:
    hand: list[CardId | None] = []
    for slot in range(HAND_SIZE):
        sl = obs[GLOBAL_OBS_DIM + slot * NUM_CARD_TYPES : GLOBAL_OBS_DIM + (slot + 1) * NUM_CARD_TYPES]
        if sl.max() > 0.5:
            hand.append(CardId(int(np.argmax(sl))))
        else:
            hand.append(None)
    return hand


class RandomAgent(BaseAgent):
    """Uniform random legal-action baseline."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        legal = np.flatnonzero(legal_mask)
        if deterministic:
            return int(legal[0])
        return int(self.rng.choice(legal))


class RuleHeuristicAgent(BaseAgent):
    """Tactical heuristic parameterized by a (guessed or oracle) WorldLaw.

    - When fixed to `standard`, demonstrates how a strong static strategy gets
      destroyed by hidden rule shifts.
    - When given the true `world`, serves as a solvability upper-bound check.
    """

    def __init__(self, assumed_world: WorldLaw | str = "standard", name: str | None = None) -> None:
        self.assumed_world = get_world(assumed_world) if isinstance(assumed_world, str) else assumed_world
        self.name = name or f"heuristic_{self.assumed_world.name}"

    def act(self, obs: np.ndarray, legal_mask: np.ndarray, *, deterministic: bool = False) -> int:
        hand = _decode_hand(obs)
        w = self.assumed_world

        player_hp = obs[0] * 48.0
        player_block = obs[1] * 30.0
        energy = int(round(obs[2] * 5.0))
        player_str = obs[3] * 10.0
        enemy_hp = obs[4] * 64.0
        enemy_vuln = obs[7] * 5.0
        intent_dmg = obs[8] * 30.0
        turn = obs[11] * 10.0
        incoming = max(0.0, intent_dmg - player_block)

        best_action = END_TURN_ACTION
        best_score = -1e9

        for slot in range(HAND_SIZE):
            if not legal_mask[slot]:
                continue
            card = hand[slot]
            if card is None:
                continue
            spec = CARD_SPECS[card]
            score = 0.0

            # Always play 0-cost energy/draw surge first
            if card == CardId.BATTLE_SURGE:
                score = 100.0
            else:
                # Estimate direct attack value under assumed WorldLaw
                if spec.is_attack and spec.hits > 0:
                    vuln_m = 1.5 if enemy_vuln > 0 else 1.0
                    per_hit = max(
                        1.0,
                        (spec.damage + player_str * spec.str_mult) * vuln_m * w.player_dmg_mult * w.armor_shell,
                    )
                    total_dmg = per_hit * spec.hits
                    score += total_dmg * 1.15
                    if total_dmg >= enemy_hp:
                        score += 80.0  # Lethal bonus!
                    # Thorns penalty
                    if w.thorns > 0:
                        thorns_dmg = max(0.0, w.thorns * spec.hits - player_block)
                        score -= thorns_dmg * 2.8
                    # Strike curse penalty
                    if card == CardId.STRIKE and w.strike_self_dmg > 0:
                        score -= w.strike_self_dmg * 4.0
                    # Vampiric vulnerable heal bonus
                    if w.vuln_heal > 0 and enemy_vuln > 0:
                        score += w.vuln_heal * spec.hits * 2.4
                    # Combo bonus
                    if w.combo_attack_energy > 0 and spec.cost <= 1:
                        score += 6.0

                # Estimate block value
                if spec.is_block and spec.block > 0:
                    blk = spec.block * w.block_mult
                    useful_blk = min(blk, incoming) + blk * w.block_retain * 0.75
                    hp_urgency = 2.0 if player_hp < 22 else 1.25
                    score += useful_blk * hp_urgency
                    if w.block_to_str > 0:
                        score += w.block_to_str * 6.5
                    if w.block_deals_dmg > 0:
                        score += w.block_deals_dmg * 1.8

                # Buff / Poison / Debuff value
                if spec.strength_gain > 0 and turn <= 5.5 and w.armor_shell >= 0.7:
                    score += spec.strength_gain * 6.0
                if spec.poison > 0:
                    turns_left = max(1.0, min(5.0, enemy_hp / 12.0))
                    score += spec.poison * w.poison_mult * turns_left * 0.55
                if spec.vulnerable > 0 and enemy_vuln <= 0.5:
                    score += 8.0 + (18.0 if w.vuln_heal > 0 else 0.0)

                # Normalize slightly by energy cost (prefer high value per energy)
                if spec.cost > 0:
                    score = score / (0.65 + 0.35 * spec.cost)

            if score > best_score:
                best_score = score
                best_action = slot

        # Avoid playing actively harmful cards (e.g., cursed Strike or Flurry into Thorns)
        if best_score < -1.0:
            return END_TURN_ACTION
        return best_action
