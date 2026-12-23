"""Fast tactical card-combat environment with hidden WorldLaws.

Supports two tiers:
- Tier 1 (diagnostic): 6-turn compact duel with lower HP and optional deterministic deck.
- Tier 2 (main arena): 10-turn tactical fight with shuffled 12-card deck and escalating enemy intents.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ruleshift.cards import BASE_DECK, CARD_SPECS, CardId, NUM_CARD_TYPES
from ruleshift.worlds import WorldLaw, get_world

HAND_SIZE: int = 4
NUM_ACTIONS: int = HAND_SIZE + 1  # 0..3 play hand slot, 4 = End Turn
END_TURN_ACTION: int = HAND_SIZE
GLOBAL_OBS_DIM: int = 16
OBS_DIM: int = GLOBAL_OBS_DIM + HAND_SIZE * NUM_CARD_TYPES  # 56


@dataclass(slots=True)
class StepResult:
    """Result of a single environment step."""

    obs: np.ndarray            # shape (OBS_DIM,), float32
    reward: float
    done: bool
    won: bool
    legal_mask: np.ndarray     # shape (NUM_ACTIONS,), bool
    deltas: np.ndarray         # shape (8,), float32: observable transition deltas
    info: dict[str, float | int | bool | str]


class RuleShiftEnv:
    """RuleShift-Card combat environment.

    Observation vector (56 dims, NO WorldLaw parameters exposed):
      [0..15]: normalized combat scalars (HP, block, energy, buffs, enemy intent, turn, piles)
      [16..55]: 4 hand slots x 10 one-hot CardId (all zeros when slot is empty)

    Transition deltas (8 dims, strictly observable from obs_next - obs):
      [d_player_hp, d_player_block, d_player_str, d_energy,
       d_enemy_hp, d_enemy_block, d_enemy_poison, d_enemy_vuln]
    """

    def __init__(
        self,
        world: WorldLaw | str = "standard",
        tier: int = 2,
        noise_level: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if tier not in (1, 2):
            raise ValueError(f"tier must be 1 or 2, got {tier}")
        self.world: WorldLaw = get_world(world) if isinstance(world, str) else world
        self.tier: int = tier
        self.noise_level: float = float(noise_level)
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Tier-specific combat scale (tightly balanced so unadapted policies lose)
        self.player_max_hp: int = 30 if tier == 1 else 38
        self.base_enemy_hp: int = 52 if tier == 1 else 82
        self.max_turns: int = 7 if tier == 1 else 10
        self.base_energy: int = 3

        # Mutable combat state
        self.player_hp: int = self.player_max_hp
        self.player_block: int = 0
        self.player_str: int = 0
        self.energy: int = self.base_energy

        self.enemy_max_hp: int = self.base_enemy_hp
        self.enemy_hp: int = self.base_enemy_hp
        self.enemy_block: int = 0
        self.enemy_str: int = 0
        self.enemy_poison: int = 0
        self.enemy_vuln: int = 0

        self.intent_dmg: int = 0
        self.intent_block: int = 0
        self.intent_buff: int = 0

        self.turn: int = 1
        self.attacks_played: int = 0
        self.blocks_played: int = 0
        self.combo_triggers_this_turn: int = 0
        self.done: bool = False
        self.won: bool = False

        self.draw_pile: list[CardId] = []
        self.discard_pile: list[CardId] = []
        self.hand: list[CardId | None] = [None] * HAND_SIZE

    def set_world(self, world: WorldLaw | str) -> None:
        """Switch active hidden WorldLaw (for continual/adaptation benchmarks)."""
        self.world = get_world(world) if isinstance(world, str) else world

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Reset combat state and return (obs, legal_mask)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.player_hp = self.player_max_hp
        self.player_block = 0
        self.player_str = 0
        self.energy = self.base_energy

        self.enemy_max_hp = max(16, int(round(self.base_enemy_hp * self.world.enemy_hp_mult)))
        self.enemy_hp = self.enemy_max_hp
        self.enemy_block = 0
        self.enemy_str = 0
        self.enemy_poison = 0
        self.enemy_vuln = 0

        self.turn = 1
        self.attacks_played = 0
        self.blocks_played = 0
        self.combo_triggers_this_turn = 0
        self.done = False
        self.won = False

        self.draw_pile = list(BASE_DECK)
        self._shuffle_draw_pile()
        self.discard_pile = []
        self.hand = [None] * HAND_SIZE
        self._draw_into_empty_slots(HAND_SIZE)
        self._roll_enemy_intent()

        return self._get_obs(), self.legal_mask()

    def _shuffle_draw_pile(self) -> None:
        if len(self.draw_pile) > 1:
            perm = self.rng.permutation(len(self.draw_pile))
            self.draw_pile = [self.draw_pile[int(i)] for i in perm]

    def _draw_one(self) -> CardId | None:
        if not self.draw_pile:
            if not self.discard_pile:
                return None
            self.draw_pile = self.discard_pile
            self.discard_pile = []
            self._shuffle_draw_pile()
        return self.draw_pile.pop()

    def _draw_into_empty_slots(self, count: int) -> None:
        drawn = 0
        for idx in range(HAND_SIZE):
            if drawn >= count:
                break
            if self.hand[idx] is None:
                card = self._draw_one()
                if card is None:
                    break
                self.hand[idx] = card
                drawn += 1

    def _roll_enemy_intent(self) -> None:
        """Escalating enemy intent pattern (optional jitter controlled by noise_level)."""
        t = self.turn
        base_atk = (8 if self.tier == 1 else 10) + (t - 1) * 2
        cycle = (t - 1) % 3
        if cycle == 0:
            dmg, blk, buff = base_atk, 0, 0
        elif cycle == 1:
            dmg, blk, buff = max(4, base_atk - 2), 6, 1
        else:
            dmg, blk, buff = base_atk + 3, 0, 0

        if self.noise_level > 0.0:
            jitter = int(self.rng.integers(-2, 3)) if self.rng.random() < self.noise_level else 0
            dmg = max(3, dmg + jitter)

        # Enemy attack scales with world.enemy_dmg_mult + enemy_str
        raw_dmg = (dmg + self.enemy_str) * self.world.enemy_dmg_mult
        self.intent_dmg = max(1, int(round(raw_dmg)))
        self.intent_block = blk
        self.intent_buff = buff

    def legal_mask(self) -> np.ndarray:
        """Boolean mask of valid actions of shape (NUM_ACTIONS,)."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if self.done:
            mask[END_TURN_ACTION] = True
            return mask
        for i, card in enumerate(self.hand):
            if card is not None and CARD_SPECS[card].cost <= self.energy:
                mask[i] = True
        mask[END_TURN_ACTION] = True
        return mask

    def _deal_damage_to_enemy(self, amount: int) -> None:
        if amount <= 0:
            return
        if self.enemy_block > 0:
            absorbed = min(self.enemy_block, amount)
            self.enemy_block -= absorbed
            amount -= absorbed
        if amount > 0:
            self.enemy_hp = max(0, self.enemy_hp - amount)

    def _deal_damage_to_player(self, amount: int) -> None:
        if amount <= 0:
            return
        if self.player_block > 0:
            absorbed = min(self.player_block, amount)
            self.player_block -= absorbed
            amount -= absorbed
        if amount > 0:
            self.player_hp = max(0, self.player_hp - amount)

    def _state_snapshot(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            self.player_hp,
            self.player_block,
            self.player_str,
            self.energy,
            self.enemy_hp,
            self.enemy_block,
            self.enemy_poison,
            self.enemy_vuln,
        )

    def step(self, action: int) -> StepResult:
        """Execute action (0..3 play card, 4 end turn)."""
        if self.done:
            raise RuntimeError("Cannot call step() on a finished episode; call reset().")
        mask = self.legal_mask()
        if action < 0 or action >= NUM_ACTIONS or not mask[action]:
            raise ValueError(f"Illegal action {action}; legal_mask={mask.tolist()}")

        before = self._state_snapshot()
        w = self.world

        if action != END_TURN_ACTION:
            card_id = self.hand[action]
            assert card_id is not None
            spec = CARD_SPECS[card_id]
            self.hand[action] = None
            self.energy -= spec.cost
            self.discard_pile.append(card_id)

            # 1. Attack resolution
            if spec.is_attack and spec.hits > 0:
                self.attacks_played += 1
                if card_id == CardId.STRIKE and w.strike_self_dmg > 0:
                    # Direct self-damage from curse law (bypasses block? absorbed by block is cleaner, or direct HP!)
                    # Direct HP loss makes the curse unmistakable even with block.
                    self.player_hp = max(0, self.player_hp - w.strike_self_dmg)

                vuln_mult = 1.5 if self.enemy_vuln > 0 else 1.0
                crit_mult = 1.0
                if self.noise_level > 0.0 and self.rng.random() < 0.25 * self.noise_level:
                    crit_mult = float(self.rng.choice([0.85, 1.15]))

                per_hit_raw = (
                    (spec.damage + self.player_str * spec.str_mult)
                    * vuln_mult
                    * w.player_dmg_mult
                    * w.armor_shell
                    * crit_mult
                )
                per_hit = max(1, int(round(per_hit_raw)))

                for _ in range(spec.hits):
                    if self.enemy_hp <= 0 or self.player_hp <= 0:
                        break
                    self._deal_damage_to_enemy(per_hit)
                    if w.vuln_heal > 0 and self.enemy_vuln > 0:
                        self.player_hp = min(self.player_max_hp, self.player_hp + w.vuln_heal)
                    if w.thorns > 0:
                        self._deal_damage_to_player(w.thorns)

                # Combo surge law: every 2nd attack played refunds energy + draws 1 card (max 2 triggers/turn)
                if (
                    w.combo_attack_energy > 0
                    and self.attacks_played % 2 == 0
                    and self.combo_triggers_this_turn < 2
                ):
                    self.combo_triggers_this_turn += 1
                    self.energy += w.combo_attack_energy
                    self._draw_into_empty_slots(1)

            # 2. Block resolution
            if spec.is_block and spec.block > 0:
                self.blocks_played += 1
                blk = max(1, int(round(spec.block * w.block_mult)))
                self.player_block += blk
                if w.block_to_str > 0:
                    self.player_str += w.block_to_str
                if w.block_deals_dmg > 0:
                    self._deal_damage_to_enemy(w.block_deals_dmg)

            # 3. Scaling / Debuff / Utility resolution
            if spec.strength_gain > 0:
                self.player_str += spec.strength_gain
            if spec.poison > 0:
                self.enemy_poison += spec.poison
            if spec.vulnerable > 0:
                self.enemy_vuln += spec.vulnerable
            if spec.energy_gain > 0:
                self.energy += spec.energy_gain
            if spec.draw > 0:
                self._draw_into_empty_slots(spec.draw)

        else:
            # End Player Turn -> discard remaining hand -> resolve Poison & Enemy Turn
            for idx in range(HAND_SIZE):
                if self.hand[idx] is not None:
                    self.discard_pile.append(self.hand[idx])  # type: ignore[arg-type]
                    self.hand[idx] = None

            # Enemy poison ticks BEFORE enemy acts (bypassing enemy block)
            if self.enemy_poison > 0 and self.enemy_hp > 0:
                p_dmg = max(1, int(round(self.enemy_poison * w.poison_mult)))
                self.enemy_hp = max(0, self.enemy_hp - p_dmg)
                self.enemy_poison = max(0, self.enemy_poison - 1)

            # Enemy acts if still alive
            if self.enemy_hp > 0:
                self.enemy_block = self.intent_block
                self._deal_damage_to_player(self.intent_dmg)
                self.enemy_str += self.intent_buff
                if self.enemy_vuln > 0:
                    self.enemy_vuln -= 1

            # Start next turn if both alive and under turn limit
            if self.enemy_hp > 0 and self.player_hp > 0:
                self.turn += 1
                if self.turn > self.max_turns:
                    # Timeout counts as a loss (prevents infinite stalling)
                    self.done = True
                    self.won = False
                else:
                    self.player_block = int(math.floor(self.player_block * w.block_retain))
                    self.energy = self.base_energy
                    self.attacks_played = 0
                    self.blocks_played = 0
                    self.combo_triggers_this_turn = 0
                    self._draw_into_empty_slots(HAND_SIZE)
                    self._roll_enemy_intent()

        # Check terminal conditions
        if not self.done:
            if self.enemy_hp <= 0 and self.player_hp > 0:
                self.done = True
                self.won = True
            elif self.player_hp <= 0:
                self.done = True
                self.won = False

        after = self._state_snapshot()
        deltas = np.array(
            [
                (after[0] - before[0]) / float(self.player_max_hp),
                (after[1] - before[1]) / 30.0,
                (after[2] - before[2]) / 10.0,
                (after[3] - before[3]) / 5.0,
                (after[4] - before[4]) / float(self.enemy_max_hp),
                (after[5] - before[5]) / 30.0,
                (after[6] - before[6]) / 20.0,
                (after[7] - before[7]) / 5.0,
            ],
            dtype=np.float32,
        )

        # Clean sparse-dominant terminal reward (+1 win / -1 loss + tiny HP margin tie-breaker)
        reward = 0.0
        if self.done:
            if self.won:
                reward = 1.0 + 0.25 * (self.player_hp / float(self.player_max_hp))
            else:
                reward = -1.0 - 0.25 * (self.enemy_hp / float(self.enemy_max_hp))

        return StepResult(
            obs=self._get_obs(),
            reward=reward,
            done=self.done,
            won=self.won,
            legal_mask=self.legal_mask(),
            deltas=deltas,
            info={
                "world": self.world.name,
                "turn": self.turn,
                "player_hp": self.player_hp,
                "enemy_hp": self.enemy_hp,
                "won": self.won,
            },
        )

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = self.player_hp / float(self.player_max_hp)
        obs[1] = min(self.player_block, 45) / 30.0
        obs[2] = self.energy / 5.0
        obs[3] = min(self.player_str, 15) / 10.0
        obs[4] = self.enemy_hp / float(self.enemy_max_hp)
        obs[5] = min(self.enemy_block, 45) / 30.0
        obs[6] = min(self.enemy_poison, 30) / 20.0
        obs[7] = min(self.enemy_vuln, 8) / 5.0
        obs[8] = min(self.intent_dmg, 45) / 30.0
        obs[9] = min(self.intent_block, 30) / 20.0
        obs[10] = min(self.intent_buff, 8) / 5.0
        obs[11] = self.turn / float(self.max_turns)
        obs[12] = min(self.attacks_played, 6) / 5.0
        obs[13] = min(self.blocks_played, 6) / 5.0
        obs[14] = len(self.draw_pile) / float(len(BASE_DECK))
        obs[15] = len(self.discard_pile) / float(len(BASE_DECK))

        for slot_idx, card in enumerate(self.hand):
            if card is not None:
                obs[GLOBAL_OBS_DIM + slot_idx * NUM_CARD_TYPES + int(card)] = 1.0
        return obs
