"""Card definitions for the RuleShift-Card tactical sandbox."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class CardId(IntEnum):
    """Distinct card types in the 12-card RuleShift deck."""

    STRIKE = 0          # 1E: Deal 6 dmg (1 hit)
    DEFEND = 1          # 1E: Gain 6 block
    FLURRY = 2          # 1E: Deal 3x3 dmg (3 hits; scales with Strength, punished by Thorns)
    HEAVY_BLOW = 3      # 2E: Deal 14 dmg (1 hit, 2x Strength scaling)
    IRON_WALL = 4       # 2E: Gain 13 block
    INFLAME = 5         # 1E: Gain +2 Strength (delayed payoff)
    VENOM = 6           # 1E: Apply 5 Poison (delayed damage, ignores Thorns & Armor Shell)
    CATALYST_STING = 7  # 1E: Deal 4 dmg (1 hit) + apply 4 Poison
    BASH = 8            # 2E: Deal 8 dmg (1 hit) + apply 2 Vulnerable (+50% attack dmg)
    BATTLE_SURGE = 9    # 0E: Gain +1 Energy + draw 1 card


NUM_CARD_TYPES: int = len(CardId)


@dataclass(frozen=True, slots=True)
class CardSpec:
    """Base nominal properties of a card (actual combat effects are modulated by WorldLaw)."""

    card_id: CardId
    name: str
    cost: int
    is_attack: bool = False
    is_block: bool = False
    damage: int = 0
    hits: int = 0
    str_mult: int = 1
    block: int = 0
    strength_gain: int = 0
    poison: int = 0
    vulnerable: int = 0
    energy_gain: int = 0
    draw: int = 0


CARD_SPECS: tuple[CardSpec, ...] = (
    CardSpec(CardId.STRIKE, "Strike", cost=1, is_attack=True, damage=6, hits=1),
    CardSpec(CardId.DEFEND, "Defend", cost=1, is_block=True, block=6),
    CardSpec(CardId.FLURRY, "Flurry", cost=1, is_attack=True, damage=3, hits=3),
    CardSpec(CardId.HEAVY_BLOW, "HeavyBlow", cost=2, is_attack=True, damage=14, hits=1, str_mult=2),
    CardSpec(CardId.IRON_WALL, "IronWall", cost=2, is_block=True, block=13),
    CardSpec(CardId.INFLAME, "Inflame", cost=1, strength_gain=2),
    CardSpec(CardId.VENOM, "Venom", cost=1, poison=5),
    CardSpec(CardId.CATALYST_STING, "CatalystSting", cost=1, is_attack=True, damage=4, hits=1, poison=4),
    CardSpec(CardId.BASH, "Bash", cost=2, is_attack=True, damage=8, hits=1, vulnerable=2),
    CardSpec(CardId.BATTLE_SURGE, "BattleSurge", cost=0, energy_gain=1, draw=1),
)

# 12-card balanced starting deck: 2 Strikes, 2 Defends, and 1 of each specialist card.
BASE_DECK: tuple[CardId, ...] = (
    CardId.STRIKE,
    CardId.STRIKE,
    CardId.DEFEND,
    CardId.DEFEND,
    CardId.FLURRY,
    CardId.HEAVY_BLOW,
    CardId.IRON_WALL,
    CardId.INFLAME,
    CardId.VENOM,
    CardId.CATALYST_STING,
    CardId.BASH,
    CardId.BATTLE_SURGE,
)
