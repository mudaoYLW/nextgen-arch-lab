"""Hidden causal WorldLaws for RuleShift-Card.

IMPORTANT: WorldLaw parameters are NEVER exposed in the agent's observation vector.
An agent must infer the active world's hidden rules strictly from interacting and
observing state transitions (HP, block, buffs, poison, energy deltas).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class WorldLaw:
    """Structured causal rules governing combat dynamics in a given world."""

    name: str
    description: str
    # Combat modulation laws
    thorns: int = 0                  # Damage reflected to player per attack hit
    armor_shell: float = 1.0         # Multiplier on direct attack damage dealt to enemy
    poison_mult: float = 1.0         # Multiplier on end-of-turn poison tick damage
    block_mult: float = 1.0          # Multiplier on block gained by player
    block_retain: float = 0.0        # Fraction of player block retained across turns (0..1)
    block_to_str: int = 0            # Strength gained whenever player plays a block card
    block_deals_dmg: int = 0         # Bonus direct damage dealt to enemy when playing a block card
    strike_self_dmg: int = 0         # Self-damage taken when playing STRIKE
    vuln_heal: int = 0               # Player HP healed per attack hit on a Vulnerable enemy
    combo_attack_energy: int = 0     # Energy refunded (+1 draw) on every 2nd attack played in a turn
    player_dmg_mult: float = 1.0     # Global player attack damage multiplier
    enemy_dmg_mult: float = 1.0      # Global enemy attack damage multiplier
    enemy_hp_mult: float = 1.0       # Enemy starting HP multiplier


NAMED_WORLDS: dict[str, WorldLaw] = {
    "standard": WorldLaw(
        name="standard",
        description="Standard rules: balanced Strength, Vulnerable, Block, and Poison.",
    ),
    "thorns": WorldLaw(
        name="thorns",
        description="Enemy reflects 5 dmg per hit and Poison ticks 1.6x; Flurry is a trap, Venom/Block/HeavyBlow shine.",
        thorns=5,
        poison_mult=1.60,
        enemy_hp_mult=0.72,
        enemy_dmg_mult=0.82,
    ),
    "iron_shell": WorldLaw(
        name="iron_shell",
        description="Direct attacks deal only 15% dmg, while Poison ticks at 2.6x dmg; must pivot to Poison + defense.",
        armor_shell=0.15,
        poison_mult=2.60,
        enemy_hp_mult=0.92,
        enemy_dmg_mult=1.02,
    ),
    "shield_master": WorldLaw(
        name="shield_master",
        description="Every Block card grants +3 Strength and 80% unused Block carries over; enemy hits 45% harder.",
        block_to_str=3,
        block_retain=0.80,
        enemy_hp_mult=1.35,
        enemy_dmg_mult=1.45,
    ),
    "vampiric_vuln": WorldLaw(
        name="vampiric_vuln",
        description="Enemy hits 45% harder, but every attack hit on a Vulnerable enemy heals +8 HP.",
        vuln_heal=8,
        enemy_dmg_mult=1.45,
        enemy_hp_mult=0.92,
    ),
    "glass_cannon": WorldLaw(
        name="glass_cannon",
        description="Block is nerfed to 10%, while attacks hit at 2.2x vs 1.55x enemy dmg; pure burst race.",
        player_dmg_mult=2.20,
        enemy_dmg_mult=1.55,
        block_mult=0.10,
        enemy_hp_mult=1.08,
    ),
    "combo_surge": WorldLaw(
        name="combo_surge",
        description="Every 2nd attack in a turn refunds +2 Energy and draws 1 card; massive boss HP requires combo chains.",
        combo_attack_energy=2,
        enemy_hp_mult=1.65,
        enemy_dmg_mult=1.22,
    ),
    "mirror_curse": WorldLaw(
        name="mirror_curse",
        description="Playing Strike deals 8 self-damage and direct attacks do 50%, while Block cards blast enemy for 11 dmg!",
        strike_self_dmg=8,
        block_deals_dmg=11,
        armor_shell=0.50,
        enemy_hp_mult=1.02,
        enemy_dmg_mult=1.10,
    ),
}

WORLD_ORDER: tuple[str, ...] = tuple(NAMED_WORLDS.keys())


def get_world(name: str) -> WorldLaw:
    """Return a named WorldLaw by key."""
    if name not in NAMED_WORLDS:
        raise KeyError(f"Unknown world {name!r}. Available: {list(NAMED_WORLDS)}")
    return NAMED_WORLDS[name]


def sample_procedural_world(seed: int) -> WorldLaw:
    """Generate a structured, solvable unseen WorldLaw from orthogonal causal atoms.

    Used for Exam 3 (Forward Transfer / Meta-Learning) across dozens of novel worlds.
    """
    rng = np.random.default_rng(seed)
    archetype = int(rng.integers(0, 6))
    thorns = 0
    armor_shell = 1.0
    poison_mult = 1.0
    block_mult = 1.0
    block_retain = 0.0
    block_to_str = 0
    block_deals_dmg = 0
    strike_self_dmg = 0
    vuln_heal = 0
    combo_attack_energy = 0
    player_dmg_mult = 1.0
    enemy_dmg_mult = 1.0
    enemy_hp_mult = 1.0

    if archetype == 0:  # Thorns family
        thorns = int(rng.integers(5, 8))
        poison_mult = float(rng.choice([1.2, 1.5, 1.8]))
        enemy_hp_mult = 0.80
        enemy_dmg_mult = 0.90
    elif archetype == 1:  # Armor + Poison family
        armor_shell = float(rng.choice([0.15, 0.20, 0.25]))
        poison_mult = float(rng.choice([2.25, 2.5, 2.75]))
        enemy_hp_mult = 0.88
        enemy_dmg_mult = 0.95
    elif archetype == 2:  # Shield-scaling family
        block_to_str = int(rng.choice([2, 3, 4]))
        block_retain = float(rng.choice([0.65, 0.80, 0.90]))
        enemy_hp_mult = 1.25 + 0.04 * block_to_str
        enemy_dmg_mult = 1.40
    elif archetype == 3:  # Vampiric / tempo family
        vuln_heal = int(rng.choice([5, 6, 7]))
        enemy_dmg_mult = float(rng.choice([1.55, 1.65, 1.75]))
        enemy_hp_mult = 1.00
    elif archetype == 4:  # High-lethality / combo family
        player_dmg_mult = float(rng.choice([1.75, 1.95, 2.15]))
        block_mult = float(rng.choice([0.10, 0.15, 0.25]))
        enemy_dmg_mult = float(rng.choice([1.60, 1.75, 1.85]))
        combo_attack_energy = int(rng.choice([0, 1]))
        enemy_hp_mult = 1.05 + 0.15 * combo_attack_energy
    else:  # Counter-curse family
        strike_self_dmg = int(rng.choice([6, 8, 10]))
        block_deals_dmg = int(rng.choice([10, 11, 13]))
        armor_shell = 0.50
        enemy_hp_mult = 1.02
        enemy_dmg_mult = 1.10

    return WorldLaw(
        name=f"proc_{seed}",
        description=f"Procedural world (seed={seed}, archetype={archetype})",
        thorns=thorns,
        armor_shell=armor_shell,
        poison_mult=poison_mult,
        block_mult=block_mult,
        block_retain=block_retain,
        block_to_str=block_to_str,
        block_deals_dmg=block_deals_dmg,
        strike_self_dmg=strike_self_dmg,
        vuln_heal=vuln_heal,
        combo_attack_energy=combo_attack_energy,
        player_dmg_mult=player_dmg_mult,
        enemy_dmg_mult=enemy_dmg_mult,
        enemy_hp_mult=enemy_hp_mult,
    )
