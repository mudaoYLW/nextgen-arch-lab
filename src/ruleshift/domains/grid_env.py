"""RuleShift-Grid: A completely non-card 5x5 spatial physics & hazard sandbox.

Designed as an independent cross-domain blind test of whether an architecture is a
truly general primitive rather than card-game-specific.

Key differences from RuleShift-Card:
- Spatial 2D kinematics on a 5x5 grid with walls, Goal, Type-A hazards, and Type-B pads.
- 5 continuous-control-like discrete actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=RECHARGE/WAIT.
- NO cards, NO hand slots, NO End-Turn concept, NO turn phases.
- Emits the exact same interface (`obs` shape (56,), `legal_mask` shape (5,), `deltas` shape (8,))
  so ALL baselines (B0..B4) and generic Latent-CDV run cleanly with zero task-specific glue.

Hidden GridWorldLaw parameters are NEVER exposed in `obs`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ruleshift.env import NUM_ACTIONS, OBS_DIM, StepResult

GRID_SIZE: int = 5
# Tile codes on the 5x5 board:
TILE_EMPTY: int = 0
TILE_WALL: int = 1
TILE_GOAL: int = 2
TILE_A: int = 3   # Normally LAVA (lethal); in `lava_swap`, becomes SAFE/BOOST!
TILE_B: int = 4   # Normally RECHARGE/BOOST pad; in `lava_swap`, becomes LAVA (lethal)!

# Actions: 0=UP(-1,0), 1=DOWN(+1,0), 2=LEFT(0,-1), 3=RIGHT(0,+1), 4=WAIT/RECHARGE(0,0)
BASE_VECS: tuple[tuple[int, int], ...] = (
    (-1, 0),  # 0: UP
    (1, 0),   # 1: DOWN
    (0, -1),  # 2: LEFT
    (0, 1),   # 3: RIGHT
    (0, 0),   # 4: WAIT/RECHARGE
)


@dataclass(frozen=True, slots=True)
class GridWorldLaw:
    """Hidden spatial physics & hazard semantics for RuleShift-Grid."""

    name: str
    description: str
    # Exact (dr, dc) displacement mapping for actions 0..4
    action_vecs: tuple[tuple[int, int], ...] = BASE_VECS
    wind: tuple[int, int] = (0, 0)         # Extra drift added to move actions (0..3)
    stride: int = 1                         # Cells moved per action step
    swap_ab_hazards: bool = False           # If True: TILE_A is safe boost, TILE_B is lethal lava!
    move_energy_cost: int = 1               # Stamina cost per move action (0..3)
    wait_energy_gain: int = 3               # Stamina restored on WAIT (action 4)
    start_energy: int = 14                  # Starting stamina (if <= 0, agent collapses!)
    max_steps: int = 18


GRID_NAMED_WORLDS: dict[str, GridWorldLaw] = {
    # --- Disjoint Training Worlds ---
    "standard": GridWorldLaw(
        name="standard",
        description="Standard grid physics: normal 4-way movement, Tile-A = Lava, Tile-B = Energy Pad.",
    ),
    "wind_east": GridWorldLaw(
        name="wind_east",
        description="Strong eastward wind drifts moves +1 col East when unobstructed.",
        wind=(0, 1),
        start_energy=16,
    ),
    "wind_south": GridWorldLaw(
        name="wind_south",
        description="Strong southward wind drifts moves +1 row South when unobstructed.",
        wind=(1, 0),
        start_energy=16,
    ),
    "heavy_gravity": GridWorldLaw(
        name="heavy_gravity",
        description="Moving costs 3 stamina; must use WAIT/RECHARGE (action 4) or Tile-B pads to reach Goal.",
        move_energy_cost=3,
        wait_energy_gain=5,
        start_energy=9,
        max_steps=20,
    ),
    # --- Strictly Held-Out Unseen Test Worlds ---
    "inverted_axes": GridWorldLaw(
        name="inverted_axes",
        description="100% INVERTED controls: UP<->DOWN and LEFT<->RIGHT!",
        action_vecs=((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)),
    ),
    "rotated_90": GridWorldLaw(
        name="rotated_90",
        description="90-degree clockwise rotated controls: UP->RIGHT, RIGHT->DOWN, DOWN->LEFT, LEFT->UP!",
        action_vecs=((0, 1), (0, -1), (-1, 0), (1, 0), (0, 0)),
    ),
    "lava_swap": GridWorldLaw(
        name="lava_swap",
        description="Hazard inversion: Tile-A (formerly Lava) restores stamina, Tile-B (formerly safe) is LETHAL!",
        swap_ab_hazards=True,
    ),
    "diagonal_shear": GridWorldLaw(
        name="diagonal_shear",
        description="Diagonal kinematics: UP=NE(-1,+1), DOWN=SW(+1,-1), LEFT=NW(-1,-1), RIGHT=SE(+1,+1), WAIT=N(-1,0)!",
        action_vecs=((-1, 1), (1, -1), (-1, -1), (1, 1), (-1, 0)),
        max_steps=20,
        start_energy=16,
    ),
}

GRID_TRAIN_WORLDS: tuple[str, ...] = ("standard", "wind_east", "wind_south", "heavy_gravity")
GRID_HELD_OUT_WORLDS: tuple[str, ...] = ("inverted_axes", "rotated_90", "lava_swap", "diagonal_shear")


def get_grid_world(name: str) -> GridWorldLaw:
    if name not in GRID_NAMED_WORLDS:
        raise KeyError(f"Unknown grid world {name!r}. Available: {list(GRID_NAMED_WORLDS)}")
    return GRID_NAMED_WORLDS[name]


def sample_procedural_grid_world(seed: int) -> GridWorldLaw:
    """Generate coherent spatial physics variations (wind / gravity / stride) for pretraining.

    Control inversions, rotations, hazard swaps, and diagonal shear are reserved strictly
    for the held-out test worlds (`GRID_HELD_OUT_WORLDS`).
    """
    rng = np.random.default_rng(seed)
    arch = int(rng.integers(0, 4))
    if arch == 0:
        return GridWorldLaw(name=f"gproc_{seed}", description="standard_var", start_energy=15)
    elif arch == 1:
        winds = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        w = winds[int(rng.integers(0, len(winds)))]
        return GridWorldLaw(name=f"gproc_{seed}", description=f"wind={w}", wind=w, start_energy=16)
    elif arch == 2:
        cost = int(rng.choice([2, 3]))
        return GridWorldLaw(
            name=f"gproc_{seed}",
            description=f"heavy cost={cost}",
            move_energy_cost=cost,
            wait_energy_gain=cost + 2,
            start_energy=9,
            max_steps=20,
        )
    else:
        return GridWorldLaw(
            name=f"gproc_{seed}",
            description="long_stride",
            stride=2,
            start_energy=16,
            max_steps=18,
        )


class RuleShiftGridEnv:
    """5x5 spatial navigation environment with hidden kinematics and hazard laws.

    Observation vector (56 dims, NO GridWorldLaw parameters exposed):
      [0..1]:   agent (r, c) normalized to [0, 1]
      [2..3]:   goal (gr, gc) normalized to [0, 1]
      [4..5]:   signed delta to goal (gr - r, gc - c) / 4.0
      [6]:      Manhattan distance to goal / 8.0
      [7]:      energy / 16.0
      [8]:      step_count / max_steps
      [9]:      alive flag (1.0 or 0.0)
      [10..11]: nearest Tile-A relative vector (da_r, da_c) / 4.0
      [12..13]: nearest Tile-B relative vector (db_r, db_c) / 4.0
      [14..15]: current tile indicators [on_A, on_B]
      [16..55]: 8 surrounding cells (N,S,W,E,NE,NW,SE,SW) x 5 one-hot tile types (Empty,Wall,Goal,A,B)
    """

    def __init__(
        self,
        world: GridWorldLaw | str = "standard",
        noise_level: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.world: GridWorldLaw = get_grid_world(world) if isinstance(world, str) else world
        self.noise_level = float(noise_level)
        self.rng = np.random.default_rng(seed)

        self.grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
        self.agent_r = 0
        self.agent_c = 0
        self.goal_r = GRID_SIZE - 1
        self.goal_c = GRID_SIZE - 1
        self.energy = self.world.start_energy
        self.steps = 0
        self.done = False
        self.won = False
        self.alive = True

    def set_world(self, world: GridWorldLaw | str) -> None:
        self.world = get_grid_world(world) if isinstance(world, str) else world

    def _has_safe_path(self) -> bool:
        """BFS check guaranteeing every generated board is solvable under the active world's hazards & actions."""
        w = self.world
        lethal_tile = TILE_B if w.swap_ab_hazards else TILE_A
        start = (self.agent_r, self.agent_c)
        goal = (self.goal_r, self.goal_c)
        visited = {start}
        queue = [start]
        while queue:
            r, c = queue.pop(0)
            if (r, c) == goal:
                return True
            for a in range(NUM_ACTIONS):
                nr, nc = self._simulate_move(r, c, a, deterministic=True)
                if (nr, nc) not in visited and self.grid[nr, nc] != lethal_tile:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Sample a guaranteed-solvable 5x5 layout with Goal, 2 Walls, 3 Tile-A, 3 Tile-B
        for _ in range(40):
            self.grid.fill(TILE_EMPTY)
            coords = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
            perm = self.rng.permutation(len(coords))
            picked = [coords[int(i)] for i in perm]

            self.agent_r, self.agent_c = picked[0]
            # Pick a goal at Manhattan distance >= 3 from agent
            goal_pos = None
            for pos in picked[1:]:
                if abs(pos[0] - self.agent_r) + abs(pos[1] - self.agent_c) >= 3:
                    goal_pos = pos
                    break
            assert goal_pos is not None
            self.goal_r, self.goal_c = goal_pos
            self.grid[self.goal_r, self.goal_c] = TILE_GOAL

            remaining = [p for p in picked[1:] if p != goal_pos]
            for pos in remaining[0:2]:
                self.grid[pos] = TILE_WALL
            for pos in remaining[2:5]:
                self.grid[pos] = TILE_A
            for pos in remaining[5:8]:
                self.grid[pos] = TILE_B

            if self._has_safe_path():
                break

        self.energy = self.world.start_energy
        self.steps = 0
        self.done = False
        self.won = False
        self.alive = True
        return self._get_obs(), self.legal_mask()

    def legal_mask(self) -> np.ndarray:
        return np.ones(NUM_ACTIONS, dtype=bool)

    def _simulate_move(self, r: int, c: int, action: int, *, deterministic: bool = False) -> tuple[int, int]:
        w = self.world
        dr, dc = w.action_vecs[action]
        if action < 4:
            dr = dr * w.stride + w.wind[0]
            dc = dc * w.stride + w.wind[1]
        if not deterministic and self.noise_level > 0.0 and self.rng.random() < 0.25 * self.noise_level:
            # Stochastic slip: small chance of staying put or slipping 1 orthogonal cell
            slip = BASE_VECS[int(self.rng.integers(0, NUM_ACTIONS))]
            dr, dc = slip

        nr = int(np.clip(r + dr, 0, GRID_SIZE - 1))
        nc = int(np.clip(c + dc, 0, GRID_SIZE - 1))
        if self.grid[nr, nc] == TILE_WALL:
            return r, c
        return nr, nc

    def _snapshot(self) -> np.ndarray:
        dist = (abs(self.goal_r - self.agent_r) + abs(self.goal_c - self.agent_c)) / 8.0
        return np.array(
            [
                self.agent_r / 4.0,
                self.agent_c / 4.0,
                (self.goal_r - self.agent_r) / 4.0,
                (self.goal_c - self.agent_c) / 4.0,
                dist,
                self.energy / 16.0,
                self.steps / float(self.world.max_steps),
                1.0 if self.alive else 0.0,
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> StepResult:
        if self.done:
            raise RuntimeError("Cannot call step() on finished episode; call reset().")
        if action < 0 or action >= NUM_ACTIONS:
            raise ValueError(f"Illegal action {action}")

        before = self._snapshot()
        prev_dist = abs(self.goal_r - self.agent_r) + abs(self.goal_c - self.agent_c)
        w = self.world
        self.steps += 1

        # Apply spatial movement
        nr, nc = self._simulate_move(self.agent_r, self.agent_c, action, deterministic=False)
        self.agent_r, self.agent_c = nr, nc

        # Energy dynamics
        if action == 4 and w.action_vecs[4] == (0, 0):
            self.energy = min(16, self.energy + w.wait_energy_gain)
        else:
            self.energy -= w.move_energy_cost

        tile = int(self.grid[self.agent_r, self.agent_c])
        lethal_tile = TILE_B if w.swap_ab_hazards else TILE_A
        boost_tile = TILE_A if w.swap_ab_hazards else TILE_B
        new_dist = abs(self.goal_r - self.agent_r) + abs(self.goal_c - self.agent_c)

        # Mild potential-based shaping (invariant across laws!) helps all RL baselines avoid wait-collapse
        reward = 0.04 * float(prev_dist - new_dist) - 0.01
        if tile == TILE_GOAL:
            self.done = True
            self.won = True
            reward = 1.0 + 0.25 * max(0.0, 1.0 - self.steps / float(w.max_steps))
        elif tile == lethal_tile:
            self.done = True
            self.won = False
            self.alive = False
            reward = -1.25
        else:
            if tile == boost_tile:
                self.energy = min(16, self.energy + 3)
            if self.energy <= 0 or self.steps >= w.max_steps:
                self.done = True
                self.won = False
                self.alive = self.energy > 0
                dist_frac = new_dist / 8.0
                reward = -1.0 - 0.25 * dist_frac

        after = self._snapshot()
        deltas = (after - before).astype(np.float32)

        return StepResult(
            obs=self._get_obs(),
            reward=reward,
            done=self.done,
            won=self.won,
            legal_mask=self.legal_mask(),
            deltas=deltas,
            info={
                "world": w.name,
                "turn": self.steps,
                "player_hp": max(0, self.energy),
                "enemy_hp": abs(self.goal_r - self.agent_r) + abs(self.goal_c - self.agent_c),
                "won": self.won,
            },
        )

    def _nearest_tile_rel(self, tile_code: int) -> tuple[float, float]:
        best_d = 999
        best_rel = (0.0, 0.0)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if self.grid[r, c] == tile_code:
                    d = abs(r - self.agent_r) + abs(c - self.agent_c)
                    if d < best_d:
                        best_d = d
                        best_rel = ((r - self.agent_r) / 4.0, (c - self.agent_c) / 4.0)
        return best_rel

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = self.agent_r / 4.0
        obs[1] = self.agent_c / 4.0
        obs[2] = self.goal_r / 4.0
        obs[3] = self.goal_c / 4.0
        obs[4] = (self.goal_r - self.agent_r) / 4.0
        obs[5] = (self.goal_c - self.agent_c) / 4.0
        obs[6] = (abs(self.goal_r - self.agent_r) + abs(self.goal_c - self.agent_c)) / 8.0
        obs[7] = max(0, self.energy) / 16.0
        obs[8] = self.steps / float(self.world.max_steps)
        obs[9] = 1.0 if self.alive else 0.0
        obs[10], obs[11] = self._nearest_tile_rel(TILE_A)
        obs[12], obs[13] = self._nearest_tile_rel(TILE_B)
        cur_tile = int(self.grid[self.agent_r, self.agent_c])
        obs[14] = 1.0 if cur_tile == TILE_A else 0.0
        obs[15] = 1.0 if cur_tile == TILE_B else 0.0

        # 8 surrounding neighborhood cells x 5 one-hot tile types (dims 16..55)
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (-1, -1), (1, 1), (1, -1)]
        for i, (dr, dc) in enumerate(neighbors):
            nr, nc = self.agent_r + dr, self.agent_c + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                t = int(self.grid[nr, nc])
            else:
                t = TILE_WALL  # Out of bounds behaves as a Wall
            obs[16 + i * 5 + t] = 1.0
        return obs
