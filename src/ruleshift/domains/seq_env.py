"""RuleShift-Seq: Pure Symbolic / Algorithmic 4-Register Sequence Rule-Induction Sandbox.

Third completely independent benchmark domain (ZERO cards, ZERO 2D spatial grid, ZERO HP/energy!):
Tests whether an architecture can induce abstract symbolic/algorithmic laws in 1-10 episodes:
- State: 4-slot symbolic tape `seq in {0,1,2,3,4}^4`, target `goal in {0,1,2,3,4}^4`, cursor `pos in {0,1,2,3}`.
- Actions (5 discrete CPU opcodes):
    0: OP_INC   (default: s[pos] = (s[pos] + 1) % 5)
    1: OP_DEC   (default: s[pos] = (s[pos] - 1) % 5)
    2: OP_RIGHT (default: pos = (pos + 1) % 4)
    3: OP_LEFT  (default: pos = (pos - 1) % 4)
    4: OP_SWAP  (default: swap s[pos], s[(pos+1)%4])
- Emits the exact standard interface (`obs` shape (56,), `legal_mask` shape (5,), `deltas` shape (8,))
  so ALL baselines (B0..B4) and our A4/A5/A6 architectures run head-to-head with zero glue code.
- Hidden `SeqWorldLaw` is NEVER exposed in `obs`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from ruleshift.env import NUM_ACTIONS, OBS_DIM, StepResult

TAPE_LEN: int = 4
ALPHABET: int = 5  # Symbols 0..4 (Z_5)


@dataclass(frozen=True, slots=True)
class SeqWorldLaw:
    """Hidden symbolic / algorithmic execution semantics for RuleShift-Seq."""

    name: str
    description: str
    # Opcode permutation: external action `a` executes internal primitive `op_perm[a]`
    # Internal primitives: 0=arith_a, 1=arith_b, 2=cursor_right, 3=cursor_left, 4=op4
    op_perm: tuple[int, int, int, int, int] = (0, 1, 2, 3, 4)
    # Affine modular arithmetic on Z_5:
    #   prim 0: s -> (mul_a * s + add_a) % 5
    #   prim 1: s -> (mul_b * s + add_b) % 5
    mul_a: int = 1
    add_a: int = 1
    mul_b: int = 1
    add_b: int = 4  # -1 mod 5
    cursor_step: int = 1            # +1 normal, -1 inverted
    auto_advance: int = 0           # cursor shift after arith edit (0 or +1)
    coupled_delta: int = 0          # if != 0, arith edits also shift s[(pos+1)%4] by coupled_delta*(+1/-1)
    op4_mode: str = "swap"          # "swap" | "rotate_left" | "complement"
    forbidden_sym: int = -1         # if >= 0, writing this symbol at cursor causes instant fault (-1.25, done!)
    max_steps: int = 12


SEQ_NAMED_WORLDS: dict[str, SeqWorldLaw] = {
    # --- Disjoint Training Worlds ---
    "standard": SeqWorldLaw(
        name="standard",
        description="Standard Z_5 register machine: INC(+1), DEC(-1), RIGHT(+1), LEFT(-1), SWAP(pos, pos+1).",
    ),
    "step2_arith": SeqWorldLaw(
        name="step2_arith",
        description="Double-step modular arithmetic: INC(+2 mod 5), DEC(-2 mod 5).",
        add_a=2,
        add_b=3,
    ),
    "auto_advance": SeqWorldLaw(
        name="auto_advance",
        description="Tape-writer mode: every INC/DEC automatically advances cursor +1.",
        auto_advance=1,
    ),
    "coupled_neighbor": SeqWorldLaw(
        name="coupled_neighbor",
        description="Coupled registers: INC/DEC also shifts adjacent register (pos+1)%4 by +/-1.",
        coupled_delta=1,
    ),
    # --- Strictly Held-Out Unseen Symbolic Test Worlds ---
    "cipher_invert": SeqWorldLaw(
        name="cipher_invert",
        description="Inverted arithmetic (+1<->-1), inverted cursor (R<->L), and OP4 rotates entire tape left!",
        add_a=4,
        add_b=1,
        cursor_step=-1,
        op4_mode="rotate_left",
    ),
    "mod_multiply": SeqWorldLaw(
        name="mod_multiply",
        description="Nonlinear Galois-field F_5 arithmetic: OP0=(2s+3)%5, OP1=(3s+1)%5 + coupled ripple + rotate_left!",
        mul_a=2,
        add_a=3,
        mul_b=3,
        add_b=1,
        coupled_delta=1,
        op4_mode="rotate_left",
    ),
    "op_permute": SeqWorldLaw(
        name="op_permute",
        description="Unknown CPU ISA: all 5 opcodes scrambled (0->LEFT, 1->SWAP, 2->INC, 3->DEC, 4->RIGHT)!",
        op_perm=(3, 4, 0, 1, 2),
    ),
    "cursed_symbol": SeqWorldLaw(
        name="cursed_symbol",
        description="Symbol 2 is a LETHAL hardware fault (-1.25 crash), and OP4 becomes Complement (4 - s) to jump over 2!",
        op4_mode="complement",
        forbidden_sym=2,
    ),
}

SEQ_TRAIN_WORLDS: tuple[str, ...] = ("standard", "step2_arith", "auto_advance", "coupled_neighbor")
SEQ_HELD_OUT_WORLDS: tuple[str, ...] = ("cipher_invert", "mod_multiply", "op_permute", "cursed_symbol")


def get_seq_world(name: str) -> SeqWorldLaw:
    if name not in SEQ_NAMED_WORLDS:
        raise KeyError(f"Unknown seq world {name!r}. Available: {list(SEQ_NAMED_WORLDS)}")
    return SEQ_NAMED_WORLDS[name]


def sample_procedural_seq_world(seed: int) -> SeqWorldLaw:
    """Sample coherent training variations (strides, auto-advance, mild coupling).

    Opcode scrambling, sign/cursor inversion, nonlinear Galois multiplication, and forbidden-symbol
    faults are strictly reserved for `SEQ_HELD_OUT_WORLDS`.
    """
    rng = np.random.default_rng(seed)
    arch = int(rng.integers(0, 4))
    if arch == 0:
        return SeqWorldLaw(name=f"sproc_{seed}", description="standard_var")
    elif arch == 1:
        return SeqWorldLaw(name=f"sproc_{seed}", description="step2", add_a=2, add_b=3)
    elif arch == 2:
        return SeqWorldLaw(name=f"sproc_{seed}", description="auto_adv", auto_advance=1)
    else:
        return SeqWorldLaw(name=f"sproc_{seed}", description="coupled", coupled_delta=1)


def _circ_dist(a: int, b: int) -> int:
    d = abs(a - b) % ALPHABET
    return min(d, ALPHABET - d)


def apply_seq_law(
    seq: tuple[int, int, int, int],
    pos: int,
    action: int,
    law: SeqWorldLaw,
) -> tuple[tuple[int, int, int, int], int, bool]:
    """Pure transition helper returning `(next_seq, next_pos, fault_triggered)`."""
    prim = law.op_perm[action]
    s = list(seq)
    npos = pos
    fault = False

    if prim == 0:
        s[pos] = (law.mul_a * s[pos] + law.add_a) % ALPHABET
        if law.coupled_delta != 0:
            nxt = (pos + 1) % TAPE_LEN
            s[nxt] = (s[nxt] + law.coupled_delta) % ALPHABET
        if law.forbidden_sym >= 0 and s[pos] == law.forbidden_sym:
            fault = True
        if law.auto_advance != 0:
            npos = (pos + law.auto_advance) % TAPE_LEN
    elif prim == 1:
        s[pos] = (law.mul_b * s[pos] + law.add_b) % ALPHABET
        if law.coupled_delta != 0:
            nxt = (pos + 1) % TAPE_LEN
            s[nxt] = (s[nxt] - law.coupled_delta) % ALPHABET
        if law.forbidden_sym >= 0 and s[pos] == law.forbidden_sym:
            fault = True
        if law.auto_advance != 0:
            npos = (pos + law.auto_advance) % TAPE_LEN
    elif prim == 2:
        npos = (pos + law.cursor_step) % TAPE_LEN
    elif prim == 3:
        npos = (pos - law.cursor_step) % TAPE_LEN
    else:  # prim == 4
        if law.op4_mode == "swap":
            nxt = (pos + 1) % TAPE_LEN
            s[pos], s[nxt] = s[nxt], s[pos]
        elif law.op4_mode == "rotate_left":
            s = [s[1], s[2], s[3], s[0]]
        elif law.op4_mode == "complement":
            s[pos] = (ALPHABET - 1 - s[pos]) % ALPHABET
            if law.forbidden_sym >= 0 and s[pos] == law.forbidden_sym:
                fault = True

    return (s[0], s[1], s[2], s[3]), npos, fault


def seq_bfs_first_action(
    seq: tuple[int, int, int, int],
    pos: int,
    goal: tuple[int, int, int, int],
    law: SeqWorldLaw,
    max_depth: int = 8,
) -> tuple[int, int]:
    """Return `(best_first_action, optimal_distance)` via BFS; `(-1, 99)` if unreachable."""
    if seq == goal:
        return 2, 0
    visited = {(seq, pos)}
    q: deque[tuple[tuple[int, int, int, int], int, int, int]] = deque([(seq, pos, -1, 0)])
    while q:
        cur_s, cur_p, first_a, depth = q.popleft()
        if depth >= max_depth:
            continue
        for a in range(NUM_ACTIONS):
            ns, np_, fault = apply_seq_law(cur_s, cur_p, a, law)
            if fault:
                continue
            fa = a if first_a == -1 else first_a
            if ns == goal:
                return fa, depth + 1
            st = (ns, np_)
            if st not in visited:
                visited.add(st)
                q.append((ns, np_, fa, depth + 1))
    return -1, 99


class RuleShiftSeqEnv:
    """4-Register Symbolic Sequence Machine with hidden algebraic & algorithmic WorldLaws.

    Observation vector (56 dims, ZERO SeqWorldLaw parameters exposed):
      [0..3]:   cursor position one-hot (4)
      [4]:      exact match fraction (# matching slots / 4)
      [5..8]:   per-slot circular distance to goal / 2.0 (4)
      [9]:      total circular distance / 8.0
      [10]:     step_count / max_steps
      [11]:     cursor_pos / 3.0
      [12..15]: per-slot mismatch flag (1.0 if s[i] != g[i] else 0.0) (4)
      [16..35]: current sequence 4 slots x 5 symbol one-hots (20)
      [36..55]: goal sequence 4 slots x 5 symbol one-hots (20)
    """

    def __init__(
        self,
        world: SeqWorldLaw | str = "standard",
        noise_level: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.world: SeqWorldLaw = get_seq_world(world) if isinstance(world, str) else world
        self.noise_level = float(noise_level)
        self.rng = np.random.default_rng(seed)

        self.seq: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.goal: tuple[int, int, int, int] = (1, 1, 1, 1)
        self.pos: int = 0
        self.steps: int = 0
        self.done: bool = False
        self.won: bool = False
        self.alive: bool = True

    def set_world(self, world: SeqWorldLaw | str) -> None:
        self.world = get_seq_world(world) if isinstance(world, str) else world

    def _total_dist(self, s: tuple[int, int, int, int]) -> int:
        return sum(_circ_dist(s[i], self.goal[i]) for i in range(TAPE_LEN))

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        w = self.world
        # Sample a guaranteed-solvable puzzle 3..5 optimal steps away from goal under active law!
        # Start from a random safe start state, execute 3..5 random non-faulty steps to generate a
        # guaranteed-reachable goal (and ensure goal != start & goal avoids forbidden_sym!).
        valid_syms = [x for x in range(ALPHABET) if x != w.forbidden_sym]
        for _ in range(40):
            start = tuple(int(self.rng.choice(valid_syms)) for _ in range(TAPE_LEN))
            pos0 = int(self.rng.integers(0, TAPE_LEN))
            cur_s, cur_p = start, pos0
            n_walk = int(self.rng.integers(3, 6))
            ok = True
            for _ in range(n_walk):
                a = int(self.rng.integers(0, NUM_ACTIONS))
                ns, np_, fault = apply_seq_law(cur_s, cur_p, a, w)
                if fault:
                    ok = False
                    break
                cur_s, cur_p = ns, np_
            if not ok or cur_s == start:
                continue
            # Ensure non-trivial difficulty (at least 2 registers differ, or 3+ steps)
            if sum(int(start[i] != cur_s[i]) for i in range(TAPE_LEN)) < 2:
                continue
            self.seq = start
            self.goal = cur_s
            self.pos = pos0
            break
        else:
            self.seq = (0, 1, 0, 1)
            self.goal = (1, 0, 1, 0)
            self.pos = 0

        self.steps = 0
        self.done = False
        self.won = False
        self.alive = True
        return self._get_obs(), self.legal_mask()

    def legal_mask(self) -> np.ndarray:
        return np.ones(NUM_ACTIONS, dtype=bool)

    def _snapshot(self) -> np.ndarray:
        matches = sum(int(self.seq[i] == self.goal[i]) for i in range(TAPE_LEN)) / float(TAPE_LEN)
        dist = self._total_dist(self.seq) / 8.0
        return np.array(
            [
                self.seq[0] / 4.0,
                self.seq[1] / 4.0,
                self.seq[2] / 4.0,
                self.seq[3] / 4.0,
                self.pos / 3.0,
                matches,
                dist,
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
        prev_matches = sum(int(self.seq[i] == self.goal[i]) for i in range(TAPE_LEN))
        prev_dist = self._total_dist(self.seq)
        w = self.world
        self.steps += 1

        # Optional execution jitter under Exam 4 (noise_level > 0)
        eff_action = action
        if self.noise_level > 0.0 and self.rng.random() < 0.25 * self.noise_level:
            eff_action = int(self.rng.integers(0, NUM_ACTIONS))

        ns, np_, fault = apply_seq_law(self.seq, self.pos, eff_action, w)
        self.seq = ns
        self.pos = np_

        new_matches = sum(int(self.seq[i] == self.goal[i]) for i in range(TAPE_LEN))
        new_dist = self._total_dist(self.seq)

        # Invariant progress shaping (exact matches + circular proximity)
        reward = 0.08 * float(new_matches - prev_matches) + 0.03 * float(prev_dist - new_dist) - 0.015
        if fault:
            self.done = True
            self.won = False
            self.alive = False
            reward = -1.25
        elif self.seq == self.goal:
            self.done = True
            self.won = True
            reward = 1.0 + 0.25 * max(0.0, 1.0 - self.steps / float(w.max_steps))
        elif self.steps >= w.max_steps:
            self.done = True
            self.won = False
            reward = -1.0 - 0.25 * (new_dist / 8.0)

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
                "player_hp": int(self.alive),
                "enemy_hp": TAPE_LEN - new_matches,
                "won": self.won,
            },
        )

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[self.pos] = 1.0
        matches = sum(int(self.seq[i] == self.goal[i]) for i in range(TAPE_LEN))
        obs[4] = matches / float(TAPE_LEN)
        total_d = 0
        for i in range(TAPE_LEN):
            d = _circ_dist(self.seq[i], self.goal[i])
            obs[5 + i] = d / 2.0
            total_d += d
            obs[12 + i] = 0.0 if self.seq[i] == self.goal[i] else 1.0
        obs[9] = total_d / 8.0
        obs[10] = self.steps / float(self.world.max_steps)
        obs[11] = self.pos / 3.0

        for i in range(TAPE_LEN):
            obs[16 + i * ALPHABET + self.seq[i]] = 1.0
            obs[36 + i * ALPHABET + self.goal[i]] = 1.0
        return obs
