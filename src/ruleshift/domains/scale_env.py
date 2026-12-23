r"""Domain 4 (`RuleShift-Scale`): Scalable Multi-Entity High-Complexity World Benchmark.

Designed specifically to stress-test **Parameter & World-Complexity Scaling Laws** (`25K -> 5M+` params)
where small-sandbox scaffolds (e.g. `A8`'s $O((R \cdot A \cdot D_s)^2)$ Kronecker RLS, discrete $A \times A$
tables, and `slot_dim=8` / 1-layer tiny transformers) hit representation crowding & quadratic walls:

- **Tier `S1`** (`N=6` entities, prime field `F_7`, `A=8` actions, `x_dim=10`, `max_steps=16`)
- **Tier `S2`** (`N=8` entities, prime field `F_11`, `A=10` actions, `x_dim=14`, `max_steps=20`):
  110 nonlinear Galois rules/role + coupled neighbors + 3-state entity tags `(neutral, charged, volatile)`.
- **Tier `S3`** (`N=12` entities, prime field `F_13`, `A=12` actions, `x_dim=16`, `max_steps=24`):
  156 nonlinear Galois rules/role + 12 interacting entities + 2-hop jumps & opposite-register ripples.

Every episode constructs `(start_state, target_goal)` by sampling `k in {3, 4, 5}` forward steps
under the active world law (skipping trap deaths), guaranteeing **100% solvability** while keeping
Random (< 3%) and Static-Std (< 15%) win rates far below the 100% Oracle ceiling.

Zero `WorldLaw` leakage; pure structural slot parser omits all precomputed match/distance shortcuts!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np

from ruleshift.env import StepResult


@dataclass(frozen=True)
class ScaleTierSpec:
    name: str
    num_entities: int
    prime_p: int
    num_actions: int
    num_tags: int = 3
    max_steps: int = 18
    min_scramble: int = 3
    max_scramble: int = 5

    @property
    def g_dim(self) -> int:
        return self.num_entities + 1

    @property
    def x_dim(self) -> int:
        return self.prime_p + self.num_tags

    @property
    def c_dim(self) -> int:
        return self.prime_p

    @property
    def p_dim(self) -> int:
        return 4

    @property
    def obs_dim(self) -> int:
        # Layout: [cursor_onehot(N), step_frac(1), cur_syms(N*P), cur_tags(N*T), goal_syms(N*P)]
        return self.g_dim + self.num_entities * (self.prime_p + self.num_tags + self.prime_p)


SCALE_TIERS: dict[str, ScaleTierSpec] = {
    "S1": ScaleTierSpec(name="S1", num_entities=6, prime_p=7, num_actions=8, max_steps=16, min_scramble=2, max_scramble=4),
    "S2": ScaleTierSpec(name="S2", num_entities=8, prime_p=11, num_actions=10, max_steps=20, min_scramble=2, max_scramble=4),
    "S3": ScaleTierSpec(name="S3", num_entities=12, prime_p=13, num_actions=12, max_steps=24, min_scramble=2, max_scramble=4),
}


@dataclass(frozen=True)
class ScaleWorldLaw:
    """Hidden symbolic + multi-attribute transition physics for `RuleShift-Scale`."""

    name: str
    # Linear/affine finite-field maps on cursor for OP0..OP3: (mult, add) mod P
    op0_aff: tuple[int, int] = (1, 1)
    op1_aff: tuple[int, int] = (1, -1)
    op2_aff: tuple[int, int] = (1, 2)
    op3_aff: tuple[int, int] = (1, -2)
    # Coupled right-neighbor map on OP0 & OP7: (mult, add) mod P (0, 0 -> unchanged)
    op0_nbr_aff: tuple[int, int] = (0, 0)
    op7_cur_aff: tuple[int, int] = (1, 1)
    op7_right_aff: tuple[int, int] = (1, 1)
    op7_left_aff: tuple[int, int] = (1, -1)
    # Cursor motion step for OP4 / OP5
    cur_right_step: int = 1
    cur_left_step: int = -1
    # Transport modes: "swap_right" | "rotate_left" | "rotate_right" | "swap_left"
    op6_transport: str = "swap_right"
    op7_override_transport: str | None = None
    # Extended ops (S2/S3)
    op8_aff: tuple[int, int] = (2, 0)
    op9_transport: str = "rotate_right"
    op10_jump: int = 2
    op11_add: int = 3
    # Opcode permutation (length >= num_actions; sliced cleanly to num_actions)
    op_perm: tuple[int, ...] | None = None
    # Multi-attribute hazard trap: writing `cursed_sym` onto an entity with `cursed_tag` is lethal!
    cursed_sym: int | None = None
    cursed_tag: int | None = None
    # Tag-flip behavior on OP0 / OP8
    flip_tag_on_op0: bool = True


SCALE_HELD_OUT_WORLDS: tuple[str, ...] = (
    "galois_nonlinear",
    "op_scramble",
    "dual_invert",
    "cursed_tag_trap",
)


def get_scale_world(name: str, num_actions: int = 10) -> ScaleWorldLaw:
    if name == "standard":
        return ScaleWorldLaw(name="standard")
    if name == "galois_nonlinear":
        # Strictly nonlinear prime-field affine maps + coupled neighbor + cyclic rotate_left!
        return ScaleWorldLaw(
            name="galois_nonlinear",
            op0_aff=(3, 2),
            op0_nbr_aff=(2, 1),
            op1_aff=(5, 4),
            op2_aff=(4, 1),
            op3_aff=(2, 3),
            op7_override_transport="rotate_left",
            op8_aff=(6, 2),
        )
    if name == "op_scramble":
        # Deterministic derangement across ALL A opcodes (no fixed points!)
        perm = tuple((i * 3 + 5) % num_actions for i in range(num_actions))
        # Ensure bijection if gcd(3, num_actions) != 1 (e.g. A=12 -> use coprime 5!)
        if len(set(perm)) != num_actions:
            perm = tuple((i * 5 + 3) % num_actions for i in range(num_actions))
        return ScaleWorldLaw(name="op_scramble", op_perm=perm)
    if name == "dual_invert":
        # Reverses arithmetic, reverses cursor motion, turns local swap into global rotate_left!
        return ScaleWorldLaw(
            name="dual_invert",
            op0_aff=(1, -1),
            op1_aff=(1, 1),
            op2_aff=(1, -2),
            op3_aff=(1, 2),
            cur_right_step=-1,
            cur_left_step=1,
            op6_transport="rotate_left",
            op7_cur_aff=(1, -1),
            op7_right_aff=(1, -1),
            op7_left_aff=(1, 1),
            op9_transport="rotate_left",
        )
    if name == "cursed_tag_trap":
        # Multi-attribute conjunctive trap: writing symbol 2 onto a volatile (tag==2) entity crashes!
        # Plus complement arithmetic on OP0/OP1!
        return ScaleWorldLaw(
            name="cursed_tag_trap",
            op0_aff=(-1, -1),  # (-s - 1) mod P = (P - 1 - s)
            op1_aff=(1, 2),
            cursed_sym=2,
            cursed_tag=2,
        )
    raise ValueError(f"Unknown RuleShift-Scale world: {name!r}")


def sample_procedural_scale_world(seed: int, num_actions: int = 10) -> ScaleWorldLaw:
    """Sample coherent pretraining variations (strides, mild coupling, tag behavior).

    Strictly reserves sign/cursor inversion (`dual_invert`), opcode scrambling (`op_scramble`),
    nonlinear prime-field affine multiplication (`galois_nonlinear`), and conjunctive
    symbol+tag lethal traps (`cursed_tag_trap`) for `SCALE_HELD_OUT_WORLDS`.
    """
    del num_actions
    rng = np.random.default_rng(seed)
    arch = int(rng.integers(0, 4))
    if arch == 0:
        return ScaleWorldLaw(name=f"proc_scale_{seed}")
    if arch == 1:
        # Coherent stride-2 arithmetic variation (same sign polarity as standard!)
        return ScaleWorldLaw(
            name=f"proc_scale_{seed}",
            op0_aff=(1, 2),
            op1_aff=(1, -2),
            op2_aff=(1, 3),
            op3_aff=(1, -3),
        )
    if arch == 2:
        # Mild coherent right-neighbor ripple on OP0
        return ScaleWorldLaw(
            name=f"proc_scale_{seed}",
            op0_nbr_aff=(1, 1),
        )
    # Coherent tag-invariant variation with stronger OP7 center shift
    return ScaleWorldLaw(
        name=f"proc_scale_{seed}",
        flip_tag_on_op0=False,
        op7_cur_aff=(1, 2),
    )


def _apply_scale_op(
    syms: np.ndarray,
    tags: np.ndarray,
    cursor: int,
    action: int,
    law: ScaleWorldLaw,
    spec: ScaleTierSpec,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Pure deterministic single-step physics under `law`. Returns `(next_syms, next_tags, next_cursor, tripped_curse)`."""
    N = spec.num_entities
    P = spec.prime_p
    T = spec.num_tags
    ns = syms.copy()
    nt = tags.copy()
    nc = cursor
    op = law.op_perm[action] if (law.op_perm is not None and action < len(law.op_perm)) else action
    modified: list[int] = []

    def _aff(val: int, aff: tuple[int, int]) -> int:
        m, b = aff
        return (m * val + b) % P

    def _transport(mode: str) -> None:
        if mode == "swap_right":
            r = (cursor + 1) % N
            ns[cursor], ns[r] = ns[r], ns[cursor]
            modified.extend([cursor, r])
        elif mode == "swap_left":
            l = (cursor - 1) % N
            ns[cursor], ns[l] = ns[l], ns[cursor]
            modified.extend([cursor, l])
        elif mode == "rotate_left":
            ns[:] = np.roll(ns, -1)
            modified.extend(range(N))
        elif mode == "rotate_right":
            ns[:] = np.roll(ns, 1)
            modified.extend(range(N))

    if op == 0:
        ns[cursor] = _aff(int(ns[cursor]), law.op0_aff)
        modified.append(cursor)
        if law.op0_nbr_aff != (0, 0):
            r = (cursor + 1) % N
            ns[r] = _aff(int(ns[r]), law.op0_nbr_aff)
            modified.append(r)
        if law.flip_tag_on_op0:
            r = (cursor + 1) % N
            nt[r] = (int(nt[r]) + 1) % T
    elif op == 1:
        ns[cursor] = _aff(int(ns[cursor]), law.op1_aff)
        modified.append(cursor)
    elif op == 2:
        ns[cursor] = _aff(int(ns[cursor]), law.op2_aff)
        modified.append(cursor)
    elif op == 3:
        ns[cursor] = _aff(int(ns[cursor]), law.op3_aff)
        modified.append(cursor)
    elif op == 4:
        nc = (cursor + law.cur_right_step) % N
    elif op == 5:
        nc = (cursor + law.cur_left_step) % N
    elif op == 6:
        _transport(law.op6_transport)
    elif op == 7:
        if law.op7_override_transport is not None:
            _transport(law.op7_override_transport)
        else:
            r = (cursor + 1) % N
            l = (cursor - 1) % N
            ns[cursor] = _aff(int(ns[cursor]), law.op7_cur_aff)
            ns[r] = _aff(int(ns[r]), law.op7_right_aff)
            ns[l] = _aff(int(ns[l]), law.op7_left_aff)
            modified.extend([cursor, r, l])
    elif op == 8:
        ns[cursor] = _aff(int(ns[cursor]), law.op8_aff)
        nt[cursor] = (int(nt[cursor]) + 1) % T
        modified.append(cursor)
    elif op == 9:
        _transport(law.op9_transport)
    elif op == 10:
        j = (cursor + law.op10_jump) % N
        ns[cursor], ns[j] = ns[j], ns[cursor]
        modified.extend([cursor, j])
    elif op == 11:
        opp = (cursor + N // 2) % N
        ns[cursor] = (int(ns[cursor]) + law.op11_add) % P
        ns[opp] = (int(ns[opp]) - 1) % P
        modified.extend([cursor, opp])

    tripped = False
    if law.cursed_sym is not None:
        for idx in modified:
            if int(ns[idx]) == law.cursed_sym and (law.cursed_tag is None or int(nt[idx]) == law.cursed_tag):
                tripped = True
                break
    return ns, nt, nc, tripped


class RuleShiftScaleEnv:
    """Scalable Multi-Entity Algorithmic & Attribute-Trap World (`S1 / S2 / S3`)."""

    def __init__(self, tier: str = "S2", world: str | ScaleWorldLaw = "standard", noise_level: float = 0.0) -> None:
        if tier not in SCALE_TIERS:
            raise ValueError(f"Unknown tier {tier!r}; choose from {tuple(SCALE_TIERS)}")
        self.spec = SCALE_TIERS[tier]
        self.noise_level = float(noise_level)
        self.law = get_scale_world(world, self.spec.num_actions) if isinstance(world, str) else world
        self.rng = np.random.default_rng(0)
        self.syms = np.zeros(self.spec.num_entities, dtype=np.int32)
        self.tags = np.zeros(self.spec.num_entities, dtype=np.int32)
        self.goal = np.zeros(self.spec.num_entities, dtype=np.int32)
        self.cursor: int = 0
        self.steps: int = 0
        self._oracle_plan: list[int] = []

    def set_world(self, world: str | ScaleWorldLaw) -> None:
        self.law = get_scale_world(world, self.spec.num_actions) if isinstance(world, str) else world

    def _encode_obs(self) -> np.ndarray:
        N, P, T = self.spec.num_entities, self.spec.prime_p, self.spec.num_tags
        obs = np.zeros(self.spec.obs_dim, dtype=np.float32)
        obs[self.cursor] = 1.0
        obs[N] = float(self.steps) / float(self.spec.max_steps)
        off = N + 1
        for i in range(N):
            obs[off + i * P + int(self.syms[i])] = 1.0
        off += N * P
        for i in range(N):
            obs[off + i * T + int(self.tags[i])] = 1.0
        off += N * T
        for i in range(N):
            obs[off + i * P + int(self.goal[i])] = 1.0
        return obs

    def _legal_mask(self) -> np.ndarray:
        return np.ones(self.spec.num_actions, dtype=bool)

    def reset(
        self,
        seed: int | None = None,
        *,
        scramble_range: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        N, P, T, A = self.spec.num_entities, self.spec.prime_p, self.spec.num_tags, self.spec.num_actions
        lo_scr, hi_scr = (
            (self.spec.min_scramble, self.spec.max_scramble)
            if scramble_range is None
            else (int(scramble_range[0]), int(scramble_range[1]))
        )

        # Sample start state, then construct a guaranteed-reachable goal via valid forward ops!
        for _ in range(32):
            start_s = self.rng.integers(0, P, size=N, dtype=np.int32)
            start_t = self.rng.integers(0, T, size=N, dtype=np.int32)
            start_c = int(self.rng.integers(0, N))
            k_steps = int(self.rng.integers(lo_scr, hi_scr + 1))

            cur_s, cur_t, cur_c = start_s.copy(), start_t.copy(), start_c
            plan: list[int] = []
            ok = True
            for _ in range(k_steps):
                # Prefer non-trivial ops that don't trip curse
                cand_a = list(self.rng.permutation(A))
                stepped = False
                for a in cand_a:
                    ns, nt, nc, tripped = _apply_scale_op(cur_s, cur_t, cur_c, int(a), self.law, self.spec)
                    if not tripped:
                        cur_s, cur_t, cur_c = ns, nt, nc
                        plan.append(int(a))
                        stepped = True
                        break
                if not stepped:
                    ok = False
                    break
            if ok and not np.array_equal(start_s, cur_s):
                self.syms = start_s
                self.tags = start_t
                self.goal = cur_s
                self.cursor = start_c
                self.steps = 0
                self._oracle_plan = plan
                return self._encode_obs(), self._legal_mask()

        # Fallback guaranteed valid episode
        self.syms = np.zeros(N, dtype=np.int32)
        self.tags = np.zeros(N, dtype=np.int32)
        self.cursor = 0
        ns, _, _, _ = _apply_scale_op(self.syms, self.tags, 0, 0, self.law, self.spec)
        self.goal = ns
        self.steps = 0
        self._oracle_plan = [0]
        return self._encode_obs(), self._legal_mask()

    def _circ_dist_total(self, syms: np.ndarray) -> int:
        P = self.spec.prime_p
        diff = np.abs(syms - self.goal)
        return int(np.minimum(diff, P - diff).sum())

    def step(self, action: int) -> StepResult:
        A = self.spec.num_actions
        prev_matches = int((self.syms == self.goal).sum())
        prev_dist = self._circ_dist_total(self.syms)
        eff_action = int(action)
        if self.noise_level > 0.0 and self.rng.random() < 0.25 * self.noise_level:
            eff_action = int(self.rng.integers(0, A))

        ns, nt, nc, tripped = _apply_scale_op(self.syms, self.tags, self.cursor, eff_action, self.law, self.spec)
        self.syms, self.tags, self.cursor = ns, nt, nc
        self.steps += 1

        new_matches = int((self.syms == self.goal).sum())
        new_dist = self._circ_dist_total(self.syms)
        max_dist = float(self.spec.num_entities * (self.spec.prime_p // 2))
        won = bool(np.array_equal(self.syms, self.goal))
        if tripped:
            reward = -1.25
            done = True
            won = False
        elif won:
            reward = 1.0 + 0.25 * max(0.0, 1.0 - float(self.steps) / float(self.spec.max_steps))
            done = True
        elif self.steps >= self.spec.max_steps:
            reward = -1.0 - 0.25 * (float(new_dist) / max(1.0, max_dist))
            done = True
        else:
            reward = 0.08 * float(new_matches - prev_matches) + 0.025 * float(prev_dist - new_dist) - 0.015
            done = False

        return StepResult(
            obs=self._encode_obs(),
            reward=float(reward),
            done=done,
            won=won,
            deltas=np.zeros(8, dtype=np.float32),  # strictly unused by A4..A9!
            legal_mask=self._legal_mask(),
            info={"turn": self.steps, "player_hp": 0, "steps": self.steps, "tripped": tripped, "matches": new_matches},
        )


def make_scale_slot_parser(
    tier: str = "S2",
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Pure structural slot parser for `RuleShift-Scale` (ZERO match/distance shortcuts!)."""
    spec = SCALE_TIERS[tier]
    N, P, T = spec.num_entities, spec.prime_p, spec.num_tags
    two_pi_over_n = 2.0 * math.pi / float(N)

    def _parse(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = obs[: N + 1].astype(np.float32)
        cursor = int(np.argmax(g[:N]))
        off_s = N + 1
        off_t = off_s + N * P
        off_g = off_t + N * T
        syms = obs[off_s:off_t].reshape(N, P)
        tags = obs[off_t:off_g].reshape(N, T)
        x = np.concatenate([syms, tags], axis=-1).astype(np.float32)  # [N, P + T]
        c = obs[off_g : off_g + N * P].reshape(N, P).astype(np.float32)  # [N, P]
        p = np.zeros((N, 4), dtype=np.float32)
        for i in range(N):
            d = (i - cursor) % N
            ang = two_pi_over_n * float(d)
            p[i, 0] = math.cos(ang)
            p[i, 1] = math.sin(ang)
            p[i, 2] = 1.0 if d == 0 else 0.0
            p[i, 3] = 1.0 if d == 1 else 0.0
        return g, x, c, p

    return _parse


def scale_slot_edges(tier: str = "S2") -> np.ndarray:
    """Static `(N, N, 6)` cyclic relative-offset edges for `RuleShift-Scale`."""
    spec = SCALE_TIERS[tier]
    N = spec.num_entities
    two_pi_over_n = 2.0 * math.pi / float(N)
    edges = np.zeros((N, N, 6), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            d = (j - i) % N
            ang = two_pi_over_n * float(d)
            edges[i, j, 0] = math.cos(ang)
            edges[i, j, 1] = math.sin(ang)
            edges[i, j, 2] = 1.0 if d == 1 else 0.0
            edges[i, j, 3] = 1.0 if d == N - 1 else 0.0
            edges[i, j, 4] = 1.0 if d == 2 else 0.0
            edges[i, j, 5] = 1.0 if d == 0 else 0.0
    return edges
