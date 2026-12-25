"""Vectorized Real Slay the Spire 2 (`sts2_rs.RsE2EEnv`) Rollout & Paired Eval Pool.

Drives real Slay the Spire 2 runs (A0–A10, Ironclad / all characters) in parallel via
`sts2_rs.E2eTrainEnv` (`RsE2EEnv`), emitting:
  - Exact `spire-mentor` `tokens.Tok` arrays (packed via `ppo.e2e.net.to_batch`)
  - 100% honest causal transition feedback `fb_t` (observed BEFORE choosing `a_t`)
  - 100% honest next-step auxiliary prediction targets `aux_target`
  - Exact per-run episode completion records `(won, floor, act, bosses, total_reward, rows)`
"""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import os
from typing import Any, Sequence

import numpy as np
import torch

from ppo.e2e import contracts as C
from ppo.e2e import env as e2e_env
from ppo.e2e import net as e2e_net
from ppo.e2e import rsenv
from ppo.e2e.tokens import Tok

from .model import AUX_TARGET_DIM, FEEDBACK_DIM, RunMemoryState, SpireE2EModel


# Exact honest RUNCTX continuous column indices (token 0 of `Tok.cont`)
_COL_ACT = C.XF["R_ACT"]
_COL_FLOOR = C.XF["R_FLOOR"]
_COL_HP_FRAC = C.XF["R_HP_FRAC"]
_COL_IN_COMBAT = C.XF["R_IN_COMBAT"]

GAME_VERSION = "v0.111.0"


def extract_honest_scalars(tok: Tok) -> tuple[float, float, float, float]:
    """Read `(hp_frac, floor_norm, act_norm, in_combat)` strictly from honest RUNCTX token 0."""
    c0 = tok.cont[0]
    return (
        float(c0[_COL_HP_FRAC]),
        float(c0[_COL_FLOOR]),
        float(c0[_COL_ACT]),
        1.0 if tok.is_combat else 0.0,
    )


def toks_to_row_batch(toks: Sequence[Tok]) -> dict[str, np.ndarray]:
    """Concatenate `B` `Tok` objects into the flat numpy row-batch dict `e2e_net.to_batch` expects."""
    n = len(toks)
    empty_u16 = np.zeros(0, dtype=np.uint16)
    empty_f16 = np.zeros(0, dtype=np.float16)
    empty_i16 = np.zeros((0, C.N_CAT), dtype=np.int16)
    empty_cf16 = np.zeros((0, C.N_CONT), dtype=np.float16)
    empty_i8 = np.zeros(0, dtype=np.int8)

    def _cat(arrs: list[np.ndarray], fallback: np.ndarray) -> np.ndarray:
        non_empty = [a for a in arrs if len(a) > 0]
        return np.concatenate(non_empty, axis=0) if non_empty else fallback

    return {
        "n_tok": np.asarray([t.n_tok for t in toks], dtype=np.int32),
        "cat": np.concatenate([t.cat for t in toks], axis=0),
        "cont": np.concatenate([t.cont for t in toks], axis=0),
        "sec": np.concatenate([t.sec for t in toks], axis=0),
        "tok_flags": np.concatenate([t.tok_flags for t in toks], axis=0),
        "n_classes": np.asarray([t.n_classes for t in toks], dtype=np.uint16),
        "cls_tok": np.concatenate([t.cls_tok for t in toks], axis=0),
        "cls_kind": np.concatenate([t.cls_kind for t in toks], axis=0),
        "n_pool": np.asarray([len(t.pool_tok) for t in toks], dtype=np.int32),
        "pool_tok": _cat([t.pool_tok for t in toks], empty_u16),
        "pool_vid": _cat([t.pool_vid for t in toks], empty_u16),
        "pool_w": _cat([t.pool_w for t in toks], empty_f16),
        "n_priv": np.asarray([t.n_priv for t in toks], dtype=np.int32),
        "pcat": _cat([t.pcat for t in toks], empty_i16),
        "pcont": _cat([t.pcont for t in toks], empty_cf16),
        "psec": _cat([t.psec for t in toks], empty_i8),
        "n_ppool": np.asarray([len(t.ppool_tok) for t in toks], dtype=np.int32),
        "ppool_tok": _cat([t.ppool_tok for t in toks], empty_u16),
        "ppool_vid": _cat([t.ppool_vid for t in toks], empty_u16),
        "ppool_w": _cat([t.ppool_w for t in toks], empty_f16),
        "dtype": np.asarray([t.dtype for t in toks], dtype=np.uint8),
        "is_combat": np.asarray([t.is_combat for t in toks], dtype=bool),
    }


_RB_KEYS = (
    "n_tok", "cat", "cont", "sec", "tok_flags",
    "n_classes", "cls_tok", "cls_kind",
    "n_pool", "pool_tok", "pool_vid", "pool_w",
    "n_priv", "pcat", "pcont", "psec",
    "n_ppool", "ppool_tok", "ppool_vid", "ppool_w",
    "dtype", "is_combat",
)


def concat_row_batches(rbs: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Fast concatenation of worker-packed flat row-batch dicts along axis=0."""
    if len(rbs) == 1:
        return rbs[0]
    return {k: np.concatenate([rb[k] for rb in rbs], axis=0) for k in _RB_KEYS}


def row_batches_to_batch(
    rbs: Sequence[dict[str, np.ndarray]],
    device: torch.device | str,
    *,
    len_buckets: Sequence[int] | None = e2e_net.LEN_BUCKETS,
    opt_buckets: Sequence[int] | None = e2e_net.OPT_BUCKETS,
) -> e2e_net.TokenBatch:
    dev = torch.device(device)
    rb = concat_row_batches(rbs)
    return e2e_net.to_batch(
        rb,
        device=dev,
        len_buckets=len_buckets,
        opt_buckets=opt_buckets,
        pin=(dev.type == "cuda"),
    )


def toks_to_batch(
    toks: Sequence[Tok],
    device: torch.device | str,
    *,
    len_buckets: Sequence[int] | None = e2e_net.LEN_BUCKETS,
    opt_buckets: Sequence[int] | None = e2e_net.OPT_BUCKETS,
) -> e2e_net.TokenBatch:
    dev = torch.device(device)
    rb = toks_to_row_batch(toks)
    return e2e_net.to_batch(
        rb,
        device=dev,
        len_buckets=len_buckets,
        opt_buckets=opt_buckets,
        pin=(dev.type == "cuda"),
    )


def _open_rs_env(seed: int, character: str, ascension: int) -> tuple[rsenv.RsE2EEnv, rsenv.RsDecision]:
    """Open a fresh real `RsE2EEnv` and advance to its first stored decision."""
    import sts2_rs

    cur_seed = int(seed) % (2**31 - 1)
    for _ in range(32):
        try:
            rm = sts2_rs.RunManager(
                cur_seed,
                character=character,
                ascension_level=int(ascension),
                neow_start=True,
                act1="roll",
                game_version=GAME_VERSION,
                mode="agent",
                interactive_potion_swap=True,
            )
            cfg = e2e_env.EnvConfig(allow_any_run=True, f9_p=0.0)
            env = rsenv.RsE2EEnv(cur_seed, rm=rm, cfg=cfg)
            d = env.reset()
            if isinstance(d, rsenv.RsDecision):
                return env, d
        except Exception:
            pass
        cur_seed = (cur_seed + 1) % (2**31 - 1)
    raise RuntimeError(f"Failed to start RsE2EEnv near seed={seed} ({character} A{ascension})")


@dataclass
class RunSlot:
    """One live real-STS2 environment slot tracking honest previous-step telemetry."""

    slot_id: int
    character: str
    ascension: int
    next_seed: int
    seed_stride: int
    env: rsenv.RsE2EEnv | None = None
    cur_dec: rsenv.RsDecision | None = None
    hp_frac: float = 1.0
    floor_norm: float = 0.0
    act_norm: float = 0.333
    is_combat: float = 0.0

    def start_new(self) -> tuple[Tok, np.ndarray]:
        env, dec = _open_rs_env(self.next_seed, self.character, self.ascension)
        self.next_seed = (self.next_seed + self.seed_stride) % (2**31 - 1)
        self.env = env
        self.cur_dec = dec
        tok = dec.tok
        self.hp_frac, self.floor_norm, self.act_norm, self.is_combat = extract_honest_scalars(tok)
        fb = np.zeros(FEEDBACK_DIM, dtype=np.float32)
        return tok, fb

    def step(self, action: int) -> tuple[Tok, float, bool, np.ndarray, np.ndarray, dict[str, Any] | None]:
        """Apply `action`, return `(next_tok, reward, done, next_fb, aux_target, episode_info)`."""
        assert self.env is not None and self.cur_dec is not None
        act = int(action)
        if act < 0 or act >= self.cur_dec.n_classes:
            act = 0
        prev_hp = self.hp_frac
        prev_fl = self.floor_norm
        prev_cm = self.is_combat

        try:
            res = self.env.step(act)
        except Exception:
            # Rare engine error: terminate cleanly as a loss and reset
            aux = np.asarray([-prev_hp, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            ep = {"won": False, "floor": 0, "act": 1, "bosses": 0, "total_reward": 0.0, "rows": 0, "error": True}
            tok, fb = self.start_new()
            return tok, 0.0, True, fb, aux, ep

        if isinstance(res, rsenv.RsDecision):
            self.cur_dec = res
            tok = res.tok
            rew = float(res.reward)
            hp, fl, act_n, cm = extract_honest_scalars(tok)
            hp_d = hp - prev_hp
            fl_d = fl - prev_fl
            entered = 1.0 if (prev_cm < 0.5 and cm > 0.5) else 0.0
            exited = 1.0 if (prev_cm > 0.5 and cm < 0.5) else 0.0

            self.hp_frac, self.floor_norm, self.act_norm, self.is_combat = hp, fl, act_n, cm
            fb = np.asarray(
                [rew * 10.0, prev_cm, cm, entered, exited, hp_d * 4.0, fl_d * 20.0, act_n],
                dtype=np.float32,
            )
            aux = np.asarray(
                [hp_d * 4.0, rew * 10.0, cm, exited, 0.0],
                dtype=np.float32,
            )
            return tok, rew, False, fb, aux, None

        # Terminal (E2ETerminal)
        term: e2e_env.E2ETerminal = res
        rew = float(term.reward)
        won = bool(term.won)
        aux = np.asarray(
            [0.0 if won else (-prev_hp * 4.0), rew * 10.0, 0.0, 1.0 if won else 0.0, 0.0 if won else 1.0],
            dtype=np.float32,
        )
        ep = {
            "won": won,
            "floor": int(term.floor),
            "act": int(term.act),
            "bosses": int(term.bosses),
            "total_reward": float(term.total_reward),
            "rows": int(term.rows),
            "outcome": str(term.outcome),
            "seed": int(term.seed),
        }
        tok, fb = self.start_new()
        return tok, rew, True, fb, aux, ep


def _worker_main(conn: Any, cfg: dict[str, Any]) -> None:
    """Subprocess worker driving `k` real `RsE2EEnv` slots."""
    os.environ["STS2_GAME_VERSION"] = GAME_VERSION
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    import sts2_client
    sts2_client.set_game_version(GAME_VERSION)

    slots = [
        RunSlot(
            slot_id=cfg["slot_offset"] + i,
            character=cfg["character"],
            ascension=cfg["ascension"],
            next_seed=cfg["seed_base"] + cfg["slot_offset"] + i,
            seed_stride=cfg["total_envs"],
        )
        for i in range(cfg["n_local"])
    ]
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            out = [s.start_new() for s in slots]
            conn.send(([o[0] for o in out], np.stack([o[1] for o in out], axis=0)))
        elif cmd == "step":
            toks, rews, dones, fbs, auxs, eps = [], [], [], [], [], []
            for s, a in zip(slots, payload, strict=True):
                tok, r, d, fb, aux, ep = s.step(int(a))
                toks.append(tok)
                rews.append(r)
                dones.append(d)
                fbs.append(fb)
                auxs.append(aux)
                if ep is not None:
                    eps.append(ep)
            conn.send((
                toks,
                np.asarray(rews, dtype=np.float32),
                np.asarray(dones, dtype=bool),
                np.stack(fbs, axis=0),
                np.stack(auxs, axis=0),
                eps,
            ))
        elif cmd == "reset_packed":
            out = [s.start_new() for s in slots]
            rb = toks_to_row_batch([o[0] for o in out])
            conn.send((rb, np.stack([o[1] for o in out], axis=0)))
        elif cmd == "step_packed":
            toks, rews, dones, fbs, auxs, eps = [], [], [], [], [], []
            for s, a in zip(slots, payload, strict=True):
                tok, r, d, fb, aux, ep = s.step(int(a))
                toks.append(tok)
                rews.append(r)
                dones.append(d)
                fbs.append(fb)
                auxs.append(aux)
                if ep is not None:
                    eps.append(ep)
            conn.send((
                toks_to_row_batch(toks),
                np.asarray(rews, dtype=np.float32),
                np.asarray(dones, dtype=bool),
                np.stack(fbs, axis=0),
                np.stack(auxs, axis=0),
                eps,
            ))
        elif cmd == "close":
            conn.close()
            break


class SpireVecEnv:
    """Vectorized real Slay the Spire 2 environment pool (`n_workers=0` or multi-process).

    Supports both classic synchronous `reset()/step()` AND zero-staleness Ping-Pong
    double-buffered async overlap (`reset_grouped()` + `send_step_group()` / `recv_step_group()`)
    with worker-side flat `row_batch` pre-packing!
    """

    def __init__(
        self,
        n_envs: int,
        *,
        character: str = "Ironclad",
        ascension: int = 0,
        seed_base: int = 1_000_000_000,
        n_workers: int = 0,
    ) -> None:
        self.n_envs = int(n_envs)
        self.character = character
        self.ascension = int(ascension)
        self.n_workers = int(n_workers)
        self._slots: list[RunSlot] | None = None
        self._conns: list[Any] = []
        self._procs: list[mp.Process] = []
        self._splits: list[int] = []
        self._worker_ranges: list[tuple[int, int]] = []
        self._group_workers: tuple[list[int], list[int]] = ([], [])
        self._group_env_ranges: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0))

        if self.n_workers <= 0:
            self._slots = [
                RunSlot(
                    slot_id=i,
                    character=character,
                    ascension=ascension,
                    next_seed=seed_base + i,
                    seed_stride=n_envs,
                )
                for i in range(n_envs)
            ]
        else:
            ctx = mp.get_context("spawn")
            base_k, rem = divmod(n_envs, self.n_workers)
            offset = 0
            for w in range(self.n_workers):
                k = base_k + (1 if w < rem else 0)
                if k == 0:
                    continue
                parent_c, child_c = ctx.Pipe()
                wcfg = dict(
                    slot_offset=offset,
                    n_local=k,
                    total_envs=n_envs,
                    character=character,
                    ascension=ascension,
                    seed_base=seed_base,
                )
                p = ctx.Process(target=_worker_main, args=(child_c, wcfg), daemon=True)
                p.start()
                child_c.close()
                self._conns.append(parent_c)
                self._procs.append(p)
                self._splits.append(k)
                self._worker_ranges.append((offset, offset + k))
                offset += k

            n_w = len(self._conns)
            if n_w >= 2:
                mid = n_w // 2
                g0 = list(range(0, mid))
                g1 = list(range(mid, n_w))
                e_mid = self._worker_ranges[mid][0]
                self._group_workers = (g0, g1)
                self._group_env_ranges = ((0, e_mid), (e_mid, n_envs))

    @property
    def supports_pingpong(self) -> bool:
        return len(self._group_workers[0]) > 0 and len(self._group_workers[1]) > 0

    @property
    def group_workers(self) -> tuple[list[int], list[int]]:
        return self._group_workers

    @property
    def group_env_ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return self._group_env_ranges

    @property
    def worker_ranges(self) -> list[tuple[int, int]]:
        return self._worker_ranges

    def reset_grouped(
        self,
    ) -> tuple[tuple[list[dict[str, np.ndarray]], np.ndarray], tuple[list[dict[str, np.ndarray]], np.ndarray]]:
        """Reset all workers using worker-side flat packing, returning `(g0, g1)` halves."""
        assert self.supports_pingpong
        for c in self._conns:
            c.send(("reset_packed", None))
        out = []
        for g in (0, 1):
            rbs, fbs = [], []
            for wi in self._group_workers[g]:
                rb, fb = self._conns[wi].recv()
                rbs.append(rb)
                fbs.append(fb)
            out.append((rbs, np.concatenate(fbs, axis=0)))
        return out[0], out[1]

    def send_step_group(self, group_id: int, actions_g: np.ndarray | Sequence[int]) -> None:
        """Non-blocking step dispatch for half `group_id` (`0` or `1`)."""
        acts = [int(a) for a in actions_g]
        offset = 0
        for wi in self._group_workers[group_id]:
            k = self._splits[wi]
            self._conns[wi].send(("step_packed", acts[offset : offset + k]))
            offset += k

    def recv_step_group(
        self, group_id: int
    ) -> tuple[list[dict[str, np.ndarray]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Collect worker-packed step results for half `group_id` (`0` or `1`)."""
        rbs: list[dict[str, np.ndarray]] = []
        rews, dones, fbs, auxs = [], [], [], []
        eps: list[dict[str, Any]] = []
        for wi in self._group_workers[group_id]:
            rb, r, d, f, a_t, ep = self._conns[wi].recv()
            rbs.append(rb)
            rews.append(r)
            dones.append(d)
            fbs.append(f)
            auxs.append(a_t)
            eps.extend(ep)
        return (
            rbs,
            np.concatenate(rews, axis=0),
            np.concatenate(dones, axis=0),
            np.concatenate(fbs, axis=0),
            np.concatenate(auxs, axis=0),
            eps,
        )

    def reset(self) -> tuple[list[Tok], np.ndarray]:
        if self._slots is not None:
            out = [s.start_new() for s in self._slots]
            return [o[0] for o in out], np.stack([o[1] for o in out], axis=0)
        for c in self._conns:
            c.send(("reset", None))
        toks: list[Tok] = []
        fbs: list[np.ndarray] = []
        for c in self._conns:
            t, f = c.recv()
            toks.extend(t)
            fbs.append(f)
        return toks, np.concatenate(fbs, axis=0)

    def step(
        self, actions: np.ndarray | Sequence[int]
    ) -> tuple[list[Tok], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        acts = [int(a) for a in actions]
        if self._slots is not None:
            toks, rews, dones, fbs, auxs, eps = [], [], [], [], [], []
            for s, a in zip(self._slots, acts, strict=True):
                tok, r, d, fb, aux, ep = s.step(a)
                toks.append(tok)
                rews.append(r)
                dones.append(d)
                fbs.append(fb)
                auxs.append(aux)
                if ep is not None:
                    eps.append(ep)
            return (
                toks,
                np.asarray(rews, dtype=np.float32),
                np.asarray(dones, dtype=bool),
                np.stack(fbs, axis=0),
                np.stack(auxs, axis=0),
                eps,
            )

        offset = 0
        for c, k in zip(self._conns, self._splits, strict=True):
            c.send(("step", acts[offset : offset + k]))
            offset += k
        toks_all: list[Tok] = []
        rews_all, dones_all, fbs_all, auxs_all = [], [], [], []
        eps_all: list[dict[str, Any]] = []
        for c in self._conns:
            t, r, d, f, a_t, ep = c.recv()
            toks_all.extend(t)
            rews_all.append(r)
            dones_all.append(d)
            fbs_all.append(f)
            auxs_all.append(a_t)
            eps_all.extend(ep)
        return (
            toks_all,
            np.concatenate(rews_all, axis=0),
            np.concatenate(dones_all, axis=0),
            np.concatenate(fbs_all, axis=0),
            np.concatenate(auxs_all, axis=0),
            eps_all,
        )

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
        self._conns.clear()
        self._procs.clear()


@torch.no_grad()
def evaluate_paired_runs(
    model: SpireE2EModel,
    seeds: Sequence[int],
    *,
    character: str = "Ironclad",
    ascension: int = 0,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    use_bf16: bool = True,
    persistent_attempts: int = 1,
) -> dict[str, Any]:
    """Evaluate `model` greedily on strictly paired unseen `seeds` in parallel batches.

    When `persistent_attempts > 1`, plays each seed `K` times sequentially while keeping
    the model's weights 100% FROZEN (`no_grad`) and keeping `RunMemoryState` ALIVE across
    attempts (zero-backprop Test-Time Adaptation!). Stateless models (`base`, `lv6`) are
    identical across all attempts; memory models (`gdn`, `a10`) can adapt online!
    """
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == "cuda") else torch.float32
    was_training = model.training
    model.eval()

    seed_list = [int(s) for s in seeds]
    n_seeds = len(seed_list)
    per_attempt_results: list[list[dict[str, Any]]] = [[] for _ in range(persistent_attempts)]

    for start in range(0, n_seeds, batch_size):
        chunk_seeds = seed_list[start : start + batch_size]
        B = len(chunk_seeds)
        # Keep memory state across attempts if persistent_attempts > 1!
        mem_state: RunMemoryState | None = model.init_memory(B, dev)

        for att in range(persistent_attempts):
            envs: list[rsenv.RsE2EEnv | None] = []
            decs: list[rsenv.RsDecision | None] = []
            active = [True] * B
            prev_hp = np.ones(B, dtype=np.float32)
            prev_fl = np.zeros(B, dtype=np.float32)
            prev_cm = np.zeros(B, dtype=np.float32)
            fb_np = np.zeros((B, FEEDBACK_DIM), dtype=np.float32)
            # Only reset memory on attempt 0! On attempt >= 1, keep M_lin + epi_bank alive,
            # only clearing `prev_act_h` via soft boundary so prior attempts' lessons persist!
            step_reset = np.full(B, att == 0, dtype=bool)
            results_chunk: list[dict[str, Any] | None] = [None] * B

            for i, s in enumerate(chunk_seeds):
                env, d = _open_rs_env(s, character, ascension)
                envs.append(env)
                decs.append(d)
                hp, fl, _, cm = extract_honest_scalars(d.tok)
                prev_hp[i], prev_fl[i], prev_cm[i] = hp, fl, cm

            while any(active):
                act_idx = [i for i, ok in enumerate(active) if ok]
                toks_act = [decs[i].tok for i in act_idx]  # type: ignore[union-attr]
                tb = toks_to_batch(toks_act, dev)
                idx_t = torch.tensor(act_idx, dtype=torch.long, device=dev)
                sub_state = mem_state.slice_batch(idx_t) if mem_state is not None else None
                fb_t = torch.from_numpy(fb_np[act_idx]).to(dev)
                rst_t = torch.from_numpy(step_reset[act_idx]).to(dev)

                with torch.no_grad(), torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)
                ):
                    out, new_sub = model.forward_step(
                        tb, fb_t, rst_t, sub_state, compute_value=False, inplace=True
                    )
                    chosen = out.logits.argmax(dim=-1)
                    new_sub = model.record_step_action(new_sub, out, chosen)

                # Write updated sub-states back into persistent chunk state
                if mem_state is not None and new_sub is not None:
                    mem_state.M_lin[idx_t] = new_sub.M_lin
                    mem_state.epi_k[idx_t] = new_sub.epi_k
                    mem_state.epi_v[idx_t] = new_sub.epi_v
                    mem_state.epi_w[idx_t] = new_sub.epi_w
                    mem_state.epi_haz[idx_t] = new_sub.epi_haz
                    mem_state.epi_rid[idx_t] = new_sub.epi_rid
                    mem_state.epi_ptr[idx_t] = new_sub.epi_ptr
                    mem_state.cur_rid[idx_t] = new_sub.cur_rid
                    mem_state.prev_act_h[idx_t] = new_sub.prev_act_h
                    mem_state.prev_state_h[idx_t] = new_sub.prev_state_h

                step_reset[act_idx] = False
                acts_cpu = chosen.tolist()
                for local_k, slot_i in enumerate(act_idx):
                    res = envs[slot_i].step(int(acts_cpu[local_k]))  # type: ignore[union-attr]
                    if isinstance(res, rsenv.RsDecision):
                        decs[slot_i] = res
                        rew = float(res.reward)
                        hp, fl, act_n, cm = extract_honest_scalars(res.tok)
                        entered = 1.0 if (prev_cm[slot_i] < 0.5 and cm > 0.5) else 0.0
                        exited = 1.0 if (prev_cm[slot_i] > 0.5 and cm < 0.5) else 0.0
                        fb_np[slot_i] = np.asarray(
                            [
                                rew * 10.0,
                                prev_cm[slot_i],
                                cm,
                                entered,
                                exited,
                                (hp - prev_hp[slot_i]) * 4.0,
                                (fl - prev_fl[slot_i]) * 20.0,
                                act_n,
                            ],
                            dtype=np.float32,
                        )
                        prev_hp[slot_i], prev_fl[slot_i], prev_cm[slot_i] = hp, fl, cm
                    else:
                        term: e2e_env.E2ETerminal = res
                        active[slot_i] = False
                        # Feed terminal outcome feedback into Attempt+1 first step if TTA enabled!
                        fb_np[slot_i] = np.asarray(
                            [
                                float(term.reward) * 10.0,
                                prev_cm[slot_i],
                                0.0,
                                0.0,
                                1.0 if term.won else 0.0,
                                0.0 if term.won else (-prev_hp[slot_i] * 4.0),
                                0.0,
                                float(term.act) / 3.0,
                            ],
                            dtype=np.float32,
                        )
                        results_chunk[slot_i] = {
                            "seed": chunk_seeds[slot_i],
                            "won": bool(term.won),
                            "floor": int(term.floor),
                            "act": int(term.act),
                            "bosses": int(term.bosses),
                            "total_reward": float(term.total_reward),
                            "rows": int(term.rows),
                            "outcome": str(term.outcome),
                        }

            per_attempt_results[att].extend(results_chunk)  # type: ignore[arg-type]

    if was_training:
        model.train()

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        wins = [1.0 if r["won"] else 0.0 for r in rows]
        a1 = [1.0 if r["bosses"] >= 1 else 0.0 for r in rows]
        a2 = [1.0 if r["bosses"] >= 2 else 0.0 for r in rows]
        floors = [float(r["floor"]) for r in rows]
        rews = [float(r["total_reward"]) for r in rows]
        return {
            "n_seeds": len(rows),
            "win_rate": float(np.mean(wins)),
            "act1_clear": float(np.mean(a1)),
            "act2_clear": float(np.mean(a2)),
            "mean_floor": float(np.mean(floors)),
            "mean_reward": float(np.mean(rews)),
            "per_seed_won": [int(r["won"]) for r in rows],
            "per_seed_floor": [int(r["floor"]) for r in rows],
        }

    summary = _summarize(per_attempt_results[0])
    if persistent_attempts > 1:
        summary["attempts"] = [_summarize(rows) for rows in per_attempt_results]
    return summary
