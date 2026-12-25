"""L2 Shared-Memory Packed Async Vectorized Environment Pool (`ShmPackedVecEnv`).

Drop-in Python/multiprocessing twin of the L3 native Rust Rayon pool
(`a10_rs_vec.AsyncPackedVecEnv`), exposing the exact same two-half async ping-pong
interface:
  - `.group_env_ranges -> list[tuple[int, int]]`
  - `.reset_grouped() -> ((pack_dict_0, fb_0), (pack_dict_1, fb_1))`
  - `.submit_step_group(group: int, actions: np.ndarray) -> None`
  - `.wait_step_group(group: int) -> (pack_dict, rewards, dones, fb, aux_tgt, episodes)`
  - `.close() -> None`

Key L2 optimizations over `env_pool.SpireVecEnv`:
  1. Converts `Tok` -> `CompactPackedHost` INSIDE each worker process (eliminating
     main-thread `e2e_net.to_batch` and dense `[J, vocab_rows]` pool matrices).
  2. Writes all NumPy arrays into a reusable pre-allocated `SharedMemory` ring buffer
     per worker (sending only a tiny `(offset, shape, dtype)` header dict + `episodes`
     over `mp.Pipe` — ZERO large array pickling!).
  3. Parent owns all `SharedMemory` segments with `try/finally`, `atexit`, and `SIGTERM`
     cleanup so `/dev/shm` never leaks, and workers unregister their attached handles
     from `multiprocessing.resource_tracker` to avoid Python 3.12 shutdown warnings.
"""

from __future__ import annotations

import atexit
import inspect
import itertools
import multiprocessing as mp
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import signal
import sys
import threading
import traceback
from typing import Any, Sequence

import numpy as np

from . import env_pool
from .env_pool import GAME_VERSION, RunSlot, toks_to_row_batch
from .model import AUX_TARGET_DIM, FEEDBACK_DIM
from .packed_types import (
    CompactPackedHost,
    concat_compact_packed,
    row_batch_to_compact_packed,
)

# Exact array keys in CompactPackedHost / Rust pack_dict schema
_PACK_KEYS: tuple[str, ...] = (
    "cat",
    "cont",
    "sec",
    "cu",
    "pool_tok",
    "pool_vid",
    "pool_w",
    "cls_tok",
    "cls_kind",
    "cls_row",
    "cls_col",
    "n_classes",
    "dtype",
    "is_combat",
    "pcat",
    "pcont",
    "psec",
    "ppool_tok",
    "ppool_vid",
    "ppool_w",
    "vcu",
    "h_dst",
    "p_dst",
)

_POOL_COUNTER = itertools.count(1)
_ACTIVE_SHMS: dict[str, SharedMemory] = {}
_ACTIVE_SHMS_LOCK = threading.Lock()
_CLEANUP_INSTALLED = False
_PREV_SIGTERM: Any = None


def compact_packed_to_dict(h: CompactPackedHost) -> dict[str, Any]:
    """Convert `CompactPackedHost` into the `pack_dict` mapping matching `a10_rs_vec`."""
    return {
        "B": int(h.B),
        "max_len": int(h.max_len),
        "vmax_len": int(h.vmax_len),
        "max_opt": int(h.max_opt),
        "cat": h.cat,
        "cont": h.cont,
        "sec": h.sec,
        "cu": h.cu,
        "pool_tok": h.pool_tok,
        "pool_vid": h.pool_vid,
        "pool_w": h.pool_w,
        "cls_tok": h.cls_tok,
        "cls_kind": h.cls_kind,
        "cls_row": h.cls_row,
        "cls_col": h.cls_col,
        "n_classes": h.n_classes,
        "dtype": h.dtype,
        "is_combat": h.is_combat,
        "pcat": h.pcat,
        "pcont": h.pcont,
        "psec": h.psec,
        "ppool_tok": h.ppool_tok,
        "ppool_vid": h.ppool_vid,
        "ppool_w": h.ppool_w,
        "vcu": h.vcu,
        "h_dst": h.h_dst,
        "p_dst": h.p_dst,
    }


def _safe_close_and_unlink(shm: SharedMemory) -> None:
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _cleanup_all_shms() -> None:
    with _ACTIVE_SHMS_LOCK:
        items = list(_ACTIVE_SHMS.items())
        _ACTIVE_SHMS.clear()
    for _, shm in items:
        _safe_close_and_unlink(shm)


def _sigterm_cleanup_handler(signum: int, frame: Any) -> None:
    _cleanup_all_shms()
    prev = _PREV_SIGTERM
    if callable(prev):
        prev(signum, frame)
    elif prev == signal.SIG_IGN:
        return
    else:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)


def _ensure_cleanup_handlers() -> None:
    global _CLEANUP_INSTALLED, _PREV_SIGTERM
    with _ACTIVE_SHMS_LOCK:
        if _CLEANUP_INSTALLED:
            return
        atexit.register(_cleanup_all_shms)
        if threading.current_thread() is threading.main_thread():
            try:
                _PREV_SIGTERM = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _sigterm_cleanup_handler)
            except Exception:
                pass
        _CLEANUP_INSTALLED = True


def _unregister_child_shm(shm: SharedMemory) -> None:
    """Prevent child's Python 3.12 resource_tracker from warning on parent-owned shm."""
    shm_name = getattr(shm, "_name", None)
    if shm_name is not None:
        try:
            resource_tracker.unregister(shm_name, "shared_memory")
        except Exception:
            pass


class _ShmRingWriter:
    """Writes a dict of NumPy arrays into a pre-allocated multi-slot SharedMemory ring buffer."""

    def __init__(self, shm: SharedMemory, n_slots: int = 2) -> None:
        self.shm = shm
        self.n_slots = max(1, int(n_slots))
        self.slot_bytes = (shm.size // self.n_slots) & ~63
        self.slot_idx = 0

    def write(self, arrays: dict[str, np.ndarray]) -> tuple[str, Any]:
        contig: dict[str, np.ndarray] = {}
        rel = 0
        for k, arr in arrays.items():
            a = np.ascontiguousarray(arr)
            contig[k] = a
            rel = (rel + 7) & ~7
            rel += a.nbytes

        if rel > self.slot_bytes:
            # Overflow safety valve: never crash if an extreme step exceeds slot_bytes
            return "inline", contig

        base = self.slot_idx * self.slot_bytes
        self.slot_idx = (self.slot_idx + 1) % self.n_slots
        buf = self.shm.buf
        cursor = base
        specs: dict[str, tuple[int, tuple[int, ...], str]] = {}
        for k, a in contig.items():
            cursor = (cursor + 7) & ~7
            nb = a.nbytes
            if nb > 0:
                buf[cursor : cursor + nb] = memoryview(a).cast("B")
            specs[k] = (cursor, a.shape, a.dtype.str)
            cursor += nb
        return "shm", specs


def _pack_to_array_dict(pack: CompactPackedHost) -> dict[str, np.ndarray]:
    return {k: getattr(pack, k) for k in _PACK_KEYS}


def _pack_scalars(pack: CompactPackedHost) -> tuple[int, int, int, int]:
    return (int(pack.B), int(pack.max_len), int(pack.vmax_len), int(pack.max_opt))


def _read_worker_arrays(
    shm: SharedMemory,
    mode: str,
    payload: Any,
    scalars: tuple[int, int, int, int],
    *,
    copy_out: bool,
) -> tuple[CompactPackedHost, dict[str, np.ndarray]]:
    if mode == "shm":
        buf = shm.buf
        arrs: dict[str, np.ndarray] = {}
        for k, (off, shape, dt_str) in payload.items():
            dt = np.dtype(dt_str)
            if int(np.prod(shape)) == 0:
                arrs[k] = np.empty(shape, dtype=dt)
            else:
                view = np.ndarray(shape, dtype=dt, buffer=buf, offset=off)
                arrs[k] = view.copy() if copy_out else view
    else:
        arrs = payload

    B, max_len, vmax_len, max_opt = scalars
    pack = CompactPackedHost(
        B=B,
        max_len=max_len,
        vmax_len=vmax_len,
        max_opt=max_opt,
        cat=arrs["cat"],
        cont=arrs["cont"],
        sec=arrs["sec"],
        cu=arrs["cu"],
        pool_tok=arrs["pool_tok"],
        pool_vid=arrs["pool_vid"],
        pool_w=arrs["pool_w"],
        cls_tok=arrs["cls_tok"],
        cls_kind=arrs["cls_kind"],
        cls_row=arrs["cls_row"],
        cls_col=arrs["cls_col"],
        n_classes=arrs["n_classes"],
        dtype=arrs["dtype"],
        is_combat=arrs["is_combat"],
        pcat=arrs["pcat"],
        pcont=arrs["pcont"],
        psec=arrs["psec"],
        ppool_tok=arrs["ppool_tok"],
        ppool_vid=arrs["ppool_vid"],
        ppool_w=arrs["ppool_w"],
        vcu=arrs["vcu"],
        h_dst=arrs["h_dst"],
        p_dst=arrs["p_dst"],
    )
    return pack, arrs


_SHM_HAS_TRACK = "track" in inspect.signature(SharedMemory.__init__).parameters


def _shm_worker_main(conn: Any, cfg: dict[str, Any]) -> None:
    """Subprocess worker driving `k` real `RsE2EEnv` slots with SharedMemory packed output."""
    game_version = str(cfg.get("game_version", GAME_VERSION))
    os.environ["STS2_GAME_VERSION"] = game_version
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    env_pool.GAME_VERSION = game_version

    import sts2_client

    sts2_client.set_game_version(game_version)

    if _SHM_HAS_TRACK:
        shm = SharedMemory(name=cfg["shm_name"], create=False, track=False)
    else:
        shm = SharedMemory(name=cfg["shm_name"], create=False)
        _unregister_child_shm(shm)
    writer = _ShmRingWriter(shm, n_slots=int(cfg.get("ring_slots", 2)))

    try:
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
            try:
                cmd, payload = conn.recv()
            except EOFError:
                break

            if cmd == "close":
                break

            try:
                if cmd == "reset":
                    out = [s.start_new() for s in slots]
                    pack = row_batch_to_compact_packed(toks_to_row_batch([o[0] for o in out]))
                    arrs = _pack_to_array_dict(pack)
                    arrs["fb"] = np.stack([o[1] for o in out], axis=0).astype(np.float32, copy=False)
                    mode, spec = writer.write(arrs)
                    conn.send(("ok", mode, spec, _pack_scalars(pack), []))

                elif cmd == "reset_slice":
                    s0, s1 = payload
                    out = [s.start_new() for s in slots[s0:s1]]
                    pack = row_batch_to_compact_packed(toks_to_row_batch([o[0] for o in out]))
                    arrs = _pack_to_array_dict(pack)
                    arrs["fb"] = np.stack([o[1] for o in out], axis=0).astype(np.float32, copy=False)
                    mode, spec = writer.write(arrs)
                    conn.send(("ok", mode, spec, _pack_scalars(pack), []))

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
                    pack = row_batch_to_compact_packed(toks_to_row_batch(toks))
                    arrs = _pack_to_array_dict(pack)
                    arrs["rews"] = np.asarray(rews, dtype=np.float32)
                    arrs["dones"] = np.asarray(dones, dtype=bool)
                    arrs["fb"] = np.stack(fbs, axis=0).astype(np.float32, copy=False)
                    arrs["aux_tgt"] = np.stack(auxs, axis=0).astype(np.float32, copy=False)
                    mode, spec = writer.write(arrs)
                    conn.send(("ok", mode, spec, _pack_scalars(pack), eps))

                elif cmd == "step_slice":
                    s0, s1, acts = payload
                    toks, rews, dones, fbs, auxs, eps = [], [], [], [], [], []
                    for s, a in zip(slots[s0:s1], acts, strict=True):
                        tok, r, d, fb, aux, ep = s.step(int(a))
                        toks.append(tok)
                        rews.append(r)
                        dones.append(d)
                        fbs.append(fb)
                        auxs.append(aux)
                        if ep is not None:
                            eps.append(ep)
                    pack = row_batch_to_compact_packed(toks_to_row_batch(toks))
                    arrs = _pack_to_array_dict(pack)
                    arrs["rews"] = np.asarray(rews, dtype=np.float32)
                    arrs["dones"] = np.asarray(dones, dtype=bool)
                    arrs["fb"] = np.stack(fbs, axis=0).astype(np.float32, copy=False)
                    arrs["aux_tgt"] = np.stack(auxs, axis=0).astype(np.float32, copy=False)
                    mode, spec = writer.write(arrs)
                    conn.send(("ok", mode, spec, _pack_scalars(pack), eps))
                else:
                    conn.send(("error", f"Unknown worker command: {cmd!r}", None, None, []))
            except Exception:
                conn.send(("error", traceback.format_exc(), None, None, []))
    finally:
        try:
            conn.close()
        except Exception:
            pass
        try:
            shm.close()
        except Exception:
            pass


def _build_spawn_pythonpath() -> str:
    """Ensure spawned child processes inherit paths needed to import `ruleshift.sts2` and `ppo.e2e`."""
    entries: list[str] = []
    seen: set[str] = set()
    existing = os.environ.get("PYTHONPATH", "")
    # Include `src/` root (parents[2]) so spawned child processes can import `ruleshift.sts2`
    pkg_root = str(Path(__file__).resolve().parents[2])
    candidates = [pkg_root] + [p for p in sys.path if p]
    if existing:
        candidates.extend(existing.split(os.pathsep))
    for p in candidates:
        if p and p not in seen:
            seen.add(p)
            entries.append(p)
    return os.pathsep.join(entries)


class ShmPackedVecEnv:
    """L2 `/dev/shm` packed async vectorized environment pool.

    Matches `a10_rs_vec.AsyncPackedVecEnv` method-for-method:
      - `group_env_ranges -> list[tuple[int, int]]`
      - `reset_grouped() -> ((pack_dict_0, fb_0), (pack_dict_1, fb_1))`
      - `submit_step_group(group: int, actions: np.ndarray) -> None`
      - `wait_step_group(group: int) -> (pack_dict, rewards, dones, fb, aux_tgt, episodes)`
      - `close() -> None`
    """

    def __init__(
        self,
        n_envs: int,
        *,
        character: str = "Ironclad",
        ascension: int = 0,
        seed_base: int = 1_000_000_000,
        n_workers: int = 2,
        game_version: str = GAME_VERSION,
        ring_slots: int = 2,
        slot_bytes_per_env: int = 160 * 1024,
        min_slot_bytes: int = 2 * 1024 * 1024,
    ) -> None:
        if n_envs < 2:
            raise ValueError(f"ShmPackedVecEnv requires n_envs >= 2, got {n_envs}")

        self.n_envs = int(n_envs)
        self.character = str(character)
        self.ascension = int(ascension)
        self.seed_base = int(seed_base)
        self.n_workers = int(n_workers)
        self.game_version = str(game_version)
        self._ring_slots = max(2, int(ring_slots))
        self._closed = False

        self._slots: list[RunSlot] | None = None
        self._pending_local_acts: dict[int, list[int]] = {}
        self._conns: list[Any] = []
        self._procs: list[mp.Process] = []
        self._shms: list[SharedMemory] = []
        self._shm_names: list[str] = []
        self._splits: list[int] = []
        self._worker_ranges: list[tuple[int, int]] = []
        self._single_worker_sliced = False
        self._group_workers: tuple[list[int], list[int]] = ([], [])
        self._group_env_ranges: list[tuple[int, int]] = []

        if self.n_workers <= 0:
            env_pool.GAME_VERSION = self.game_version
            self._slots = [
                RunSlot(
                    slot_id=i,
                    character=self.character,
                    ascension=self.ascension,
                    next_seed=self.seed_base + i,
                    seed_stride=self.n_envs,
                )
                for i in range(self.n_envs)
            ]
            mid = self.n_envs // 2
            self._group_env_ranges = [(0, mid), (mid, self.n_envs)]
            return

        _ensure_cleanup_handlers()
        pool_id = next(_POOL_COUNTER)
        effective_workers = min(self.n_workers, self.n_envs)
        ctx = mp.get_context("spawn")
        base_k, rem = divmod(self.n_envs, effective_workers)

        old_pypath = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = _build_spawn_pythonpath()
        try:
            offset = 0
            for w in range(effective_workers):
                k = base_k + (1 if w < rem else 0)
                if k == 0:
                    continue
                slot_bytes = max(int(min_slot_bytes), k * int(slot_bytes_per_env))
                slot_bytes = (slot_bytes + 63) & ~63
                total_shm_bytes = slot_bytes * self._ring_slots
                shm_name = f"a10shm_{os.getpid()}_{pool_id}_{w}"
                shm = SharedMemory(name=shm_name, create=True, size=total_shm_bytes)
                with _ACTIVE_SHMS_LOCK:
                    _ACTIVE_SHMS[shm.name] = shm
                self._shms.append(shm)
                self._shm_names.append(shm.name)

                parent_c, child_c = ctx.Pipe()
                wcfg = dict(
                    slot_offset=offset,
                    n_local=k,
                    total_envs=self.n_envs,
                    character=self.character,
                    ascension=self.ascension,
                    seed_base=self.seed_base,
                    game_version=self.game_version,
                    shm_name=shm.name,
                    ring_slots=self._ring_slots,
                )
                p = ctx.Process(target=_shm_worker_main, args=(child_c, wcfg), daemon=True)
                p.start()
                child_c.close()
                self._conns.append(parent_c)
                self._procs.append(p)
                self._splits.append(k)
                self._worker_ranges.append((offset, offset + k))
                offset += k
        except Exception:
            self.close()
            raise
        finally:
            if old_pypath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pypath

        n_w = len(self._conns)
        if n_w >= 2:
            mid_w = n_w // 2
            g0 = list(range(0, mid_w))
            g1 = list(range(mid_w, n_w))
            e_mid = self._worker_ranges[mid_w][0]
            self._group_workers = (g0, g1)
            self._group_env_ranges = [(0, e_mid), (e_mid, self.n_envs)]
        else:
            # 1 worker process handling both halves via slice commands
            mid = self.n_envs // 2
            self._single_worker_sliced = True
            self._group_workers = ([0], [0])
            self._group_env_ranges = [(0, mid), (mid, self.n_envs)]

    @property
    def group_env_ranges(self) -> list[tuple[int, int]]:
        return list(self._group_env_ranges)

    @property
    def shm_names(self) -> list[str]:
        """Names of active `/dev/shm` segments owned by this pool (empty after `close()`)."""
        return list(self._shm_names)

    def _recv_checked(self, wi: int) -> tuple[str, Any, tuple[int, int, int, int], list[dict[str, Any]]]:
        status, mode_or_err, payload, scalars, eps = self._conns[wi].recv()
        if status != "ok":
            raise RuntimeError(f"ShmPackedVecEnv worker {wi} failed:\n{mode_or_err}")
        return mode_or_err, payload, scalars, eps

    def reset_grouped(
        self,
    ) -> tuple[tuple[dict[str, Any], np.ndarray], tuple[dict[str, Any], np.ndarray]]:
        """Reset all environments and return `((pack_dict_0, fb_0), (pack_dict_1, fb_1))`."""
        if self._slots is not None:
            out: list[tuple[dict[str, Any], np.ndarray]] = []
            for s, e in self._group_env_ranges:
                res = [sl.start_new() for sl in self._slots[s:e]]
                pack = row_batch_to_compact_packed(toks_to_row_batch([r[0] for r in res]))
                fb = np.stack([r[1] for r in res], axis=0).astype(np.float32, copy=False)
                out.append((compact_packed_to_dict(pack), fb))
            return out[0], out[1]

        if self._single_worker_sliced:
            out_s: list[tuple[dict[str, Any], np.ndarray]] = []
            for s, e in self._group_env_ranges:
                self._conns[0].send(("reset_slice", (s, e)))
                mode, payload, scalars, _ = self._recv_checked(0)
                pack, arrs = _read_worker_arrays(self._shms[0], mode, payload, scalars, copy_out=True)
                fb = arrs["fb"]
                del arrs
                out_s.append((compact_packed_to_dict(pack), fb))
            return out_s[0], out_s[1]

        for c in self._conns:
            c.send(("reset", None))

        out_m: list[tuple[dict[str, Any], np.ndarray]] = []
        for g in (0, 1):
            w_ids = self._group_workers[g]
            single = len(w_ids) == 1
            packs: list[CompactPackedHost] = []
            fbs: list[np.ndarray] = []
            for wi in w_ids:
                mode, payload, scalars, _ = self._recv_checked(wi)
                pack, arrs = _read_worker_arrays(self._shms[wi], mode, payload, scalars, copy_out=single)
                packs.append(pack)
                fbs.append(arrs["fb"])
                del arrs
            merged_pack = packs[0] if single else concat_compact_packed(packs)
            merged_fb = fbs[0] if single else np.concatenate(fbs, axis=0)
            del packs, fbs
            out_m.append((compact_packed_to_dict(merged_pack), merged_fb))
        return out_m[0], out_m[1]

    def submit_step_group(self, group: int, actions: np.ndarray | Sequence[int]) -> None:
        """Non-blocking step dispatch for half-group `group` (`0` or `1`)."""
        g = int(group)
        acts = [int(a) for a in actions]
        s_g, e_g = self._group_env_ranges[g]
        expected = e_g - s_g
        if len(acts) != expected:
            raise ValueError(f"Expected {expected} actions for group {g}, got {len(acts)}")

        if self._slots is not None:
            self._pending_local_acts[g] = acts
            return

        if self._single_worker_sliced:
            self._conns[0].send(("step_slice", (s_g, e_g, acts)))
            return

        offset = 0
        for wi in self._group_workers[g]:
            k = self._splits[wi]
            self._conns[wi].send(("step", acts[offset : offset + k]))
            offset += k

    def wait_step_group(
        self, group: int
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Wait for half-group `group` (`0` or `1`) and return `(pack_dict, rewards, dones, fb, aux_tgt, episodes)`."""
        g = int(group)
        if self._slots is not None:
            s_g, e_g = self._group_env_ranges[g]
            acts = self._pending_local_acts.pop(g)
            toks, rews, dones, fbs, auxs, eps = [], [], [], [], [], []
            for sl, a in zip(self._slots[s_g:e_g], acts, strict=True):
                tok, r, d, fb, aux, ep = sl.step(a)
                toks.append(tok)
                rews.append(r)
                dones.append(d)
                fbs.append(fb)
                auxs.append(aux)
                if ep is not None:
                    eps.append(ep)
            pack = row_batch_to_compact_packed(toks_to_row_batch(toks))
            return (
                compact_packed_to_dict(pack),
                np.asarray(rews, dtype=np.float32),
                np.asarray(dones, dtype=bool),
                np.stack(fbs, axis=0).astype(np.float32, copy=False),
                np.stack(auxs, axis=0).astype(np.float32, copy=False),
                eps,
            )

        if self._single_worker_sliced:
            mode, payload, scalars, eps = self._recv_checked(0)
            pack, arrs = _read_worker_arrays(self._shms[0], mode, payload, scalars, copy_out=True)
            rews, dones, fb, aux = arrs["rews"], arrs["dones"], arrs["fb"], arrs["aux_tgt"]
            del arrs
            return compact_packed_to_dict(pack), rews, dones, fb, aux, eps

        w_ids = self._group_workers[g]
        single = len(w_ids) == 1
        packs: list[CompactPackedHost] = []
        rews_l: list[np.ndarray] = []
        dones_l: list[np.ndarray] = []
        fbs_l: list[np.ndarray] = []
        auxs_l: list[np.ndarray] = []
        eps_all: list[dict[str, Any]] = []

        for wi in w_ids:
            mode, payload, scalars, eps = self._recv_checked(wi)
            pack, arrs = _read_worker_arrays(self._shms[wi], mode, payload, scalars, copy_out=single)
            packs.append(pack)
            rews_l.append(arrs["rews"])
            dones_l.append(arrs["dones"])
            fbs_l.append(arrs["fb"])
            auxs_l.append(arrs["aux_tgt"])
            if eps:
                eps_all.extend(eps)
            del arrs

        merged_pack = packs[0] if single else concat_compact_packed(packs)
        merged_rews = rews_l[0] if single else np.concatenate(rews_l, axis=0)
        merged_dones = dones_l[0] if single else np.concatenate(dones_l, axis=0)
        merged_fb = fbs_l[0] if single else np.concatenate(fbs_l, axis=0)
        merged_aux = auxs_l[0] if single else np.concatenate(auxs_l, axis=0)
        del packs, rews_l, dones_l, fbs_l, auxs_l
        return compact_packed_to_dict(merged_pack), merged_rews, merged_dones, merged_fb, merged_aux, eps_all

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)
            except Exception:
                pass
        self._conns.clear()
        self._procs.clear()

        for shm in self._shms:
            with _ACTIVE_SHMS_LOCK:
                _ACTIVE_SHMS.pop(shm.name, None)
            _safe_close_and_unlink(shm)
        self._shms.clear()
        self._shm_names.clear()
        self._slots = None

    def __enter__(self) -> ShmPackedVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
