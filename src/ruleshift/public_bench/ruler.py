"""RULER-Style Long-Context Evaluation Suite & Multi-Length Streaming PPL (2K..16K).

Designed following Hsieh et al. (COLM 2024, "RULER: What's the Real Context Size of Your Long-Context
Language Models?") with strict scientific safeguards:
  1. ZERO artificial formatting telltales: all values are natural two-word English adjective-noun phrases
     (`"amber falcon"`, `"silver canyon"`, ...) guaranteed to be exact 2 GPT-2 BPE tokens (`1/4096` chance),
     embedded seamlessly inside real held-out FineWeb-Edu prose haystacks.
  2. Strict train/eval split of BOTH phrasing templates AND entity/variable names so write gates cannot
     memorize literal triggers during short format SFT.
  3. Four complementary RULER tasks across `T in {2048, 4096, 8192, 16384}`:
     - `s_niah`  : Single Needle-in-a-Haystack at random depth in `[0.05, 0.90]`.
     - `mk_niah` : Multi-Key NIAH (4 distinct entity bindings scattered across the haystack; query 1).
     - `mv_niah` : Multi-Value Stateful Overwrite (initial binding + 2 distractors + later value update;
                   tracks both `exact_match` on latest value AND `stale_err` on overwritten value).
     - `vt`      : 2-Hop Variable Tracking (`X -> tag`, later `Y copies X`, plus 2 distractor chains; query `Y`).
  4. Strict O(1) chunk-streaming evaluation (`forward_streaming(..., return_last_n=...)`) for all tasks
     and held-out FineWeb-Edu long-context perplexity (`Val PPL @ 2K, 4K, 8K, 16K`, plus second-half PPL).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable
import numpy as np
import torch
import torch.nn.functional as F


RULER_TASKS: tuple[str, ...] = ("s_niah", "mk_niah", "mv_niah", "vt")

# Candidate pools (filtered dynamically at runtime to strict 1-token GPT-2 BPE with leading space)
_CANDIDATE_ADJS: tuple[str, ...] = (
    "amber", "azure", "bright", "bronze", "calm", "cedar", "clear", "cobalt",
    "copper", "coral", "crimson", "crystal", "dark", "deep", "amber", "emerald",
    "faint", "fierce", "frozen", "gentle", "gilded", "golden", "grand", "granite",
    "green", "heavy", "hidden", "hollow", "humble", "ivory", "jade", "keen",
    "light", "lunar", "marble", "misty", "modern", "narrow", "noble", "northern",
    "olive", "orange", "pale", "plain", "polished", "prime", "purple", "quiet",
    "rapid", "red", "rigid", "royal", "rustic", "sacred", "scarlet", "serene",
    "sharp", "silent", "silver", "simple", "smooth", "solar", "solid", "southern",
    "steady", "steel", "stone", "stormy", "strong", "subtle", "swift", "tall",
    "timber", "velvet", "violet", "vivid", "warm", "western", "white", "wild",
)

_CANDIDATE_NOUNS: tuple[str, ...] = (
    "anchor", "arrow", "atlas", "badge", "banner", "beacon", "bridge", "brook",
    "cabin", "canyon", "castle", "cedar", "chamber", "chariot", "citadel", "cliff",
    "cloud", "comet", "compass", "condor", "copper", "crater", "crest", "crown",
    "crystal", "dagger", "delta", "desert", "dolphin", "dragon", "eagle", "ember",
    "falcon", "feather", "forest", "fortress", "fountain", "garden", "glacier", "griffin",
    "harbor", "harvest", "haven", "hawk", "helmet", "horizon", "island", "ivory",
    "jacket", "jasper", "journal", "kernel", "kingdom", "knight", "lagoon", "lantern",
    "laurel", "ledger", "leopard", "lighthouse", "lizard", "magnet", "manor", "mantle",
    "meadow", "meteor", "mirror", "monarch", "mountain", "nebula", "needle", "oasis",
    "obelisk", "ocean", "oracle", "orchard", "osprey", "palace", "panther", "parchment",
    "pavilion", "pebble", "pelican", "pendant", "phoenix", "pillar", "pine", "pioneer",
    "planet", "plaza", "pocket", "portal", "prairie", "prism", "pyramid", "quarry",
    "quartz", "quiver", "raven", "reef", "relic", "ribbon", "ridge", "river",
)

_TRAIN_ENTITIES: tuple[str, ...] = (
    "alpha", "beacon", "cascade", "delta", "echo", "falcon", "gamma", "harbor",
    "indigo", "juniper", "kestrel", "lumen", "meridian", "nexus", "omega", "prism",
    "quartz", "ridge", "sierra", "titan", "umbra", "vector", "willow", "zenith",
)

_EVAL_ENTITIES: tuple[str, ...] = (
    "aurora", "bastion", "cobalt", "drifter", "equinox", "fjord", "glacier", "helios",
    "island", "jasper", "kronos", "lagoon", "monarch", "nebula", "orion", "polaris",
    "quasar", "riviera", "solstice", "tempest", "utopia", "vanguard", "warden", "zephyr",
)

# Phrasing templates strictly split into train (for optional short SFT) vs held-out eval.
_NIAH_FACT_TRAIN: tuple[tuple[str, str], ...] = (
    ("Note that the codename for ", " is"),
    ("According to the registry, the label assigned to ", " is"),
    ("Records confirm the designation for ", " is"),
    ("The catalog entry for ", " reads"),
)
_NIAH_FACT_EVAL: tuple[tuple[str, str], ...] = (
    ("In the latest briefing, the tag linked to ", " is"),
    ("Archival logs specify that the marker for ", " is"),
)

_NIAH_QUERY_TRAIN: tuple[tuple[str, str], ...] = (
    ("\nQuestion: What is the codename for ", "? Answer:"),
    ("\nQuery: State the label assigned to ", ". Label:"),
    ("\nRecall the designation for ", ":"),
)
_NIAH_QUERY_EVAL: tuple[tuple[str, str], ...] = (
    ("\nWhat tag is linked to ", "? The tag is"),
    ("\nIdentify the current marker for ", ":"),
)

_OVERWRITE_UPDATE_TRAIN: tuple[tuple[str, str], ...] = (
    ("Update: the designation for ", " has been replaced with"),
    ("Revision notice: the label assigned to ", " is now"),
    ("Correction: the codename for ", " was changed to"),
)
_OVERWRITE_UPDATE_EVAL: tuple[tuple[str, str], ...] = (
    ("Latest amendment: the marker for ", " is updated to"),
    ("Superseding earlier records, the tag linked to ", " is now"),
)

_VT_INIT_TRAIN: tuple[tuple[str, str], ...] = (
    ("Variable ", " holds the value"),
    ("Register ", " is initialized to"),
)
_VT_INIT_EVAL: tuple[tuple[str, str], ...] = (
    ("Slot ", " stores the token"),
    ("Container ", " is set to"),
)

_VT_COPY_TRAIN: tuple[tuple[str, str, str], ...] = (
    ("Variable ", " now copies the exact value of Variable ", "."),
    ("Register ", " is assigned the same value as Register ", "."),
)
_VT_COPY_EVAL: tuple[tuple[str, str, str], ...] = (
    ("Slot ", " inherits the current token from Slot ", "."),
    ("Container ", " mirrors the contents of Container ", "."),
)

_VT_QUERY_TRAIN: tuple[tuple[str, str], ...] = (
    ("\nQuestion: What value does Variable ", " hold? Answer:"),
    ("\nQuery: What is stored in Register ", "? Value:"),
)
_VT_QUERY_EVAL: tuple[tuple[str, str], ...] = (
    ("\nWhat token does Slot ", " store? Token:"),
    ("\nIdentify the contents of Container ", ":"),
)


@dataclass(frozen=True)
class RulerBatch:
    task: str
    inputs: torch.Tensor        # [B, T] long
    targets: torch.Tensor       # [B, T] long
    answer_mask: torch.Tensor   # [B, T] bool (True on exact 2-token answer positions)
    answer_len: int             # always 2 (exact 2 BPE tokens: " <adj> <noun>")
    stale_targets: torch.Tensor | None  # [B, answer_len] long for mv_niah (None for other tasks)


class RulerVocabPools:
    """Verified single-token GPT-2 BPE word pools guaranteeing exact 2-token natural English values."""

    def __init__(self, encode_fn: Callable[[str], list[int]]) -> None:
        self.encode_fn = encode_fn
        adjs: list[tuple[str, int]] = []
        seen_a: set[str] = set()
        for w in _CANDIDATE_ADJS:
            if w in seen_a:
                continue
            ids = encode_fn(" " + w)
            if len(ids) == 1:
                adjs.append((w, ids[0]))
                seen_a.add(w)
        nouns: list[tuple[str, int]] = []
        seen_n: set[str] = set()
        for w in _CANDIDATE_NOUNS:
            if w in seen_n:
                continue
            ids = encode_fn(" " + w)
            if len(ids) == 1:
                nouns.append((w, ids[0]))
                seen_n.add(w)
        if len(adjs) < 16 or len(nouns) < 16:
            raise RuntimeError(f"Insufficient single-token BPE words: adjs={len(adjs)}, nouns={len(nouns)}")
        self.adjs = adjs
        self.nouns = nouns
        self.period_toks = encode_fn(".\n")
        self.nl_toks = encode_fn("\n")

    def sample_value(self, rng: np.random.Generator, exclude: set[tuple[int, int]] | None = None) -> tuple[str, list[int]]:
        for _ in range(128):
            a_str, a_id = self.adjs[int(rng.integers(0, len(self.adjs)))]
            n_str, n_id = self.nouns[int(rng.integers(0, len(self.nouns)))]
            pair = (a_id, n_id)
            if exclude is None or pair not in exclude:
                return f" {a_str} {n_str}", [a_id, n_id]
        raise RuntimeError("Failed to sample unique RULER value")


def _insert_needles_into_haystack(
    haystack_tokens: np.ndarray,
    needles: list[list[int]],
    query_toks: list[int],
    answer_toks: list[int],
    seq_len: int,
    rng: np.random.Generator,
    *,
    ordered: bool = False,
) -> np.ndarray:
    """Embed `needles` at random (or ordered) depths inside a contiguous real-text haystack slice."""
    total_needle = sum(len(n) for n in needles)
    tail_len = len(query_toks) + len(answer_toks)
    avail_hay = (seq_len + 1) - total_needle - tail_len
    if avail_hay < 32:
        raise ValueError(f"seq_len={seq_len} too small for RULER prompt (avail_hay={avail_hay})")
    max_start = len(haystack_tokens) - avail_hay - 1
    if max_start <= 0:
        raise ValueError(f"Haystack length {len(haystack_tokens)} too small for avail_hay={avail_hay}")

    h_start = int(rng.integers(0, max_start))
    hay = np.asarray(haystack_tokens[h_start : h_start + avail_hay], dtype=np.int64)

    k = len(needles)
    depths = np.sort(rng.uniform(0.05, 0.90, size=k))
    if not ordered:
        perm = rng.permutation(k)
        needles = [needles[i] for i in perm]
    cuts = [int(round(float(d) * avail_hay)) for d in depths]

    pieces: list[np.ndarray] = []
    prev = 0
    for cut, needle in zip(cuts, needles):
        c = max(prev, min(avail_hay, cut))
        pieces.append(hay[prev:c])
        pieces.append(np.asarray(needle, dtype=np.int64))
        prev = c
    pieces.append(hay[prev:avail_hay])
    pieces.append(np.asarray(query_toks, dtype=np.int64))
    pieces.append(np.asarray(answer_toks, dtype=np.int64))
    full = np.concatenate(pieces, axis=0)
    assert len(full) == seq_len + 1, f"Expected {seq_len + 1}, got {len(full)}"
    return full


def generate_ruler_batch(
    task: str,
    haystack_tokens: np.ndarray,
    pools: RulerVocabPools,
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    split: str = "eval",
    device: str | torch.device = "cpu",
) -> RulerBatch:
    """Generate a batch of RULER-style long-context examples (`s_niah`, `mk_niah`, `mv_niah`, or `vt`)."""
    if task not in RULER_TASKS:
        raise ValueError(f"Unknown RULER task {task!r}; choose from {RULER_TASKS}")
    enc = pools.encode_fn
    is_train = split == "train"
    ent_pool = _TRAIN_ENTITIES if is_train else _EVAL_ENTITIES
    fact_tpls = _NIAH_FACT_TRAIN if is_train else _NIAH_FACT_EVAL
    query_tpls = _NIAH_QUERY_TRAIN if is_train else _NIAH_QUERY_EVAL
    upd_tpls = _OVERWRITE_UPDATE_TRAIN if is_train else _OVERWRITE_UPDATE_EVAL
    vt_init_tpls = _VT_INIT_TRAIN if is_train else _VT_INIT_EVAL
    vt_copy_tpls = _VT_COPY_TRAIN if is_train else _VT_COPY_EVAL
    vt_query_tpls = _VT_QUERY_TRAIN if is_train else _VT_QUERY_EVAL

    ans_len = 2
    seqs = np.zeros((batch_size, seq_len + 1), dtype=np.int64)
    ans_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_list: list[list[int]] = []

    for b in range(batch_size):
        used_vals: set[tuple[int, int]] = set()
        if task == "s_niah":
            ent = ent_pool[int(rng.integers(0, len(ent_pool)))]
            _, val_ids = pools.sample_value(rng, used_vals)
            p1, p2 = fact_tpls[int(rng.integers(0, len(fact_tpls)))]
            q1, q2 = query_tpls[int(rng.integers(0, len(query_tpls)))]
            needle = pools.nl_toks + enc(f"{p1}{ent}{p2}") + val_ids + pools.period_toks
            query = enc(f"{q1}{ent}{q2}")
            full = _insert_needles_into_haystack(haystack_tokens, [needle], query, val_ids, seq_len, rng)

        elif task == "mk_niah":
            # 4 distinct entities scattered across haystack; query 1 at random
            ents = [ent_pool[i] for i in rng.choice(len(ent_pool), size=4, replace=False)]
            needles = []
            vals = []
            for ent in ents:
                _, v_ids = pools.sample_value(rng, used_vals)
                used_vals.add((v_ids[0], v_ids[1]))
                vals.append(v_ids)
                p1, p2 = fact_tpls[int(rng.integers(0, len(fact_tpls)))]
                needles.append(pools.nl_toks + enc(f"{p1}{ent}{p2}") + v_ids + pools.period_toks)
            q_idx = int(rng.integers(0, len(ents)))
            q1, q2 = query_tpls[int(rng.integers(0, len(query_tpls)))]
            query = enc(f"{q1}{ents[q_idx]}{q2}")
            full = _insert_needles_into_haystack(haystack_tokens, needles, query, vals[q_idx], seq_len, rng)

        elif task == "mv_niah":
            # Target entity gets an initial value (stale) and a later overwritten value (target), plus 2 distractors
            ents = [ent_pool[i] for i in rng.choice(len(ent_pool), size=3, replace=False)]
            target_ent, dist1, dist2 = ents
            _, stale_ids = pools.sample_value(rng, used_vals)
            used_vals.add((stale_ids[0], stale_ids[1]))
            _, fresh_ids = pools.sample_value(rng, used_vals)
            used_vals.add((fresh_ids[0], fresh_ids[1]))
            _, d1_ids = pools.sample_value(rng, used_vals)
            used_vals.add((d1_ids[0], d1_ids[1]))
            _, d2_ids = pools.sample_value(rng, used_vals)
            used_vals.add((d2_ids[0], d2_ids[1]))

            p1, p2 = fact_tpls[int(rng.integers(0, len(fact_tpls)))]
            u1, u2 = upd_tpls[int(rng.integers(0, len(upd_tpls)))]
            d1_p1, d1_p2 = fact_tpls[int(rng.integers(0, len(fact_tpls)))]
            d2_p1, d2_p2 = fact_tpls[int(rng.integers(0, len(fact_tpls)))]
            n_init = pools.nl_toks + enc(f"{p1}{target_ent}{p2}") + stale_ids + pools.period_toks
            n_d1 = pools.nl_toks + enc(f"{d1_p1}{dist1}{d1_p2}") + d1_ids + pools.period_toks
            n_upd = pools.nl_toks + enc(f"{u1}{target_ent}{u2}") + fresh_ids + pools.period_toks
            n_d2 = pools.nl_toks + enc(f"{d2_p1}{dist2}{d2_p2}") + d2_ids + pools.period_toks
            # Ordered insertion guarantees n_upd strictly follows n_init in the stream
            ordered_needles = [n_init, n_d1, n_upd, n_d2] if rng.random() < 0.5 else [n_d1, n_init, n_d2, n_upd]
            q1, q2 = query_tpls[int(rng.integers(0, len(query_tpls)))]
            query = enc(f"{q1}{target_ent}{q2}")
            full = _insert_needles_into_haystack(
                haystack_tokens, ordered_needles, query, fresh_ids, seq_len, rng, ordered=True
            )
            stale_list.append(stale_ids)

        else:  # task == "vt" (2-hop variable tracking: X -> V, Y copies X, plus 2 distractor chains)
            ents = [ent_pool[i] for i in rng.choice(len(ent_pool), size=6, replace=False)]
            pairs = [(ents[0], ents[1]), (ents[2], ents[3]), (ents[4], ents[5])]
            vals = []
            for _ in range(3):
                _, v_ids = pools.sample_value(rng, used_vals)
                used_vals.add((v_ids[0], v_ids[1]))
                vals.append(v_ids)
            init_t = vt_init_tpls[int(rng.integers(0, len(vt_init_tpls)))]
            copy_t = vt_copy_tpls[int(rng.integers(0, len(vt_copy_tpls)))]
            query_t = vt_query_tpls[int(rng.integers(0, len(vt_query_tpls)))]

            # All 3 initializations precede all 3 copy hops (ordered=True), shuffled within each phase
            init_needles = [
                pools.nl_toks + enc(f"{init_t[0]}{x}{init_t[1]}") + v_ids + pools.period_toks
                for (x, _), v_ids in zip(pairs, vals)
            ]
            copy_needles = [
                pools.nl_toks + enc(f"{copy_t[0]}{y}{copy_t[1]}{x}{copy_t[2]}\n")
                for (x, y) in pairs
            ]
            p_init = rng.permutation(3)
            p_copy = rng.permutation(3)
            ordered_needles = [init_needles[i] for i in p_init] + [copy_needles[i] for i in p_copy]
            q_idx = int(rng.integers(0, 3))
            _, y_target = pairs[q_idx]
            query = enc(f"{query_t[0]}{y_target}{query_t[1]}")
            full = _insert_needles_into_haystack(
                haystack_tokens, ordered_needles, query, vals[q_idx], seq_len, rng, ordered=True
            )

        seqs[b] = full
        ans_mask[b, seq_len - ans_len : seq_len] = True

    dev = torch.device(device)
    t = torch.from_numpy(seqs).to(dev)
    stale_t = torch.tensor(stale_list, dtype=torch.long, device=dev) if stale_list else None
    return RulerBatch(
        task=task,
        inputs=t[:, :-1].contiguous(),
        targets=t[:, 1:].contiguous(),
        answer_mask=torch.from_numpy(ans_mask).to(dev),
        answer_len=ans_len,
        stale_targets=stale_t,
    )


@torch.no_grad()
def evaluate_streaming_ppl_multi_length(
    model: torch.nn.Module,
    val_tokens: np.ndarray,
    *,
    lengths: tuple[int, ...] = (2048, 4096, 8192, 16384),
    n_seqs_by_len: dict[int, int] | None = None,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    chunk_size: int | None = None,
    yarn_orig_max_len: int | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate strict O(1) chunk-streaming validation PPL across multiple context lengths.

    Reports both full-sequence `ppl_all` and second-half `ppl_second_half` (isolating how much extra
    long-range context actually lowers loss on later tokens) without materializing `[B, T, V]` at once.
    When `yarn_orig_max_len` is provided, applies YaRN scaling `scale = max(1.0, L / yarn_orig_max_len)`
    to `full_rope` layers for each evaluation length `L` and resets to `1.0` before returning.
    """
    model.eval()
    amp_on = (device.type == "cuda") and (amp_dtype != torch.float32)
    C = int(chunk_size if chunk_size is not None else getattr(model.cfg, "chunk_size", 32))
    out: dict[str, dict[str, float]] = {}

    high_vram_cuda = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(device).total_memory >= 30 * (1024**3)
    )
    raw_final_norm = getattr(model.final_norm, "_orig_mod", model.final_norm)

    try:
        for L in lengths:
            if yarn_orig_max_len is not None and hasattr(model, "set_rope_yarn_scale"):
                model.set_rope_yarn_scale(max(1.0, float(L) / float(yarn_orig_max_len)), orig_max_len=yarn_orig_max_len)
            default_n = 16 if L <= 2048 else (8 if L <= 4096 else (4 if L <= 8192 else 2))
            n_seqs = int(n_seqs_by_len.get(L, default_n)) if n_seqs_by_len else default_n
            max_avail = (len(val_tokens) - 1) // L
            n_seqs = max(1, min(n_seqs, max_avail))
            if high_vram_cuda:
                bs = min(8 if L <= 4096 else (4 if L <= 8192 else 2), n_seqs)
            else:
                bs = min(4 if L <= 4096 else (2 if L <= 8192 else 1), n_seqs)

            total_nll_t = torch.zeros((), device=device, dtype=torch.float64)
            total_tok = 0
            half_nll_t = torch.zeros((), device=device, dtype=torch.float64)
            half_tok = 0
            half_cut = L // 2

            idx = 0
            while idx < n_seqs:
                b_cur = min(bs, n_seqs - idx)
                seqs = np.stack(
                    [val_tokens[(idx + j) * L : (idx + j + 1) * L + 1] for j in range(b_cur)],
                    axis=0,
                ).astype(np.int64)
                t_all = torch.from_numpy(seqs).to(device)
                inp = t_all[:, :-1]
                tgt = t_all[:, 1:]

                # Chunked streaming forward computing per-chunk CE loss (zero [B, T, V] blowup even at 16K!)
                B = inp.shape[0]
                dtype = model.tok_emb.weight.dtype
                kv_dtype = amp_dtype if amp_on else dtype
                raw_blocks = [getattr(blk, "_orig_mod", blk) for blk in model.blocks]
                uses_fla = any(blk.mixer_type == "gdn_fla" for blk in raw_blocks)
                fla_cache = None
                if uses_fla:
                    from fla.models.utils import Cache

                    fla_cache = Cache()

                from ruleshift.stream.models import StaticKVCache

                states = []
                head_dim = model.cfg.d_model // model.cfg.n_heads
                for blk in raw_blocks:
                    if blk.mixer_type == "gdn_fla":
                        states.append(fla_cache)
                    elif blk.mixer_type in ("full_rope", "full_nope"):
                        states.append(
                            StaticKVCache.allocate(B, model.cfg.n_heads, L, head_dim, device=device, dtype=kv_dtype)
                        )
                    else:
                        states.append(blk.init_state(B, device, dtype))

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                    for start in range(0, L, C):
                        end = min(L, start + C)
                        x = model.tok_emb(inp[:, start:end])
                        for li, blk in enumerate(raw_blocks):
                            x, states[li] = blk.forward_streaming_chunk(x, states[li])
                        logits = model.lm_head(raw_final_norm(x)).float()
                        loss_tok = F.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]),
                            tgt[:, start:end].reshape(-1),
                            reduction="none",
                        ).view(B, end - start)
                        total_nll_t = total_nll_t + loss_tok.sum(dtype=torch.float64)
                        total_tok += int(loss_tok.numel())
                        if end > half_cut:
                            s0 = max(0, half_cut - start)
                            sl = loss_tok[:, s0:]
                            half_nll_t = half_nll_t + sl.sum(dtype=torch.float64)
                            half_tok += int(sl.numel())
                idx += b_cur

            total_nll = float(total_nll_t.item())
            half_nll = float(half_nll_t.item())
            out[str(L)] = {
                "n_seqs": n_seqs,
                "ppl_all": round(float(math.exp(min(20.0, total_nll / max(1, total_tok)))), 4),
                "ppl_second_half": round(float(math.exp(min(20.0, half_nll / max(1, half_tok)))), 4),
            }
    finally:
        if yarn_orig_max_len is not None and hasattr(model, "set_rope_yarn_scale"):
            model.set_rope_yarn_scale(1.0, orig_max_len=yarn_orig_max_len)
    return out


@torch.no_grad()
def evaluate_ruler_suite(
    model: torch.nn.Module,
    val_tokens: np.ndarray,
    pools: RulerVocabPools,
    *,
    lengths: tuple[int, ...] = (2048, 4096, 8192, 16384),
    tasks: tuple[str, ...] = RULER_TASKS,
    n_samples_per_task: int = 32,
    eval_seed: int = 202601,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    yarn_orig_max_len: int | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate all RULER tasks across `lengths` via true autoregressive chunk-streaming greedy decode.

    Deterministic `eval_seed` guarantees every architecture is tested on identical RULER instances.
    Using true multi-step autoregressive decoding (feeding each predicted answer token back into the
    live streaming state) ensures `mv_niah` `stale_err` is never masked by teacher forcing.
    """
    model.eval()
    amp_on = (device.type == "cuda") and (amp_dtype != torch.float32)
    high_vram_cuda = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(device).total_memory >= 30 * (1024**3)
    )
    results: dict[str, dict[str, dict[str, float]]] = {}

    try:
        for L in lengths:
            if yarn_orig_max_len is not None and hasattr(model, "set_rope_yarn_scale"):
                model.set_rope_yarn_scale(max(1.0, float(L) / float(yarn_orig_max_len)), orig_max_len=yarn_orig_max_len)
            if high_vram_cuda:
                bs = 8 if L <= 8192 else 4
            else:
                bs = 8 if L <= 2048 else (4 if L <= 4096 else (2 if L <= 8192 else 1))
            n_eval = n_samples_per_task if L <= 8192 else min(n_samples_per_task, 16)
            len_res: dict[str, dict[str, float]] = {}

            for ti, task in enumerate(tasks):
                rng = np.random.default_rng(eval_seed + L * 17 + ti * 1009)
                exact_hits = 0
                tok_hits = 0
                tok_total = 0
                stale_hits = 0
                stale_tok1_hits = 0
                done = 0

                while done < n_eval:
                    b_cur = min(bs, n_eval - done)
                    batch = generate_ruler_batch(
                        task, val_tokens, pools, batch_size=b_cur, seq_len=L, rng=rng, split="eval", device=device
                    )
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                        if hasattr(model, "generate_streaming_greedy"):
                            prompt_len = L - (batch.answer_len - 1)
                            preds = model.generate_streaming_greedy(
                                batch.inputs[:, :prompt_len], max_new_tokens=batch.answer_len
                            )
                        else:
                            tail_logits = model.forward_streaming(batch.inputs, return_last_n=batch.answer_len)
                            preds = tail_logits.argmax(dim=-1)  # [B, answer_len]
                    gold = batch.targets[:, -batch.answer_len :]
                    eq = preds == gold
                    exact_hits += int(eq.all(dim=-1).sum().item())
                    tok_hits += int(eq.sum().item())
                    tok_total += int(eq.numel())
                    if batch.stale_targets is not None:
                        stale_hits += int((preds == batch.stale_targets).all(dim=-1).sum().item())
                        stale_tok1_hits += int((preds[:, 0] == batch.stale_targets[:, 0]).sum().item())
                    done += b_cur

                entry: dict[str, float] = {
                    "n_samples": done,
                    "exact_match": round(exact_hits / max(1, done), 4),
                    "tok_acc": round(tok_hits / max(1, tok_total), 4),
                }
                if task == "mv_niah":
                    entry["stale_err"] = round(stale_hits / max(1, done), 4)
                    entry["stale_err_tok1"] = round(stale_tok1_hits / max(1, done), 4)
                len_res[task] = entry

            len_res["macro_avg_exact"] = {
                "exact_match": round(float(np.mean([len_res[t]["exact_match"] for t in tasks])), 4)
            }
            results[str(L)] = len_res
    finally:
        if yarn_orig_max_len is not None and hasattr(model, "set_rope_yarn_scale"):
            model.set_rope_yarn_scale(1.0, orig_max_len=yarn_orig_max_len)
    return results
