"""Official Zoology MQAR (Arora et al., ICLR 2024) & Stateful Key-Overwrite Recall Benchmarks.

Key fairness guarantees (fixing every Domain 5 shortcut):
  1. Single shared token vocabulary `[1 .. vocab_size - 1]` for ALL keys, values, and optional
     random fillers (ZERO disjoint token-ID bands; a Layer-0 linear gate cannot separate roles by ID).
  2. Standard Zoology MQAR causal format: `[k_1, v_1, ..., k_m, v_m]` followed by power-law spaced
     queries where `inputs[q_pos] = k_i` and `labels[q_pos] = v_i` (query values are NEVER leaked into
     `inputs`, matching `HazyResearch/zoology`).
  3. Stateful Key-Overwrite MQAR: writes `N` distinct keys (with `N > d_head`), overwrites 50% of
     keys with new values after a shared-vocab distractor gap, and separately scores:
       - `overwrite_acc` (must output latest value),
       - `stale_error_rate` (how often the model wrongly outputs the overwritten old value),
       - `retain_acc` (untouched old keys — measures catastrophic forgetting).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


IGNORE_INDEX: int = -100


@dataclass(frozen=True)
class MQARBatch:
    inputs: torch.Tensor          # [B, T] long
    labels: torch.Tensor          # [B, T] long (IGNORE_INDEX outside query targets)
    overwrite_mask: torch.Tensor  # [B, T] bool (True on overwritten-key query targets)
    retain_mask: torch.Tensor     # [B, T] bool (True on untouched-key query targets)
    stale_targets: torch.Tensor   # [B, T] long (old value at overwritten query positions, else IGNORE_INDEX)


def _sample_power_law_gaps(rng: np.random.Generator, n_gaps: int, max_gap: int, power_a: float = 0.01) -> np.ndarray:
    """Sample positive gaps following Zoology's power-law spacing distribution."""
    if max_gap <= 1:
        return np.ones(n_gaps, dtype=np.int64)
    k = np.arange(1, max_gap + 1, dtype=np.float64)
    p = k ** (-power_a)
    p = p / p.sum()
    return rng.choice(k.astype(np.int64), size=n_gaps, replace=True, p=p)


def generate_mqar_batch(
    batch_size: int,
    *,
    seq_len: int = 256,
    num_kv_pairs: int = 32,
    vocab_size: int = 8192,
    power_a: float = 0.01,
    random_filler: bool = False,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    device: str | torch.device = "cpu",
) -> MQARBatch:
    """Generate a batch of Official Zoology Multi-Query Associative Recall (MQAR) sequences.

    Follows Arora et al. (*Zoology*, ICLR 2024):
      - `vocab_size = 8192`, `0` = blank filler token (or random shared-vocab filler if `random_filler=True`).
      - Keys and values are sampled without replacement from the SAME shared pool `[1 .. vocab_size - 1]`.
      - Prefix `[0 .. 2*num_kv_pairs - 1]` contains `[k_0, v_0, ..., k_{m-1}, v_{m-1}]`.
      - Queries are placed at power-law spaced positions inside `[2*num_kv_pairs .. seq_len - 1]`:
        `inputs[pos] = k_i`, `labels[pos] = v_i` (strictly causal next-token prediction from `k_i`).
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    context_size = 2 * num_kv_pairs
    avail = seq_len - context_size
    if avail < num_kv_pairs:
        raise ValueError(f"seq_len={seq_len} too small for num_kv_pairs={num_kv_pairs} (need >= {3 * num_kv_pairs})")
    if 2 * num_kv_pairs >= vocab_size:
        raise ValueError(f"vocab_size={vocab_size} too small for 2*num_kv_pairs={2 * num_kv_pairs}")

    inputs = np.zeros((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    retain_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    overwrite_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_targets = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)

    for b in range(batch_size):
        # Sample 2 * num_kv_pairs distinct tokens from the SINGLE shared pool [1 .. vocab_size - 1]
        tokens = rng.choice(vocab_size - 1, size=2 * num_kv_pairs, replace=False) + 1
        keys = tokens[:num_kv_pairs]
        vals = tokens[num_kv_pairs:]

        if random_filler:
            # Fill background with random tokens from the SAME shared vocab (excluding active keys to keep recall well-defined)
            filler = rng.integers(1, vocab_size, size=seq_len, dtype=np.int64)
            key_set = set(keys.tolist())
            for idx in range(context_size, seq_len):
                while int(filler[idx]) in key_set:
                    filler[idx] = int(rng.integers(1, vocab_size))
            inputs[b] = filler

        inputs[b, 0:context_size:2] = keys
        inputs[b, 1:context_size:2] = vals

        # Place num_kv_pairs queries in [context_size .. seq_len - 1] using power-law gaps (Zoology style)
        # Ensure all queries fit without collision by sampling gaps and normalizing or direct weighted choice
        n_slots = avail // 2
        if n_slots >= num_kv_pairs:
            # Prefer non-adjacent 2-token spacing (like Zoology) with power-law preference over distances
            slot_idx = np.arange(n_slots, dtype=np.float64)
            # Power-law weights over offset from context end
            w = (slot_idx + 1.0) ** (-power_a)
            w = w / w.sum()
            chosen_slots = rng.choice(n_slots, size=num_kv_pairs, replace=False, p=w)
            q_positions = context_size + chosen_slots * 2
        else:
            q_positions = context_size + rng.choice(avail, size=num_kv_pairs, replace=False)

        perm = rng.permutation(num_kv_pairs)
        for qi, pos in zip(perm, q_positions):
            inputs[b, int(pos)] = keys[qi]
            labels[b, int(pos)] = vals[qi]
            retain_mask[b, int(pos)] = True

    dev = torch.device(device)
    return MQARBatch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        overwrite_mask=torch.from_numpy(overwrite_mask).to(dev),
        retain_mask=torch.from_numpy(retain_mask).to(dev),
        stale_targets=torch.from_numpy(stale_targets).to(dev),
    )


def generate_overwrite_mqar_batch(
    batch_size: int,
    *,
    seq_len: int = 512,
    num_kv_pairs: int = 48,
    overwrite_frac: float = 0.5,
    vocab_size: int = 4096,
    power_a: float = 0.01,
    fixed_long_gap: bool = False,
    random_filler: bool = False,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    device: str | torch.device = "cpu",
) -> MQARBatch:
    """Generate Stateful Key-Overwrite Recall with shared vocabulary and Zoology power-law query spacing.

    Sequence layout (identical shared vocab `[1..vocab_size-1]` as Official Zoology MQAR):
      1. Initial writes: `num_kv_pairs` pairs `[k_i, v_i^(0)]` (length `2 * N`).
      2. First gap (`Uniform[0, rem//2]` during training so induction heads form cleanly, or `rem//2`
         when `fixed_long_gap=True` to test strict long-range retention beyond sliding windows).
      3. Overwrites: `M = round(overwrite_frac * N)` randomly selected keys re-written as `[k_i, v_i^(1)]`
         with brand-new values `v_i^(1) != v_i^(0)` (length `2 * M`).
      4. Shuffled queries over ALL `N` keys placed across `[ow_end .. seq_len - 1]` with Zoology power-law
         spacing (`inputs[pos] = k_i`, `labels[pos] = latest value`):
         - `overwrite_mask=True` & `stale_targets=v_i^(0)` for overwritten keys,
         - `retain_mask=True` for untouched keys.
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    n_ow = max(1, min(num_kv_pairs - 1, int(round(num_kv_pairs * overwrite_frac))))
    write1_len = 2 * num_kv_pairs
    write2_len = 2 * n_ow
    query_len = 2 * num_kv_pairs
    rem = seq_len - (write1_len + write2_len + query_len)
    if rem < 4:
        raise ValueError(
            f"seq_len={seq_len} too small for num_kv_pairs={num_kv_pairs}, n_ow={n_ow} "
            f"(need >= {write1_len + write2_len + query_len + 4})"
        )

    need_unique = 2 * num_kv_pairs + n_ow
    if need_unique >= vocab_size:
        raise ValueError(f"vocab_size={vocab_size} too small for {need_unique} unique episode tokens")

    inputs = np.zeros((batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)
    overwrite_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    retain_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_targets = np.full((batch_size, seq_len), IGNORE_INDEX, dtype=np.int64)

    for b in range(batch_size):
        uniq = rng.choice(vocab_size - 1, size=need_unique, replace=False) + 1
        keys = uniq[:num_kv_pairs]
        vals_old = uniq[num_kv_pairs : 2 * num_kv_pairs]
        vals_new = uniq[2 * num_kv_pairs :]

        if random_filler:
            filler = rng.integers(1, vocab_size, size=seq_len, dtype=np.int64)
            key_set = set(keys.tolist())
            for idx in range(seq_len):
                while int(filler[idx]) in key_set:
                    filler[idx] = int(rng.integers(1, vocab_size))
            inputs[b] = filler

        # 1. Initial writes
        inputs[b, 0:write1_len:2] = keys
        inputs[b, 1:write1_len:2] = vals_old

        # 2. Overwrite subset after gap1 (randomized gap in [0, rem//2] unless fixed_long_gap=True)
        max_gap1 = rem // 2
        gap1 = max_gap1 if fixed_long_gap else int(rng.integers(0, max_gap1 + 1))
        ow_indices = rng.choice(num_kv_pairs, size=n_ow, replace=False)
        ow_start = write1_len + gap1
        ow_end = ow_start + write2_len
        inputs[b, ow_start:ow_end:2] = keys[ow_indices]
        inputs[b, ow_start + 1 : ow_end : 2] = vals_new

        latest = vals_old.copy()
        is_ow = np.zeros(num_kv_pairs, dtype=np.bool_)
        for j, ki in enumerate(ow_indices):
            latest[ki] = vals_new[j]
            is_ow[ki] = True

        # 3. Shuffled queries placed across [ow_end .. seq_len - 1] with Zoology power-law spacing
        avail_q = seq_len - ow_end
        n_slots = avail_q // 2
        if n_slots >= num_kv_pairs:
            slot_idx = np.arange(n_slots, dtype=np.float64)
            w = (slot_idx + 1.0) ** (-power_a)
            w = w / w.sum()
            chosen_slots = rng.choice(n_slots, size=num_kv_pairs, replace=False, p=w)
            q_positions = ow_end + chosen_slots * 2
        else:
            q_positions = ow_end + rng.choice(avail_q, size=num_kv_pairs, replace=False)

        perm = rng.permutation(num_kv_pairs)
        for ki, pos in zip(perm, q_positions):
            p = int(pos)
            inputs[b, p] = keys[ki]
            labels[b, p] = latest[ki]
            if is_ow[ki]:
                overwrite_mask[b, p] = True
                stale_targets[b, p] = vals_old[ki]
            else:
                retain_mask[b, p] = True

    dev = torch.device(device)
    return MQARBatch(
        inputs=torch.from_numpy(inputs).to(dev),
        labels=torch.from_numpy(labels).to(dev),
        overwrite_mask=torch.from_numpy(overwrite_mask).to(dev),
        retain_mask=torch.from_numpy(retain_mask).to(dev),
        stale_targets=torch.from_numpy(stale_targets).to(dev),
    )
