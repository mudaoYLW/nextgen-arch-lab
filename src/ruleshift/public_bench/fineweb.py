"""Deterministic FineWeb-Edu (`sample-10BT`) Sharder & Streaming Memmap Loader.

Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into strictly disjoint, flat `uint16` raw binary
files (`val.bin` followed by `train.bin`) tokenized with GPT-2 BPE (`tiktoken`, parallel Rust threads).
Every competing architecture reads the EXACT same token stream in the EXACT same sequential order via
`SequentialMemmapLoader`, supporting exact step-indexed checkpoint resume with zero network stalls.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np
import torch

from ruleshift.public_bench.text_lm import GPT2_VOCAB_PADDED, get_gpt2_encoder


@dataclass(frozen=True)
class FineWebShards:
    train_path: Path
    val_path: Path
    train_tokens: int
    val_tokens: int
    dataset: str
    config: str

    def open_memmaps(self) -> tuple[np.memmap, np.memmap]:
        tr = np.memmap(self.train_path, dtype=np.uint16, mode="r", shape=(self.train_tokens,))
        va = np.memmap(self.val_path, dtype=np.uint16, mode="r", shape=(self.val_tokens,))
        return tr, va


def write_tokens_to_shard(
    texts_iter,
    *,
    train_path: Path,
    val_path: Path,
    target_train_tokens: int,
    target_val_tokens: int,
    batch_docs: int = 256,
    num_threads: int = 8,
    log_every_tokens: int = 100_000_000,
    encode_fn=None,
    eot_token: int | None = None,
) -> tuple[int, int]:
    """Tokenize an iterable of document strings into strictly disjoint `val.bin` then `train.bin` (`uint16`).

    Extracted as a pure helper so local unit tests can exercise deterministic sharding & resume without
    touching HuggingFace Hub or requiring optional tokenizer packages.
    """
    if encode_fn is not None:
        eot = 0 if eot_token is None else int(eot_token)

        def encode_batch(docs: list[str]) -> list[list[int]]:
            return [encode_fn(d) for d in docs]

    else:
        try:
            import tiktoken

            enc = tiktoken.get_encoding("gpt2")
            eot = int(enc.eot_token)

            def encode_batch(docs: list[str]) -> list[list[int]]:
                return enc.encode_ordinary_batch(docs, num_threads=num_threads)

        except ImportError:
            enc_fallback, _, eot = get_gpt2_encoder()

            def encode_batch(docs: list[str]) -> list[list[int]]:
                return [enc_fallback(d) for d in docs]

    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_val = val_path.with_suffix(".bin.tmp")
    tmp_train = train_path.with_suffix(".bin.tmp")

    val_written = 0
    train_written = 0
    next_log = log_every_tokens
    t0 = time.perf_counter()

    doc_buf: list[str] = []
    val_buf: list[int] = []
    train_buf: list[int] = []
    flush_thresh = 2_000_000

    with open(tmp_val, "wb") as f_val, open(tmp_train, "wb") as f_train:
        def _flush_val(force: bool = False) -> None:
            nonlocal val_written
            if val_buf and (force or len(val_buf) >= flush_thresh):
                need = max(0, target_val_tokens - val_written)
                if need > 0:
                    arr = np.asarray(val_buf[:need], dtype=np.uint16)
                    arr.tofile(f_val)
                    val_written += len(arr)
                val_buf.clear()

        def _flush_train(force: bool = False) -> None:
            nonlocal train_written, next_log
            if train_buf and (force or len(train_buf) >= flush_thresh):
                need = max(0, target_train_tokens - train_written)
                if need > 0:
                    arr = np.asarray(train_buf[:need], dtype=np.uint16)
                    arr.tofile(f_train)
                    train_written += len(arr)
                train_buf.clear()
                if log_every_tokens > 0 and train_written >= next_log:
                    dt = max(1e-3, time.perf_counter() - t0)
                    print(
                        f"  [FineWeb Shard] train={train_written/1e6:6.1f}M / {target_train_tokens/1e6:.1f}M tok "
                        f"({(val_written + train_written)/dt/1e6:.2f}M tok/s)",
                        flush=True,
                    )
                    next_log += log_every_tokens

        def _process_docs(docs: list[str]) -> bool:
            nonlocal val_written, train_written
            if not docs:
                return train_written >= target_train_tokens and val_written >= target_val_tokens
            encoded = encode_batch(docs)
            for toks in encoded:
                if not toks:
                    continue
                if val_written + len(val_buf) < target_val_tokens:
                    val_buf.extend(toks)
                    val_buf.append(eot)
                    if val_written + len(val_buf) >= target_val_tokens:
                        _flush_val(force=True)
                elif train_written + len(train_buf) < target_train_tokens:
                    train_buf.extend(toks)
                    train_buf.append(eot)
                    if len(train_buf) >= flush_thresh:
                        _flush_train(force=False)
                else:
                    return True
            _flush_val(force=False)
            _flush_train(force=False)
            return train_written >= target_train_tokens and val_written >= target_val_tokens

        for txt in texts_iter:
            if not txt or not txt.strip():
                continue
            doc_buf.append(txt)
            if len(doc_buf) >= batch_docs:
                done = _process_docs(doc_buf)
                doc_buf.clear()
                if done:
                    break

        if doc_buf and not (train_written >= target_train_tokens and val_written >= target_val_tokens):
            _process_docs(doc_buf)
            doc_buf.clear()

        _flush_val(force=True)
        _flush_train(force=True)

    tmp_val.replace(val_path)
    tmp_train.replace(train_path)
    return train_written, val_written


def prepare_fineweb_edu_shards(
    cache_dir: str | Path,
    *,
    target_train_tokens: int = 2_050_000_000,
    target_val_tokens: int = 4_000_000,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config: str = "sample-10BT",
    num_threads: int = 8,
) -> FineWebShards:
    """Download & GPT-2-BPE-tokenize FineWeb-Edu (`sample-10BT`) into flat uint16 binary shards.

    Reuses existing shards automatically if `meta.json` confirms sufficient `train_tokens` & `val_tokens`.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "fineweb_meta.json"
    train_path = cache / "fineweb_train_gpt2.bin"
    val_path = cache / "fineweb_val_gpt2.bin"

    if meta_path.exists() and train_path.exists() and val_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tr_n = int(meta.get("train_tokens", 0))
        va_n = int(meta.get("val_tokens", 0))
        if (
            tr_n >= target_train_tokens
            and va_n >= target_val_tokens
            and train_path.stat().st_size == tr_n * 2
            and val_path.stat().st_size == va_n * 2
        ):
            print(
                f"  [FineWeb Cache Hit] train={tr_n/1e6:.1f}M tok, val={va_n/1e6:.2f}M tok in {cache}",
                flush=True,
            )
            return FineWebShards(
                train_path=train_path,
                val_path=val_path,
                train_tokens=tr_n,
                val_tokens=va_n,
                dataset=str(meta.get("dataset", dataset_name)),
                config=str(meta.get("config", dataset_config)),
            )

    from datasets import load_dataset

    print(
        f"  [FineWeb Build] Streaming {dataset_name} ({dataset_config}) -> "
        f"val={target_val_tokens/1e6:.2f}M + train={target_train_tokens/1e6:.1f}M GPT-2 tokens...",
        flush=True,
    )
    t0 = time.perf_counter()
    ds = load_dataset(dataset_name, name=dataset_config, split="train", streaming=True)
    texts = (row["text"] for row in ds)
    tr_n, va_n = write_tokens_to_shard(
        texts,
        train_path=train_path,
        val_path=val_path,
        target_train_tokens=target_train_tokens,
        target_val_tokens=target_val_tokens,
        num_threads=num_threads,
    )
    if tr_n < target_train_tokens or va_n < target_val_tokens:
        raise RuntimeError(
            f"Stream exhausted early: got train={tr_n} (need {target_train_tokens}), val={va_n} (need {target_val_tokens})"
        )
    meta = {
        "dataset": dataset_name,
        "config": dataset_config,
        "vocab_padded": GPT2_VOCAB_PADDED,
        "dtype": "uint16",
        "train_tokens": tr_n,
        "val_tokens": va_n,
        "build_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [FineWeb Ready] val={va_n/1e6:.2f}M + train={tr_n/1e6:.1f}M tok built in {meta['build_sec']:.1f}s",
        flush=True,
    )
    return FineWebShards(
        train_path=train_path,
        val_path=val_path,
        train_tokens=tr_n,
        val_tokens=va_n,
        dataset=dataset_name,
        config=dataset_config,
    )


class SequentialMemmapLoader:
    """Exact step-indexed sequential loader over a 1D `uint16` token memmap.

    Guarantees that:
      1. Every competing architecture receives the EXACT same tokens at every `(step, micro_idx)`.
      2. Resuming from checkpoint `step` jumps in O(1) directly to the exact next token offset.
      3. Within 1 epoch (`total_tokens <= len(tokens)`), zero tokens are ever repeated.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        *,
        micro_batch: int,
        grad_accum: int,
        seq_len: int,
    ) -> None:
        self.tokens = tokens
        self.n_tokens = int(len(tokens))
        self.micro_batch = int(micro_batch)
        self.grad_accum = int(grad_accum)
        self.seq_len = int(seq_len)
        self.tokens_per_micro = self.micro_batch * self.seq_len
        self.tokens_per_step = self.tokens_per_micro * self.grad_accum
        if self.n_tokens < self.tokens_per_micro + 2:
            raise ValueError(
                f"Token memmap too small ({self.n_tokens}) for micro_batch={micro_batch}, seq_len={seq_len}"
            )

    def get_micro_batch(
        self,
        step: int,
        micro_idx: int,
        *,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous `(inputs, targets)` of shape `[micro_batch, seq_len]` for `(step, micro_idx)`."""
        global_offset = step * self.tokens_per_step + micro_idx * self.tokens_per_micro
        # Safe wrap if a small synthetic test runs multiple epochs
        max_start = self.n_tokens - (self.tokens_per_micro + 1)
        start = global_offset % max_start if global_offset > max_start else global_offset
        flat = np.asarray(self.tokens[start : start + self.tokens_per_micro + 1], dtype=np.int64)
        inp = flat[:-1].reshape(self.micro_batch, self.seq_len)
        tgt = flat[1:].reshape(self.micro_batch, self.seq_len)
        dev = torch.device(device)
        return (
            torch.from_numpy(inp.copy()).to(dev, non_blocking=(dev.type == "cuda")),
            torch.from_numpy(tgt.copy()).to(dev, non_blocking=(dev.type == "cuda")),
        )
