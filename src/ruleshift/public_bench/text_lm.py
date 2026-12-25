"""Real Natural Language Modeling (WikiText-103, GPT-2 BPE) & Passkey Needle-in-a-Haystack Retrieval.

Uses standard third-party English text (`wikitext-103-raw-v1`, tokenized with GPT-2 BPE via `tiktoken`,
vocab padded to 50,304 for Tensor Core alignment) with cached `uint16` `.npy` memmaps for fast GPU training.
Provides:
  1. `prepare_wikitext103_tokens(cache_dir)` -> `(train_tokens, val_tokens)` `np.ndarray[uint16]`.
  2. `sample_lm_batch(tokens, batch_size, seq_len, rng)` -> contiguous causal LM windows.
  3. `generate_passkey_batch(haystack_tokens, tokenizer_encode, ...)` -> real WikiText-103 haystack
     surrounding a 5-digit passkey fact at random depth in `[0.1, 0.9]` for `T in {512, 1024, 2048, 4096, 8192}`.
  4. `profile_streaming_memory_and_speed(...)` -> peak CUDA MiB & tok/s across sequence lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable
import numpy as np
import torch


GPT2_VOCAB_PADDED: int = 50_304  # 50,257 padded to multiple of 64


def get_gpt2_encoder() -> tuple[Callable[[str], list[int]], Callable[[list[int]], str], int]:
    """Return `(encode, decode, eot_id)` using `tiktoken` (preferred) or HuggingFace `transformers`."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        return (
            lambda s: enc.encode(s, disallowed_special=()),
            lambda ids: enc.decode(ids),
            int(enc.eot_token),
        )
    except ImportError:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("gpt2")
        return (
            lambda s: tok.encode(s, add_special_tokens=False),
            lambda ids: tok.decode(ids),
            int(tok.eos_token_id),
        )


def prepare_wikitext103_tokens(cache_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Download and GPT-2-BPE-tokenize WikiText-103 train & validation splits into cached `.npy` uint16 files."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tr_path = cache / "wikitext103_train_gpt2.npy"
    va_path = cache / "wikitext103_val_gpt2.npy"
    if tr_path.exists() and va_path.exists():
        return np.load(tr_path, mmap_mode="r"), np.load(va_path, mmap_mode="r")

    from datasets import load_dataset

    encode, _, eot = get_gpt2_encoder()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def _tokenize_split(split_name: str, out_file: Path) -> np.ndarray:
        ids: list[int] = []
        for row in ds[split_name]:
            txt = row["text"]
            if txt and txt.strip():
                ids.extend(encode(txt))
                ids.append(eot)
        arr = np.asarray(ids, dtype=np.uint16)
        np.save(out_file, arr)
        return np.load(out_file, mmap_mode="r")

    tr = _tokenize_split("train", tr_path)
    va = _tokenize_split("validation", va_path)
    return tr, va


def sample_lm_batch(
    token_stream: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(inputs, targets)` of shape `[B, seq_len]` uniformly from a 1D uint16 token stream."""
    max_start = len(token_stream) - (seq_len + 1)
    if max_start <= 0:
        raise ValueError(f"Token stream len {len(token_stream)} too short for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size)
    chunks = np.stack([token_stream[s : s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
    t = torch.from_numpy(chunks).to(device)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


@dataclass(frozen=True)
class PasskeyBatch:
    inputs: torch.Tensor        # [B, T] long
    targets: torch.Tensor       # [B, T] long
    answer_mask: torch.Tensor   # [B, T] bool (True on exact passkey digit tokens)
    depths: list[float]         # relative insertion depth in (0, 1)


PASSKEY_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    # Train templates (0..3)
    ("\nThe secret passkey is", ".\n", "\nWhat is the secret passkey? The secret passkey is"),
    ("\nRemember the vault code:", ".\n", "\nRecall the vault code:"),
    ("\nConfidential access PIN =", ".\n", "\nEnter the confidential access PIN ="),
    ("\nArchive verification key is", ".\n", "\nProvide the archive verification key:"),
    # Held-out / paraphrase test templates (4..5)
    ("\nEmergency override digits:", ".\n", "\nRepeat the emergency override digits:"),
    ("\nSecurity token sequence is", ".\n", "\nState the security token sequence:"),
)


def generate_passkey_batch(
    haystack_tokens: np.ndarray,
    encode_fn: Callable[[str], list[int]],
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    min_depth: float = 0.05,
    max_depth: float = 0.85,
    n_digits: int = 5,
    multi_template: bool = False,
    template_split: str = "all",
    device: str | torch.device = "cpu",
) -> PasskeyBatch:
    """Embed a random `n_digits` passkey inside real English WikiText-103 haystack tokens.

    When `multi_template=True`, samples from diverse natural-language phrasings (`template_split` in
    `{"train" (0..3), "heldout" (4..5), "all" (0..5)}`) so write gates cannot rely on a single literal trigger.
    Using space-separated single digits ensures every digit is a single unambiguous token under GPT-2 BPE.
    """
    if not multi_template:
        tpl_pool = [PASSKEY_TEMPLATES[0]]
    elif template_split == "train":
        tpl_pool = list(PASSKEY_TEMPLATES[:4])
    elif template_split == "heldout":
        tpl_pool = list(PASSKEY_TEMPLATES[4:])
    else:
        tpl_pool = list(PASSKEY_TEMPLATES)

    encoded_pool = [(encode_fn(p), encode_fn(m), encode_fn(q)) for p, m, q in tpl_pool]
    space_digit_ids = [encode_fn(f" {d}")[-1] for d in range(10)]

    seqs = np.zeros((batch_size, seq_len + 1), dtype=np.int64)
    ans_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    depths: list[float] = []

    for b in range(batch_size):
        prefix_toks, mid_toks, query_toks = encoded_pool[int(rng.integers(0, len(encoded_pool)))]
        needle_len = len(prefix_toks) + n_digits + len(mid_toks)
        tail_len = len(query_toks) + n_digits
        avail_hay = (seq_len + 1) - needle_len - tail_len
        if avail_hay < 16:
            raise ValueError(f"seq_len={seq_len} too small for passkey prompt (need >= {needle_len + tail_len + 16})")
        max_hay_start = len(haystack_tokens) - avail_hay - 1
        if max_hay_start <= 0:
            raise ValueError("Haystack token stream too short for requested seq_len")

        digits = rng.integers(0, 10, size=n_digits).tolist()
        code_toks = [space_digit_ids[d] for d in digits]
        needle = prefix_toks + code_toks + mid_toks

        depth = float(rng.uniform(min_depth, max_depth))
        depths.append(depth)
        n_pre = int(round(depth * avail_hay))
        n_post = avail_hay - n_pre

        h_start = int(rng.integers(0, max_hay_start))
        hay = haystack_tokens[h_start : h_start + avail_hay].astype(np.int64)

        full = np.concatenate(
            [
                hay[:n_pre],
                np.asarray(needle, dtype=np.int64),
                hay[n_pre : n_pre + n_post],
                np.asarray(query_toks, dtype=np.int64),
                np.asarray(code_toks, dtype=np.int64),
            ],
            axis=0,
        )
        assert len(full) == seq_len + 1
        seqs[b] = full
        ans_mask[b, seq_len - n_digits : seq_len] = True

    dev = torch.device(device)
    t = torch.from_numpy(seqs).to(dev)
    return PasskeyBatch(
        inputs=t[:, :-1].contiguous(),
        targets=t[:, 1:].contiguous(),
        answer_mask=torch.from_numpy(ans_mask).to(dev),
        depths=depths,
    )


@torch.no_grad()
def profile_streaming_memory_and_speed(
    model: torch.nn.Module,
    *,
    lengths: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    batch_size: int = 2,
    vocab_size: int = GPT2_VOCAB_PADDED,
    chunk_size: int | None = None,
    return_last_only: bool = True,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, dict[str, float]]:
    """Measure peak inference VRAM (MiB) and streaming throughput (tok/s) across context lengths.

    With `return_last_only=True` (default), only the final token's vocabulary logits are projected,
    isolating true persistent KV-cache (`O(T)`) vs recurrent/episodic state (`O(1)`) memory growth.
    """
    model.eval()
    if use_bf16 and device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        amp_dtype = torch.float32
    amp_on = amp_dtype != torch.float32
    out: dict[str, dict[str, float]] = {}
    for L in lengths:
        x = torch.randint(1, min(vocab_size, 4096), (batch_size, L), device=device)
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_on):
                    _ = model.forward_streaming(
                        x[:, : min(L, 128)], chunk_size=chunk_size, return_last_only=return_last_only
                    )
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                _ = model.forward_streaming(x, chunk_size=chunk_size, return_last_only=return_last_only)
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak_mib = (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 * 1024.0)
            else:
                peak_mib = 0.0
            dt = max(1e-6, time.perf_counter() - t0)
            out[str(L)] = {
                "peak_delta_mib": round(float(peak_mib), 2),
                "tok_per_s": round(float(batch_size * L) / dt, 1),
                "latency_ms": round(dt * 1000.0, 2),
            }
        except RuntimeError as exc:
            out[str(L)] = {"error": str(exc)[:120]}
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out
