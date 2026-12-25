# `a10_rs_vec` — Native Rust L3 `AsyncPackedVecEnv`

Standalone PyO3 (`abi3-py311`) + Rayon Rust extension that drives real Slay the Spire 2
(`sts2-e2e`) runs in parallel and emits zero-padding `CompactPackedHost` dictionaries directly,
eliminating Python `multiprocessing`, `Pipe` pickling, Python `Tok` wrappers, and dense
`e2e_net.to_batch` CPU padding.

## Local Build (Devbox / Linux)

`Cargo.toml` references `../../../spire-mentor/sts2-rs/crates/{sts2-core,sts2-wire,sts2-e2e}`
read-only via relative path (zero modifications to `spire-mentor`).

```bash
cd /path/to/ruleshift-lab/rust/a10_rs_vec
PYO3_PYTHON=/path/to/spire-mentor/sts2-pycli/.venv/bin/python \
  cargo build --release --offline
cp target/release/liba10_rs_vec.so ../../src/ruleshift/sts2/a10_rs_vec.abi3.so
```

## Google Colab Compatibility & Build Note

- **Verified binary portability (`GLIBC_2.34` max)**: Checked via `objdump -T` and `ldd`:
  `a10_rs_vec.abi3.so` links only `libgcc_s.so.1`, `libm.so.6`, and `libc.so.6` with
  maximum glibc symbol version **`GLIBC_2.34`**. That means the prebuilt
  `../../src/ruleshift/sts2/a10_rs_vec.abi3.so` loads **directly** on both Ubuntu 22.04 (`glibc 2.35`,
  standard Google Colab) and Ubuntu 24.04 (`glibc 2.39`) without recompiling!
- **Python & NumPy ABI**: Built with PyO3 `abi3-py311` and pure-Python `numpy.ndarray`
  construction over `PyByteArray`, so the `.abi3.so` has **zero NumPy C-ABI coupling**
  and works across Python 3.11 / 3.12 / 3.13 / 3.14 and NumPy 1.x / 2.x.
- **Rebuilding from source on Colab** (if needed on another arch/distro):

```bash
# Assuming spire-mentor and ruleshift-lab are sibling directories:
cd ruleshift-lab/rust/a10_rs_vec
PYO3_PYTHON=$(which python3) cargo build --release
cp target/release/liba10_rs_vec.so ../../src/ruleshift/sts2/a10_rs_vec.abi3.so
```
