"""Graceful collection guard for Domain 6 (real Slay the Spire 2 `sts2_rs` / `ppo.e2e`) tests.

External clones of `ruleshift-lab` without a local `spire-mentor` / `sts2_rs` installation
automatically skip `tests/sts2/` cleanly during `uv run pytest`, while local runs with
`spire-mentor` / `STS2_GAME_VERSION` execute the full Domain 6 integration suite.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

# Automatically wire up sibling `spire-mentor/sts2-pycli/python` if present on disk.
_SIBLING_PYCLI = pathlib.Path(__file__).resolve().parents[3] / "spire-mentor" / "sts2-pycli" / "python"
if _SIBLING_PYCLI.is_dir() and str(_SIBLING_PYCLI) not in sys.path:
    sys.path.insert(0, str(_SIBLING_PYCLI))

def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


_HAS_STS2_PPO = _has_module("ppo.e2e") and _has_module("sts2_rs")


def pytest_ignore_collect(collection_path: pathlib.Path, config) -> bool:  # type: ignore[no-untyped-def]
    if _HAS_STS2_PPO:
        return False
    # Ignore STS2-dependent test files when optional `ppo.e2e` is not installed, while still
    # allowing pure-PyTorch unit tests (if any) to run if they don't import `ppo.e2e`.
    sts2_dir = pathlib.Path(__file__).resolve().parent
    try:
        p = pathlib.Path(str(collection_path)).resolve()
        if p.is_relative_to(sts2_dir) and p.suffix == ".py" and p.name != "conftest.py":
            return True
    except Exception:
        pass
    return False
