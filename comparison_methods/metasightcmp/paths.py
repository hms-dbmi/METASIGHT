from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("METASIGHTCMP_DATA", PKG_ROOT / "data")).resolve()


def runs_root() -> Path:
    return Path(os.environ.get("METASIGHTCMP_RUNS", PKG_ROOT / "runs")).resolve()


def _inside(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def check_out_dir(p) -> Path:
    p = Path(p).resolve()
    if _inside(p, data_dir()):
        raise ValueError(f"refusing to write inside the input data folder: {p}")
    return p


def out_dir(*parts: str) -> Path:
    d = check_out_dir(runs_root().joinpath(*parts))
    d.mkdir(parents=True, exist_ok=True)
    return d
