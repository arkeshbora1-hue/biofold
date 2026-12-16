"""Canonical filesystem layout. Every module resolves paths through here."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BIOFOLD_DATA", ROOT / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CACHE = DATA / "cache"
REPORTS = Path(os.environ.get("BIOFOLD_REPORTS", ROOT / "reports"))
CONFIGS = ROOT / "configs"
WEB = ROOT / "web"


def ensure_dirs() -> None:
    for p in (RAW, PROCESSED, CACHE, REPORTS):
        p.mkdir(parents=True, exist_ok=True)


def run_dir(run_id: str) -> Path:
    d = REPORTS / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def rel(p: Path | str) -> str:
    """A path as recorded in metrics.json: relative to the project, POSIX style.

    Absolute paths must never reach a metrics file. They pin a run to one
    machine, and on a shared or published repository they leak the operator's
    username and directory layout -- every metrics.json in this project's early
    runs embedded a full C:\\Users\\<name>\\... path for exactly that reason.
    Relative paths are also what a reader needs: the README cites run artefacts
    by repo-relative path, and those citations should resolve in a clone.

    Falls back to the bare filename for anything outside the project, so a
    custom BIOFOLD_REPORTS elsewhere on disk still does not leak its location.
    """
    p = Path(p)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name
