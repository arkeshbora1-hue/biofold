"""Persist and load serving bundles.

A bundle is written twice: once inside its own run directory as the permanent
record, and once as data/processed/latest_<task>.joblib, which is the only thing
the API reads. The API refuses to serve if that file is missing -- it never
trains on demand, because a model trained at request time would have no recorded
metrics and nothing to cite.
"""
from __future__ import annotations

from pathlib import Path

from ..paths import PROCESSED


def save_bundle(bundle: dict, run_directory: Path, task: str) -> list[Path]:
    import joblib
    PROCESSED.mkdir(parents=True, exist_ok=True)
    a = run_directory / f"model_{task}.joblib"
    b = PROCESSED / f"latest_{task}.joblib"
    joblib.dump(bundle, a)
    joblib.dump(bundle, b)
    return [a, b]


def load_bundle(task: str) -> dict | None:
    import joblib
    p = PROCESSED / f"latest_{task}.joblib"
    if not p.exists():
        return None
    return joblib.load(p)
