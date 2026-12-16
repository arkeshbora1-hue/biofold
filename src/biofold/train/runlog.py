"""Run identity, config snapshotting, and environment capture."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from ..paths import CONFIGS, run_dir


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        p = CONFIGS / Path(path).name
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with open(p) as fh:
        return yaml.safe_load(fh) or {}


def make_run_id(cfg: dict, prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = cfg.get("tag") or cfg.get("name") or "run"
    return f"{prefix}_{tag}_{stamp}"


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed the RNGs, and optionally force single-threaded math.

    Seeding alone is NOT enough for reproducibility here. sklearn's
    HistGradientBoosting* accumulate histograms across OpenMP threads, and
    floating-point addition is not associative, so the same seed gives slightly
    different trees depending on thread scheduling. Measured on this project:
    four runs of the AMP classifier at seed 0 gave cluster-split PR-AUC of
    0.9268, 0.9282, 0.9405 and 0.9429 -- a spread of 0.016, which is larger than
    some of the differences between models being compared.

    deterministic=True pins the thread count to 1, which makes runs bit-exact at
    a real cost in wall time. Leave it off for exploration; turn it on for any
    number that goes in a report or a comparison.
    """
    random.seed(seed)
    np.random.seed(seed)
    if deterministic:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except ImportError:
            pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def environment() -> dict:
    env: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset (multithreaded)"),
        "deterministic_math": os.environ.get("OMP_NUM_THREADS") == "1",
    }
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "transformers", "Bio"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            env[mod] = None
    try:
        import torch
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda_version"] = torch.version.cuda
    except ImportError:
        env["cuda_available"] = False
    try:
        env["git_commit"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            timeout=5).stdout.strip() or None
    except Exception:
        env["git_commit"] = None
    return env


class Run:
    """Collects everything a run produces and writes it atomically at the end."""

    def __init__(self, cfg: dict, prefix: str):
        self.cfg = cfg
        self.run_id = make_run_id(cfg, prefix)
        self.dir = run_dir(self.run_id)
        self.t0 = time.time()
        self.payload: dict = {
            "run_id": self.run_id,
            "config": cfg,
            "environment": environment(),
            "scale_label": None,
            "provenance": {},
            "results": {},
            "notes": [],
        }
        with open(self.dir / "config_snapshot.yaml", "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        print(f"[run] {self.run_id}  ->  {self.dir}")

    def note(self, msg: str) -> None:
        self.payload["notes"].append(msg)
        print(f"[note] {msg}")

    def set_scale_label(self, label: str | None) -> None:
        """e.g. 'cpu-subsample'. Every metric in this run then carries the label."""
        self.payload["scale_label"] = label
        if label:
            self.note(f"metrics in this run are labelled [{label}]")

    def record(self, key: str, value) -> None:
        self.payload["results"][key] = value

    def provenance(self, key: str, value) -> None:
        self.payload["provenance"][key] = value

    def finish(self) -> Path:
        self.payload["wall_seconds"] = round(time.time() - self.t0, 1)
        out = self.dir / "metrics.json"
        with open(out, "w") as fh:
            json.dump(self.payload, fh, indent=2, default=str)
        print(f"[run] wrote {out}  ({self.payload['wall_seconds']}s)")
        return out
