"""Run artefacts must not carry absolute paths.

This repository is public and its reports/ directory is committed as the
evidence behind the README's numbers. An absolute path in a metrics file leaks
the operator's username and directory layout (every early run here recorded a
full C:\\Users\\<name>\\... path), and it does not resolve in a clone. Paths are
recorded through paths.rel() instead.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from biofold.paths import REPORTS, ROOT, rel

# Windows drive-letter paths, UNC paths, and POSIX home/user paths.
ABSOLUTE = re.compile(r"(^[A-Za-z]:[\\/])|(^\\\\)|(^/(home|Users)/)")


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _metrics_files() -> list[Path]:
    return sorted(REPORTS.glob("*/metrics.json")) if REPORTS.exists() else []


def test_rel_strips_the_project_prefix():
    assert rel(ROOT / "reports" / "x" / "metrics.json") == "reports/x/metrics.json"
    assert rel(ROOT / "data") == "data"


def test_rel_does_not_leak_locations_outside_the_project():
    """A custom BIOFOLD_REPORTS elsewhere must not put its path in a report."""
    outside = Path(ROOT.anchor or "/") / "somewhere" / "else" / "model.joblib"
    assert rel(outside) == "model.joblib"
    assert "somewhere" not in rel(outside)


@pytest.mark.skipif(not _metrics_files(), reason="no runs recorded yet")
@pytest.mark.parametrize("path", _metrics_files(), ids=lambda p: p.parent.name)
def test_committed_metrics_have_no_absolute_paths(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    offenders = [s for s in _strings(payload) if ABSOLUTE.match(s)]
    assert not offenders, (
        f"{path.parent.name}/metrics.json records absolute paths, which leak the "
        f"machine's layout into a public repo: {offenders[:3]}"
    )
