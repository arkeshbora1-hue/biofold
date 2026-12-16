"""Build web/fixtures/model_cards.json from real run artefacts.

The front end shows a table of held-out scores. Hand-typing those into the page
is how a README ends up quoting a number no run ever produced, so they are
generated from reports/<run_id>/metrics.json instead and regenerated whenever a
run is rerun.

    python scripts/make_model_cards.py                 # latest run per task
    python scripts/make_model_cards.py --thermo <id> --amp <id>

Picks the most recent run of each task unless told otherwise. Fails loudly if a
run is missing rather than emitting a partial card.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "web" / "fixtures" / "model_cards.json"


def run_timestamp(d: Path) -> str:
    """The UTC stamp at the end of a run directory name.

    Names are <task>_<features>_<stamp>, so the feature tag sits between the
    prefix and the stamp and sorting the whole name is NOT chronological:
    'thermo_desc_20261217...' sorts before 'thermo_esm650_20261216...' because
    'd' < 'e', which would quietly publish a run a day older than the newest.
    Sort on the stamp alone.
    """
    return d.name.rsplit("_", 1)[-1]


def latest(prefix: str) -> Path:
    runs = [d for d in REPORTS.glob(f"{prefix}*") if (d / "metrics.json").exists()]
    if not runs:
        sys.exit(f"no completed run found for prefix {prefix!r} in {REPORTS}")
    return max(runs, key=run_timestamp)


def load(run: Path) -> dict:
    return json.loads((run / "metrics.json").read_text(encoding="utf-8"))


def thermo_card(run: Path) -> dict:
    m = load(run)
    by = m["results"]["by_split"]
    rows = []
    for name, v in by["cluster"].items():
        if name.startswith("_") or not isinstance(v, dict) or "test" not in v:
            continue
        rnd = by["random"].get(name)
        if not isinstance(rnd, dict) or "test" not in rnd:
            continue
        rows.append({
            "features": "ESM-2 650M" if name.endswith("_esm") else
                        ("—" if name.startswith("baseline") else "descriptors"),
            "model": {"gbm_descriptors": "HistGradientBoosting",
                      "ridge_esm": "Ridge",
                      "mlp_esm": "MLP",
                      "baseline_predict_train_mean": "predict train mean"}.get(name, name),
            "cluster": round(v["test"]["spearman_rho"], 4),
            "random": round(rnd["test"]["spearman_rho"], 4),
            "best": False,
        })
    rows.sort(key=lambda r: -r["cluster"])
    sel = by["cluster"].get("_selection", {})
    for r in rows:
        r["best"] = (r["model"] in ("Ridge", "MLP", "HistGradientBoosting")
                     and round(r["cluster"], 4) == round(sel.get("test_rho_of_selected", -9), 4))
    split = m["provenance"]["split"]
    return {
        "task": "Thermostability — Spearman ρ on held-out melting temperature",
        "run_id": m["run_id"],
        "metric_label": "cluster split (ρ)",
        "rows": rows,
        "note": (
            f"{split['n_sequences']:,} proteins, {split['n_clusters']:,} MMseqs2 clusters at "
            f"30% identity, largest {split['largest_cluster']}. Model chosen on validation, "
            f"never on test. Baseline predicts the training mean, which is ρ = 0 by construction."
        ),
    }


def amp_card(run: Path) -> dict:
    m = load(run)
    by = m["results"]["classifier_by_split"]
    rows = []
    # Metrics live under ["test"], not at the top of the model entry.
    for name, v in by["cluster"].items():
        if name.startswith("_") or not isinstance(v, dict):
            continue
        rnd = by["random"].get(name)
        if not isinstance(v.get("test"), dict) or not isinstance(rnd, dict) \
                or not isinstance(rnd.get("test"), dict):
            continue
        rows.append({
            "features": "ESM-2 650M" if name.endswith("_esm") else "descriptors",
            "model": {"gbm": "HistGradientBoosting", "mlp": "MLP", "logreg": "Logistic"}
                     .get(name.split("_")[0], name),
            "cluster": round(v["test"]["pr_auc"], 4),
            "random": round(rnd["test"]["pr_auc"], 4),
            "best": False,
        })
    rows.sort(key=lambda r: -r["cluster"])
    if rows:
        rows[0]["best"] = True
    split = m["provenance"]["split"]
    return {
        "task": "Antimicrobial peptide — PR-AUC on held-out peptides",
        "run_id": m["run_id"],
        "metric_label": "cluster split (PR-AUC)",
        "rows": rows,
        "note": (
            f"{split['n_sequences']:,} peptides, 50/50 positives to negatives, "
            f"{split['n_clusters']:,} clusters. Negatives are proteins merely lacking an "
            f"antimicrobial annotation, so precision against real non-AMPs is unknown."
        ),
    }


CANDIDATES_CSV = ROOT / "reports" / "amp_candidates.csv"
CANDIDATES_OUT = ROOT / "web" / "fixtures" / "candidates.json"

NUMERIC = {"rank", "length", "classifier_score", "kmer_novelty", "search_fitness",
           "net_charge", "gravy", "hydrophobic_moment", "isoelectric_point",
           "frac_hydrophobic", "n_cys", "max_homopolymer_run",
           "hemolysis_proxy_UNVALIDATED", "max_identity_to_training"}


def write_candidates(amp_run: Path) -> int:
    """Publish the designed peptides to the front end, caveats included.

    The CSV's leading '#' block is the warning that these are unvalidated
    hypotheses. It is carried into the JSON so the page cannot show the
    sequences without it.
    """
    import csv

    if not CANDIDATES_CSV.exists():
        print(f"  (no {CANDIDATES_CSV.name}; skipping candidates)")
        return 0

    lines = CANDIDATES_CSV.read_text(encoding="utf-8").splitlines()
    caveat = [ln.lstrip("# ").rstrip() for ln in lines if ln.startswith("#")]
    caveat = [c for c in caveat if c]
    rows = list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))

    out = []
    for r in rows:
        rec = {}
        for k, v in r.items():
            if k in NUMERIC:
                try:
                    rec[k] = float(v)
                except (TypeError, ValueError):
                    rec[k] = None
            else:
                rec[k] = v
        out.append(rec)

    CANDIDATES_OUT.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATES_OUT.write_text(json.dumps({
        "run_id": amp_run.name,
        "caveat": caveat,
        "count": len(out),
        "candidates": out,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {CANDIDATES_OUT.relative_to(ROOT).as_posix()} ({len(out)} candidates)")
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thermo", default=None)
    ap.add_argument("--amp", default=None)
    a = ap.parse_args()

    t_run = REPORTS / a.thermo if a.thermo else latest("thermo_")
    a_run = REPORTS / a.amp if a.amp else latest("amp_")

    payload = {
        "generated_from": [t_run.name, a_run.name],
        "intro": (
            "Held-out scores from runs on one machine. The cluster split holds out whole "
            "sequence-identity clusters, so no test sequence has a near-duplicate in "
            "training; the random split is shown only to expose the gap."
        ),
        "tasks": [thermo_card(t_run), amp_card(a_run)],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} from {t_run.name} + {a_run.name}")
    for task in payload["tasks"]:
        # The task titles carry Greek rho and em dashes; a Windows console is
        # cp1252 and raises UnicodeEncodeError on them. The JSON is UTF-8 and
        # keeps the real characters -- only this progress line is folded to ASCII.
        label = task["task"].encode("ascii", "replace").decode("ascii")
        print(f"  {label[:52]:52s} {len(task['rows'])} rows")
    write_candidates(a_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
