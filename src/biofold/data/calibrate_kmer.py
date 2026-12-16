"""Measure what k-mer Jaccard threshold corresponds to a given sequence identity.

    python -m biofold.data.calibrate_kmer --identity 0.30

The k-mer fallback clustering needs a threshold, and picking one by intuition is
how you end up claiming a 30% identity cut while actually enforcing something
near 70%. This measures the mapping instead.

Method: take real sequences from the dataset, mutate each to a series of known
identity levels by substituting a controlled fraction of positions, then measure
the 3-mer Jaccard of each variant against its parent. That gives identity ->
Jaccard directly, with the dataset's own length and composition distribution.

Caveat, stated plainly: substitution-only mutation is an optimistic model of
divergence. Real homologues at 30% identity also carry insertions and deletions,
which shred k-mers faster than substitutions do. So the Jaccard value this
reports for a given identity is an UPPER bound, and a threshold set from it will
merge somewhat less than true homology would. Clustering more aggressively than
this suggests is the safe direction for leakage.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .. import AA20
from ..paths import REPORTS


def kmer_jaccard(a: str, b: str, k: int = 3) -> float:
    ka = {a[i:i + k] for i in range(max(len(a) - k + 1, 1))}
    kb = {b[i:i + k] for i in range(max(len(b) - k + 1, 1))}
    union = len(ka | kb)
    return len(ka & kb) / union if union else 0.0


def mutate_to_identity(seq: str, identity: float, rng: np.random.Generator) -> str:
    """Substitute a random (1 - identity) fraction of positions."""
    n_sub = int(round(len(seq) * (1.0 - identity)))
    if n_sub <= 0:
        return seq
    pos = rng.choice(len(seq), size=min(n_sub, len(seq)), replace=False)
    s = list(seq)
    for p in pos:
        choices = [c for c in AA20 if c != s[p]]
        s[p] = choices[int(rng.integers(len(choices)))]
    return "".join(s)


def calibrate(seqs: list[str], *, k: int = 3, n_samples: int = 400,
              levels=(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
              seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(seqs), size=min(n_samples, len(seqs)), replace=False)
    sample = [seqs[i] for i in pick]

    table = []
    for lvl in levels:
        js = [kmer_jaccard(s, mutate_to_identity(s, lvl, rng), k) for s in sample]
        table.append({
            "identity": lvl,
            "jaccard_mean": round(float(np.mean(js)), 4),
            "jaccard_p05": round(float(np.percentile(js, 5)), 4),
            "jaccard_median": round(float(np.median(js)), 4),
            "jaccard_p95": round(float(np.percentile(js, 95)), 4),
        })

    # Also measure unrelated pairs: the threshold must sit well above this floor
    # or clustering will merge everything.
    idx = rng.choice(len(seqs), size=(min(300, len(seqs) // 2), 2), replace=True)
    bg = [kmer_jaccard(seqs[i], seqs[j], k) for i, j in idx if i != j]

    return {
        "k": k,
        "n_sequences_sampled": len(sample),
        "length_median": int(np.median([len(s) for s in sample])),
        "identity_to_jaccard": table,
        "unrelated_pair_background": {
            "mean": round(float(np.mean(bg)), 4),
            "p95": round(float(np.percentile(bg, 95)), 4),
            "max": round(float(np.max(bg)), 4),
            "n_pairs": len(bg),
        },
        "method": "substitution-only mutation; Jaccard here is an UPPER bound "
                  "for real homologues, which also carry indels",
    }


def recommend(cal: dict, target_identity: float) -> dict:
    """Pick the threshold that merges sequences at or above the target identity.

    Uses the 5th percentile, not the mean: the threshold must catch the harder
    tail of pairs at the target identity, or those pairs split across train and
    test and leak.
    """
    rows = sorted(cal["identity_to_jaccard"], key=lambda r: r["identity"])
    below = [r for r in rows if r["identity"] <= target_identity + 1e-9]
    row = below[-1] if below else rows[0]
    thr = row["jaccard_p05"]
    floor = cal["unrelated_pair_background"]["p95"]
    usable = thr > floor
    return {
        "target_identity": target_identity,
        "recommended_kmer_threshold": round(float(thr), 4),
        "basis": f"5th percentile Jaccard at identity {row['identity']}",
        "unrelated_background_p95": floor,
        "separable": usable,
        "warning": None if usable else (
            f"At {target_identity:.0%} identity the Jaccard signal ({thr}) does not "
            f"clear the unrelated-pair background ({floor}). A k-mer threshold "
            f"cannot express this cut: use MMseqs2 for an identity-based split."
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--identity", type=float, default=0.30)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--dataset", choices=["meltome", "amp"], default="meltome")
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args(argv)

    if args.dataset == "meltome":
        from . import meltome
        df, _ = meltome.load()
        seqs = df["sequence"].tolist()
    else:
        from . import amp
        pos, _ = amp.load_positives()
        seqs = pos["sequence"].tolist()

    cal = calibrate(seqs, k=args.k, n_samples=args.n)
    rec = recommend(cal, args.identity)
    out = {"dataset": args.dataset, "calibration": cal, "recommendation": rec}

    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"kmer_calibration_{args.dataset}_k{args.k}.json"
    path.write_text(json.dumps(out, indent=2))

    print(f"dataset={args.dataset}  k={args.k}  median length={cal['length_median']}")
    print(f"{'identity':>9} {'J p05':>8} {'J median':>9} {'J p95':>8}")
    for r in cal["identity_to_jaccard"]:
        print(f"{r['identity']:>9.2f} {r['jaccard_p05']:>8.4f} "
              f"{r['jaccard_median']:>9.4f} {r['jaccard_p95']:>8.4f}")
    bg = cal["unrelated_pair_background"]
    print(f"unrelated pairs: mean={bg['mean']} p95={bg['p95']} max={bg['max']}")
    print(json.dumps(rec, indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
