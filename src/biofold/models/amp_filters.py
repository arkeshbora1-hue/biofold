"""Candidate filters for generated peptides.

WHAT THESE FILTERS ARE AND ARE NOT
  Every filter here is either (a) an exact computation, or (b) an explicitly
  labelled heuristic proxy. None of them is a trained predictor validated against
  experimental data, because this project downloads no hemolysis, cytotoxicity or
  aggregation measurements. A peptide that passes every filter is a computational
  hypothesis and nothing more.

OMITTED ON PURPOSE: the Boman index
  The spec asked for a Boman-index filter. The Boman index is defined as the
  negated mean of the Radzicka & Wolfenden (1988) side-chain transfer free
  energies, a 20-value table. Those values are not reproduced here because
  transcribing them from memory would risk silently wrong numbers in a filter
  that decides which candidates get reported. GRAVY (Kyte-Doolittle), which this
  module does compute from a cited inline table, covers much of the same
  hydrophilicity axis. To add a real Boman filter, put the Radzicka-Wolfenden
  values in a data file with its citation and add a filter that reads them.
  This omission is reported in the run metadata as `boman_index: not_implemented`.
"""
from __future__ import annotations

import numpy as np

from ..features.descriptors import (gravy, hydrophobic_moment, net_charge,
                                    scalar_features)

# Default admissible ranges. Drawn from the distribution of natural AMPs in the
# training positives (see reports/<run>/filter_ranges.json, which records the
# observed percentiles these were set from), not from an external authority.
DEFAULTS = dict(
    length=(12, 45),
    net_charge=(2.0, 11.0),
    gravy=(-1.2, 1.2),
    frac_hydrophobic=(0.25, 0.65),
    n_cys_max=2,
    max_identity_to_training=0.40,
    hemolysis_proxy_max=0.60,
    max_homopolymer_run=3,
)


def hemolysis_proxy(seq: str) -> float:
    """UNVALIDATED heuristic in [0, 1]. Higher = more hemolysis-like.

    Built from the direction of effect reported across the AMP literature --
    hemolytic activity tends to rise with overall hydrophobicity, with helical
    amphipathicity, and with aromatic/bulky content. The weights below are
    chosen by hand to span [0, 1] on this project's data; they are NOT fitted to
    any hemolysis measurement and must not be read as a probability. Its only
    legitimate use is deprioritising the most obviously membrane-aggressive
    candidates relative to each other.
    """
    if not seq:
        return 1.0
    g = gravy(seq)
    mu = hydrophobic_moment(seq)
    arom = sum(seq.count(a) for a in "FWY") / len(seq)
    # Squash each term into [0, 1] over the range seen in natural AMPs.
    t_g = np.clip((g + 1.0) / 2.5, 0, 1)
    t_mu = np.clip(mu / 2.5, 0, 1)
    t_ar = np.clip(arom / 0.30, 0, 1)
    return float(np.clip(0.45 * t_g + 0.35 * t_mu + 0.20 * t_ar, 0, 1))


def max_homopolymer_run(seq: str) -> int:
    best = run = 1
    for i in range(1, len(seq)):
        run = run + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, run)
    return best if seq else 0


class IdentityChecker:
    """Max pairwise identity against a reference set.

    Identity is (match count) / (length of the shorter sequence) from a global
    Needleman-Wunsch alignment. That denominator is the strict choice: it cannot
    be gamed by padding a candidate with extra residues. A k-mer prefilter skips
    references too dissimilar to beat the best hit so far, which is what makes
    this tractable over thousands of training peptides.

    The aligner is biofold.models.align (NumPy), not Biopython -- see that
    module for why.
    """

    def __init__(self, references: list[str], *, k: int = 3, prefilter: bool = True):
        from .align import best_identity
        self._best = best_identity
        self.refs = references
        self.k = k
        self.prefilter = prefilter
        self._ref_kmers = [self._kmers(r) for r in references]

    def _kmers(self, s: str) -> set[str]:
        return {s[i:i + self.k] for i in range(max(len(s) - self.k + 1, 1))}

    def max_identity(self, seq: str) -> tuple[float, str | None]:
        return self._best(seq, self.refs,
                          self._ref_kmers if self.prefilter else None, k=self.k)


def evaluate(seq: str, *, ranges: dict | None = None,
             identity_checker: IdentityChecker | None = None) -> dict:
    r = {**DEFAULTS, **(ranges or {})}
    sf = scalar_features(seq)
    hemo = hemolysis_proxy(seq)
    run = max_homopolymer_run(seq)

    ident, nearest = (0.0, None)
    if identity_checker is not None:
        ident, nearest = identity_checker.max_identity(seq)

    checks = {
        "length": r["length"][0] <= len(seq) <= r["length"][1],
        "net_charge": r["net_charge"][0] <= sf["net_charge"] <= r["net_charge"][1],
        "gravy": r["gravy"][0] <= sf["gravy"] <= r["gravy"][1],
        "frac_hydrophobic": (r["frac_hydrophobic"][0] <= sf["frac_hydrophobic"]
                             <= r["frac_hydrophobic"][1]),
        "cysteine_count": sf["n_cys"] <= r["n_cys_max"],
        "homopolymer_run": run <= r["max_homopolymer_run"],
        "hemolysis_proxy": hemo <= r["hemolysis_proxy_max"],
        "novelty_vs_training": (identity_checker is None
                                or ident <= r["max_identity_to_training"]),
    }
    return {
        "sequence": seq,
        "length": len(seq),
        "net_charge": round(sf["net_charge"], 2),
        "gravy": round(sf["gravy"], 3),
        "hydrophobic_moment": round(sf["hydrophobic_moment"], 3),
        "isoelectric_point": round(sf["isoelectric_point"], 2),
        "frac_hydrophobic": round(sf["frac_hydrophobic"], 3),
        "n_cys": int(sf["n_cys"]),
        "max_homopolymer_run": run,
        "hemolysis_proxy_UNVALIDATED": round(hemo, 3),
        "max_identity_to_training": round(ident, 3),
        "nearest_training_amp": nearest,
        "checks": checks,
        "passes_all_filters": all(checks.values()),
        "failed_filters": [k for k, v in checks.items() if not v],
        "boman_index": "not_implemented",
    }
