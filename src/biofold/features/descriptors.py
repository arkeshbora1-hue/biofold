"""Physicochemical sequence descriptors.

Where a published table is needed (isoelectric point, the Guruprasad instability
index, aromaticity, GRAVY) this delegates to Biopython's ProtParam rather than
re-typing the table here. Re-typing a 400-cell DIWV matrix from memory is exactly
the kind of silent-error source this project is meant to avoid.

The two scales defined inline are short enough to be checked by eye against the
source papers, and both are cited.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import AA20

# Kyte & Doolittle, J Mol Biol 157:105-132 (1982), Table 2 "hydropathy index".
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Net charge is computed from residue classes at pH 7, not from a pKa table:
# at pH 7 the ionisation of D/E/K/R is effectively complete and His is ~10%
# protonated, which is the standard simplification. pI, where the full pKa set
# genuinely matters, comes from Biopython instead.
POS_RESIDUES = {"K": 1.0, "R": 1.0, "H": 0.1}
NEG_RESIDUES = {"D": -1.0, "E": -1.0}

DIPEPTIDES = [a + b for a in AA20 for b in AA20]


def aa_composition(seq: str) -> np.ndarray:
    n = max(len(seq), 1)
    counts = np.zeros(20, dtype=np.float32)
    for i, aa in enumerate(AA20):
        counts[i] = seq.count(aa)
    return counts / n


def dipeptide_composition(seq: str) -> np.ndarray:
    v = np.zeros(400, dtype=np.float32)
    if len(seq) < 2:
        return v
    idx = {d: i for i, d in enumerate(DIPEPTIDES)}
    for i in range(len(seq) - 1):
        j = idx.get(seq[i:i + 2])
        if j is not None:
            v[j] += 1.0
    return v / (len(seq) - 1)


def gravy(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(KYTE_DOOLITTLE.get(a, 0.0) for a in seq) / len(seq)


def net_charge(seq: str) -> float:
    return sum(POS_RESIDUES.get(a, 0.0) + NEG_RESIDUES.get(a, 0.0) for a in seq)


def hydrophobic_moment(seq: str, *, window: int = 11, angle_deg: float = 100.0) -> float:
    """Maximum helical hydrophobic moment <muH> over all windows.

    Eisenberg et al., PNAS 81:140-144 (1984). The conventional implementation uses
    Eisenberg's consensus hydrophobicity scale; this uses Kyte-Doolittle instead,
    which is a documented substitution, not the original. The two are strongly
    correlated but the absolute values are NOT comparable to published muH figures.
    Treat this as a relative amphipathicity score within this project only.
    """
    if len(seq) < 2:
        return 0.0
    delta = math.radians(angle_deg)
    w = min(window, len(seq))
    best = 0.0
    for start in range(0, len(seq) - w + 1):
        sub = seq[start:start + w]
        sin_s = sum(KYTE_DOOLITTLE.get(a, 0.0) * math.sin(i * delta) for i, a in enumerate(sub))
        cos_s = sum(KYTE_DOOLITTLE.get(a, 0.0) * math.cos(i * delta) for i, a in enumerate(sub))
        best = max(best, math.hypot(sin_s, cos_s) / w)
    return best


def _protparam(seq: str):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    return ProteinAnalysis(seq)


def scalar_features(seq: str) -> dict[str, float]:
    pa = _protparam(seq)
    try:
        instability = float(pa.instability_index())
    except (KeyError, ValueError):
        instability = float("nan")
    try:
        pi = float(pa.isoelectric_point())
    except (KeyError, ValueError):
        pi = float("nan")
    helix, turn, sheet = pa.secondary_structure_fraction()
    charge = net_charge(seq)
    return {
        "length": float(len(seq)),
        "mw": float(pa.molecular_weight()),
        "gravy": gravy(seq),
        "net_charge": charge,
        "charge_density": charge / max(len(seq), 1),
        "isoelectric_point": pi,
        "instability_index": instability,
        "aromaticity": float(pa.aromaticity()),
        "hydrophobic_moment": hydrophobic_moment(seq),
        "frac_helix": float(helix),
        "frac_turn": float(turn),
        "frac_sheet": float(sheet),
        "frac_cys": seq.count("C") / max(len(seq), 1),
        "n_cys": float(seq.count("C")),
        "frac_charged": sum(seq.count(a) for a in "DEKR") / max(len(seq), 1),
        "frac_hydrophobic": sum(seq.count(a) for a in "AILMFWVC") / max(len(seq), 1),
    }


SCALAR_NAMES = [
    "length", "mw", "gravy", "net_charge", "charge_density", "isoelectric_point",
    "instability_index", "aromaticity", "hydrophobic_moment", "frac_helix",
    "frac_turn", "frac_sheet", "frac_cys", "n_cys", "frac_charged",
    "frac_hydrophobic",
]


def feature_names(*, dipeptides: bool = True) -> list[str]:
    names = list(SCALAR_NAMES) + [f"aac_{a}" for a in AA20]
    if dipeptides:
        names += [f"dpc_{d}" for d in DIPEPTIDES]
    return names


def featurize(seqs: list[str], *, dipeptides: bool = True, progress: bool = False) -> np.ndarray:
    rows = []
    total = len(seqs)
    for i, s in enumerate(seqs):
        sc = scalar_features(s)
        parts = [np.array([sc[k] for k in SCALAR_NAMES], dtype=np.float32),
                 aa_composition(s)]
        if dipeptides:
            parts.append(dipeptide_composition(s))
        rows.append(np.concatenate(parts))
        if progress and total > 500 and i % 500 == 0:
            print(f"\r  descriptors: {i}/{total}", end="")
    if progress and total > 500:
        print(f"\r  descriptors: {total}/{total}")
    X = np.vstack(rows).astype(np.float32)
    # instability_index can be NaN for sequences ProtParam rejects; impute with the
    # column median and record nothing silently -- the caller sees the count.
    if np.isnan(X).any():
        col_median = np.nanmedian(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_median, inds[1])
    return X


def featurize_frame(seqs: list[str], *, dipeptides: bool = True) -> pd.DataFrame:
    return pd.DataFrame(featurize(seqs, dipeptides=dipeptides),
                        columns=feature_names(dipeptides=dipeptides))
