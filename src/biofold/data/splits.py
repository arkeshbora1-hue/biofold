"""Cluster splits, plus the random split kept only as a leakage control.

The headline metric for every model in this repo is the CLUSTER split. The random
split exists so the README can show the gap between them. That gap is the single
most informative number here: a large one means the random split was measuring
memorisation of near-duplicate sequences, which is what most sequence-property
benchmarks accidentally report.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .cluster import cluster_sequences


def cluster_split(
    labels: np.ndarray,
    *,
    frac: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    cluster_keys: dict[int, str] | None = None,
) -> np.ndarray:
    """Assign whole clusters to train/val/test. Returns an array of 'train'/'val'/'test'.

    Clusters are greedily packed, largest first, to hit the target fractions by
    MEMBER count rather than cluster count -- a handful of huge clusters would
    otherwise blow past the target.

    DETERMINISM, and why `cluster_keys` exists
    ------------------------------------------
    Ordering clusters by size alone is not enough: with 11,503 singletons out of
    14,794 clusters, nearly every comparison is a tie, and whatever breaks those
    ties decides the entire partition. This function used to break them by the
    backend's cluster NUMBERING (np.unique over the integer labels, shuffled by a
    seeded permutation). MMseqs2 is multithreaded and numbers clusters in a
    different order on each run, so the same seed over the same data produced a
    different split every time. Measured on the thermostability task, identical
    config and seed: cluster-split Spearman 0.4948, then 0.4579, then 0.4727,
    while the random split reproduced to the digit (0.4628 twice) -- which is
    what localised the bug to here rather than to the models.

    So ties are broken on cluster CONTENT instead. `cluster_keys` maps cluster id
    to a stable, content-derived string (biofold.data.splits.build passes the
    lexicographically smallest member sequence). The order then depends only on
    the partition, never on how the backend happened to label or emit it. The
    seed still shuffles -- it is mixed into the tie-break hash -- so different
    seeds give genuinely different splits while one seed always gives one split.

    Falls back to the integer label when no keys are given, which is reproducible
    only if the caller's labelling is; `build` always passes keys.
    """
    n = len(labels)
    uniq, sizes = np.unique(labels, return_counts=True)

    def tiebreak(cid: int) -> str:
        key = (cluster_keys or {}).get(int(cid), str(int(cid)))
        return hashlib.sha1(f"{seed}\x00{key}".encode()).hexdigest()

    names = ("train", "val", "test")
    targets = np.array(frac, dtype=float) * n
    filled = np.zeros(3, dtype=float)
    assign: dict[int, str] = {}

    # Largest clusters first; content-keyed hash breaks every tie.
    order = sorted(zip(uniq.tolist(), sizes.tolist()),
                   key=lambda t: (-t[1], tiebreak(t[0])))
    for cid, size in order:
        deficit = (targets - filled) / np.maximum(targets, 1)
        j = int(np.argmax(deficit))
        assign[int(cid)] = names[j]
        filled[j] += size

    out = np.array([assign[int(c)] for c in labels], dtype=object)
    return out


def random_split(
    n: int, *, frac: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(frac[0] * n)
    n_va = int(frac[1] * n)
    out = np.empty(n, dtype=object)
    out[idx[:n_tr]] = "train"
    out[idx[n_tr:n_tr + n_va]] = "val"
    out[idx[n_tr + n_va:]] = "test"
    return out


def build(
    df: pd.DataFrame,
    *,
    seq_col: str = "sequence",
    identity: float = 0.3,
    backend: str = "auto",
    frac: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    kmer_k: int = 3,
    kmer_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """Add `cluster`, `split_cluster` and `split_random` columns. Returns (df, meta)."""
    seqs = df[seq_col].tolist()
    labels, meta = cluster_sequences(
        seqs, identity=identity, backend=backend,
        kmer_k=kmer_k, kmer_threshold=kmer_threshold,
    )
    df = df.copy()
    df["cluster"] = labels

    # A content-derived identity per cluster, so the split cannot depend on how
    # the backend numbered or ordered them. The smallest member sequence is
    # unique to the cluster's contents and costs nothing to compute.
    keys: dict[int, str] = {}
    for cid, seq in zip(labels, seqs):
        c = int(cid)
        if c not in keys or seq < keys[c]:
            keys[c] = seq

    df["split_cluster"] = cluster_split(labels, frac=frac, seed=seed,
                                        cluster_keys=keys)
    df["split_random"] = random_split(len(df), frac=frac, seed=seed)

    meta["split_sizes_cluster"] = {
        k: int(v) for k, v in df["split_cluster"].value_counts().items()
    }
    meta["split_sizes_random"] = {
        k: int(v) for k, v in df["split_random"].value_counts().items()
    }
    meta["cluster_leakage_check"] = _leakage_check(df)
    return df, meta


def _leakage_check(df: pd.DataFrame) -> dict:
    """Prove the cluster split did what it claims. Any non-zero value is a bug."""
    shared = 0
    for cid, grp in df.groupby("cluster"):
        if grp["split_cluster"].nunique() > 1:
            shared += 1
    # The random split is expected to shatter clusters -- that is the point of showing it.
    shattered_random = int(
        df.groupby("cluster")["split_random"].nunique().gt(1).sum()
    )
    return {
        "clusters_spanning_multiple_cluster_splits": int(shared),
        "must_be_zero": True,
        "clusters_shattered_by_random_split": shattered_random,
        "interpretation": (
            "The first number must be 0. The second counts clusters the random "
            "split spread across train and test -- every one of those is a route "
            "for a near-duplicate of a test sequence to sit in training."
        ),
    }
