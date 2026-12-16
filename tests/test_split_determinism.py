"""The cluster split must depend on the partition, not on how it is labelled.

Background. cluster_split() packs clusters largest-first. With 11,503 singletons
out of 14,794 clusters almost every comparison is a size tie, so the tie-break
decides the whole partition. It used to break ties on the backend's integer
cluster numbering. MMseqs2 is multithreaded and numbers clusters differently on
each run, so one seed over one dataset gave a different split every time:
measured cluster-split Spearman of 0.4948, then 0.4579, then 0.4727 on identical
config and seed, while the random split reproduced exactly. Three published
"held-out" scores, one dataset, no code change between them.

The fix keys tie-breaking to cluster CONTENT. These tests assert the property
that matters: relabelling the clusters, or presenting them in another order,
must not move a single sequence between splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biofold.data.splits import build, cluster_split


def _labels_and_keys(sizes: list[int]):
    """Build cluster labels plus a content key per cluster."""
    labels, keys = [], {}
    for cid, n in enumerate(sizes):
        labels += [cid] * n
        keys[cid] = f"SEQ{cid:04d}"
    return np.array(labels), keys


def test_relabelling_clusters_does_not_change_the_split():
    sizes = [40, 12, 7] + [1] * 300          # the real shape: a long singleton tail
    labels, keys = _labels_and_keys(sizes)

    a = cluster_split(labels, seed=0, cluster_keys=keys)

    # Same partition, different numbering: shuffle which integer names which
    # cluster, exactly as a differently-threaded MMseqs2 run would.
    rng = np.random.default_rng(99)
    perm = rng.permutation(len(sizes))
    remap = {old: int(new) for old, new in enumerate(perm)}
    labels_b = np.array([remap[int(c)] for c in labels])
    keys_b = {remap[old]: k for old, k in keys.items()}

    b = cluster_split(labels_b, seed=0, cluster_keys=keys_b)

    assert list(a) == list(b), (
        "renumbering the clusters moved sequences between splits -- the split "
        "depends on the backend's labelling, not on the clustering"
    )


def test_different_seeds_still_give_different_splits():
    """Determinism must not have been bought by ignoring the seed."""
    sizes = [40, 12, 7] + [1] * 300
    labels, keys = _labels_and_keys(sizes)
    a = cluster_split(labels, seed=0, cluster_keys=keys)
    b = cluster_split(labels, seed=1, cluster_keys=keys)
    assert list(a) != list(b)


def test_whole_clusters_stay_together():
    sizes = [40, 12, 7] + [1] * 300
    labels, keys = _labels_and_keys(sizes)
    out = cluster_split(labels, seed=0, cluster_keys=keys)
    df = pd.DataFrame({"cluster": labels, "split": out})
    spanning = df.groupby("cluster")["split"].nunique().gt(1).sum()
    assert spanning == 0


def test_fractions_are_approximately_respected():
    sizes = [40, 12, 7] + [1] * 300
    labels, keys = _labels_and_keys(sizes)
    out = cluster_split(labels, seed=0, frac=(0.8, 0.1, 0.1), cluster_keys=keys)
    n = len(labels)
    train = (out == "train").sum() / n
    assert 0.70 < train < 0.90, f"train fraction {train:.3f} is far from 0.8"


def test_build_is_stable_across_cluster_input_order():
    """End to end: the same sequences in a different row order must yield the
    same split per sequence."""
    seqs = [f"M{'A' * i}K" for i in range(4, 44)]
    df = pd.DataFrame({"sequence": seqs})

    d1, _ = build(df, identity=0.3, backend="kmer-jaccard", seed=0,
                  kmer_k=3, kmer_threshold=0.2)
    first = dict(zip(d1["sequence"], d1["split_cluster"]))

    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    d2, _ = build(shuffled, identity=0.3, backend="kmer-jaccard", seed=0,
                  kmer_k=3, kmer_threshold=0.2)
    second = dict(zip(d2["sequence"], d2["split_cluster"]))

    moved = [s for s in first if first[s] != second[s]]
    assert not moved, f"{len(moved)}/{len(first)} sequences changed split when the input was reordered"
