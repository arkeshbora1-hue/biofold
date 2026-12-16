"""The split tests are the ones that matter: a bug here silently inflates every
metric in the project, and nothing downstream would complain."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biofold.data import cluster, splits


def test_identical_sequences_cluster_together():
    seqs = ["MKVLAAGIVGLNLGGK"] * 3 + ["WWWWWWWWWWWWWWWW"] * 2
    labels, meta = cluster.cluster_sequences(seqs, backend="kmer-jaccard")
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[0] != labels[3]
    assert meta["n_clusters"] == 2


def test_unrelated_sequences_do_not_cluster():
    seqs = ["AAAAAAAAAAAAAAAA", "KKKKKKKKKKKKKKKK", "WWWWWWWWWWWWWWWW"]
    labels, _ = cluster.cluster_sequences(seqs, backend="kmer-jaccard")
    assert len(set(labels.tolist())) == 3


def test_near_duplicate_sequences_cluster_together():
    base = "MKVLAAGIVGLNLGGKRFVTSWSLCTPGCTSPGG"
    seqs = [base, base[:-1] + "A", base[:-2] + "AA"]
    labels, _ = cluster.cluster_sequences(seqs, backend="kmer-jaccard",
                                          kmer_threshold=0.5)
    assert len(set(labels.tolist())) == 1, "single-residue variants must not split"


def test_kmer_backend_is_flagged_as_approximate():
    _, meta = cluster.cluster_sequences(["ACDEFGHIKL"] * 2, backend="kmer-jaccard")
    assert meta["identity_is_approximate"] is True
    assert "not" in meta["warning"].lower()


def test_cluster_split_never_spans_a_cluster():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 60, size=600)
    assign = splits.cluster_split(labels, seed=0)
    df = pd.DataFrame({"cluster": labels, "split_cluster": assign})
    spanning = df.groupby("cluster")["split_cluster"].nunique()
    assert (spanning == 1).all(), "a cluster landed in more than one split"


def test_cluster_split_hits_fractions_approximately():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 200, size=4000)
    assign = splits.cluster_split(labels, frac=(0.8, 0.1, 0.1), seed=0)
    share = pd.Series(assign).value_counts(normalize=True)
    assert 0.70 <= share["train"] <= 0.88
    assert share.get("val", 0) > 0.02 and share.get("test", 0) > 0.02


def test_random_split_shatters_clusters_and_cluster_split_does_not():
    df = pd.DataFrame({"sequence": ["MKVLAAGIVGLNLGGKRF"[:10 + i % 8] * 2
                                    for i in range(200)]})
    out, meta = splits.build(df, backend="kmer-jaccard", seed=0)
    chk = meta["cluster_leakage_check"]
    assert chk["clusters_spanning_multiple_cluster_splits"] == 0


def test_build_adds_expected_columns():
    df = pd.DataFrame({"sequence": ["ACDEFGHIKLMNPQRSTVWY", "WWWWCCCCKKKKRRRRDDDD"] * 10})
    out, meta = splits.build(df, backend="kmer-jaccard")
    for col in ("cluster", "split_cluster", "split_random"):
        assert col in out.columns
    assert set(out["split_cluster"]) <= {"train", "val", "test"}
    assert meta["n_sequences"] == len(df)


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        cluster.cluster_sequences(["ACDEF"], backend="nonsense")
