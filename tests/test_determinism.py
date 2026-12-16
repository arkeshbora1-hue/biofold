"""Regression tests for cross-process reproducibility.

Background: clustering was nondeterministic across processes because `_kmers`
returns a frozenset and CPython randomises string hashing per process, so set
iteration order -- and therefore greedy tie-breaking -- varied. Two runs at
seed 0 produced identical feature and label hashes but different cluster
memberships, and cluster-split PR-AUC moved from 0.9485 to 0.9216.

A same-process test cannot catch that, because within one process the hash seed
is constant. These tests run a child process with an explicitly DIFFERENT
PYTHONHASHSEED and require the clustering to come out identical anyway.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest

SNIPPET = """
import hashlib, sys
import numpy as np
from biofold.data import cluster

rng = np.random.default_rng(7)
alphabet = "ACDEFGHIKLMNPQRSTVWY"
seqs = []
for i in range(220):
    n = 40 + (i % 50)
    seqs.append("".join(rng.choice(list(alphabet), size=n)))
# Add near-duplicates so there is real clustering work with ties to break.
seqs += [s[:-3] + "AAA" for s in seqs[:60]]

labels, meta = cluster.cluster_sequences(seqs, backend="kmer-jaccard",
                                         kmer_threshold=0.2)
h = hashlib.sha1(np.ascontiguousarray(labels)).hexdigest()
print(h, meta["n_clusters"])
"""


def _run_with_hashseed(seed: str) -> str:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    env["PYTHONPATH"] = "src"
    r = subprocess.run([sys.executable, "-c", SNIPPET], capture_output=True,
                       text=True, env=env, timeout=600)
    if r.returncode != 0:
        pytest.fail(f"child process failed:\n{r.stderr[-2000:]}")
    return r.stdout.strip()


def test_clustering_is_stable_across_hash_seeds():
    a = _run_with_hashseed("0")
    b = _run_with_hashseed("12345")
    c = _run_with_hashseed("98765")
    assert a == b == c, (
        "clustering changed with PYTHONHASHSEED -- set iteration order is "
        f"leaking into the result again.\n0: {a}\n12345: {b}\n98765: {c}"
    )


def test_cluster_labels_stable_within_process():
    import numpy as np
    from biofold.data import cluster
    rng = np.random.default_rng(3)
    seqs = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=50))
            for _ in range(120)]
    l1, _ = cluster.cluster_sequences(seqs, backend="kmer-jaccard", kmer_threshold=0.2)
    l2, _ = cluster.cluster_sequences(seqs, backend="kmer-jaccard", kmer_threshold=0.2)
    assert hashlib.sha1(l1.tobytes()).hexdigest() == hashlib.sha1(l2.tobytes()).hexdigest()


def test_split_assignment_is_seed_stable():
    import numpy as np
    import pandas as pd
    from biofold.data import splits
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"sequence": [
        "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=45)) for _ in range(150)]})
    a, _ = splits.build(df, backend="kmer-jaccard", kmer_threshold=0.2, seed=0)
    b, _ = splits.build(df, backend="kmer-jaccard", kmer_threshold=0.2, seed=0)
    assert (a["split_cluster"].values == b["split_cluster"].values).all()
    c, _ = splits.build(df, backend="kmer-jaccard", kmer_threshold=0.2, seed=1)
    assert not (a["split_cluster"].values == c["split_cluster"].values).all(), \
        "a different seed must give a different split, or the seed is ignored"
