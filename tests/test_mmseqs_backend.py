"""MMseqs2 backend tests.

Skipped when MMseqs2 is absent, so the suite still passes on a bare checkout.
When it IS present these are the tests that matter most, because the whole point
of installing it is that the k-mer fallback provably cannot express a 30%
identity cut (see biofold/data/cluster.py and reports/kmer_calibration_*.json).
"""
from __future__ import annotations

import pytest

from biofold.data import cluster

pytestmark = pytest.mark.skipif(
    cluster._which("mmseqs") is None, reason="MMseqs2 not installed"
)

BASE = ("MKVLAAGIVGLNLGGKRFVTSWSLCTPGCTSPGGGSNCSFCCMSWLNFLKYIAKYGKKAVSAAWKYKGKV"
        "EYHLMNGANGYLTRVNGKTVYRVTKDPVSAVFGVISNCWGSAGAGFGPQH")
OTHER = ("WWWWCCCCKKKKRRRRDDDDEEEEFFFFGGGGHHHHIIIILLLLMMMMNNNNPPPPQQQQSSSSTTTT"
         "YYYYVVVVAAAACCCCDDDDEEEEFFFFGGGG")


def test_mmseqs_is_selected_when_available():
    assert cluster.available_backend() == "mmseqs"


def test_mmseqs_clusters_near_duplicates_and_separates_unrelated():
    seqs = [BASE, BASE[:-3] + "AAA", OTHER, OTHER[:-3] + "AAA"]
    labels, meta = cluster.cluster_sequences(seqs, identity=0.3, backend="mmseqs")
    assert meta["backend_used"] == "mmseqs"
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_mmseqs_reports_exact_identity_not_approximate():
    """The fallback must flag itself as approximate; MMseqs2 must not."""
    _, meta = cluster.cluster_sequences([BASE, OTHER], identity=0.3, backend="mmseqs")
    assert meta["identity_is_approximate"] is False
    assert "effective_identity_estimate" not in meta
    assert meta.get("warning") is None


def test_mmseqs_assigns_every_sequence():
    seqs = [BASE, OTHER, BASE[10:80], "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS"]
    labels, meta = cluster.cluster_sequences(seqs, identity=0.3, backend="mmseqs")
    assert len(labels) == len(seqs)
    assert (labels >= 0).all(), "unassigned sequence slipped through"
    assert meta["n_clusters"] == int(labels.max()) + 1


def test_mmseqs_is_deterministic():
    seqs = [BASE, BASE[:-3] + "AAA", OTHER, OTHER[:-3] + "AAA", BASE[5:90]]
    a, _ = cluster.cluster_sequences(seqs, identity=0.3, backend="mmseqs")
    b, _ = cluster.cluster_sequences(seqs, identity=0.3, backend="mmseqs")
    assert a.tolist() == b.tolist()


def test_lower_identity_threshold_merges_at_least_as_much():
    seqs = [BASE, BASE[:60] + OTHER[:40], OTHER, BASE[20:100]]
    strict, _ = cluster.cluster_sequences(seqs, identity=0.9, backend="mmseqs")
    loose, _ = cluster.cluster_sequences(seqs, identity=0.3, backend="mmseqs")
    assert int(loose.max()) + 1 <= int(strict.max()) + 1
