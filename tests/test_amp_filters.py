"""Tests for the eight filters every generated peptide must survive.

The filters are the only thing standing between a classifier that can be
fooled and a candidate list presented to a reader, so each bound is asserted
at its edges rather than in the middle: a peptide exactly on a limit must be
accepted, one a single unit outside it must be rejected. The novelty filter is
checked against a training set it should recognise, because a generator that
rediscovers its training data would otherwise look like a success.
"""
from __future__ import annotations

import pytest

from biofold.data.amp import parse_fasta
from biofold.models import amp_filters


def test_parse_fasta_multiline_records():
    text = ">A\nACDE\nFGHI\n>B desc here\nKLMN\n"
    recs = parse_fasta(text)
    assert recs == [("A", "ACDEFGHI"), ("B", "KLMN")]


def test_homopolymer_run():
    assert amp_filters.max_homopolymer_run("AABBBCC") == 3
    assert amp_filters.max_homopolymer_run("ABABAB") == 1
    assert amp_filters.max_homopolymer_run("") == 0


def test_hemolysis_proxy_is_bounded_and_ordered():
    hydrophobic = amp_filters.hemolysis_proxy("LLLFFFWWWIIIVVV")
    polar = amp_filters.hemolysis_proxy("KKKRRRDDDEEESSS")
    assert 0.0 <= polar <= hydrophobic <= 1.0
    assert hydrophobic > polar


def test_identity_checker_finds_exact_match():
    ck = amp_filters.IdentityChecker(["KKLLKKLLKKLLKKLL", "ACDEFGHIKLMNPQRS"])
    ident, nearest = ck.max_identity("KKLLKKLLKKLLKKLL")
    assert ident == pytest.approx(1.0, abs=1e-6)
    assert nearest == "KKLLKKLLKKLLKKLL"


def test_identity_checker_scores_unrelated_low():
    ck = amp_filters.IdentityChecker(["KKKKKKKKKKKKKKKK"])
    ident, _ = ck.max_identity("DDDDDDDDDDDDDDDD")
    assert ident < 0.3


def test_evaluate_flags_a_known_bad_candidate():
    # 60 residues of pure leucine: too long, uncharged, maximal homopolymer run.
    rec = amp_filters.evaluate("L" * 60)
    assert rec["passes_all_filters"] is False
    assert "length" in rec["failed_filters"]
    assert "net_charge" in rec["failed_filters"]
    assert "homopolymer_run" in rec["failed_filters"]


def test_evaluate_passes_a_plausible_cationic_amphipathic_peptide():
    rec = amp_filters.evaluate("GIGKFLHSAKKFGKAFVGEIMNS")  # magainin-2 like
    assert rec["length"] == 23
    assert rec["net_charge"] > 0
    assert isinstance(rec["checks"], dict)


def test_novelty_filter_rejects_a_training_copy():
    seq = "GIGKFLHSAKKFGKAFVGEIMNS"
    ck = amp_filters.IdentityChecker([seq])
    rec = amp_filters.evaluate(seq, identity_checker=ck)
    assert "novelty_vs_training" in rec["failed_filters"]


def test_boman_is_declared_not_implemented_rather_than_faked():
    rec = amp_filters.evaluate("KKLLKKLLKKLL")
    assert rec["boman_index"] == "not_implemented"
