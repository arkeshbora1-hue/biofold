"""The identity check gates which generated peptides get reported, so it gets
its own tests rather than riding on the filter tests."""
from __future__ import annotations

import pytest

from biofold.models import align


def test_identical_sequences_score_one():
    assert align.identity("ACDEFGHIKL", "ACDEFGHIKL") == pytest.approx(1.0)


def test_completely_different_sequences_score_zero():
    assert align.identity("AAAAAAAAAA", "KKKKKKKKKK") == pytest.approx(0.0, abs=1e-9)


def test_single_substitution():
    # 9 of 10 match, no gaps needed.
    assert align.identity("ACDEFGHIKL", "ACDEFGHIKW") == pytest.approx(0.9)


def test_identity_is_symmetric():
    a, b = "KKLLKKLLKKLL", "KKLLKKLLKK"
    assert align.identity(a, b) == pytest.approx(align.identity(b, a))


def test_shorter_sequence_is_the_denominator():
    # A substring of a longer reference is 100% identical to it by this
    # definition -- padding cannot dilute the score.
    assert align.identity("ACDEFG", "ACDEFGHIKLMN") == pytest.approx(1.0)


def test_empty_sequence():
    assert align.identity("", "ACDEF") == 0.0


def test_nw_score_matches_hand_computation():
    # "AC" vs "AC": two matches, score 2.
    assert align.nw_score("AC", "AC") == pytest.approx(2.0)
    # "A" vs "AC" with free end gaps: one match, trailing gap free -> 1.
    assert align.nw_score("A", "AC") == pytest.approx(1.0)
    # Strict global instead penalises that trailing gap -> 1 - 1 = 0.
    assert align.nw_score("A", "AC", free_end_gaps=False) == pytest.approx(0.0)


def test_internal_gaps_are_still_penalised():
    # A clean 6-residue overlap beats the same residues split by an insertion.
    clean = align.nw_score("ACDEFG", "ACDEFG")
    gapped = align.nw_score("ACDWWWEFG", "ACDEFG")
    assert gapped < clean


def test_exact_substring_of_a_training_peptide_is_caught():
    """The regression this alignment mode exists for: a verbatim fragment of a
    known AMP must not be reported as novel."""
    training = "GIGKFLHSAKKFGKAFVGEIMNS"
    fragment = training[4:18]
    assert align.identity(fragment, training) == pytest.approx(1.0)


def test_best_identity_picks_the_closest_reference():
    refs = ["KKKKKKKKKK", "ACDEFGHIKL", "WWWWWWWWWW"]
    ident, nearest = align.best_identity("ACDEFGHIKL", refs)
    assert nearest == "ACDEFGHIKL"
    assert ident == pytest.approx(1.0)


def test_best_identity_with_prefilter_matches_without():
    refs = ["KKLLKKLLKKLL", "ACDEFGHIKLMN", "GIGKFLHSAKKF", "WWCCWWCCWWCC"]
    kmers = [{r[i:i + 3] for i in range(len(r) - 2)} for r in refs]
    q = "GIGKFLHSAKKW"
    a, _ = align.best_identity(q, refs, kmers)
    b, _ = align.best_identity(q, refs, None)
    assert a == pytest.approx(b)


def test_no_biopython_align_dependency():
    """Guards the reason this module exists: it must keep working when
    Biopython's compiled aligner cannot load."""
    import sys
    assert not any(m.startswith("Bio.Align") for m in sys.modules), \
        "Bio.Align got imported; the identity check must not depend on it"
    assert align.identity("ACDEFGHIKL", "ACDEFGHIKL") == pytest.approx(1.0)
