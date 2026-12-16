"""Tests for the descriptors and the metric layer they are scored with.

Two separate concerns share this file because they share a failure mode:
both are silent. A descriptor computed slightly wrong still returns a
plausible float, and a metric that mishandles a degenerate input still returns
a number. So the descriptors are checked against values worked out by hand,
and the metrics are checked on the inputs that break them -- a constant
prediction, which makes Spearman undefined, and NumPy scalar types, which do
not survive JSON serialisation.
"""
from __future__ import annotations

import numpy as np
import pytest

from biofold.eval import metrics as M
from biofold.features import descriptors as D


def test_aa_composition_sums_to_one():
    v = D.aa_composition("ACDEFGHIKLMNPQRSTVWY")
    assert pytest.approx(v.sum(), abs=1e-6) == 1.0
    assert np.allclose(v, 0.05)


def test_dipeptide_composition_sums_to_one():
    v = D.dipeptide_composition("ACDEFGHIKLMNPQRSTVWY")
    assert pytest.approx(v.sum(), abs=1e-6) == 1.0


def test_dipeptide_composition_short_sequence_is_zero():
    assert D.dipeptide_composition("A").sum() == 0.0


def test_gravy_matches_hand_computation():
    # Kyte-Doolittle: I=4.5, W=-0.9 -> mean 1.8
    assert pytest.approx(D.gravy("IW"), abs=1e-9) == (4.5 + -0.9) / 2


def test_net_charge_signs():
    assert D.net_charge("KKK") == pytest.approx(3.0)
    assert D.net_charge("DDD") == pytest.approx(-3.0)
    assert D.net_charge("KD") == pytest.approx(0.0)
    assert D.net_charge("AAA") == pytest.approx(0.0)


def test_hydrophobic_moment_is_higher_for_amphipathic_helix():
    # Alternating polar/apolar with ~100 deg periodicity is the amphipathic case.
    amphipathic = "LKKLLKLLKKLLKLLKKL"
    uniform = "LLLLLLLLLLLLLLLLLL"
    assert D.hydrophobic_moment(amphipathic) > D.hydrophobic_moment(uniform)


def test_featurize_shape_and_finiteness():
    seqs = ["ACDEFGHIKLMNPQRSTVWY", "KKKKWWWWAAAA", "MGSSHHHHHHSSGLVPRGSHM"]
    X = D.featurize(seqs, dipeptides=True)
    assert X.shape == (3, len(D.feature_names(dipeptides=True)))
    assert np.isfinite(X).all(), "NaN/inf leaked out of featurize"


def test_featurize_without_dipeptides_is_narrower():
    a = D.featurize(["ACDEFGHIKL"], dipeptides=True)
    b = D.featurize(["ACDEFGHIKL"], dipeptides=False)
    assert b.shape[1] == a.shape[1] - 400


def test_regression_metrics_on_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = M.regression(y, y)
    assert m["spearman_rho"] == 1.0
    assert m["rmse"] == 0.0
    assert m["r2"] == 1.0


def test_regression_reports_mean_baseline():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = M.regression(y, np.full(4, y.mean()))
    assert m["baseline_rmse_predict_mean"] == pytest.approx(m["rmse"], abs=1e-6)


def test_classification_reports_majority_baseline_beside_accuracy():
    y = np.array([0] * 90 + [1] * 10)
    score = np.zeros(100)  # predicts the majority class every time
    m = M.classification(y, score)
    assert m["accuracy"] == 0.9
    assert m["baseline_accuracy_majority_class"] == 0.9
    assert m["mcc"] == 0.0, "a majority-class predictor must score MCC 0"


def test_calibration_error_is_zero_for_a_calibrated_predictor():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)
    cal = M.calibration_curve(y, p)
    assert cal["expected_calibration_error"] < 0.02


def test_metrics_are_json_serialisable_with_plain_types():
    """Metrics land in metrics.json and in the saved bundle that /models returns.

    A numpy scalar survives both quietly and then makes FastAPI return a 500:
    "Unable to serialize unknown type: <class 'numpy.bool'>", which is how
    GET /models broke. json.dumps with no default= is the check -- it refuses
    numpy types exactly as pydantic does.
    """
    import json

    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    cases = [
        M.regression(y, y + rng.normal(scale=0.3, size=200)),  # normal
        M.regression(y, np.full(200, y.mean())),               # constant prediction
    ]
    labels = (y > 0).astype(int)
    cases.append(M.classification(labels, rng.uniform(size=200)))
    cases.append(M.leakage_gap({"spearman_rho": 0.4}, {"spearman_rho": 0.7}))

    for i, case in enumerate(cases):
        json.dumps(case)  # raises TypeError on any numpy scalar
        for k, v in case.items():
            assert not type(v).__module__.startswith("numpy"), \
                f"case {i} field {k!r} is a numpy type ({type(v)})"


def test_leakage_gap_direction():
    g = M.leakage_gap({"spearman_rho": 0.4}, {"spearman_rho": 0.7})
    assert g["gap"] == pytest.approx(0.3)
    assert g["cluster_split"] == 0.4
