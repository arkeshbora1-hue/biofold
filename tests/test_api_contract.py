"""Contract tests between the FastAPI service and web/js/api.js.

The browser client was written against a spec rather than an observed response,
and the built-in browser cannot open a localhost server, so the happy path could
not be clicked through end to end. These tests close that gap from the other
side: they assert the API really returns every field api.js reads, at the paths
api.js posts to, for the body shape api.js sends.

The field list below is derived from web/js/api.js `normalise()`, which reads
obj.prediction, obj.unit, obj.per_residue, obj.model and obj.caveats. If the API
stops returning one of those the client silently degrades to nulls and empty
arrays, which looks like a working page showing nothing -- the exact failure a
type check in the client cannot report.
"""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("httpx", reason="httpx not installed (needed by TestClient)")

from fastapi.testclient import TestClient  # noqa: E402

from biofold.serve.api import app  # noqa: E402
from biofold.train.artifacts import load_bundle  # noqa: E402

# Exactly the paths in web/js/api.js ENDPOINTS.
THERMO_PATH = "/predict/thermostability"
AMP_PATH = "/predict/amp"
# Exactly the keys web/js/api.js normalise() reads.
CLIENT_FIELDS = ("prediction", "unit", "per_residue", "model", "caveats")

MAGAININ = "GIGKFLHSAKKFGKAFVGEIMNS"

client = TestClient(app)

needs_thermo = pytest.mark.skipif(
    load_bundle("thermo") is None, reason="no trained thermostability model")
needs_amp = pytest.mark.skipif(
    load_bundle("amp") is None, reason="no trained AMP model")


def test_health_is_reachable():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models_available"]) == {"thermo", "amp"}


@needs_thermo
def test_thermostability_returns_every_field_the_client_reads():
    r = client.post(THERMO_PATH, json={"sequence": MAGAININ})
    assert r.status_code == 200, r.text
    body = r.json()
    missing = [f for f in CLIENT_FIELDS if f not in body]
    assert not missing, f"web/js/api.js reads these and the API omits them: {missing}"
    assert isinstance(body["prediction"], (int, float))
    assert isinstance(body["unit"], str) and body["unit"]
    assert isinstance(body["per_residue"], list)
    assert isinstance(body["model"], str) and body["model"]
    assert isinstance(body["caveats"], list) and body["caveats"]
    assert all(isinstance(c, str) for c in body["caveats"])


@needs_thermo
def test_per_residue_length_matches_the_sequence():
    """The client paints per_residue onto residues one-for-one."""
    r = client.post(THERMO_PATH, json={"sequence": MAGAININ})
    pr = r.json()["per_residue"]
    if pr:  # empty is a documented case for the ESM-feature model
        assert len(pr) == len(MAGAININ), (
            f"{len(pr)} saliency values for {len(MAGAININ)} residues -- the "
            f"explorer would mis-colour the structure"
        )
        assert all(isinstance(v, (int, float)) for v in pr)
        assert all(0.0 <= v <= 1.0 for v in pr), "saliency must be normalised to [0,1]"


@needs_amp
def test_amp_returns_every_field_the_client_reads():
    r = client.post(AMP_PATH, json={"sequence": MAGAININ})
    assert r.status_code == 200, r.text
    body = r.json()
    missing = [f for f in CLIENT_FIELDS if f not in body]
    assert not missing, f"web/js/api.js reads these and the API omits them: {missing}"
    assert 0.0 <= body["prediction"] <= 1.0
    assert body["unit"] == "probability"
    assert "filters" in body and "passes_all_filters" in body["filters"]


@needs_amp
def test_amp_scores_a_known_amp_above_a_known_non_amp():
    """Magainin-2 is a real AMP; a polyglutamate tract is not."""
    hit = client.post(AMP_PATH, json={"sequence": MAGAININ}).json()["prediction"]
    miss = client.post(AMP_PATH, json={"sequence": "EEEEEEEEEEEEEEEEEEEE"}).json()["prediction"]
    assert hit > miss, f"AMP {hit} did not outscore non-AMP {miss}"


def test_non_standard_residues_are_rejected():
    r = client.post(AMP_PATH, json={"sequence": "ACDEFXXZZ"})
    assert r.status_code == 422
    assert "non-standard" in r.text.lower()


def test_whitespace_and_case_are_normalised():
    r = client.post(THERMO_PATH, json={"sequence": " gigkf lhsakk\nFGKAFVGEIMNS "})
    assert r.status_code in (200, 503), r.text
    if r.status_code == 200:
        assert r.json()["sequence_length"] == len(MAGAININ)


def test_models_endpoint_exposes_metrics_for_citation():
    """The page shows which model produced a number; it must be able to."""
    body = client.get("/models").json()
    for task in ("thermo", "amp"):
        if body[task] is not None:
            assert "run_id" in body[task]
            assert "test_metrics_cluster_split" in body[task]
