"""Inference API.

    uvicorn biofold.serve.api:app --port 8000

Endpoints
    GET  /health
    GET  /models
    POST /predict/thermostability   {"sequence": "..."} -> Tm in C + per-residue saliency
    POST /predict/amp               {"sequence": "..."} -> AMP probability + filter report

Every response carries the metrics of the model that produced it and the caveats
that apply to it. A prediction leaving this service is never a bare number.

If no trained bundle exists the predict endpoints return 503 with instructions,
rather than training something unrecorded at request time.
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .. import AA20
from ..features import descriptors
from ..models import amp_filters
from ..train.artifacts import load_bundle

app = FastAPI(title="biofold", version="0.1.0",
              description="Protein thermostability and AMP inference.")

# The explorer is a static page opened from file:// or a local http.server, so
# its origin is "null" or an arbitrary localhost port. This service is intended
# to be bound to localhost only; do not expose it publicly with this policy.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["GET", "POST"], allow_headers=["*"],
)

_CACHE: dict[str, dict | None] = {}


def _bundle(task: str) -> dict:
    if task not in _CACHE:
        _CACHE[task] = load_bundle(task)
    b = _CACHE[task]
    if b is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No trained {task} model found at data/processed/latest_{task}.joblib. "
                f"Train one first: python -m biofold.train."
                f"{'thermostability --config configs/thermo_descriptors.yaml' if task == 'thermo' else 'amp --config configs/amp_esm.yaml'}"
            ),
        )
    return b


class SequenceIn(BaseModel):
    sequence: str = Field(..., min_length=2, max_length=4000)

    @field_validator("sequence")
    @classmethod
    def clean(cls, v: str) -> str:
        s = "".join(v.split()).upper()
        bad = sorted(set(s) - set(AA20))
        if bad:
            raise ValueError(
                f"non-standard residues: {''.join(bad)}. "
                f"Only the 20 standard amino acids are supported."
            )
        return s


def _features(seq: str, bundle: dict) -> np.ndarray:
    if bundle["features"] == "esm":
        from ..features import esm_embed
        model = (bundle.get("esm") or {}).get("model", "facebook/esm2_t33_650M_UR50D")
        X, _ = esm_embed.embed([seq], model_name=model, progress=False, use_cache=False)
        return X
    return descriptors.featurize([seq], dipeptides=bundle.get("dipeptides", True))


def _windowed_saliency(seq: str, bundle: dict, *, window: int = 15) -> list[float]:
    """Occlusion saliency: re-predict with each window replaced by glycine.

    This is a genuine measurement of the deployed model's sensitivity, not a
    proxy -- but it is O(len/stride) forward passes, so it is only computed for
    the descriptor model. For the ESM model it would mean one embedding pass per
    window, which is too slow for an interactive request; that case returns an
    empty list and the response says so.
    """
    if bundle["features"] == "esm":
        return []
    base = float(bundle["sklearn_model"].predict(_features(seq, bundle))[0])
    stride = max(1, window // 3)
    contrib = np.zeros(len(seq), dtype=float)
    counts = np.zeros(len(seq), dtype=float)
    variants, spans = [], []
    for start in range(0, len(seq), stride):
        end = min(start + window, len(seq))
        variants.append(seq[:start] + "G" * (end - start) + seq[end:])
        spans.append((start, end))
    if not variants:
        return []
    X = descriptors.featurize(variants, dipeptides=bundle.get("dipeptides", True))
    preds = bundle["sklearn_model"].predict(X)
    for (start, end), p in zip(spans, preds):
        contrib[start:end] += abs(base - float(p))
        counts[start:end] += 1
    vals = contrib / np.maximum(counts, 1)
    rng = float(vals.max() - vals.min())
    if rng > 0:
        vals = (vals - vals.min()) / rng
    return [round(float(v), 4) for v in vals]


@app.get("/health")
def health() -> dict:
    from ..features.esm_embed import device_report
    return {
        "status": "ok",
        "models_available": {t: load_bundle(t) is not None for t in ("thermo", "amp")},
        "device": device_report(),
    }


def _jsonable(obj):
    """Coerce numpy scalars to built-ins, recursively.

    Metrics are generated with plain types now, but a bundle pickled by an older
    run can still hold a numpy.bool_ or numpy.float32, and pydantic refuses it
    with "Unable to serialize unknown type: <class 'numpy.bool'>" -- a 500 on
    GET /models for a model that otherwise predicts perfectly well. The endpoint
    should survive whatever is on disk, so it coerces rather than trusting the
    artifact.
    """
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):      # covers bool_, int64, float32, ...
        return obj.item()
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


@app.get("/models")
def models() -> dict:
    out = {}
    for t in ("thermo", "amp"):
        b = load_bundle(t)
        out[t] = None if b is None else {
            "run_id": b["run_id"], "model_key": b["model_key"],
            "features": b["features"],
            "test_metrics_cluster_split": b.get("test_metrics_cluster_split"),
            "scale_label": b.get("scale_label"),
        }
    return _jsonable(out)


@app.post("/predict/thermostability")
def predict_thermostability(body: SequenceIn) -> dict:
    b = _bundle("thermo")
    seq = body.sequence
    tm = float(b["sklearn_model"].predict(_features(seq, b))[0])
    sal = _windowed_saliency(seq, b)
    m = b.get("test_metrics_cluster_split") or {}
    caveats = [
        "Trained on the FLIP Meltome split: bulk proteome melting temperatures, "
        "not purified-protein Tm. Expect systematic offset for any one protein.",
        f"Held-out cluster-split Spearman rho = {m.get('spearman_rho')}, "
        f"RMSE = {m.get('rmse')} C against a target spread of "
        f"{m.get('target_std')} C. Treat the point estimate as a ranking signal, "
        f"not a measurement.",
    ]
    if b.get("scale_label"):
        caveats.append(f"Model trained on a reduced dataset [{b['scale_label']}].")
    if not sal:
        caveats.append("Per-residue saliency is unavailable for the ESM-feature "
                       "model (too slow for an interactive request).")
    return {
        "prediction": round(tm, 2), "unit": "C", "per_residue": sal,
        "per_residue_meaning": ("occlusion saliency in [0,1]: how much the "
                                "prediction moves when a 15-residue window is "
                                "replaced by glycine" if sal else None),
        "model": b["model_key"], "run_id": b["run_id"],
        "sequence_length": len(seq), "caveats": caveats,
    }


@app.post("/predict/amp")
def predict_amp(body: SequenceIn) -> dict:
    b = _bundle("amp")
    seq = body.sequence
    prob = float(b["sklearn_model"].predict_proba(_features(seq, b))[0, 1])
    report = amp_filters.evaluate(seq)
    m = b.get("test_metrics_cluster_split") or {}
    return {
        "prediction": round(prob, 4), "unit": "probability", "per_residue": [],
        "model": b["model_key"], "run_id": b["run_id"],
        "filters": report,
        "caveats": [
            "Negatives were proteins merely lacking an antimicrobial annotation, "
            "so real-world precision is unknown and this probability is not "
            "calibrated against nature.",
            f"Held-out cluster-split PR-AUC = {m.get('pr_auc')}, "
            f"ROC-AUC = {m.get('roc_auc')}, MCC = {m.get('mcc')} at a positive "
            f"rate of {m.get('positive_rate')}.",
            "The hemolysis column in the filter report is an unvalidated "
            "heuristic, not a toxicity prediction.",
            "Any candidate requires MIC and hemolysis assays before it means anything.",
        ],
    }
