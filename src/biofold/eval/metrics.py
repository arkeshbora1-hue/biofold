"""Metric computation. Regression reports rank and error; classification reports
threshold-free discrimination plus calibration -- never bare accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn import metrics as skm


def regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    # A constant prediction (the mean baseline) makes correlation undefined.
    # Report it as 0.0 with a flag rather than letting NaN propagate into a
    # report where it would read as a missing value instead of "no rank signal".
    # np.std can return a denormal rather than exact 0 for a constant array
    # built by arithmetic, so test the spread directly and re-check the result
    # for non-finiteness afterwards. A NaN reaching a report reads as "missing"
    # when it actually means "no rank signal", which is a different claim.
    # bool(), not the bare comparison: np.ptp(...) == 0.0 yields a numpy.bool_,
    # which lands in metrics.json and in the saved model bundle, and pydantic
    # then refuses to serialise it -- GET /models returned a 500 with
    # "Unable to serialize unknown type: <class 'numpy.bool'>". Every flag in a
    # metrics dict has to be a built-in type for that reason.
    constant = bool((np.ptp(y_pred) == 0.0) or (np.ptp(y_true) == 0.0))
    if constant:
        rho = p_rho = r = 0.0
    else:
        sp = stats.spearmanr(y_true, y_pred)
        pe = stats.pearsonr(y_true, y_pred)
        rho, p_rho, r = float(sp.statistic), float(sp.pvalue), float(pe.statistic)
        if not np.isfinite(rho) or not np.isfinite(r):
            constant = True
            rho = p_rho = r = 0.0

    resid = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "constant_prediction": constant,
        "spearman_rho": round(rho, 4),
        "spearman_p": p_rho,
        "pearson_r": round(r, 4),
        "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 4),
        "mae": round(float(np.mean(np.abs(resid))), 4),
        "r2": round(float(skm.r2_score(y_true, y_pred)), 4),
        # A model that only predicts the training mean scores r2 ~ 0 but can still
        # show a flattering RMSE on a narrow target, so report the spread it had
        # to beat.
        "target_std": round(float(np.std(y_true)), 4),
        "baseline_rmse_predict_mean": round(float(np.sqrt(np.mean(
            (y_true - np.mean(y_true)) ** 2))), 4),
    }


def classification(y_true: np.ndarray, y_score: np.ndarray, *, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_hat = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "positive_rate": round(float(y_true.mean()), 4),
        "threshold": threshold,
        "roc_auc": round(float(skm.roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(skm.average_precision_score(y_true, y_score)), 4),
        "mcc": round(float(skm.matthews_corrcoef(y_true, y_hat)), 4),
        "f1": round(float(skm.f1_score(y_true, y_hat, zero_division=0)), 4),
        "precision": round(float(skm.precision_score(y_true, y_hat, zero_division=0)), 4),
        "recall": round(float(skm.recall_score(y_true, y_hat, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4),
        "accuracy": round(float(skm.accuracy_score(y_true, y_hat)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "brier": round(float(np.mean((y_score - y_true) ** 2)), 4),
        # Accuracy is meaningless without the majority-class rate beside it.
        "baseline_accuracy_majority_class": round(
            float(max(y_true.mean(), 1 - y_true.mean())), 4),
    }
    out["calibration"] = calibration_curve(y_true, y_score)
    return out


def calibration_curve(y_true: np.ndarray, y_score: np.ndarray, *, bins: int = 10) -> dict:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(y_score, edges[1:-1]), 0, bins - 1)
    rows = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        conf = float(y_score[m].mean())
        freq = float(y_true[m].mean())
        n = int(m.sum())
        ece += (n / len(y_true)) * abs(conf - freq)
        rows.append({"bin": b, "n": n,
                     "mean_predicted": round(conf, 4),
                     "observed_frequency": round(freq, 4)})
    return {"bins": rows, "expected_calibration_error": round(float(ece), 4)}


def leakage_gap(cluster_metrics: dict, random_metrics: dict, key: str = "spearman_rho") -> dict:
    c, r = cluster_metrics.get(key), random_metrics.get(key)
    if c is None or r is None:
        return {"available": False}
    gap = float(r - c)
    # The interpretation has to follow the measurement. Asserting "the random
    # split is inflated" when the measured gap is zero would be a fabricated
    # finding dressed as a caveat.
    if gap > 0.05:
        verdict = (
            f"Material leakage: the random split scores {gap:.3f} higher because "
            f"near-duplicate sequences sit on both sides of it. Quote the "
            f"cluster-split number."
        )
    elif gap < -0.05:
        verdict = (
            f"The cluster split scores {-gap:.3f} HIGHER than the random split. "
            f"That is not leakage. It usually means the cluster split happened to "
            f"draw an easier test set, so treat the difference as split variance, "
            f"not signal."
        )
    else:
        verdict = (
            f"No material leakage detected (gap {gap:+.3f}). The two splits agree, "
            f"so for this dataset near-duplicate contamination is not what limits "
            f"the score. Note this says nothing about leakage the clustering "
            f"itself failed to catch -- check the clustering backend's "
            f"effective_identity_estimate before concluding the split is clean."
        )
    return {
        "available": True,
        "metric": key,
        "cluster_split": c,
        "random_split": r,
        "gap": round(gap, 4),
        "material_leakage": bool(gap > 0.05),
        "interpretation": verdict,
    }
