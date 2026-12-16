"""Scikit-learn heads shared by the thermostability and AMP tasks.

Hyperparameters are selected on the VALIDATION split only. The test split is
touched exactly once, by biofold.train, after the choice is frozen.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def gbm_regressor(seed: int = 0, **kw) -> HistGradientBoostingRegressor:
    """Gradient-boosted trees. sklearn's own implementation, so no extra dependency."""
    params = dict(max_iter=400, learning_rate=0.06, max_depth=None,
                  max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=25,
                  random_state=seed)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def gbm_classifier(seed: int = 0, **kw) -> HistGradientBoostingClassifier:
    params = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                  min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=25, random_state=seed)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


def ridge_regressor(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def mlp_regressor(seed: int = 0, hidden=(512, 128), **kw) -> Pipeline:
    params = dict(hidden_layer_sizes=hidden, activation="relu", alpha=1e-3,
                  learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                  n_iter_no_change=20, validation_fraction=0.1, random_state=seed)
    params.update(kw)
    return Pipeline([("scale", StandardScaler()), ("mlp", MLPRegressor(**params))])


def logistic_classifier(C: float = 1.0, seed: int = 0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                  random_state=seed)),
    ])


def mlp_classifier(seed: int = 0, hidden=(256, 64), **kw) -> Pipeline:
    params = dict(hidden_layer_sizes=hidden, activation="relu", alpha=1e-3,
                  learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                  n_iter_no_change=20, validation_fraction=0.1, random_state=seed)
    params.update(kw)
    return Pipeline([("scale", StandardScaler()), ("mlp", MLPClassifier(**params))])


RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def select_ridge_alpha(Xtr, ytr, Xva, yva, alphas=RIDGE_ALPHAS) -> tuple[float, list[dict]]:
    from scipy import stats
    trace = []
    best, best_rho = alphas[0], -np.inf
    for a in alphas:
        m = ridge_regressor(alpha=a).fit(Xtr, ytr)
        rho = float(stats.spearmanr(yva, m.predict(Xva)).statistic)
        trace.append({"alpha": a, "val_spearman": round(rho, 4)})
        if rho > best_rho:
            best, best_rho = a, rho
    return best, trace
