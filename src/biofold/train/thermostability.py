"""Train and evaluate thermostability regressors.

    python -m biofold.train.thermostability --config configs/thermo_descriptors.yaml

Protocol
  1. Load Meltome, record every filtering decision.
  2. Cluster sequences, build the cluster split AND a random split.
  3. Featurize.
  4. For each split scheme independently: fit on train, select on val, score test once.
  5. Report both, plus the gap between them.

Step 4 is deliberately repeated per split scheme rather than reusing one fitted
model: a model selected on a random-split validation set has already seen
near-duplicates of its own test set, and reusing it would understate the gap.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..data import meltome, splits
from ..paths import rel
from ..eval import metrics as M
from ..features import descriptors
from ..models import heads
from .runlog import Run, load_config, seed_everything


def _subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def _fit_and_score(name, model, Xtr, ytr, Xva, yva, Xte, yte) -> dict:
    model.fit(Xtr, ytr)
    return {
        "model": name,
        "val": M.regression(yva, model.predict(Xva)),
        "test": M.regression(yte, model.predict(Xte)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="override config data.max_rows (0 = no cap)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", False)))
    run = Run(cfg, prefix="thermo")

    # ---- environment-driven scale decision, stated not hidden -----------------
    from ..features.esm_embed import device_report
    dev = device_report()
    run.provenance("device", dev)
    use_esm = bool(cfg.get("features", {}).get("esm", {}).get("enabled", False))
    if use_esm and dev.get("torch") is None:
        run.note("ESM features requested but torch is not installed -- "
                 "descriptor models only. [unverified: ESM results]")
        use_esm = False

    max_rows = args.max_rows if args.max_rows is not None else \
        int(cfg.get("data", {}).get("max_rows", 0))
    if not dev.get("cuda") and use_esm and max_rows == 0:
        max_rows = int(cfg.get("data", {}).get("cpu_max_rows", 4000))
        run.set_scale_label("cpu-subsample")
        run.note(f"no CUDA device: capping to {max_rows} rows for ESM embedding")

    # ---- data -----------------------------------------------------------------
    print("[1/5] loading Meltome")
    df, prov = meltome.load(max_len=int(cfg.get("data", {}).get("max_len", 1024)))
    run.provenance("meltome", prov)
    print(f"      {prov['rows_downloaded']} downloaded -> {prov['rows_final']} usable; "
          f"Tm {prov['tm_min_c']}-{prov['tm_max_c']} C (mean {prov['tm_mean_c']})")
    for f in prov["filters"]:
        print(f"        - {f['reason']}: -{f['rows_removed']}")

    if max_rows:
        before = len(df)
        df = _subsample(df, max_rows, seed)
        run.note(f"subsampled {before} -> {len(df)} rows (max_rows={max_rows})")

    # ---- splits ----------------------------------------------------------------
    print("[2/5] clustering + splitting")
    scfg = cfg.get("split", {})
    df, smeta = splits.build(
        df, identity=float(scfg.get("identity", 0.3)),
        backend=scfg.get("backend", "auto"),
        kmer_k=int(scfg.get("kmer_k", 3)),
        kmer_threshold=float(scfg.get("kmer_threshold", 0.5)),
        frac=tuple(scfg.get("frac", (0.8, 0.1, 0.1))), seed=seed,
    )
    run.provenance("split", smeta)
    print(f"      backend={smeta['backend_used']}  clusters={smeta['n_clusters']}  "
          f"largest={smeta['largest_cluster']}  singletons={smeta['singleton_clusters']}")
    if smeta.get("warning"):
        run.note("CLUSTERING: " + smeta["warning"])
    lk = smeta["cluster_leakage_check"]
    print(f"      leakage check: {lk['clusters_spanning_multiple_cluster_splits']} clusters "
          f"span splits (must be 0); random split shatters "
          f"{lk['clusters_shattered_by_random_split']} clusters")
    if lk["clusters_spanning_multiple_cluster_splits"] != 0:
        raise AssertionError("cluster split leaked; refusing to report metrics")

    # ---- features ---------------------------------------------------------------
    print("[3/5] featurizing")
    seqs = df["sequence"].tolist()
    y = df["tm"].to_numpy(dtype=float)

    feature_sets: dict[str, np.ndarray] = {}
    use_dpc = bool(cfg.get("features", {}).get("dipeptides", True))
    Xd = descriptors.featurize(seqs, dipeptides=use_dpc, progress=True)
    feature_sets["descriptors"] = Xd
    run.provenance("descriptors", {"shape": list(Xd.shape), "dipeptides": use_dpc})

    if use_esm:
        from ..features import esm_embed
        ecfg = cfg["features"]["esm"]
        Xe, emeta = esm_embed.embed(
            seqs, model_name=ecfg.get("model", "facebook/esm2_t33_650M_UR50D"),
            pooling=ecfg.get("pooling", "mean"),
            max_len=int(ecfg.get("max_len", 1022)),
            batch_size=int(ecfg.get("batch_size", 8)),
            device=ecfg.get("device", "auto"),
        )
        feature_sets["esm"] = Xe
        run.provenance("esm", emeta)
        if emeta["truncated_sequences"]:
            run.note(f"{emeta['truncated_sequences']} sequences truncated at "
                     f"{emeta['max_len']} residues before embedding")

    # ---- train per split scheme --------------------------------------------------
    print("[4/5] training")
    results: dict[str, dict] = {}
    for scheme in ("cluster", "random"):
        col = f"split_{scheme}"
        tr = (df[col] == "train").to_numpy()
        va = (df[col] == "val").to_numpy()
        te = (df[col] == "test").to_numpy()
        per_scheme: dict[str, dict] = {}

        for fname, X in feature_sets.items():
            Xtr, Xva, Xte = X[tr], X[va], X[te]
            ytr, yva, yte = y[tr], y[va], y[te]

            if fname == "descriptors":
                per_scheme["gbm_descriptors"] = _fit_and_score(
                    "HistGradientBoostingRegressor(descriptors)",
                    heads.gbm_regressor(seed=seed), Xtr, ytr, Xva, yva, Xte, yte)
            else:
                alpha, trace = heads.select_ridge_alpha(Xtr, ytr, Xva, yva)
                r = _fit_and_score(f"Ridge(alpha={alpha}, esm)",
                                   heads.ridge_regressor(alpha=alpha),
                                   Xtr, ytr, Xva, yva, Xte, yte)
                r["alpha_search"] = trace
                per_scheme["ridge_esm"] = r
                per_scheme["mlp_esm"] = _fit_and_score(
                    "MLPRegressor(esm)", heads.mlp_regressor(seed=seed),
                    Xtr, ytr, Xva, yva, Xte, yte)

        # Always include the dumbest honest baseline, so every number above has
        # something to be better than.
        mean_pred = np.full(te.sum(), y[tr].mean())
        per_scheme["baseline_predict_train_mean"] = {
            "model": "predict train mean",
            "test": M.regression(y[te], mean_pred),
        }
        per_scheme["_split_sizes"] = {"train": int(tr.sum()), "val": int(va.sum()),
                                      "test": int(te.sum())}
        results[scheme] = per_scheme
        # Select on VALIDATION, report TEST. Selecting on test -- which this line
        # used to do -- quietly turns the held-out split into a model-selection
        # set and biases the headline upward: on the first 650M run it promoted
        # mlp_esm (test 0.5967) over ridge_esm, while validation preferred
        # ridge_esm, whose honest test score is 0.5898. A small gap, and exactly
        # the kind of optimism this project exists to measure, so it is recorded
        # rather than quietly corrected.
        ranked = [k for k in per_scheme if not k.startswith(("_", "baseline"))]
        best = max(ranked, key=lambda k: per_scheme[k]["val"]["spearman_rho"])
        on_test = max(ranked, key=lambda k: per_scheme[k]["test"]["spearman_rho"])
        per_scheme["_selection"] = {
            "selected_on": "val spearman_rho",
            "selected": best,
            "test_rho_of_selected": per_scheme[best]["test"]["spearman_rho"],
            "best_on_test_would_be": on_test,
            "test_rho_of_that": per_scheme[on_test]["test"]["spearman_rho"],
            "selection_optimism": round(
                per_scheme[on_test]["test"]["spearman_rho"]
                - per_scheme[best]["test"]["spearman_rho"], 4),
        }
        print(f"      {scheme:8s} best={best} (on val) "
              f"test_rho={per_scheme[best]['test']['spearman_rho']}"
              + ("" if on_test == best else
                 f"   [test-picked would be {on_test} @ "
                 f"{per_scheme[on_test]['test']['spearman_rho']}]"))

    run.record("by_split", results)

    # ---- leakage gap per model ------------------------------------------------
    gaps = {}
    for mname in results["cluster"]:
        if mname.startswith(("_", "baseline")):
            continue
        if mname in results["random"]:
            gaps[mname] = M.leakage_gap(results["cluster"][mname]["test"],
                                        results["random"][mname]["test"])
    run.record("leakage_gap", gaps)

    # ---- persist the cluster-split winner for serving -------------------------
    # Selected on the CLUSTER split's validation score, never the random one.
    cl = results["cluster"]
    pick = max((k for k in cl if not k.startswith(("_", "baseline"))),
               key=lambda k: cl[k]["val"]["spearman_rho"])
    feat = "esm" if pick.endswith("esm") else "descriptors"
    tr_mask = (df["split_cluster"] != "test").to_numpy()  # refit on train+val
    final = (heads.gbm_regressor(seed=seed) if feat == "descriptors"
             else heads.mlp_regressor(seed=seed))
    final.fit(feature_sets[feat][tr_mask], y[tr_mask])
    bundle = {
        "task": "thermostability", "run_id": run.run_id, "model_key": pick,
        "features": feat, "dipeptides": use_dpc, "target_unit": "degrees_celsius",
        "esm": run.payload["provenance"].get("esm"),
        "test_metrics_cluster_split": cl[pick]["test"],
        "scale_label": run.payload["scale_label"],
        "sklearn_model": final,
    }
    from .artifacts import save_bundle
    paths = save_bundle(bundle, run.dir, "thermo")
    run.record("serving_bundle", [rel(p) for p in paths])
    print(f"      refit {pick} on train+val -> {paths[-1].name}")

    print("[5/5] writing report")
    out = run.finish()
    print(json.dumps(gaps, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
