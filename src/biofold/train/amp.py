"""Train the AMP classifier, then run both generators and filter candidates.

    python -m biofold.train.amp --config configs/amp_esm.yaml

Writes reports/<run_id>/metrics.json and reports/amp_candidates.csv.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from ..data import amp as amp_data
from ..data import splits
from ..eval import metrics as M
from ..features import descriptors
from ..models import amp_filters, heads
from ..paths import REPORTS, rel
from .runlog import Run, load_config, seed_everything

CAVEAT_HEADER = [
    "# biofold generated antimicrobial peptide candidates",
    "# ",
    "# THESE ARE COMPUTATIONAL HYPOTHESES, NOT VALIDATED ANTIMICROBIALS.",
    "# Every score below comes from a model trained on sequence data alone. No",
    "# peptide in this file has been synthesised or tested. The classifier was",
    "# trained against negatives assembled from proteins merely lacking an",
    "# antimicrobial annotation, so its precision in the real world is unknown.",
    "# The hemolysis column is an UNVALIDATED hand-weighted heuristic, not a",
    "# trained toxicity predictor, and must not be read as a safety assessment.",
    "# Wet-lab validation -- MIC assays against defined strains plus a hemolysis",
    "# assay on red blood cells -- is required before any of this means anything.",
    "# ",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--top", type=int, default=50)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", False)))
    run = Run(cfg, prefix="amp")

    from ..features.esm_embed import device_report
    dev = device_report()
    run.provenance("device", dev)

    # ---- data -----------------------------------------------------------------
    print("[1/6] loading AMP data")
    df, prov = amp_data.load(ratio=float(cfg.get("data", {}).get("neg_ratio", 1.0)),
                             seed=seed)
    run.provenance("amp_data", prov)
    print(f"      positives={prov['n_positive']}  negatives={prov['n_negative']}  "
          f"positive_fraction={prov['positive_fraction']}")

    print("[2/6] clustering + splitting")
    scfg = cfg.get("split", {})
    df, smeta = splits.build(df, identity=float(scfg.get("identity", 0.3)),
                             backend=scfg.get("backend", "auto"),
                             kmer_k=int(scfg.get("kmer_k", 3)),
                             kmer_threshold=float(scfg.get("kmer_threshold", 0.5)),
                             seed=seed)
    run.provenance("split", smeta)
    if smeta.get("warning"):
        run.note("CLUSTERING: " + smeta["warning"])
    if smeta["cluster_leakage_check"]["clusters_spanning_multiple_cluster_splits"] != 0:
        raise AssertionError("cluster split leaked; refusing to report metrics")
    print(f"      backend={smeta['backend_used']}  clusters={smeta['n_clusters']}")

    # ---- features ---------------------------------------------------------------
    print("[3/6] featurizing")
    seqs = df["sequence"].tolist()
    y = df["label"].to_numpy(dtype=int)
    feature_sets = {"descriptors": descriptors.featurize(seqs, dipeptides=True,
                                                         progress=True)}

    ecfg = cfg.get("features", {}).get("esm", {})
    if ecfg.get("enabled") and dev.get("torch"):
        from ..features import esm_embed
        Xe, emeta = esm_embed.embed(
            seqs, model_name=ecfg.get("model", "facebook/esm2_t33_650M_UR50D"),
            pooling=ecfg.get("pooling", "mean"),
            batch_size=int(ecfg.get("batch_size", 16)),
            device=ecfg.get("device", "auto"))
        feature_sets["esm"] = Xe
        run.provenance("esm", emeta)
    elif ecfg.get("enabled"):
        run.note("ESM requested but torch missing -- descriptor baseline only")

    # Fingerprint exactly what goes into training, so a metric that moves between
    # runs can be attributed to the data or to the fit, not argued about.
    import hashlib
    fp = {
        name: hashlib.sha1(np.ascontiguousarray(X)).hexdigest()[:16]
        for name, X in feature_sets.items()
    }
    fp["labels"] = hashlib.sha1(np.ascontiguousarray(y)).hexdigest()[:16]
    fp["split_cluster"] = hashlib.sha1(
        "".join(df["split_cluster"]).encode()).hexdigest()[:16]
    run.provenance("input_fingerprint", fp)
    print(f"      fingerprint: {fp}")

    # ---- classifier ---------------------------------------------------------------
    print("[4/6] training classifiers")
    results: dict = {}
    best_key, best_pr, best_model, best_X = None, -1.0, None, None

    for scheme in ("cluster", "random"):
        col = f"split_{scheme}"
        tr, va, te = [(df[col] == s).to_numpy() for s in ("train", "val", "test")]
        per: dict = {}
        for fname, X in feature_sets.items():
            for mname, mk in (("gbm", heads.gbm_classifier),
                              ("logreg", heads.logistic_classifier),
                              ("mlp", heads.mlp_classifier)):
                if fname == "esm" and mname == "gbm":
                    continue  # trees on 1280 dense dims: slow and reliably worse
                model = mk(seed=seed) if mname != "logreg" else mk(seed=seed)
                model.fit(X[tr], y[tr])
                pv = model.predict_proba(X[va])[:, 1]
                pt = model.predict_proba(X[te])[:, 1]
                key = f"{mname}_{fname}"
                per[key] = {"model": key,
                            "val": M.classification(y[va], pv),
                            "test": M.classification(y[te], pt)}
                if scheme == "cluster" and per[key]["val"]["pr_auc"] > best_pr:
                    best_pr, best_key, best_model, best_X = (
                        per[key]["val"]["pr_auc"], key, model, fname)
        per["_split_sizes"] = {k: int(v.sum()) for k, v in
                               (("train", tr), ("val", va), ("test", te))}
        results[scheme] = per
        pick = max((k for k in per if not k.startswith("_")),
                   key=lambda k: per[k]["test"]["pr_auc"])
        print(f"      {scheme:8s} best={pick} "
              f"PR-AUC={per[pick]['test']['pr_auc']} "
              f"ROC-AUC={per[pick]['test']['roc_auc']} "
              f"MCC={per[pick]['test']['mcc']}")

    run.record("classifier_by_split", results)
    run.record("selected_for_generation",
               {"model": best_key, "features": best_X, "selected_on": "cluster val PR-AUC"})
    run.record("leakage_gap", {
        k: M.leakage_gap(results["cluster"][k]["test"], results["random"][k]["test"],
                         key="pr_auc")
        for k in results["cluster"] if not k.startswith("_") and k in results["random"]})

    # ---- generation ------------------------------------------------------------
    print(f"[5/6] generating (scoring model: {best_key})")
    train_pos = df[(df["label"] == 1) & (df["split_cluster"] == "train")]["sequence"].tolist()
    gcfg = cfg.get("generation", {})

    # Novelty must be part of the FITNESS, not only a post-hoc filter.
    # First run of this pipeline: every one of 300 candidates failed the novelty
    # filter (mean identity to training 0.554 against a 0.40 threshold), because
    # the search was seeded from real training AMPs and the classifier happily
    # scores their near-copies at 0.9999. A filter applied after the search can
    # only reject; it cannot steer. So novelty enters the objective here.
    from ..models.align import KmerNoveltyIndex
    novelty_index = KmerNoveltyIndex(train_pos, k=int(gcfg.get("novelty_k", 4)))
    nov_w = float(gcfg.get("novelty_weight", 1.0))
    nov_floor = float(gcfg.get("novelty_floor", 0.35))

    def classifier_prob(cands: list[str]) -> np.ndarray:
        X = descriptors.featurize(cands, dipeptides=True)
        if best_X == "esm":
            from ..features import esm_embed
            X, _ = esm_embed.embed(cands, model_name=ecfg.get(
                "model", "facebook/esm2_t33_650M_UR50D"), progress=False, use_cache=False)
        return best_model.predict_proba(X)[:, 1]

    def score_fn(cands: list[str]) -> np.ndarray:
        p = classifier_prob(cands)
        nov = np.array([novelty_index.novelty(c) for c in cands])
        # Hard gate below the floor, then a smooth bonus above it. Without the
        # gate the search trades novelty away for the last 0.001 of probability.
        gate = np.where(nov < nov_floor, nov / max(nov_floor, 1e-9), 1.0)
        return p * gate * (1.0 + nov_w * nov) / (1.0 + nov_w)

    from ..models.amp_gen import EvolutionaryDesigner, SequenceVAE

    evo = EvolutionaryDesigner(
        score_fn, seed=seed,
        pop_size=int(gcfg.get("pop_size", 300)),
        generations=int(gcfg.get("generations", 40)),
        length_range=tuple(gcfg.get("length_range", (12, 45))))
    # Deliberately NOT seeded with real training AMPs: seeding made the search a
    # local walk around known peptides and every candidate failed novelty. The
    # initial population is drawn from the AMP-like composition prior instead.
    evo_cands = evo.run(seeds=None)
    run.record("evolutionary_history", evo.history[-10:])
    print(f"      evolutionary: {len(evo_cands)} unique elites, "
          f"best score {evo_cands[0][1]:.4f}" if evo_cands else "      evolutionary: none")

    vae_cands: list[tuple[str, float]] = []
    if gcfg.get("vae", {}).get("enabled", True) and dev.get("torch"):
        vae = SequenceVAE(seed=seed, max_len=int(gcfg.get("vae", {}).get("max_len", 48)))
        vae.fit(train_pos, epochs=int(gcfg.get("vae", {}).get("epochs", 120)))
        samples = list({s for s in vae.sample(int(gcfg.get("vae", {}).get("n_samples", 600)))})
        if samples:
            sc = score_fn(samples)
            vae_cands = sorted(zip(samples, sc.tolist()), key=lambda kv: -kv[1])
        run.record("vae_history", vae.history[-10:])
        print(f"      vae: {len(vae_cands)} unique samples")
    else:
        run.note("VAE generator skipped (torch unavailable or disabled)")

    # ---- filter ------------------------------------------------------------------
    print("[6/6] filtering candidates")
    checker = amp_filters.IdentityChecker(train_pos)
    rows = []
    for source, cands in (("evolutionary", evo_cands), ("vae", vae_cands)):
        batch = cands[: int(gcfg.get("filter_top_n", 400))]
        if not batch:
            continue
        seqs_b = [s for s, _ in batch]
        # Report the raw classifier probability, not the novelty-adjusted search
        # fitness -- the fitness is an internal objective and would be
        # misleading in a results table.
        probs = classifier_prob(seqs_b)
        for (seq, fitness), prob in zip(batch, probs):
            rec = amp_filters.evaluate(seq, identity_checker=checker)
            rec["source"] = source
            rec["classifier_score"] = round(float(prob), 4)
            rec["search_fitness"] = round(float(fitness), 4)
            rec["kmer_novelty"] = round(float(novelty_index.novelty(seq)), 4)
            rows.append(rec)

    passed = [r for r in rows if r["passes_all_filters"]]
    passed.sort(key=lambda r: -r["classifier_score"])

    # Diversity-aware selection. Ranking by score alone returned a top-50 that
    # was really four or five motif families -- ranks 1, 3, 5 and 6 of the first
    # run were all single-residue variants of KWHWRWVM... Fifty near-copies of
    # one peptide is one hypothesis, not fifty, so candidates are accepted
    # greedily only while they stay below max_mutual_identity against everything
    # already accepted.
    max_mutual = float(gcfg.get("max_mutual_identity", 0.6))
    from ..models.align import identity as pair_identity
    top: list[dict] = []
    for r in passed:
        if len(top) >= args.top:
            break
        if all(pair_identity(r["sequence"], s["sequence"]) <= max_mutual for s in top):
            top.append(r)
    run.record("diversity_selection", {
        "max_mutual_identity": max_mutual,
        "passed_filters": len(passed),
        "selected_after_diversity": len(top),
        "note": ("candidates dropped here were filter-clean but too similar to a "
                 "higher-scoring candidate already selected"),
    })

    comparison = {}
    for source in ("evolutionary", "vae"):
        sub = [r for r in rows if r["source"] == source]
        sp = [r for r in sub if r["passes_all_filters"]]
        comparison[source] = {
            "generated": len(sub),
            "passed_all_filters": len(sp),
            "pass_rate": round(len(sp) / len(sub), 4) if sub else None,
            "mean_classifier_score": round(float(np.mean([r["classifier_score"]
                                                          for r in sub])), 4) if sub else None,
            "mean_identity_to_training": round(float(np.mean(
                [r["max_identity_to_training"] for r in sub])), 4) if sub else None,
            "in_top_n": sum(1 for r in top if r["source"] == source),
        }
    run.record("generator_comparison", comparison)
    run.record("filter_failure_counts", {
        k: sum(1 for r in rows if k in r["failed_filters"])
        for k in (rows[0]["checks"] if rows else {})})
    run.record("n_candidates_reported", len(top))
    print(f"      {len(rows)} scored -> {len(passed)} passed -> reporting {len(top)}")
    for s, c in comparison.items():
        print(f"        {s:14s} pass_rate={c['pass_rate']} in_top={c['in_top_n']}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    out_csv = REPORTS / "amp_candidates.csv"
    cols = ["rank", "source", "sequence", "length", "classifier_score",
            "kmer_novelty", "search_fitness", "net_charge",
            "gravy", "hydrophobic_moment", "isoelectric_point", "frac_hydrophobic",
            "n_cys", "max_homopolymer_run", "hemolysis_proxy_UNVALIDATED",
            "max_identity_to_training", "nearest_training_amp", "boman_index"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        for line in CAVEAT_HEADER:
            fh.write(line + "\n")
        fh.write(f"# run_id: {run.run_id}\n")
        fh.write(f"# scoring model: {best_key} (cluster-split val PR-AUC {best_pr:.4f})\n#\n")
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(top, 1):
            w.writerow({**r, "rank": i})
    print(f"      wrote {out_csv}")
    run.record("candidates_csv", rel(out_csv))

    from .artifacts import save_bundle
    paths = save_bundle({
        "task": "amp", "run_id": run.run_id, "model_key": best_key,
        "features": best_X, "dipeptides": True,
        "test_metrics_cluster_split": results["cluster"][best_key]["test"],
        "positive_fraction_in_training": prov["positive_fraction"],
        "esm": run.payload["provenance"].get("esm"),
        "sklearn_model": best_model,
    }, run.dir, "amp")
    run.record("serving_bundle", [rel(p) for p in paths])

    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
