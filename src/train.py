"""Model fitting, validation-based model selection, threshold tuning & artifact export.

Usage: python -m src.train
"""
from __future__ import annotations
import itertools, json, logging, time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.config import (ARTIFACT_DIR, REPORT_DIR, FIG_DIR, FEATURES, NUMERIC_FEATURES,
                        CATEGORICAL_FEATURES, BINARY_FEATURES, RANDOM_STATE, MODEL_VERSION,
                        VAL_SIZE, TEST_SIZE, EXCLUDED_COLUMNS)
from src.data_pipeline import load_raw, stratified_split, xy, build_preprocessor
from src.evaluate import evaluate, tune_threshold, plot_pr_curves, plot_confusion
from src.heuristics import heuristic_score, RULE_THRESHOLD
from src.monitoring import build_reference_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def make_logreg(C=1.0):
    return Pipeline([("prep", build_preprocessor()),
                     ("model", LogisticRegression(class_weight="balanced", max_iter=2000, C=C))])


def make_gbm(**kw):
    return Pipeline([("prep", build_preprocessor()),
                     ("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE,
                                                              early_stopping=False, **kw))])


def main():
    df = load_raw()
    train, val, test = stratified_split(df)
    Xtr, ytr = xy(train); Xva, yva = xy(val); Xte, yte = xy(test)
    results, curves = {}, {}

    # Baseline 1: heuristic rule (no learning)
    p = heuristic_score(Xte)
    results["Heuristic rule"] = evaluate(yte, p, RULE_THRESHOLD); curves["Heuristic rule"] = (yte, p)

    # Candidate 1: class-weighted logistic regression (C chosen on VALIDATION PR-AUC)
    lr_search = []
    for C in [0.1, 1.0, 10.0]:
        m = make_logreg(C).fit(Xtr, ytr)
        lr_search.append({"C": C, "val_pr_auc": evaluate(yva, m.predict_proba(Xva)[:, 1], 0.5)["pr_auc"]})
    best_C = max(lr_search, key=lambda r: r["val_pr_auc"])["C"]
    lr = make_logreg(best_C).fit(Xtr, ytr)
    pv_lr = lr.predict_proba(Xva)[:, 1]
    thr_lr = tune_threshold(yva, pv_lr)
    val_lr = evaluate(yva, pv_lr, thr_lr)
    p = lr.predict_proba(Xte)[:, 1]
    results["Logistic regression (weighted)"] = evaluate(yte, p, thr_lr); curves["Logistic regression (weighted)"] = (yte, p)

    # Candidate 2: class-weighted HistGradientBoosting, small grid selected on VALIDATION PR-AUC
    grid = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "max_iter": [200, 400],
            "l2_regularization": [0.0, 1.0]}
    search = []
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        m = make_gbm(**params).fit(Xtr, ytr)
        pv = m.predict_proba(Xva)[:, 1]
        ev = evaluate(yva, pv, tune_threshold(yva, pv))
        search.append({**params, "val_pr_auc": ev["pr_auc"], "val_f1": ev["f1_churn"]})
        log.info("grid %s -> val PR-AUC %.4f", params, ev["pr_auc"])
    best = max(search, key=lambda r: r["val_pr_auc"])
    best_params = {k: best[k] for k in grid}
    log.info("best params %s", best_params)
    gbm = make_gbm(**best_params).fit(Xtr, ytr)
    pv_gbm = gbm.predict_proba(Xva)[:, 1]
    thr_gbm = tune_threshold(yva, pv_gbm)
    val_gbm = evaluate(yva, pv_gbm, thr_gbm)
    p = gbm.predict_proba(Xte)[:, 1]
    results["HistGradientBoosting (weighted)"] = evaluate(yte, p, thr_gbm)
    curves["HistGradientBoosting (weighted)"] = (yte, p)

    # Champion = higher VALIDATION PR-AUC (test set is never used for selection)
    if val_lr["pr_auc"] >= val_gbm["pr_auc"]:
        champ_name, champ, thr, val_metrics = "Logistic regression (weighted)", lr, thr_lr, val_lr
        challenger = gbm
        model_type, champ_params = "LogisticRegression", {"C": best_C, "class_weight": "balanced"}
        unw = Pipeline([("prep", build_preprocessor()),
                        ("model", LogisticRegression(max_iter=2000, C=best_C))])
    else:
        champ_name, champ, thr, val_metrics = "HistGradientBoosting (weighted)", gbm, thr_gbm, val_gbm
        challenger = lr
        model_type, champ_params = "HistGradientBoostingClassifier", best_params
        unw = Pipeline([("prep", build_preprocessor()),
                        ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=False,
                                                                 **best_params))])
    log.info("champion: %s (val PR-AUC LR=%.4f HGB=%.4f)", champ_name, val_lr["pr_auc"], val_gbm["pr_auc"])
    t0 = time.perf_counter()
    champ = clone(champ).fit(Xtr, ytr)
    fit_seconds = time.perf_counter() - t0

    # Ablation: champion WITHOUT class weighting and with default 0.5 threshold
    pu = unw.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    results["Champion unweighted, thr=0.5 (ablation)"] = evaluate(yte, pu, 0.5)
    gbm = champ  # keep downstream names

    # ---- export artifacts ----
    ARTIFACT_DIR.mkdir(exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(gbm, ARTIFACT_DIR / "churn_pipeline.joblib", compress=3)
    joblib.dump(challenger, ARTIFACT_DIR / "challenger_model.joblib", compress=3)
    ref = build_reference_profile(train, gbm.predict_proba(Xtr)[:, 1])
    (ARTIFACT_DIR / "reference_profile.json").write_text(json.dumps(ref, indent=2))
    meta = {
        "model_version": MODEL_VERSION, "model_type": model_type, "champion": champ_name,
        "trained_at": pd.Timestamp.now('UTC').isoformat(), "sklearn_version": sklearn.__version__,
        "features": FEATURES, "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES, "binary_features": BINARY_FEATURES,
        "known_categories": {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "decision_threshold": thr, "best_params": champ_params, "fit_seconds": fit_seconds,
        "train_prior": float(ytr.mean()),
        "excluded_columns": EXCLUDED_COLUMNS,
        "split": {"method": "stratified random on Churn, unique CustomerID",
                  "fractions": [1 - VAL_SIZE - TEST_SIZE, VAL_SIZE, TEST_SIZE],
                  "n_train": len(train), "n_val": len(val), "n_test": len(test),
                  "pos_rate": {"train": float(ytr.mean()), "val": float(yva.mean()), "test": float(yte.mean())}},
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    REPORT_DIR.mkdir(exist_ok=True)
    out = {"test": results, "val_best": val_metrics, "champion": champ_name,
           "val_candidates": {"Logistic regression (weighted)": val_lr, "HistGradientBoosting (weighted)": val_gbm},
           "lr_search": lr_search, "best_C": best_C, "grid_search": search, "best_params": best_params,
           "split": meta["split"]}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    plot_pr_curves(curves, float(yte.mean()), FIG_DIR / "pr_curves.png")
    plot_confusion(results[champ_name]["confusion_matrix"], FIG_DIR / "confusion_champion.png",
                   f"Champion (LogReg) on test, thr={thr:.3f}" if model_type == "LogisticRegression" else f"Champion (HGB) on test, thr={thr:.3f}")
    for k, v in results.items():
        log.info("%-38s PR-AUC=%.3f ROC=%.3f F1=%.3f F1-macro=%.3f R@P50=%.3f", k, v["pr_auc"], v["roc_auc"],
                 v["f1_churn"], v["f1_macro"], v["recall_at_p50"])


if __name__ == "__main__":
    main()
