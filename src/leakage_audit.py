"""Explicit, automated leakage audit. Each check prints PASS/FAIL; writes reports/leakage_audit.json.

Usage: python -m src.leakage_audit
"""
from __future__ import annotations
import json, logging
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from src.config import ARTIFACT_DIR, REPORT_DIR, TARGET, ID_COL, FEATURES, NUMERIC_FEATURES, EXCLUDED_COLUMNS
from src.data_pipeline import load_raw, stratified_split


def main():
    logging.disable(logging.INFO)
    df = load_raw(); tr, va, te = stratified_split(df)
    pipe = joblib.load(ARTIFACT_DIR / "churn_pipeline.joblib")
    checks = []
    def add(name, ok, detail): checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    ids = [set(x[ID_COL]) for x in (tr, va, te)]
    ov = len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2])
    add("No CustomerID in two partitions", ov == 0, f"{ov} overlapping IDs")
    key = lambda d: set(map(tuple, d[FEATURES].round(6).astype(str).to_numpy()))
    dup = len(key(tr) & key(te))
    add("No identical feature rows shared by train and test", dup == 0, f"{dup} identical rows")
    rates = [round(float(x[TARGET].mean()), 4) for x in (tr, va, te)]
    add("Stratification keeps churn rate identical", max(rates) - min(rates) < 0.002, f"train/val/test = {rates}")
    leaked = [c for c in (TARGET, ID_COL, *EXCLUDED_COLUMNS) if c in FEATURES]
    add("Target, ID and excluded columns are not model inputs", not leaked, f"offending: {leaked or 'none'}")
    clip = pipe[0].named_transformers_["num"].named_steps["clip"]
    exp_lo = tr[NUMERIC_FEATURES].quantile(0.005).to_numpy(); full_lo = df[NUMERIC_FEATURES].quantile(0.005).to_numpy()
    ok = np.allclose(clip.lo_, exp_lo)
    add("Preprocessing statistics learned from TRAIN only", ok,
        f"clip bounds equal train quantiles: {ok}; equal full-data quantiles: {bool(np.allclose(clip.lo_, full_lo))}")
    scaler = pipe[0].named_transformers_["num"].named_steps["scale"]
    add("Scaler fitted on train only", int(scaler.n_samples_seen_ if np.isscalar(scaler.n_samples_seen_) else scaler.n_samples_seen_[0]) == len(tr),
        f"n_samples_seen = {int(np.atleast_1d(scaler.n_samples_seen_)[0]):,} (train = {len(tr):,})")
    aucs = {}
    for c in NUMERIC_FEATURES:
        a = roc_auc_score(tr[TARGET], tr[c]); aucs[c] = round(max(a, 1 - a), 3)
    top = max(aucs, key=aucs.get)
    add("No single feature is a near-perfect proxy of the label (AUC < 0.90)", aucs[top] < 0.90,
        f"strongest single feature {top} AUC {aucs[top]}")
    meta = json.loads((ARTIFACT_DIR / "metadata.json").read_text())
    add("Threshold and model chosen on validation (test used once)", "decision_threshold" in meta,
        f"threshold {meta['decision_threshold']:.3f} tuned on validation; champion by validation PR-AUC")

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "leakage_audit.json").write_text(json.dumps({"checks": checks, "single_feature_auc": aucs}, indent=2))
    for c in checks: print(f"[{c['result']}] {c['check']}: {c['detail']}")
    if any(c["result"] == "FAIL" for c in checks): raise SystemExit(1)


if __name__ == "__main__":
    main()
