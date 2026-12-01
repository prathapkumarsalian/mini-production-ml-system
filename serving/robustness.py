"""Edge-case and degradation experiments. Usage: python -m serving.robustness"""
from __future__ import annotations
import json, logging, shutil, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import REPORT_DIR, TARGET, ARTIFACT_DIR, NUMERIC_FEATURES
from src.data_pipeline import load_raw, stratified_split
from serving.inference import ChurnScorer
from serving.schemas import validate_frame


def main():
    logging.disable(logging.ERROR)
    _, _, test = stratified_split(load_raw())
    y = test[TARGET].to_numpy(); X = test.drop(columns=[TARGET]).reset_index(drop=True)
    scorer = ChurnScorer(); rng = np.random.default_rng(7)
    rows = []

    def run(name, Xm):
        v, r = validate_frame(Xm)
        s = scorer.score(v) if len(v) else pd.DataFrame()
        keep = v.index
        pr = average_precision_score(y[keep], s.churn_probability) if len(v) else float("nan")
        rows.append({"scenario": name, "pr_auc": pr, "rows_scored": len(v), "rows_rejected": len(r),
                     "mode": s.scoring_mode.iloc[0] if len(s) else "-",
                     "unseen_flagged": int(s.unseen_category.sum()) if len(s) else 0})

    run("Clean test set (reference)", X.copy())
    Xm = X.copy()
    opt = ["ViewingHoursPerWeek", "AverageViewingDuration", "ContentDownloadsPerMonth", "UserRating",
           "SupportTicketsPerMonth"]
    for c in opt:
        Xm.loc[rng.random(len(Xm)) < 0.30, c] = np.nan
    run("30% NaN injected in 5 optional features", Xm)

    Xm = X.copy()
    Xm.loc[rng.random(len(Xm)) < 0.20, "PaymentMethod"] = "crypto wallet"
    Xm.loc[rng.random(len(Xm)) < 0.20, "DeviceRegistered"] = "smart watch"
    run("20% unseen categories (PaymentMethod, DeviceRegistered)", Xm)

    Xm = X.copy(); m = rng.random(len(Xm)) < 0.05
    Xm.loc[m, "MonthlyCharges"] = 950; Xm.loc[m, "SupportTicketsPerMonth"] = 900; Xm.loc[m, "TotalCharges"] = 900_000
    run("5% extreme (valid-range) outliers", Xm)

    Xm = X.copy().astype({"AccountAge": object, "UserRating": object}); m = rng.random(len(Xm)) < 0.02
    Xm.loc[m, "AccountAge"] = "abc"; m2 = rng.random(len(Xm)) < 0.02; Xm.loc[m2, "UserRating"] = 42
    m3 = rng.random(len(Xm)) < 0.01; Xm.loc[m3, "SubscriptionType"] = None
    run("~5% malformed rows (text in numeric, rating=42, missing required)", Xm)

    with tempfile.TemporaryDirectory() as d:
        for f in ARTIFACT_DIR.glob("*.json"):
            shutil.copy(f, d)
        Path(d, "churn_pipeline.joblib").write_bytes(b"corrupted")
        fb = ChurnScorer(d).score(X)
    rows.append({"scenario": "Corrupt model artifact -> heuristic fallback",
                 "pr_auc": average_precision_score(y, fb.churn_probability), "rows_scored": len(fb),
                 "rows_rejected": 0, "mode": fb.scoring_mode.iloc[0]})

    # single-record edge cases through the validator + scorer
    base = {"AccountAge": 30, "MonthlyCharges": 12.0, "SubscriptionType": "Standard"}
    cases = {
        "all optional fields missing": {"CustomerID": "E1", **base},
        "unseen subscription type": {"CustomerID": "E2", **base, "SubscriptionType": "Family"},
        "extreme outlier": {"CustomerID": "E3", "AccountAge": 599, "MonthlyCharges": 999, "SubscriptionType": "Basic",
                            "SupportTicketsPerMonth": 999},
        "negative AccountAge": {"CustomerID": "E4", **base, "AccountAge": -5},
        "text in numeric": {"CustomerID": "E5", **base, "MonthlyCharges": "twelve"},
        "200 viewing hours/week": {"CustomerID": "E6", **base, "ViewingHoursPerWeek": 200},
        "missing CustomerID": {**base},
    }
    single = []
    for k, rec in cases.items():
        df = pd.DataFrame([rec]); 
        if "CustomerID" not in df: df["CustomerID"] = None
        v, r = validate_frame(df)
        if len(v):
            s = scorer.score(v).iloc[0]
            single.append({"case": k, "outcome": f"scored p={s.churn_probability:.3f} ({s.risk_band}, unseen={s.unseen_category})"})
        else:
            single.append({"case": k, "outcome": "rejected: " + r.reject_reason.iloc[0]})
    out = {"batch_scenarios": rows, "single_record_cases": single}
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "robustness.json").write_text(json.dumps(out, indent=2, default=float))
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.DataFrame(single).to_string(index=False))


if __name__ == "__main__":
    main()
