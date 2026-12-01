"""Drift monitoring: PSI and Kolmogorov-Smirnov against a training reference profile.

Usage: python -m src.monitoring --current data/new_batch.csv [--scores scored.csv]
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ARTIFACT_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALERT_P = 0.01
MISSING_DELTA_WARN = 0.10  # absolute change in a feature's null rate
EPS = 1e-6


def _psi(ref_pct, cur_pct):
    r = np.clip(np.asarray(ref_pct, float), EPS, None); c = np.clip(np.asarray(cur_pct, float), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def build_reference_profile(train: pd.DataFrame, train_scores=None, n_bins=10) -> dict:
    prof = {"numeric": {}, "categorical": {}}
    for c in NUMERIC_FEATURES:
        x = train[c].dropna().to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        cnt, _ = np.histogram(np.clip(x, edges[0], edges[-1]), edges)
        rng = np.random.default_rng(0)
        prof["numeric"][c] = {"edges": edges.tolist(), "pct": (cnt / cnt.sum()).tolist(),
                              "missing_rate": float(train[c].isna().mean()),
                              "sample": rng.choice(x, size=min(2000, len(x)), replace=False).round(4).tolist()}
    for c in CATEGORICAL_FEATURES:
        prof["categorical"][c] = train[c].fillna("missing").value_counts(normalize=True).to_dict()
    if train_scores is not None:
        edges = np.linspace(0, 1, 11)
        cnt, _ = np.histogram(train_scores, edges)
        prof["score"] = {"edges": edges.tolist(), "pct": (cnt / cnt.sum()).tolist(),
                         "mean": float(np.mean(train_scores))}
    return prof


def drift_report(current: pd.DataFrame, ref: dict, scores=None) -> pd.DataFrame:
    rows = []
    for c, r in ref["numeric"].items():
        x = pd.to_numeric(current[c], errors="coerce").dropna().to_numpy(float)
        edges = np.asarray(r["edges"])
        cnt, _ = np.histogram(np.clip(x, edges[0], edges[-1]), edges)
        psi = _psi(r["pct"], cnt / max(cnt.sum(), 1))
        ks = ks_2samp(np.asarray(r["sample"]), x) if len(x) else None
        rows.append({"feature": c, "type": "numeric", "psi": psi,
                     "ks_stat": ks.statistic if ks else np.nan, "ks_p": ks.pvalue if ks else np.nan,
                     "missing_rate_ref": r["missing_rate"],
                     "missing_rate_cur": float(pd.to_numeric(current[c], errors="coerce").isna().mean())})
    for c, r in ref["categorical"].items():
        cur = current[c].fillna("missing").astype(str).str.lower().value_counts(normalize=True).to_dict()
        cats = sorted(set(r) | set(cur))
        psi = _psi([r.get(k, 0) for k in cats], [cur.get(k, 0) for k in cats])
        rows.append({"feature": c, "type": "categorical", "psi": psi, "ks_stat": np.nan, "ks_p": np.nan,
                     "unseen_share": float(sum(v for k, v in cur.items() if k not in r))})
    if scores is not None and "score" in ref:
        edges = np.asarray(ref["score"]["edges"]); cnt, _ = np.histogram(scores, edges)
        rows.append({"feature": "model_score", "type": "prediction",
                     "psi": _psi(ref["score"]["pct"], cnt / max(cnt.sum(), 1)), "ks_stat": np.nan, "ks_p": np.nan})
    rep = pd.DataFrame(rows)
    rep["status"] = np.where(rep.psi >= PSI_ALERT, "ALERT", np.where(rep.psi >= PSI_WARN, "WARN", "OK"))
    ks_flag = (rep.ks_p < KS_ALERT_P) & (rep.ks_stat > 0.1)
    rep.loc[ks_flag & (rep.status == "OK"), "status"] = "WARN"
    if "missing_rate_cur" in rep:
        miss_flag = (rep.missing_rate_cur - rep.missing_rate_ref).abs() > MISSING_DELTA_WARN
        rep.loc[miss_flag & (rep.status == "OK"), "status"] = "WARN"
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True)
    ap.add_argument("--scores", help="scored CSV with churn_probability column")
    ap.add_argument("--out", default="reports/drift_report.csv")
    a = ap.parse_args()
    ref = json.loads((ARTIFACT_DIR / "reference_profile.json").read_text())
    cur = pd.read_csv(a.current)
    sc = pd.read_csv(a.scores)["churn_probability"].to_numpy() if a.scores else None
    rep = drift_report(cur, ref, sc)
    rep.to_csv(a.out, index=False)
    print(rep.round(4).to_string(index=False))
    n_alert = int((rep.status == "ALERT").sum())
    print(f"\n{n_alert} feature(s) in ALERT -> {'TRIGGER RETRAINING REVIEW' if n_alert else 'no action'}")
