"""Interpretable rule-based churn score. Used as (1) the baseline and (2) the serving fallback.

Needs only raw fields, no fitted artifact, so it keeps working if the model file is
missing or corrupt. Rules come from simple churn-rate profiling of the TRAIN partition
(newer accounts, low engagement, higher price, many support tickets churn more).
"""
import numpy as np
import pandas as pd

RULE_THRESHOLD = 0.5  # score >= 0.5  <=> 3+ risk points


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    g = lambda c, d=0: pd.to_numeric(df.get(c, pd.Series(d, index=df.index)), errors="coerce").fillna(d)
    sub = df.get("SubscriptionType", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    pts = (
        (g("AccountAge", 60) < 24).astype(int)
        + (g("MonthlyCharges", 12) > 15).astype(int)
        + (g("ViewingHoursPerWeek", 20) < 10).astype(int)
        + (g("AverageViewingDuration", 90) < 45).astype(int)
        + (g("ContentDownloadsPerMonth", 25) < 10).astype(int)
        + (g("SupportTicketsPerMonth", 4) >= 7).astype(int)
        + (sub == "basic").astype(int)
    )
    return (pts / 6.0).clip(0, 1).to_numpy(dtype=float)
