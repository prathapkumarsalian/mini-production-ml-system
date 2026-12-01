"""Input/output schemas.

`validate_records` is a dependency-free validator used by the batch CLI and tests.
The Pydantic models below mirror the same contract for the FastAPI online path
(serving/api.py); they are only defined when pydantic is installed.
"""
from __future__ import annotations
import math
from typing import Any

import pandas as pd

# field -> (kind, required, min, max)
FIELD_SPEC: dict[str, tuple[str, bool, float | None, float | None]] = {
    "CustomerID": ("str", True, None, None),
    "AccountAge": ("num", True, 0, 600),                 # months
    "MonthlyCharges": ("num", True, 0, 1_000),
    "TotalCharges": ("num", False, 0, 1_000_000),
    "ViewingHoursPerWeek": ("num", False, 0, 168),       # cannot exceed hours in a week
    "AverageViewingDuration": ("num", False, 0, 1_440),  # minutes per session, max one day
    "ContentDownloadsPerMonth": ("num", False, 0, 10_000),
    "UserRating": ("num", False, 1, 5),
    "SupportTicketsPerMonth": ("num", False, 0, 1_000),
    "WatchlistSize": ("num", False, 0, 10_000),
    "SubscriptionType": ("str", True, None, None),
    "PaymentMethod": ("str", False, None, None),
    "ContentType": ("str", False, None, None),
    "DeviceRegistered": ("str", False, None, None),
    "GenrePreference": ("str", False, None, None),
    "PaperlessBilling": ("str", False, None, None),
    "MultiDeviceAccess": ("str", False, None, None),
    "ParentalControl": ("str", False, None, None),
    "SubtitlesEnabled": ("str", False, None, None),
}


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() == "")


def validate_record(rec: dict) -> list[str]:
    """Return a list of human-readable errors; empty list == valid.

    Hard-rejects: missing required fields, non-numeric numbers, physically impossible
    values (negative AccountAge, UserRating > 5, >168 viewing hours/week). Optional fields may be missing (imputed).
    Unknown categories are ACCEPTED (one-hot encoder ignores them) but flagged downstream.
    """
    errs = []
    for f, (kind, req, lo, hi) in FIELD_SPEC.items():
        v = rec.get(f)
        if _is_missing(v):
            if req:
                errs.append(f"{f}: required field missing")
            continue
        if kind == "num":
            try:
                x = float(v)
            except (TypeError, ValueError):
                errs.append(f"{f}: not numeric ({v!r})"); continue
            if math.isinf(x) or math.isnan(x):
                errs.append(f"{f}: non-finite value"); continue
            if lo is not None and x < lo or hi is not None and x > hi:
                errs.append(f"{f}: {x} outside allowed range [{lo}, {hi}]")
        elif not isinstance(v, str):
            errs.append(f"{f}: expected string, got {type(v).__name__}")
    return errs


def validate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a raw frame into (valid_rows, rejected_rows_with_reason)."""
    missing_cols = [f for f, s in FIELD_SPEC.items() if s[1] and f not in df.columns]
    if missing_cols:
        raise ValueError(f"input is missing required columns: {missing_cols}")
    errors = [validate_record(r) for r in df.to_dict(orient="records")]
    bad = pd.Series([bool(e) for e in errors], index=df.index)
    rejected = df[bad].copy()
    rejected["reject_reason"] = ["; ".join(e) for e in errors if e]
    return df[~bad].copy(), rejected


try:  # Pydantic contract for the online API path
    from pydantic import BaseModel, Field
    from typing import Literal, Optional

    class CustomerFeatures(BaseModel):
        CustomerID: str = Field(min_length=1)
        AccountAge: float = Field(ge=0, le=600)
        MonthlyCharges: float = Field(ge=0, le=1_000)
        TotalCharges: Optional[float] = Field(default=None, ge=0, le=1_000_000)
        ViewingHoursPerWeek: Optional[float] = Field(default=None, ge=0, le=168)
        AverageViewingDuration: Optional[float] = Field(default=None, ge=0, le=1_440)
        ContentDownloadsPerMonth: Optional[float] = Field(default=None, ge=0)
        UserRating: Optional[float] = Field(default=None, ge=1, le=5)
        SupportTicketsPerMonth: Optional[float] = Field(default=None, ge=0)
        WatchlistSize: Optional[float] = Field(default=None, ge=0)
        SubscriptionType: str
        PaymentMethod: Optional[str] = None
        ContentType: Optional[str] = None
        DeviceRegistered: Optional[str] = None
        GenrePreference: Optional[str] = None
        PaperlessBilling: Optional[str] = None
        MultiDeviceAccess: Optional[str] = None
        ParentalControl: Optional[str] = None
        SubtitlesEnabled: Optional[str] = None

    class PredictionOut(BaseModel):
        CustomerID: str
        churn_probability: float
        churn_flag: int
        risk_band: Literal["low", "medium", "high"]
        scoring_mode: Literal["model", "fallback_heuristic"]
        model_version: str
except ImportError:  # pragma: no cover - pydantic optional for the batch path
    CustomerFeatures = PredictionOut = None
