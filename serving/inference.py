"""Model loading and vectorised scoring with graceful degradation."""
from __future__ import annotations
import json, logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_DIR
from src.heuristics import heuristic_score, RULE_THRESHOLD

log = logging.getLogger("inference")


class ChurnScorer:
    """Loads the serialized pipeline once; scores DataFrames in a single vectorised call.

    If the artifact cannot be loaded or scoring raises, it degrades to the rule-based
    heuristic and labels every affected output row with scoring_mode=fallback_heuristic.
    """

    def __init__(self, artifact_dir: Path | str = ARTIFACT_DIR):
        artifact_dir = Path(artifact_dir)
        self.model, self.meta = None, {"model_version": "unavailable", "decision_threshold": 0.5}
        try:
            self.meta = json.loads((artifact_dir / "metadata.json").read_text())
            self.model = joblib.load(artifact_dir / "churn_pipeline.joblib")
            log.info("loaded model v%s", self.meta["model_version"])
        except Exception as exc:  # missing / corrupt artifact
            log.error("model load failed, running in FALLBACK mode: %s", exc)
        self.threshold = float(self.meta.get("decision_threshold", 0.5))
        self.features = self.meta.get("features")
        self.known = self.meta.get("known_categories", {})

    @property
    def healthy(self) -> bool:
        return self.model is not None

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.reindex(columns=self.features).copy()
        for c in self.meta.get("categorical_features", []):
            X[c] = X[c].astype("string").str.strip().str.lower().astype(object).where(X[c].notna(), np.nan)
        for c in self.meta.get("numeric_features", []) + self.meta.get("binary_features", []):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def unseen_categories(self, df: pd.DataFrame) -> pd.Series:
        flags = pd.Series(False, index=df.index)
        for c, cats in self.known.items():
            if c in df:
                v = df[c].astype("string").str.strip().str.lower()
                flags |= v.notna() & ~v.isin(cats)
        return flags

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        mode = "model"
        try:
            if self.model is None:
                raise RuntimeError("model not loaded")
            proba = self.model.predict_proba(self._prepare(df))[:, 1]
            if not np.all(np.isfinite(proba)):
                raise ValueError("non-finite model output")
            thr = self.threshold
        except Exception as exc:
            log.error("model scoring failed (%s); using heuristic fallback for %d rows", exc, len(df))
            proba, thr, mode = heuristic_score(df), RULE_THRESHOLD, "fallback_heuristic"
        out = pd.DataFrame({
            "CustomerID": df["CustomerID"].to_numpy(),
            "churn_probability": np.round(proba, 6),
            "churn_flag": (proba >= thr).astype(int),
        })
        out["risk_band"] = np.select([proba >= thr, proba >= thr / 2], ["high", "medium"], "low")
        out["scoring_mode"] = mode
        out["unseen_category"] = self.unseen_categories(df).to_numpy().astype(int)
        out["model_version"] = self.meta.get("model_version", "unavailable") if mode == "model" else "heuristic-1"
        return out
