"""Optional online path: FastAPI service exposing /health and /predict.

Run: uvicorn serving.api:app --port 8000
The batch CLI (serving/app.py) is the primary, benchmarked interface for this use case;
this service reuses the same ChurnScorer and schema contract for on-demand scoring.
"""
from __future__ import annotations
import logging, time
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.inference import ChurnScorer
from serving.schemas import CustomerFeatures, PredictionOut

log = logging.getLogger("api")
app = FastAPI(title="Churn scoring service", version="1.0.0")
scorer = ChurnScorer()


@app.get("/health")
def health():
    return {"status": "ok" if scorer.healthy else "degraded", "model_version": scorer.meta.get("model_version"),
            "mode": "model" if scorer.healthy else "fallback_heuristic"}


@app.post("/predict", response_model=List[PredictionOut])
def predict(records: List[CustomerFeatures]):
    # Malformed payloads are rejected by Pydantic with HTTP 422 before reaching here.
    if not records:
        raise HTTPException(status_code=400, detail="empty payload")
    if len(records) > 10_000:
        raise HTTPException(status_code=413, detail="max 10,000 records per request")
    t0 = time.perf_counter()
    df = pd.DataFrame([r.model_dump() for r in records])
    out = scorer.score(df)
    log.info("scored %d records in %.2f ms", len(df), (time.perf_counter() - t0) * 1e3)
    return out.drop(columns=["unseen_category"]).to_dict(orient="records")
