"""Batch scoring entrypoint (production-style CLI).

Usage:
  python -m serving.app --input data/inference_batch.csv --output outputs/scored.csv

Reads unseen records, validates them against the schema, quarantines malformed rows,
scores valid rows in one vectorised call, writes outputs keyed by CustomerID, and logs
an execution summary (rows in/out/rejected, fallback count, throughput).
Exit codes: 0 ok, 1 fatal input error, 2 completed in degraded (fallback) mode.
"""
from __future__ import annotations
import argparse, json, logging, sys, time
from pathlib import Path

import pandas as pd

from serving.inference import ChurnScorer
from serving.schemas import validate_frame


def run(input_path, output_path, artifact_dir=None, chunk_size=50_000, log=None):
    log = log or logging.getLogger("predict_batch")
    t0 = time.perf_counter()
    scorer = ChurnScorer(artifact_dir) if artifact_dir else ChurnScorer()
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    reject_path = output_path.with_name(output_path.stem + "_rejected.csv")
    n_in = n_ok = n_rej = n_fb = 0
    first = True
    for chunk in pd.read_csv(input_path, chunksize=chunk_size, dtype={"CustomerID": str}):
        n_in += len(chunk)
        valid, rejected = validate_frame(chunk)
        if len(rejected):
            rejected.to_csv(reject_path, mode="w" if n_rej == 0 else "a", header=n_rej == 0, index=False)
            n_rej += len(rejected)
        if len(valid):
            scored = scorer.score(valid)
            n_fb += int((scored.scoring_mode != "model").sum())
            scored.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
            first = False; n_ok += len(scored)
    elapsed = time.perf_counter() - t0
    summary = {"input": str(input_path), "output": str(output_path), "rows_in": n_in, "rows_scored": n_ok,
               "rows_rejected": n_rej, "rows_fallback": n_fb, "model_healthy": scorer.healthy,
               "elapsed_s": round(elapsed, 4), "records_per_s": round(n_in / elapsed, 1) if elapsed else None}
    log.info("batch summary %s", json.dumps(summary))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Churn batch scorer")
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--artifacts", default=None); ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--log-file", default=None)
    a = ap.parse_args(argv)
    if a.log_file:
        Path(a.log_file).parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler()] + ([logging.FileHandler(a.log_file)] if a.log_file else [])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", handlers=handlers)
    try:
        s = run(a.input, a.output, a.artifacts, a.chunk_size)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        logging.getLogger("predict_batch").error("fatal input error: %s", exc)
        return 1
    return 2 if s["rows_fallback"] else 0


if __name__ == "__main__":
    sys.exit(main())
