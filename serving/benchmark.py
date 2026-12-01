"""Empirical latency / throughput profiling.

Usage: python -m serving.benchmark [--repeats 1000]
Writes reports/benchmark.json.
"""
from __future__ import annotations
import argparse, json, logging, os, platform, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import REPORT_DIR, TARGET
from src.data_pipeline import load_raw, stratified_split
from serving.inference import ChurnScorer
from serving import app as batch_app


def pct(a):
    a = np.asarray(a) * 1e3
    return {"p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3), "mean_ms": round(float(a.mean()), 3),
            "max_ms": round(float(a.max()), 3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=1000)
    a = ap.parse_args()
    logging.disable(logging.INFO)
    _, _, test = stratified_split(load_raw())
    pool = test.drop(columns=[TARGET]).reset_index(drop=True)
    scorer = ChurnScorer()
    res = {"env": {"python": platform.python_version(), "cpu_count": os.cpu_count(), "machine": platform.machine()}}

    for _ in range(20):  # warm-up
        scorer.score(pool.iloc[[0]])
    rng = np.random.default_rng(0)
    lat = []
    for i in rng.integers(0, len(pool), a.repeats):
        t = time.perf_counter(); scorer.score(pool.iloc[[i]]); lat.append(time.perf_counter() - t)
    res["single_record_latency"] = {"repeats": a.repeats, **pct(lat)}

    thr = []
    for n in [100, 1_000, 10_000, 100_000]:
        df = pool.sample(n, replace=n > len(pool), random_state=1).reset_index(drop=True)
        times = []
        for _ in range(5 if n <= 10_000 else 3):
            t = time.perf_counter(); scorer.score(df); times.append(time.perf_counter() - t)
        med = float(np.median(times))
        thr.append({"batch_size": n, "median_s": round(med, 4), "records_per_s": round(n / med, 0),
                    "ms_per_1k": round(med / n * 1e6, 3)})
    res["vectorised_throughput"] = thr

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "batch.csv"
        pool.sample(100_000, replace=True, random_state=2).to_csv(src, index=False)
        runs = [batch_app.run(src, Path(d) / "scored.csv") for _ in range(3)]
    best = sorted(runs, key=lambda r: r["elapsed_s"])[1]
    res["end_to_end_cli_100k"] = {"rows": best["rows_in"], "elapsed_s": best["elapsed_s"],
                                  "records_per_s": best["records_per_s"],
                                  "note": "includes CSV read, schema validation, scoring and CSV write (median of 3)"}
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
