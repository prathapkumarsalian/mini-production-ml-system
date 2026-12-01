"""Concurrent load test: throughput and latency percentiles UNDER LOAD.

In-process mode (default, no server needed): N worker threads share one ChurnScorer
(as one API worker process would) and fire requests back-to-back for a fixed duration.
HTTP mode (--url): the same load is sent to a running API, e.g.
    uvicorn serving.api:app --port 8000 --workers 4
    python -m serving.load_test --url http://localhost:8000
Usage: python -m serving.load_test [--duration 10] [--concurrency 1 4 8 16] [--batch 1 100]
Writes reports/load_test.json.
"""
from __future__ import annotations
import argparse, json, logging, os, platform, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.config import REPORT_DIR, TARGET
from src.data_pipeline import load_raw, stratified_split


def run_level(call, payloads, concurrency, duration):
    lat, errors, records = [], 0, 0
    lock = threading.Lock(); stop = time.perf_counter() + duration

    def worker(seed):
        nonlocal errors, records
        rng = np.random.default_rng(seed); my_lat, my_err, my_rec = [], 0, 0
        while time.perf_counter() < stop:
            body = payloads[rng.integers(len(payloads))]
            t = time.perf_counter()
            try:
                n = call(body); my_rec += n
            except Exception:
                my_err += 1
            my_lat.append(time.perf_counter() - t)
        with lock:
            lat.extend(my_lat); errors += my_err; records += my_rec

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(worker, range(concurrency)))
    wall = time.perf_counter() - t0
    a = np.asarray(lat) * 1e3
    return {"concurrency": concurrency, "requests": len(lat), "errors": errors,
            "requests_per_s": round(len(lat) / wall, 1), "records_per_s": round(records / wall, 0),
            "p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="base URL of a running API; omit for in-process mode")
    ap.add_argument("--duration", type=float, default=10)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 100])
    a = ap.parse_args()
    logging.disable(logging.INFO)
    _, _, test = stratified_split(load_raw())
    pool = test.drop(columns=[TARGET]).reset_index(drop=True)

    if a.url:
        import requests
        session = requests.Session()
        def make_call(_):
            def call(recs):
                r = session.post(a.url.rstrip("/") + "/predict", json=recs, timeout=30); r.raise_for_status()
                return len(recs)
            return call
        to_payload = lambda df: json.loads(df.to_json(orient="records"))
    else:
        from serving.inference import ChurnScorer
        scorer = ChurnScorer()
        def make_call(_):
            return lambda df: len(scorer.score(df))
        to_payload = lambda df: df

    res = {"mode": "http " + a.url if a.url else "in-process (shared ChurnScorer, threads)",
           "env": {"python": platform.python_version(), "cpu_count": os.cpu_count(), "machine": platform.machine()},
           "duration_s_per_level": a.duration, "levels": []}
    for b in a.batch:
        payloads = [to_payload(pool.sample(b, random_state=i).reset_index(drop=True)) for i in range(50)]
        call = make_call(b)
        call(payloads[0])  # warm-up
        for c in a.concurrency:
            r = {"batch_size": b, **run_level(call, payloads, c, a.duration)}
            res["levels"].append(r)
            print(f"batch {b:4d}  concurrency {c:3d}  {r['requests_per_s']:8.1f} req/s  {r['records_per_s']:9.0f} rec/s  "
                  f"p50 {r['p50_ms']:7.2f}  p95 {r['p95_ms']:7.2f}  p99 {r['p99_ms']:7.2f} ms  errors {r['errors']}")
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "load_test.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
