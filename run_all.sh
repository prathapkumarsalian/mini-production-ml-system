#!/usr/bin/env bash
# Reproduces every number in the report end to end.
set -euo pipefail
# 1. data: download train.csv + test.csv from Kaggle 
python -m src.train                               #  split, preprocess, baselines, model, artifacts, metrics
python -m src.leakage_audit                       #  automated leakage audit (8 checks)
python -m unittest discover -s tests -t . -v      #  tests
python -m src.business_cost                       #  campaign economics / cost-optimal threshold
python -m src.make_inference_batch                #  unseen batch file for the CLI demo
python -m serving.app --input data/inference_batch.csv --output outputs/scored.csv --log-file outputs/batch.log
python -m serving.robustness                      #  edge cases + fallback
python -m src.drift_demo                          #  drift monitoring
python -m serving.benchmark                       #  latency / throughput
python -m serving.load_test                       #  concurrent load test
python reports/make_figures.py                    #  report figures
