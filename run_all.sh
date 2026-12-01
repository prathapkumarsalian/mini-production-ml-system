#!/usr/bin/env bash
# Reproduces every number in the report end to end.
set -euo pipefail
# 1. data: download train.csv + test.csv from Kaggle (safrin03) into data/  (see README)
python -m src.train                               # 2. split, preprocess, baselines, model, artifacts, metrics
python -m src.leakage_audit                       #    automated leakage audit (8 checks)
python -m unittest discover -s tests -t . -v      # 3. tests
python -m src.business_cost                       #    campaign economics / cost-optimal threshold
python -m src.make_inference_batch                # 4. unseen batch file for the CLI demo
python -m serving.app --input data/inference_batch.csv --output outputs/scored.csv --log-file outputs/batch.log
python -m serving.robustness                      # 5. edge cases + fallback
python -m src.drift_demo                          # 6. drift monitoring
python -m serving.benchmark                       # 7. latency / throughput
python -m serving.load_test                       #    concurrent load test
python reports/make_figures.py                    # 8. report figures
