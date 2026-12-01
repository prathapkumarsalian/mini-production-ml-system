# Mini Production ML System: Subscriber Churn Prediction

End-to-end churn system built on the public
Kaggle dataset **"Predictive Analytics for Customer Churn: Dataset"** (safrin03; originally a Coursera
Data Science Challenge for a video-streaming subscription service). It covers a leak-free stratified split,
train-only preprocessing, class-weighted models with a validation-tuned threshold and validation-based
champion selection, serialized artifacts, a production-style batch scoring CLI (plus an optional FastAPI
service), latency/throughput profiling, robustness tests and PSI/KS drift monitoring.

## Data

Download from https://www.kaggle.com/datasets/safrin03/predictive-analytics-for-customer-churn-dataset
and place the two files here (they are not committed: ~62 MB, Kaggle licence "Other", educational use):

```
data/train.csv   # 243,787 labelled subscribers, 21 columns, Churn rate 18.1%, no missing values
data/test.csv    # 104,480 UNLABELLED subscribers -> used as the unseen production batch
```

Features: 9 numeric (AccountAge, MonthlyCharges, TotalCharges, ViewingHoursPerWeek, AverageViewingDuration,
ContentDownloadsPerMonth, UserRating, SupportTicketsPerMonth, WatchlistSize) and 9 categorical
(SubscriptionType, PaymentMethod, ContentType, DeviceRegistered, GenrePreference, PaperlessBilling,
MultiDeviceAccess, ParentalControl, SubtitlesEnabled). `CustomerID` is the key only; `Gender` is
deliberately excluded as a protected attribute.

Repository: https://github.com/prathapkumarsalian/mini-production-ml-system

## Quickstart

Tested with Python 3.12. `requirements.txt` pins the direct dependencies; `requirements-lock.txt` locks
the complete environment (direct + transitive) used to produce every number in the report.


**Windows (PowerShell, e.g. the VS Code terminal)**
'''sh Windows Powershell
python -m venv .venv 
.\.venv\Scripts\Activate.ps1                # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-lock.txt
.\run_all.ps1                               # same steps as run_all.sh
```

**Linux / macOS**

```bash
python -m venv .venv && source .venv/bin/activate  
pip install -r requirements-lock.txt        # or: pip install -r requirements.txt
./run_all.sh                                # trains, audits, tests, scores, profiles, drift report, figures
```

If an exact pin has no pre-built wheel for your Python version, use `pip install -r requirements.txt`
(or the package names without versions); results are reproducible to the reported precision.

Individual steps:

```bash
python -m src.train                                 # artifacts/*.joblib, metadata.json, reports/metrics.json
python -m src.leakage_audit                         # 8 automated leakage checks -> reports/leakage_audit.json
python -m unittest discover -s tests -t . -v        # 17 unit tests
python -m src.business_cost                         # campaign economics, cost-optimal threshold -> reports/business_cost.json
python -m src.make_inference_batch                  # data/inference_batch.csv (5,000 rows of test.csv + bad rows)
python -m serving.app --input data/inference_batch.csv --output outputs/scored.csv --log-file outputs/batch.log
python -m serving.app --input data/test.csv --output outputs/scored_full.csv     # score all 104,480 unseen rows
python -m serving.robustness                        # edge cases + fallback experiment
python -m src.drift_demo                            # PSI/KS: test.csv vs train, plus a simulated shock
python -m serving.benchmark                         # reports/benchmark.json (latency percentiles, throughput)
python -m serving.load_test                         # concurrent load test -> reports/load_test.json
python -m serving.load_test --url http://localhost:8000   # same load against the running API
```

Batch CLI exit codes: `0` success, `1` fatal input error, `2` completed in degraded (fallback) mode.
Outputs: `outputs/scored.csv` (CustomerID, churn_probability, churn_flag, risk_band, scoring_mode,
unseen_category, model_version) and `outputs/scored_rejected.csv` (malformed rows + reason).

### Optional online API

```bash
pip install -r requirements-api.txt
uvicorn serving.api:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '[{"CustomerID":"C1","AccountAge":6,"MonthlyCharges":17.5,"SubscriptionType":"Basic","PaymentMethod":"Electronic check"}]'
```
PowerShell:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" `
  -Body '[{"CustomerID":"C1","AccountAge":6,"MonthlyCharges":17.5,"SubscriptionType":"Basic","PaymentMethod":"Electronic check"}]'
```

Interactive docs: http://localhost:8000/docs

### Docker (optional)

```bash
docker build -t churn-batch . && docker run --rm -v $PWD/data:/app/data -v $PWD/outputs:/app/outputs churn-batch
```

## Results (held-out stratified test set, n = 36,569, churn rate 18.1%)

| Model | PR-AUC | ROC-AUC | F1 (churn) | F1-macro | Recall@P>=0.5 | Threshold |
|---|---|---|---|---|---|---|
| Heuristic rule | 0.290 | 0.667 | 0.376 | 0.599 | 0.045 | 0.500 |
| **Logistic regression, weighted (champion)** | **0.409** | **0.753** | **0.446** | **0.634** | **0.262** | 0.562 |
| HistGradientBoosting, weighted (challenger) | 0.404 | 0.750 | 0.441 | 0.625 | 0.258 | 0.550 |
| Champion unweighted, thr=0.5 (ablation) | 0.409 | 0.753 | 0.197 | 0.549 | 0.261 | 0.500 |

The champion was chosen on **validation** PR-AUC (LogReg 0.401 vs HGB 0.398); the test set was used once.
Single-record latency (in-process, 1000 calls): p50 19.7 ms, p95 63.9 ms, p99 78.3 ms.
Under concurrent load (1 vCPU, one shared scorer) the service saturates at about 30 requests/s; with 100-record
requests that is about 3,000 records/s, and p95 grows from 61 ms (1 client) to 974 ms (16 clients, single records).
Business value (assumed: contact 2 + retention credit 10 per contacted customer, 30% save rate, 12 months of
MonthlyCharges saved): the champion at the validation cost-optimal threshold 0.595 yields a net 70,110 on the
36,569-customer test set vs 45,549 for the heuristic at a similar contact volume (+54%); contacting everyone loses 117,407.
Vectorised throughput at 100k records: 48,062 records/s; end-to-end CLI (read + validate + score + write): 20,282 records/s.

## Repository layout

```
README.md, requirements.txt, requirements-lock.txt, requirements-api.txt, Dockerfile, run_all.sh, run_all.ps1
data/        train.csv, test.csv (download from Kaggle), inference_batch.csv (generated)
artifacts/   churn_pipeline.joblib (champion), challenger_model.joblib, metadata.json, reference_profile.json
src/         config.py, data_pipeline.py, heuristics.py, train.py, evaluate.py, monitoring.py,
             drift_demo.py, make_inference_batch.py, leakage_audit.py, business_cost.py
serving/     app.py (batch CLI), predict_batch.py (alias), inference.py, schemas.py, api.py (FastAPI),
             benchmark.py, load_test.py, robustness.py
tests/       test_schemas.py, test_inference.py
reports/     metrics.json, leakage_audit.json, business_cost.json, benchmark.json, load_test.json,
             robustness.json, drift_demo.csv, figures/, make_figures.py
```

## Citation

safrin03, "Predictive Analytics for Customer Churn: Dataset", Kaggle,
https://www.kaggle.com/datasets/safrin03/predictive-analytics-for-customer-churn-dataset (Coursera Data Science Challenge).
