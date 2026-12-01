# Windows / PowerShell equivalent of run_all.sh. Reproduces every number in the report.
# Usage (from the project folder, with .venv activated):  .\run_all.ps1
$ErrorActionPreference = "Stop"
function Step($cmd) {
    Write-Host "`n>>> $cmd" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) { throw "Step failed (exit $LASTEXITCODE): $cmd" }
}
if (-not (Test-Path "data\train.csv") -or -not (Test-Path "data\test.csv")) {
    throw "Put train.csv and test.csv from Kaggle (safrin03) into the data\ folder first (see README)."
}
Step "python -m src.train"                                 # split, preprocess, baselines, models, artifacts, metrics
Step "python -m src.leakage_audit"                         # automated leakage audit (8 checks)
Step "python -m unittest discover -s tests -t . -v"        # unit tests
Step "python -m src.business_cost"                         # campaign economics / cost-optimal threshold
Step "python -m src.make_inference_batch"                  # unseen batch for the CLI demo
Step "python -m serving.app --input data\inference_batch.csv --output outputs\scored.csv --log-file outputs\batch.log"
Step "python -m serving.robustness"                        # edge cases + fallback
Step "python -m src.drift_demo"                            # drift monitoring
Step "python -m serving.benchmark"                         # latency / throughput
Step "python -m serving.load_test"                         # concurrent load test
Step "python reports\make_figures.py"                      # report figures
Write-Host "`nAll steps completed." -ForegroundColor Green
