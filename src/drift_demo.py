"""Drift monitoring demonstration.
(1) Real unseen batch: Kaggle test.csv (104,480 unlabelled subscribers) vs the TRAIN reference profile.
(2) Simulated shock: the same batch with a price rise, an engagement drop, a new payment method
    and a broken upstream feed (40% missing ratings).
Usage: python -m src.drift_demo"""

import json, logging
import numpy as np
import pandas as pd
from src.data_pipeline import read_dataset
from src.config import ARTIFACT_DIR, REPORT_DIR, UNSEEN_FILE, ID_COL
from src.data_pipeline import clean
from src.monitoring import drift_report
from serving.inference import ChurnScorer

logging.disable(logging.INFO)
ref = json.loads((ARTIFACT_DIR / "reference_profile.json").read_text())
X = clean(read_dataset(UNSEEN_FILE))
sc = ChurnScorer()
r1 = drift_report(X, ref, sc.score(X).churn_probability.to_numpy())
shock = X.copy(); rng = np.random.default_rng(3)
shock["MonthlyCharges"] *= 1.25
shock["ViewingHoursPerWeek"] *= 0.5
shock.loc[rng.random(len(shock)) < 0.15, "PaymentMethod"] = "crypto wallet"
shock.loc[rng.random(len(shock)) < 0.40, "UserRating"] = np.nan
r2 = drift_report(shock, ref, sc.score(shock).churn_probability.to_numpy())
m = r1[["feature", "psi", "ks_stat", "status"]].merge(r2[["feature", "psi", "ks_stat", "status"]], on="feature",
                                                       suffixes=("_natural", "_shock"))
m.to_csv(REPORT_DIR / "drift_demo.csv", index=False)
print(m.round(4).to_string(index=False))
