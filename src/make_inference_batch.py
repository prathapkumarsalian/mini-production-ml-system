"""Creates data/inference_batch.csv from the UNLABELLED Kaggle test.csv plus a few malformed rows
(to demonstrate validation and quarantine in the batch CLI)."""
import numpy as np
import pandas as pd
from src.data_pipeline import read_dataset
from src.config import DATA_DIR, UNSEEN_FILE, ID_COL

batch = read_dataset(UNSEEN_FILE).sample(5000, random_state=11).reset_index(drop=True)
batch = batch.astype({"AccountAge": object})
batch.loc[0, "AccountAge"] = "unknown"           # malformed -> rejected
batch.loc[1, "SubscriptionType"] = np.nan         # missing required -> rejected
batch.loc[2, "PaymentMethod"] = "crypto wallet"   # unseen category -> scored + flagged
batch.loc[3, "UserRating"] = np.nan               # missing optional -> imputed
batch.to_csv(DATA_DIR / "inference_batch.csv", index=False)
print(f"wrote {len(batch)} rows to {DATA_DIR / 'inference_batch.csv'}")
