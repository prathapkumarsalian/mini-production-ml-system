"""Ingestion, cleaning, leak-free stratified split and the preprocessing pipeline.

Every transformer in `build_preprocessor` is FITTED ONLY on the training partition
(inside the sklearn Pipeline in train.py) and merely applied to validation, test and
inference data.
"""
from __future__ import annotations
import logging
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import train_test_split

from src.config import (TRAIN_FILE, TARGET, ID_COL, NUMERIC_FEATURES, BINARY_FEATURES,
                        CATEGORICAL_FEATURES, FEATURES, VAL_SIZE, TEST_SIZE, RANDOM_STATE)

log = logging.getLogger(__name__)


def read_dataset(path) -> pd.DataFrame:
    """Read a Kaggle CSV (train.csv / test.csv) and print what was loaded."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download train.csv and test.csv from "
            "https://www.kaggle.com/datasets/safrin03/predictive-analytics-for-customer-churn-dataset "
            "and place them in the data/ folder.")
    df = pd.read_csv(path, dtype={ID_COL: str})
    print(f"[data] Loaded {path.name}: {len(df):,} rows x {df.shape[1]} columns from {path}")
    return df


def load_raw(path=TRAIN_FILE) -> pd.DataFrame:
    return clean(read_dataset(path))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Schema-level cleaning that uses no statistics (safe before splitting)."""
    df = df.copy()
    df = df.drop_duplicates(subset=[ID_COL])
    for c in NUMERIC_FEATURES + BINARY_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype("string").str.strip().str.lower().astype(object).where(df[c].notna(), np.nan)
    return df


def stratified_split(df: pd.DataFrame):
    """Stratified 70/15/15 split on the churn label (no timestamps exist in this dataset).

    Rows are unique per CustomerID (checked), so no subscriber leaks across partitions.
    """
    assert df[ID_COL].is_unique
    train, rest = train_test_split(df, test_size=VAL_SIZE + TEST_SIZE, stratify=df[TARGET],
                                   random_state=RANDOM_STATE)
    val, test = train_test_split(rest, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE), stratify=rest[TARGET],
                                 random_state=RANDOM_STATE)
    assert not (set(train[ID_COL]) & set(val[ID_COL]) or set(train[ID_COL]) & set(test[ID_COL])
                or set(val[ID_COL]) & set(test[ID_COL]))
    for name, part in [("train", train), ("val", val), ("test", test)]:
        log.info("%s: %d rows, churn=%.4f", name, len(part), part[TARGET].mean())
    return train, val, test


def xy(df: pd.DataFrame):
    return df[FEATURES], df[TARGET].astype(int).to_numpy()


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorises numeric columns to [q_low, q_high] quantiles learned on TRAIN only.

    Protects the model (and especially the linear baseline) from extreme outliers
    arriving at inference time.
    """

    def __init__(self, q_low: float = 0.005, q_high: float = 0.995):
        self.q_low, self.q_high = q_low, q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q_low, axis=0)
        self.hi_ = np.nanquantile(X, self.q_high, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)  # NaN stays NaN -> handled by imputer

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("clip", QuantileClipper()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    parts = [("num", numeric, NUMERIC_FEATURES)]
    if BINARY_FEATURES:
        parts.append(("bin", binary, BINARY_FEATURES))
    parts.append(("cat", categorical, CATEGORICAL_FEATURES))
    return ColumnTransformer(parts, verbose_feature_names_out=False)
