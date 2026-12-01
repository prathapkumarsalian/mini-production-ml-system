"""Central configuration: dataset paths, feature lists, split settings.

Dataset: "Predictive Analytics for Customer Churn: Dataset" (Kaggle, safrin03),
originally from a Coursera Data Science Challenge. Place train.csv and test.csv in data/.
https://www.kaggle.com/datasets/safrin03/predictive-analytics-for-customer-churn-dataset
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

TRAIN_FILE = DATA_DIR / "train.csv"   # 243,787 labelled subscribers
UNSEEN_FILE = DATA_DIR / "test.csv"   # 104,480 UNLABELLED subscribers -> the "unseen" production batch

ID_COL = "CustomerID"
TARGET = "Churn"

NUMERIC_FEATURES = [
    "AccountAge", "MonthlyCharges", "TotalCharges", "ViewingHoursPerWeek", "AverageViewingDuration",
    "ContentDownloadsPerMonth", "UserRating", "SupportTicketsPerMonth", "WatchlistSize",
]
CATEGORICAL_FEATURES = [
    "SubscriptionType", "PaymentMethod", "ContentType", "DeviceRegistered", "GenrePreference",
    "PaperlessBilling", "MultiDeviceAccess", "ParentalControl", "SubtitlesEnabled",
]
BINARY_FEATURES: list[str] = []          # Yes/No flags are handled as categoricals (robust to casing/unknowns)
EXCLUDED_COLUMNS = ["Gender"]            # protected attribute: deliberately NOT used as a model feature
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

# The dataset has no timestamps, so a time-based split is impossible. We use a
# STRATIFIED random split (70 / 15 / 15) on the churn label, de-duplicated by CustomerID
# so the same subscriber can never appear in two partitions.
VAL_SIZE = 0.15
TEST_SIZE = 0.15

RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
