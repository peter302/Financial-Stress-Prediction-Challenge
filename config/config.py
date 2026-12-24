from pathlib import Path

ROOT_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR    = ROOT_DIR / "outputs"

TRAIN_PATH     = DATA_DIR / "Train.csv"
TEST_PATH      = DATA_DIR / "Test.csv"
SAMPLE_SUB     = DATA_DIR / "SampleSubmission.csv"
SUBMISSION_OUT = OUTPUT_DIR / "submission.csv"

ID_COL     = "ID"
TARGET_COL = "liquidity_stress_next_30d"
SUB_TARGET = "Target"

# months m1 to m6
MONTHS = [f"m{i}" for i in range(1, 7)]

# each tx type has these four sub-columns per month
TX_TYPES = {
    "paybill":            ["volume", "total_value", "highest_amount", "companies"],
    "merchantpay":        ["volume", "total_value", "highest_amount", "merchants"],
    "transfer_from_bank": ["volume", "total_value", "highest_amount", "banks"],
    "mm_send":            ["volume", "total_value", "highest_amount", "recipients"],
    "received":           ["volume", "total_value", "highest_amount", "senders"],
    "deposit":            ["volume", "total_value", "highest_amount", "agents"],
    "withdraw":           ["volume", "total_value", "highest_amount", "agents"],
}

CATEGORICAL_COLS = ["gender", "region", "smartphone", "segment", "earning_pattern"]

# lgbm params — tuned to balance expressiveness and overfitting
LGBM_PARAMS = {
    "n_estimators":      1000,
    "learning_rate":     0.03,
    "num_leaves":        63,
    "max_depth":         -1,
    "min_child_samples": 50,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "random_state":      42,
    "n_jobs":            -1,
    "verbose":           -1,
}

CV_SPLITS             = 5
EARLY_STOPPING_ROUNDS = 75
RANDOM_STATE          = 42


# quick mode for testing the pipeline plumbing: few trees, two folds
import os
if os.getenv("QUICK_MODE") == "1":
    LGBM_PARAMS["n_estimators"] = 50
    CV_SPLITS = 2
