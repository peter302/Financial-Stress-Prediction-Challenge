import logging
import numpy as np
import pandas as pd

from config.config import ID_COL, TARGET_COL, CATEGORICAL_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_and_clean_data(train_path, test_path):
    logger.info(f"Reading train from {train_path}")
    train_df = pd.read_csv(train_path)

    logger.info(f"Reading test from {test_path}")
    test_df = pd.read_csv(test_path)

    # any inf values will break downstream math, so swap them out first
    train_df = train_df.replace([np.inf, -np.inf], np.nan)
    test_df  = test_df.replace([np.inf, -np.inf], np.nan)

    skip = {ID_COL, TARGET_COL}
    for col in train_df.columns:
        if col in skip:
            continue
        is_cat = train_df[col].dtype in ["object", "string"] or col in CATEGORICAL_COLS
        if is_cat:
            train_df[col] = train_df[col].fillna("Missing")
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna("Missing")
        else:
            train_df[col] = train_df[col].fillna(0)
            if col in test_df.columns:
                test_df[col] = test_df[col].fillna(0)

    logger.info(f"Train: {train_df.shape} | Test: {test_df.shape}")
    return train_df, test_df
