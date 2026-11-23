import logging
import pandas as pd
from config.config import ID_COL, SUB_TARGET

logger = logging.getLogger(__name__)


def make_submission(test_df, test_preds, sample_path, out_path):
    sample = pd.read_csv(sample_path)

    preds_df = pd.DataFrame({
        ID_COL:    test_df[ID_COL].values,
        SUB_TARGET: test_preds,
    })

    # merge on sample submission to get the right row order
    submission = sample[[ID_COL]].merge(preds_df, on=ID_COL, how="left")

    missing = submission[SUB_TARGET].isnull().sum()
    if missing:
        logger.warning(f"{missing} test IDs had no prediction — check for ID mismatches.")

    submission.to_csv(out_path, index=False, lineterminator="\r\n")
    logger.info(f"Saved {len(submission)} rows to {out_path}")
    return submission
