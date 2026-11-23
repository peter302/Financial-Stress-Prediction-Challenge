import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config import TRAIN_PATH, TEST_PATH, SAMPLE_SUB, SUBMISSION_OUT
from src.data import load_and_clean_data
from src.features import engineer_features
from src.model import train_and_evaluate
from src.utils import make_submission


def main():
    train_df, test_df       = load_and_clean_data(TRAIN_PATH, TEST_PATH)
    train_eng, test_eng     = engineer_features(train_df, test_df)
    oof_preds, test_preds   = train_and_evaluate(train_eng, test_eng)
    submission              = make_submission(test_df, test_preds, SAMPLE_SUB, SUBMISSION_OUT)

    print("\n", submission.head())


if __name__ == "__main__":
    main()
