import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlflow
import yaml

from config.config import ROOT_DIR, TRAIN_PATH, TEST_PATH, SAMPLE_SUB, SUBMISSION_OUT
from src.data import load_and_clean_data
from src.features import engineer_features
from src.model import train_and_evaluate
from src.utils import make_submission

logging.basicConfig(level=logging.INFO, format="%(message)s")

MLFLOW_URI = "http://127.0.0.1:5000"
EXPERIMENT = "financial-stress"


def get_data_version():
    # the md5 fingerprint DVC stored for data/raw, so each run says which data it used
    info = yaml.safe_load((ROOT_DIR / "data" / "raw.dvc").read_text())
    return info["outs"][0]["md5"]


def main():
    SUBMISSION_OUT.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="lgbm-baseline"):
        mlflow.set_tag("data_version", get_data_version())

        train_df, test_df       = load_and_clean_data(TRAIN_PATH, TEST_PATH)
        train_eng, test_eng     = engineer_features(train_df, test_df)
        oof_preds, test_preds   = train_and_evaluate(train_eng, test_eng)
        submission              = make_submission(test_df, test_preds, SAMPLE_SUB, SUBMISSION_OUT)

        mlflow.log_artifact(str(SUBMISSION_OUT))

    print("\n", submission.head())


if __name__ == "__main__":
    main()
