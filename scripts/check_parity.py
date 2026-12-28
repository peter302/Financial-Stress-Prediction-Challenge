import mlflow
import mlflow.lightgbm

from config.config import TRAIN_PATH, TEST_PATH
from src.data import load_and_clean_data
from src.features import engineer_features

mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.lightgbm.load_model("models:/financial-stress-lgbm@champion")

train_df, test_df = load_and_clean_data(TRAIN_PATH, TEST_PATH)
_, test_eng = engineer_features(train_df, test_df)
X = test_eng.head(3).reindex(columns=list(model.feature_name_), fill_value=0)
print(model.predict_proba(X)[:, 1])
