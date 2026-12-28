import shutil
from pathlib import Path

import mlflow
import mlflow.lightgbm

mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.lightgbm.load_model("models:/financial-stress-lgbm@champion")

if Path("model").exists():
    shutil.rmtree("model")
mlflow.lightgbm.save_model(model, "model")
print("champion model saved to model/")
