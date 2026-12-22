import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

MODEL_NAME = "financial-stress-lgbm"
exp = client.get_experiment_by_name("financial-stress")

# the finished run with the best OOF AUC
runs = client.search_runs(
    [exp.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.oof_auc DESC"],
    max_results=1,
)
best = runs[0]
print("best run:", best.info.run_id, "oof_auc:", best.data.metrics["oof_auc"])

mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", MODEL_NAME)
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
print(f"registered {MODEL_NAME} version {mv.version} with alias champion")
