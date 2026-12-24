from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator

PROJECT = "/home/kuria/Financial-Stress-Prediction-Challenge"
PY = f"{PROJECT}/venv/bin/python"
DVC = f"{PROJECT}/venv/bin/dvc"

with DAG(
    dag_id="financial_stress_pipeline",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    tags=["mlops"],
) as dag:

    check_data = BashOperator(
        task_id="check_data",
        bash_command=f"cd {PROJECT} && {DVC} pull && ls -lh data/raw",
    )

    train = BashOperator(
        task_id="train",
        bash_command=f"cd {PROJECT} && QUICK_MODE=1 {PY} -W ignore scripts/run_pipeline.py",
    )

    register = BashOperator(
        task_id="register",
        bash_command=f"cd {PROJECT} && {PY} scripts/register_model.py",
    )

    check_data >> train >> register
