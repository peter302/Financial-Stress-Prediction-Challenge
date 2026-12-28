import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config.config import ID_COL, TARGET_COL
from src.features import engineer_features

MODEL_URI = os.getenv("MODEL_URI", "models:/financial-stress-lgbm@champion")
MAPPINGS_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "category_mappings.json"

state = {}


@asynccontextmanager
async def lifespan(app):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    state["model"] = mlflow.lightgbm.load_model(MODEL_URI)
    state["mappings"] = json.loads(MAPPINGS_PATH.read_text())
    yield
    state.clear()


app = FastAPI(title="Financial Stress API", lifespan=lifespan)


class PredictRequest(BaseModel):
    records: list[dict[str, Any]]


def encode(value, mapping):
    # same label codes as training; unseen values get -1, like the test set did
    if value is None or (isinstance(value, float) and np.isnan(value)):
        value = "Missing"
    candidates = [str(value)]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
        candidates += [str(int(value)), str(float(value))]
    for c in candidates:
        if c in mapping:
            return mapping[c]
    return -1


def prepare(records):
    df = pd.DataFrame(records).replace([np.inf, -np.inf], np.nan)
    mappings = state["mappings"]

    cats = {
        col: pd.Series([encode(r.get(col), m) for r in records], index=df.index)
        for col, m in mappings.items()
    }

    raw = df.drop(columns=[c for c in mappings if c in df.columns])
    for col in raw.columns:
        if col not in (ID_COL, TARGET_COL):
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0)

    feats, _ = engineer_features(raw, raw)
    for col, codes in cats.items():
        feats[col] = codes

    return feats.reindex(columns=list(state["model"].feature_name_), fill_value=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.records:
        raise HTTPException(status_code=422, detail="records must not be empty")
    X = prepare(req.records)
    proba = state["model"].predict_proba(X)[:, 1]
    ids = [r.get(ID_COL) for r in req.records]
    return {"predictions": [{"id": i, "probability": float(p)} for i, p in zip(ids, proba)]}
