# api/app.py

import os
import time
from typing import List

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# -------------------------------------------------------------
# FastAPI application
# -------------------------------------------------------------
app = FastAPI()

# -------------------------------------------------------------
# Set up a separate experiment for monitoring/drift
# (REQUIRED BY ASSIGNMENT – do not remove)
# -------------------------------------------------------------
mlflow.set_experiment("mlflow_monitoring")

# -------------------------------------------------------------
# Model location in local mlruns
# -------------------------------------------------------------
EXPERIMENT_ID = "684605924565436579"
MODEL_NAME = "m-91ec608cd93740a6bda292fcca4b96ab"

# This path works both locally and inside Docker because mlruns is copied to /app/mlruns
MODEL_URI = f"mlruns/{EXPERIMENT_ID}/models/{MODEL_NAME}/artifacts/model"

# -------------------------------------------------------------
# Allow tests to skip heavy MLflow model loading
# -------------------------------------------------------------
SKIP_MODEL_LOAD = os.getenv("SKIP_MODEL_LOAD", "false").lower() == "true"

if not SKIP_MODEL_LOAD:
    print(f"Loading model from {MODEL_URI}")
    model = mlflow.pyfunc.load_model(MODEL_URI)
else:
    print("SKIP_MODEL_LOAD is true; not loading MLflow model.")
    model = None


# -------------------------------------------------------------
# Request schema
# -------------------------------------------------------------
class Features(BaseModel):
    # matches assignment: {"data": [[...feature values...]]}
    data: List[List[float]]


# -------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(features: Features):
    # Convert list-of-lists into a DataFrame
    df = pd.DataFrame(features.data)

    # Time inference for monitoring
    start = time.time()

    if model is None:
        # This branch is mainly for tests when SKIP_MODEL_LOAD=true
        preds = [0] * len(df)
    else:
        preds = model.predict(df)

    latency = (time.time() - start) * 1000.0  # ms

    # ---------------------------------------------------------
    # Monitoring / drift logging to MLflow (REQUIRED BY ASSIGNMENT)
    # ---------------------------------------------------------
    with mlflow.start_run(run_name="inference", nested=True):
        mlflow.log_metric("latency_ms", latency)
        mlflow.log_param("batch_size", len(df))

    # Ensure predictions are a plain list
    if not isinstance(preds, list) and hasattr(preds, "tolist"):
        preds = preds.tolist()

    return {
        "predictions": preds,
        "latency_ms": latency,
    }


