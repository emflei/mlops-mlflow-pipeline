import os
import mlflow
from sklearn.datasets import load_breast_cancer
import pandas as pd

# Point MLflow at your local tracking directory
mlflow.set_tracking_uri("file:///C:/mlops-mlflow/mlruns")


def ingest(output_path: str = "data/breast_cancer.csv") -> None:
    # Make sure all runs go into the same experiment
    mlflow.set_experiment("mlflow_lifecycle")

    # Load the sklearn breast cancer dataset as a DataFrame
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    # Save to disk
    os.makedirs("data", exist_ok=True)
    df.to_csv(output_path, index=False)

    # ❗ NO start_run here.
    # If there is no active run, mlflow.log_* will automatically
    # create one. If `mlflow run` created a run, logs go there.
    mlflow.log_param("rows", len(df))
    mlflow.log_artifact(output_path)

    print("Data saved to:", output_path)


if __name__ == "__main__":
    ingest()
