import os

import mlflow
import mlflow.sklearn
import shap
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

# POINTS TO YOUR REGISTERED MODEL ARTIFACTS
MODEL_URI = (
    "mlruns/684605924565436579/"
    "models/m-91ec608cd93740a6bda292fcca4b96ab/artifacts"
)


def explain():
    mlflow.set_experiment("mlflow_interpretability")

    # Load original breast cancer dataset
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    X = df.drop(columns=["target"])
    y = df["target"]

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Load the sklearn model from MLflow
    model = mlflow.sklearn.load_model(MODEL_URI)

    # Create SHAP explainer and compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Handle old vs new SHAP behavior
    if isinstance(shap_values, list):
        # Old behavior: list of arrays per class -> use positive class
        sv = shap_values[1]
    else:
        # New behavior: single array of shape (n_samples, n_features)
        sv = shap_values

    # Make sure artifacts folder exists
    os.makedirs("explain/artifacts", exist_ok=True)

    # SHAP summary plot
    plt.figure()
    shap.summary_plot(sv, X_test, show=False)
    plt.tight_layout()
    path = "explain/artifacts/shap_summary.png"
    plt.savefig(path)
    plt.close()

    # Log SHAP plot to MLflow
    with mlflow.start_run(run_name="shap_explanations"):
        mlflow.log_artifact(path)


if __name__ == "__main__":
    explain()
