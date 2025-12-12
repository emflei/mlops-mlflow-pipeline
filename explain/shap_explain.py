# explain/shap_explain.py

import os

import mlflow
import mlflow.sklearn
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer


def _to_2d_shap(shap_values):
    """
    Ensure SHAP values are 2D: (n_samples, n_features).

    Handles:
    - Old SHAP: list of arrays per class
    - New SHAP: numpy array
    - Interaction values: (n_samples, n_features, n_features) -> sum over axis=2
    """
    # If binary classifier returns list per class, take positive class
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    # If these are interaction values (3D), convert to standard 2D SHAP values
    # by summing across the interaction dimension.
    # (n_samples, n_features, n_features) -> (n_samples, n_features)
    if hasattr(sv, "ndim") and sv.ndim == 3:
        sv = sv.sum(axis=2)

    return sv


def explain():
    mlflow.set_experiment("mlflow_interpretability")

    # ---------------------------------------------------------
    # 1) Load data
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # 2) Load model from stable local directory created by train.py
    # ---------------------------------------------------------
    project_root = os.path.dirname(os.path.dirname(__file__))
    model_dir = os.path.join(project_root, "rf_model")

    print(f"Loading sklearn model from: {model_dir}")
    model = mlflow.sklearn.load_model(model_dir)

    # ---------------------------------------------------------
    # 3) Compute SHAP values
    # ---------------------------------------------------------
    explainer = shap.TreeExplainer(model)

    # IMPORTANT:
    # If you accidentally call shap_interaction_values somewhere,
    # this conversion step still fixes it.
    shap_values = explainer.shap_values(X_test)

    sv = _to_2d_shap(shap_values)

    # Debug prints (helpful once; you can remove later)
    print(f"X_test shape: {X_test.shape}")
    print(f"SHAP values shape: {getattr(sv, 'shape', None)}")

    # ---------------------------------------------------------
    # 4) Plotting (top 20 features)
    # ---------------------------------------------------------
    os.makedirs("explain/artifacts", exist_ok=True)

    beeswarm_path = "explain/artifacts/shap_beeswarm.png"
    plt.figure()
    shap.summary_plot(sv, X_test, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(beeswarm_path, bbox_inches="tight")
    plt.close()

    bar_path = "explain/artifacts/shap_bar.png"
    plt.figure()
    shap.summary_plot(sv, X_test, plot_type="bar", max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(bar_path, bbox_inches="tight")
    plt.close()

    # ---------------------------------------------------------
    # 5) Log artifacts to MLflow
    # ---------------------------------------------------------
    with mlflow.start_run(run_name="shap_explanations"):
        mlflow.log_artifact(beeswarm_path)
        mlflow.log_artifact(bar_path)

    print("Saved SHAP plots to:")
    print(f" - {beeswarm_path}")
    print(f" - {bar_path}")


if __name__ == "__main__":
    explain()
