import os

import click
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

EXPERIMENT_NAME = "mlflow_lifecycle"


@click.command()
@click.option(
    "--data_path",
    default="data/breast_cancer.csv",
    type=str,
    help="Path to the breast cancer CSV file.",
)
@click.option(
    "--n_estimators",
    default=100,
    type=int,
    help="Number of trees in the random forest.",
)
@click.option(
    "--max_depth",
    default=5,
    type=int,
    help="Maximum depth of each tree.",
)
def train(data_path: str, n_estimators: int, max_depth: int) -> None:
    """
    Train a RandomForestClassifier on the breast cancer dataset and log
    parameters, metrics, and the model to MLflow.

    Works in both modes:
      * directly: `python src/train.py`
      * via MLflow Projects: `mlflow run . -e train ...`
    """

    # If we're NOT under `mlflow run`, choose the experiment explicitly.
    # Under `mlflow run`, MLFLOW_RUN_ID is set and MLflow already created a run
    # in the correct experiment, so we don't touch it.
    if os.getenv("MLFLOW_RUN_ID") is None:
        mlflow.set_experiment(EXPERIMENT_NAME)

    # --------------------
    # 1. Load data
    # --------------------
    df = pd.read_csv(data_path)
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # --------------------
    # 2. Train model
    # --------------------
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Probabilities for the positive class
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    # Thresholded predictions at 0.5 for "confusion-matrix" style metrics
    y_pred = (y_proba >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # --------------------
    # 3. Log params & metrics
    # --------------------
    # _get_or_start_run() inside MLflow will:
    # - attach logs to the active project run (when using `mlflow run`)
    # - or create a new run in EXPERIMENT_NAME when called directly
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)

    mlflow.log_metric("auc", auc)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1", f1)

    # --------------------
    # 4. Log the model as plain artifacts (no registry, no mlflow-artifacts)
    # --------------------
    # Save model to a local directory
    local_model_dir = "rf_model"
    if os.path.exists(local_model_dir):
        # avoid old files persisting between runs
        import shutil

        shutil.rmtree(local_model_dir)

    mlflow.sklearn.save_model(model, local_model_dir)

    # Log that directory into the run's artifacts under "model/"
    mlflow.log_artifacts(local_model_dir, artifact_path="model")

    print(
        f"Model trained. "
        f"AUC={auc:.4f}, "
        f"Accuracy={accuracy:.4f}, "
        f"Precision={precision:.4f}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}"
    )


if __name__ == "__main__":
    train()
