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
    confusion_matrix,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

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
    help=(
        "Baseline number of trees in the random forest "
        "(used as the center of the tuning grid)."
    ),
)
@click.option(
    "--max_depth",
    default=5,
    type=int,
    help=(
        "Baseline maximum depth of each tree "
        "(used as the center of the tuning grid)."
    ),
)
def train(data_path: str, n_estimators: int, max_depth: int) -> None:
    """
    Train a RandomForestClassifier on the breast cancer dataset and log
    parameters, metrics, model, confusion matrix plot, and feature importances
    to MLflow.

    Includes:
      * Light hyperparameter tuning (GridSearchCV with 3-fold StratifiedKFold)
      * Cross-validation AUC (cv_auc_mean, cv_auc_std)
      * Final evaluation on a held-out test set
      * Confusion matrix plot
      * Feature importance table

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
    # 2. Define base model & tuning grid
    # --------------------
    base_model = RandomForestClassifier(random_state=42)

    # Lightweight grid centered around the CLI inputs.
    n_estimators_grid = sorted(
        {max(10, n_estimators - 50), n_estimators, n_estimators + 50}
    )
    max_depth_grid = sorted(
        {max(2, max_depth - 2), max_depth, max_depth + 2}
    )

    param_grid = {
        "n_estimators": n_estimators_grid,
        "max_depth": max_depth_grid,
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )

    # --------------------
    # 2a. Run light hyperparameter tuning on the training split
    # --------------------
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    cv_auc_mean = float(grid_search.best_score_)
    cv_auc_std = float(
        grid_search.cv_results_["std_test_score"][grid_search.best_index_]
    )

    # --------------------
    # 2b. Evaluate best model on the held-out test set
    # --------------------
    # GridSearchCV refits best_model on X_train by default.
    y_proba = best_model.predict_proba(X_test)[:, 1]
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
    # Input (baseline) hyperparameters
    mlflow.log_param("input_n_estimators", n_estimators)
    mlflow.log_param("input_max_depth", max_depth)

    # Tuning grid
    mlflow.log_param("tuning_n_estimators_grid", n_estimators_grid)
    mlflow.log_param("tuning_max_depth_grid", max_depth_grid)

    # Best hyperparameters
    mlflow.log_param("best_n_estimators", best_params["n_estimators"])
    mlflow.log_param("best_max_depth", best_params["max_depth"])

    # Cross-validation metrics (from tuning)
    mlflow.log_metric("cv_auc_mean", cv_auc_mean)
    mlflow.log_metric("cv_auc_std", cv_auc_std)

    # Holdout test metrics
    mlflow.log_metric("auc", auc)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1", f1)

    # --------------------
    # 4. Confusion matrix plot & feature importance artifacts
    # --------------------
    # Create local artifacts folder
    artifacts_dir = "artifacts"
    os.makedirs(artifacts_dir, exist_ok=True)

    # 4a. Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])

    plt.figure()
    disp.plot(values_format="d")
    plt.title("Confusion Matrix - Test Set")
    cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    # 4b. Feature importances
    importances = best_model.feature_importances_
    feature_importances = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    fi_path = os.path.join(artifacts_dir, "feature_importances.csv")
    feature_importances.to_csv(fi_path, index=False)

    # Log top feature name as a param for quick reference
    if not feature_importances.empty:
        top_feature = feature_importances.iloc[0]["feature"]
        mlflow.log_param("top_feature", top_feature)

    # Log artifacts to MLflow
    mlflow.log_artifact(cm_path, artifact_path="plots")
    mlflow.log_artifact(fi_path, artifact_path="feature_importances")

    # --------------------
    # 5. Log the model as plain artifacts (no registry, no mlflow-artifacts)
    # --------------------
    local_model_dir = "rf_model"
    if os.path.exists(local_model_dir):
        # avoid old files persisting between runs
        import shutil

        shutil.rmtree(local_model_dir)

    mlflow.sklearn.save_model(best_model, local_model_dir)
    mlflow.log_artifacts(local_model_dir, artifact_path="model")

    print(
        "Model trained with light hyperparameter tuning. "
        f"CV AUC mean={cv_auc_mean:.4f} (std={cv_auc_std:.4f}), "
        f"AUC={auc:.4f}, "
        f"Accuracy={accuracy:.4f}, "
        f"Precision={precision:.4f}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}, "
        f"best_n_estimators={best_params['n_estimators']}, "
        f"best_max_depth={best_params['max_depth']}"
    )


if __name__ == "__main__":
    train()
