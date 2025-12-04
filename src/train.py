import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def train(
    data_path: str = "data/breast_cancer.csv",
    n_estimators: int = 100,
    max_depth: int = 5,
) -> None:
    mlflow.set_experiment("mlflow_lifecycle")

    df = pd.read_csv(data_path)
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds_proba)

    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("auc", auc)

    # 🔑 SIMPLE: log model ONLY as a run artifact, NOT to the registry
    mlflow.sklearn.log_model(model, artifact_path="model")

    print(f"Model trained, AUC={auc:.4f}")


if __name__ == "__main__":
    train()
