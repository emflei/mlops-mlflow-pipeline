# MLflow Lifecycle: Breast Cancer Classifier

This project implements a full end-to-end ML lifecycle using **MLflow**, **FastAPI**, **Docker**, and **GitHub Actions**.  
The model is trained on scikit-learn's built-in **breast cancer** dataset and served via a FastAPI microservice.

It demonstrates:

- Data ingestion & versioning with MLflow
- Model training and evaluation with MLflow tracking
- Model packaging & registration
- Deployment via FastAPI + Docker
- Basic CI pipeline with GitHub Actions
- Inference monitoring (latency, batch size)
- Model interpretability using SHAP, logged to MLflow

---

## Project Structure

```text
mlops-mlflow/
├── api/
│   ├── app.py                # FastAPI app that loads MLflow model and exposes /health and /predict
│   └── Dockerfile            # Dockerfile for API service
├── explain/
│   └── shap_explain.py       # SHAP-based global interpretability, logs plot to MLflow
├── src/
│   ├── ingest.py             # Loads data, writes CSV, logs artifact + metadata to MLflow
│   └── train.py              # Trains RandomForest, logs params, metrics, and model to MLflow
├── tests/
│   ├── test_dummy.py         # Simple sanity test for CI
│   └── test_api_health.py    # Tests FastAPI /health endpoint
├── mlruns/                   # Local MLflow tracking + model registry artifacts
├── MLproject                 # MLflow Project definition (ingest/train entry points)
├── requirements.txt
└── .github/
    └── workflows/
        └── mlflow_ci.yml     # GitHub Actions workflow for tests + MLflow training
