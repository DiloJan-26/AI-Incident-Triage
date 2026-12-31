# AI Incident Triage

An Applied AI Deployment assessment project for building a service that classifies synthetic incident reports and supports triage.

## Technology stack

Python, NumPy, scikit-learn, joblib, FastAPI, Uvicorn, Pydantic, boto3, pytest, and HTTPX. The planned cloud stack includes Amazon S3, SageMaker Pipelines, Processing Jobs, Model Registry, Serverless Inference, Amazon Bedrock, and GitHub Actions.

## Local setup

From the repository root in PowerShell, use an existing 64-bit Python 3.10 or 3.11 installation. Python 3.12 is also supported for the project setup. Replace `python` with the full path to your interpreter if it is outside `PATH`.

```powershell
python -m venv .venv
```

Install and verify the pinned dependencies with the environment's interpreter.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

See `.env.example` for the intended non-secret AWS configuration.

## Synthetic incidents and local evaluation

The dataset contains 400 fabricated incidents, with 100 each for Network, Database, Security, and Application. Seed 42 assigns whole scenario groups to either training (320 incidents) or evaluation (80 incidents). Each class has 80 training and 20 evaluation examples. The model uses only the incident text.

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe ml/generate_dataset.py
.\.venv\Scripts\python.exe ml/train_evaluate.py --input-data data/synthetic_incidents.csv --model-output-dir artifacts/logistic --evaluation-output-dir artifacts/logistic --candidate-type logistic
.\.venv\Scripts\python.exe ml/train_evaluate.py --input-data data/synthetic_incidents.csv --model-output-dir artifacts/dummy --evaluation-output-dir artifacts/dummy --candidate-type dummy
.\.venv\Scripts\python.exe -m pytest -q tests/test_model_gate.py
```

Each run writes `model.joblib` and `evaluation.json` under the chosen local `artifacts/` directory. The registration gate requires both accuracy and macro F1 of at least 0.85. Accuracy measures overall correctness, and macro F1 weighs each class equally so weak performance on one class is reflected in the gate. Rejected candidates still produce evaluation reports. The evidence directory contains reports from the two local runs.

Scenario-level separation tests generalization to distinct synthetic scenarios. The curated descriptions and balanced split do not represent the variability or class frequencies of real incident reports.

## Current status

Local dataset generation, model evaluation, and gate tests are implemented. API endpoints, cloud pipelines, model registration, and deployment workflows are planned.
