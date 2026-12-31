# AI Incident Triage

An Applied AI Deployment assessment project for building a service that classifies synthetic incident reports and supports triage.

## Technology stack

Python, NumPy, scikit-learn, joblib, FastAPI, Uvicorn, Pydantic, boto3, pytest, and HTTPX. The planned cloud stack includes Amazon S3, SageMaker Pipelines, Processing Jobs, Model Registry, Serverless Inference, Amazon Bedrock, and GitHub Actions.

## Local setup

From the repository root in PowerShell, use an existing 64-bit Python 3.10 or 3.11 installation. Python 3.12 is also supported for the project setup. Replace `python` with the full path to your interpreter if it is outside `PATH`.

```powershell
python -m venv .venv
```

Once `requirements.txt` is available, install and verify the pinned dependencies with the environment's interpreter.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

See `.env.example` for the intended non-secret AWS configuration.

## Current status

The repository scaffold and configuration example are in place. Dependency installation and version locking are pending because the setup environment could not reach the package index. Model training, API endpoints, cloud pipelines, and deployment workflows are planned.
