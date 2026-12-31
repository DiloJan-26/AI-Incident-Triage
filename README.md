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

## SageMaker pipeline

`TrainEvaluate` uses one `ml.t3.medium` Processing instance with a 10-minute runtime limit. Processing is used because the assessment account has zero Training Job quota. The job reuses the local training code and writes `model.tar.gz` and `evaluation.json` to separate S3 prefixes under `pipeline-runs/<execution-id>/`.

`QualityGate` reads accuracy and macro F1 from the Processing step's evaluation property file. Both must reach 0.85. `RegisterCandidate` attaches the archive and evaluation metrics to a model package with `PendingManualApproval`. On rejection, `RejectCandidate` ends the pipeline with an explicit gate failure. The Processing report remains available for review.

Generate the definition offline from the repository root. Substitute your configuration for the example values.

```powershell
.\.venv\Scripts\python.exe -m pipelines.build_pipeline --region ap-south-1 --bucket example-bucket --input-prefix inputs/v1 --execution-role-arn arn:aws:iam::000000000000:role/example-sagemaker-execution --model-package-group ExampleIncidentTriage --candidate-type logistic
.\.venv\Scripts\python.exe -m pytest -q tests/test_model_gate.py tests/test_sagemaker_pipeline.py
```

The definition is written to `artifacts/pipeline-definition.json` by default. `CandidateType` can be set to `dummy` at execution time to exercise the rejection branch. The builder follows the [SageMaker pipeline JSON schema](https://aws-sagemaker-mlops.github.io/sagemaker-model-building-pipeline-definition-JSON-schema/).

Before an authorized cloud run, provide an S3 bucket and an existing model package group in the target region. Under the versioned input prefix, place `synthetic_incidents.csv` at `data/synthetic_incidents.csv` and stage `processing_entrypoint.py`, `train_evaluate.py`, and `inference.py` directly under `code/`. Use a SageMaker execution role with scoped Processing, S3 read/write, image access, logging, and model package permissions. The caller needs permission to pass that role. [SageMaker Pipelines IAM requirements](https://docs.aws.amazon.com/sagemaker/latest/dg/build-and-manage-access.html)

The defaults use the AWS CPU scikit-learn 1.4.2 image with Python 3.12 for both jobs. The matching images keep the serialization dependencies aligned. For other regions, supply both `--processing-image-uri` and `--inference-image-uri` for compatible regional images. The archive contains `model.joblib` and `code/inference.py`, which SageMaker extracts beneath `/opt/ml/model`. The serving image runs `inference.py` with `SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code`. Send `{"text":"SQL queries scan every row after an index change."}` with `Content-Type: application/json` to receive a category and, when available, the classifier's probability for that category. [AWS image mappings](https://raw.githubusercontent.com/aws/sagemaker-python-sdk/master/sagemaker-core/src/sagemaker/core/image_uri_config/sklearn.json) · [AWS scikit-learn packaging example](https://sagemaker.readthedocs.io/en/stable/v3-examples/inference-examples/inference-pipeline-modelbuilder-vs-core-example.html)

## Current status

Local evaluation and the SageMaker pipeline definition are implemented and tested locally. Cloud execution, model registration, API endpoints, and deployment workflows are pending.
