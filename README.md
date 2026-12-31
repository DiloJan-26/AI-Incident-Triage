# AI Incident Triage

An Applied AI Deployment assessment for IT service desk and operations staff. The service classifies a synthetic incident as Application, Database, Network, or Security and can draft an advisory handover for human review.

The [architecture diagram](docs/architecture.md) shows two workflows. A SageMaker Processing job trains and evaluates a scikit-learn classifier, and a separate GitHub Actions workflow deploys an approved package. FastAPI calls the deployed SageMaker endpoint for the category and can call Amazon Bedrock Nova Micro for a handover. The stack uses Python 3.12, scikit-learn, NumPy, joblib, FastAPI, Uvicorn, Pydantic, boto3, S3, SageMaker Pipelines, Processing, Model Registry, Serverless Inference, GitHub Actions, and pytest.

## Repository structure

| Path | Contents |
| --- | --- |
| [`data/`](data/) and [`ml/`](ml/) | Synthetic dataset, generator, training, evaluation, Processing entry point, and inference adapter. |
| [`pipelines/`](pipelines/) | Offline builder for the native SageMaker pipeline definition. |
| [`scripts/`](scripts/) and [workflows](.github/workflows/) | Exact-version deployment script, CI, and separate manual deployment. |
| [`app/`](app/) and [`tests/`](tests/) | FastAPI service, inference clients, safety rules, and regression tests. |
| [`evidence/`](evidence/) | All 17 evidence files, including local evaluations and cloud and API captures. |
| [`docs/`](docs/) | Architecture, evidence index, and technical decision note. |

## Local setup and tests

Use PowerShell from the repository root. The pinned dependencies and CI use Python 3.12. Create `.venv` only if it does not already exist.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests
```

The suite uses synthetic data and mocks AWS operations. CI runs the same tests on pushes to `main` and by manual dispatch.

## Run the API

Use the boto3 default credential chain. The caller needs scoped `sagemaker:InvokeEndpoint` access for classification and `bedrock:InvokeModel` access to the configured inference profile for triage. Set the environment variables in your shell. [Configuration example](.env.example)

| Variable | Assessment value or behavior |
| --- | --- |
| `AWS_REGION` | `ap-south-1`, required for the SageMaker runtime client. |
| `SAGEMAKER_ENDPOINT_NAME` | `ai-incident-triage-endpoint`, required for classification. |
| `BEDROCK_REGION` | `ap-south-1` in the example. Falls back to `AWS_REGION`. |
| `BEDROCK_MODEL_ID` | Defaults to `apac.amazon.nova-micro-v1:0`. |
| `SAGEMAKER_REGION` | Region reference in `.env.example`. The API uses `AWS_REGION`. |

```powershell
$env:AWS_REGION = 'ap-south-1'
$env:SAGEMAKER_ENDPOINT_NAME = 'ai-incident-triage-endpoint'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

From a second terminal, use synthetic input for requests. The POST examples invoke the configured AWS services. `/health` checks local liveness.

```powershell
$incident = @{ text = 'SQL queries scan every row after an index change.' } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/classify -Method Post -ContentType 'application/json' -Body $incident
Invoke-RestMethod http://127.0.0.1:8000/triage -Method Post -ContentType 'application/json' -Body $incident
```

| Endpoint | Response |
| --- | --- |
| `GET /health` | `{"status":"ok"}`. |
| `POST /classify` | SageMaker `category` and `confidence` for a nonblank `text` of up to 4,000 characters. |
| `POST /triage` | Same prediction plus a validated `handover` with `summary`, `potential_impact`, `responsible_team`, `recommended_actions`, and `evidence_needed`. Bedrock is called once after successful classification. |

Both POST routes reject malformed input or recognized sensitive values with a generic `422` before any model call. Screening covers common emails, recognizable keys and tokens, credential-bearing URLs, private-key headers, and explicit passwords or bearer credentials. The application checks handover schema and completion, enforces the category’s team and exact approved investigation and evidence entries, and screens generated text for sensitive content and recognized unsafe directives. Unusable model output returns `502`, service or credential unavailability returns `503`, and upstream timeouts return `504`. Errors omit raw AWS details and incident contents. Recommendations require human review.

## Training, evaluation, and registration

Seed 42 produces 400 synthetic examples and assigns whole scenario groups to 320 training and 80 evaluation samples with balanced classes. Train candidates locally with the same classifier code used by Processing. The reports and model files go to ignored `artifacts/` directories.

```powershell
.\.venv\Scripts\python.exe ml/generate_dataset.py
foreach ($candidate in 'logistic','dummy') {
  .\.venv\Scripts\python.exe ml/train_evaluate.py --input-data data/synthetic_incidents.csv --model-output-dir "artifacts/$candidate" --evaluation-output-dir "artifacts/$candidate" --candidate-type $candidate
}
```

The cloud pipeline runs `TrainEvaluate` on one `ml.t3.medium` Processing instance with a 10-minute limit. `QualityGate` reads the evaluation JSON. Accuracy and macro F1 must both reach **0.85** to register a candidate as `PendingManualApproval`. The rejection branch creates no package. Logistic regression scored **1.00 accuracy / 1.00 macro F1** on the synthetic split. The local dummy failure test scored **0.25 / 0.10** and rejected the candidate. [Cloud evaluation](evidence/model-v2-evaluation.json) · [Local dummy rejection](evidence/local_rejected_model_evaluation.json)

Generate the definition offline with placeholder values. For an authorized cloud run, substitute your regional S3 bucket, SageMaker execution role, and registry group. Stage the dataset under `<prefix>/data/synthetic_incidents.csv` and the three files `processing_entrypoint.py`, `train_evaluate.py`, and `inference.py` under `<prefix>/code/`. Set `CandidateType` to `dummy` to exercise the rejection branch. The builder writes `artifacts/pipeline-definition.json` by default.

```powershell
.\.venv\Scripts\python.exe -m pipelines.build_pipeline --region ap-south-1 --bucket example-bucket --input-prefix inputs/v1 --execution-role-arn arn:aws:iam::000000000000:role/example-sagemaker-execution --model-package-group ExampleIncidentTriage --candidate-type logistic
```

## Manual deployment and version history

The deployment job is manually dispatched from `main` with an exact model version. It requires `Completed` and `Approved` registry metadata, serializes deployments, and verifies the active endpoint configuration and model package association. GitHub Actions assumes a scoped AWS role through OIDC, with audience `sts.amazonaws.com` and subject `repo:OWNER/REPO:ref:refs/heads/main`. Configure `AWS_DEPLOY_ROLE_ARN` and `SAGEMAKER_EXECUTION_ROLE_ARN` in GitHub Actions secrets and scope `iam:PassRole` to the execution role. The execution role needs the appropriate artifact and image access. [Deployment workflow](.github/workflows/deploy-model.yml) · [OIDC setup](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws)

- V1 and V2 failed live inference container startup. The recorded automated pipeline registered V2 after it passed the quality gate.
- V3 reused the V2 quality-gated model artifact with corrected serving settings (`PIP_BREAK_SYSTEM_PACKAGES` and `PYTHONPATH`). V3 was manually approved and deployed using the separate workflow. The cloud pipeline definition was updated afterward. [Pipeline execution](evidence/pipeline-execution.json) · [V3 approval](evidence/approved-model-v3.json) · [Deployment run](https://github.com/DiloJan-26/AI-Incident-Triage/actions/runs/52913549593)
- The captured V3 endpoint was `InService` with **2,048 MB** memory and **concurrency 1**. Four live synthetic smoke cases matched their expected classes. [Endpoint configuration](evidence/endpoint-config.json) · [Endpoint status](evidence/endpoint-status.json) · [Live smoke checks](evidence/live-classification-smoke-tests.json)

## Rollback and cleanup

For an authorized rollback, run **Deploy approved model** with an older approved version that has verified container startup. Confirm the endpoint is `InService` on the expected configuration, trace the model to the exact package, and run synthetic inference. The rollback regression uses mocked AWS clients. Live rollback remains unverified. V1 and V2 are unsuitable rollback targets because they failed startup.

After the assessment, the owner can remove project-owned AWS resources once the deployment and evidence are no longer needed. Stop active runs and confirm dependencies before deleting the endpoint, then review unused endpoint configurations, models, pipeline resources, registry assets, and S3 artifacts. Retain the required evidence and any approved rollback candidates. Review shared IAM roles or the OIDC provider separately before removing access.

## Evidence, limitations, and provenance

- [Evidence index and rubric mapping](docs/evidence-index.md) and one-page technical decision note ([PDF](docs/technical-decision-note.pdf), [Markdown](docs/technical-decision-note.md)). Demonstration recording is pending T13.
- Evaluation uses synthetic data. Smoke results cover selected cases, and classification confidence does not measure real-world accuracy. One live Security triage request returned `502` and a subsequent request returned `200`. The exact failure cause was not verified.
- Sensitive-data detection and free-text prompt-injection protections are limited to supported patterns and policy checks. Use synthetic or sanitized inputs and independently review generated summaries and advice.
- **Reused components.** The project uses pinned open-source libraries, the AWS prebuilt scikit-learn container and managed services, and upstream GitHub Actions for checkout, Python setup, and AWS credentials. **Project-specific work.** The repository history records the synthetic dataset generator, classifier and gate, pipeline and serving adapter, deployment script, API, handover safety checks, and tests. This describes the checked-in implementation without assigning individual authorship.
