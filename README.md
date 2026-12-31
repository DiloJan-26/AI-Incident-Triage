# AI Incident Triage

## Project Overview

IT service desk and operations teams need to route incident reports and prepare a useful handover before an investigator takes over. AI Incident Triage classifies a description as Application, Database, Network, or Security. The project’s trained classifier supplies the category and confidence. Amazon Bedrock Nova Micro uses that prediction and the incident description to draft an advisory handover for human review.

## System Architecture

- [ML model lifecycle](docs/architecture.md#ml-model-lifecycle--training-registration-and-deployment) · S3, SageMaker Pipelines and Processing, scikit-learn TF-IDF and logistic regression, Model Registry, and GitHub Actions with AWS STS and OIDC.
- [Runtime inference](docs/architecture.md#runtime-inference--incident-classification-and-ai-handover) · Python 3.12, FastAPI, Uvicorn, Pydantic, boto3, SageMaker Serverless Inference, and Amazon Bedrock Converse.

Model release is independent of the API process. The runtime uses the approved model already serving on the endpoint.

## Implementation and Results

| Capability | Implementation and verification |
| --- | --- |
| Automated training and conditional registration | The native SageMaker pipeline runs `TrainEvaluate` in Processing, reads its evaluation JSON, and registers passing candidates as `PendingManualApproval`. A failing candidate registers no package. [Cloud execution](evidence/pipeline-execution.json) · [Pipeline tests](tests/test_sagemaker_pipeline.py) |
| Approval and separate deployment | Manual approval precedes the version-specific deployment workflow. The deploy script verifies the active endpoint configuration and model package association. [Approved package](evidence/approved-model-v3.json) · [Deployment workflow](.github/workflows/deploy-model.yml) · [Package association](evidence/deployed-model.json) |
| Authenticated classification | boto3 invokes the serverless endpoint using the default AWS credential chain. All four live synthetic smoke cases matched their expected labels. The captured endpoint was `InService` at 2,048 MB memory and concurrency 1. [Smoke cases](evidence/live-classification-smoke-tests.json) · [Endpoint config](evidence/endpoint-config.json) · [Endpoint status](evidence/endpoint-status.json) |
| Managed handover generation | `/triage` calls Nova Micro after successful classification, validates its structured output, and enforces the category’s team, actions, and evidence choices. [Converse capture](evidence/bedrock-invocation.json) · [Live handover](evidence/triage-integration-response.txt) · [Validation tests](tests/test_bedrock_handover.py) |
| Input protection and failure handling | Shared screening runs before either model call. The API sanitizes errors for invalid input, unusable model output, unavailable dependencies, and timeouts. [Live input blocking](evidence/sensitive-data-blocking.txt) · [Mocked API tests](tests/test_api.py) |

The seed-42 synthetic dataset is split by scenario into 320 training and 80 evaluation samples. Accuracy measures the overall fraction of correct predictions. Macro F1 gives each category equal weight when summarizing precision and recall. Both must reach **0.85**, the prototype’s release threshold. Performance on real incidents remains unmeasured.

| Candidate | Accuracy | Macro F1 | Gate |
| --- | ---: | ---: | --- |
| Logistic regression | 1.00 | 1.00 | Passed · [Cloud V2 evaluation](evidence/model-v2-evaluation.json) · [Local evaluation](evidence/local_model_evaluation.json) |
| Dummy baseline | 0.25 | 0.10 | Rejected · [Local failure test](evidence/local_rejected_model_evaluation.json) |

## Setup and Execution

Use Python 3.12 and PowerShell from the repository root. Dependencies are pinned in `requirements.txt`. For cloud operations, use AWS CLI v2 or the AWS Console and approved credentials in `ap-south-1`. The API uses the boto3 default credential chain, with `sagemaker:InvokeEndpoint` for classification and `bedrock:InvokeModel` for triage. [Configuration example](.env.example)

### Local training and tests

Create `.venv` if it is absent. The test suite has 176 passing tests and uses synthetic data and mocked AWS clients. Local model runs write under ignored `artifacts/` directories. [CI workflow](.github/workflows/ci.yml)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe ml/generate_dataset.py
foreach ($candidate in 'logistic','dummy') {
  .\.venv\Scripts\python.exe ml/train_evaluate.py --input-data data/synthetic_incidents.csv --model-output-dir "artifacts/$candidate" --evaluation-output-dir "artifacts/$candidate" --candidate-type $candidate
}
.\.venv\Scripts\python.exe -m pytest -q tests
```

### Run the API

```powershell
$env:AWS_REGION = 'ap-south-1'
$env:SAGEMAKER_ENDPOINT_NAME = 'ai-incident-triage-endpoint'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

`BEDROCK_REGION` falls back to `AWS_REGION`. The default `BEDROCK_MODEL_ID` is `apac.amazon.nova-micro-v1:0`.

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Reports local liveness without invoking AWS. |
| `POST /classify` | Accepts nonblank `text` of up to 4,000 characters and returns `category` and `confidence`. |
| `POST /triage` | Accepts the same input and adds a `handover` with summary, potential impact, assigned team, advisory actions, and evidence needed. |

From a second terminal, use synthetic input. The POST examples make live AWS inference calls. [Captured classification response](evidence/classification-api-response.json)

```powershell
$incident = @{ text = 'SQL queries scan every row after an index change.' } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/classify -Method Post -ContentType 'application/json' -Body $incident
Invoke-RestMethod http://127.0.0.1:8000/triage -Method Post -ContentType 'application/json' -Body $incident
```

### Reproduce the cloud pipeline

Use an existing S3 bucket and the `AIIncidentTriage` model package group in `ap-south-1`. The operator needs permission to upload inputs, manage the pipeline, and pass the SageMaker execution role. That role needs input and artifact access and permissions to run Processing and register model packages. Replace the example names and role ARN before running live commands.

The Python command generates `artifacts/pipeline-definition.json` offline. The AWS CLI commands upload inputs, update the named pipeline, and start a live run. Use `create-pipeline` with the same arguments for a new pipeline. To exercise rejection, set `CandidateType` to `dummy` when starting a run. [Create pipeline](https://docs.aws.amazon.com/cli/latest/reference/sagemaker/create-pipeline.html) · [Update pipeline](https://docs.aws.amazon.com/cli/latest/reference/sagemaker/update-pipeline.html) · [Start execution](https://docs.aws.amazon.com/cli/latest/reference/sagemaker/start-pipeline-execution.html)

```powershell
$bucket = 'your-existing-bucket'
$prefix = 'inputs/v1'
$pipeline = 'your-pipeline-name'
$roleArn = 'arn:aws:iam::000000000000:role/example-sagemaker-execution'
.\.venv\Scripts\python.exe -m pipelines.build_pipeline --region ap-south-1 --bucket $bucket --input-prefix $prefix --execution-role-arn $roleArn --model-package-group AIIncidentTriage --candidate-type logistic
aws s3 cp data/synthetic_incidents.csv "s3://$bucket/$prefix/data/synthetic_incidents.csv" --region ap-south-1
foreach ($file in 'processing_entrypoint.py','train_evaluate.py','inference.py') {
  aws s3 cp "ml/$file" "s3://$bucket/$prefix/code/$file" --region ap-south-1
}
aws sagemaker update-pipeline --pipeline-name $pipeline --pipeline-definition file://artifacts/pipeline-definition.json --role-arn $roleArn --region ap-south-1
aws sagemaker start-pipeline-execution --pipeline-name $pipeline --pipeline-parameters 'Name=CandidateType,Value=logistic' --region ap-south-1
```

After a passing run, take the exact package version from `RegisterCandidate`, review its evaluation, and set it to **Approved** in SageMaker Model Registry. In GitHub Actions, dispatch **Deploy approved model** from `main` with that version. Verify the endpoint is `InService`, confirm the active configuration and package association, then send synthetic requests.

## Safety and Failure Handling

Input screening rejects supported sensitive values before either model call, including common emails, recognizable credentials, and explicit passwords or bearer tokens. Incident text is treated as untrusted data. Handover validation checks JSON structure, enforces the category’s approved team, actions, and evidence requests, and screens generated text for sensitive values and recognizable unsafe directives. Recommendations require human review. Pattern checks can miss obfuscated values and novel wording, and they do not verify generated facts. [Safety rules](app/safety.py) · [Database handover](evidence/database-triage-validation.txt)

| HTTP status | Sanitized response condition |
| --- | --- |
| `422` | Invalid or sensitive input. No model call. |
| `502` | Model failure or unusable output, including a rejected handover. |
| `503` | Dependency or credentials unavailable. |
| `504` | Upstream timeout. |

Errors omit raw AWS details and incident contents. Classification failure skips Bedrock. One live Security request returned `502`, and a later request returned `200`. The exact cause was not verified. [Initial failure](evidence/security-triage-initial-failure.txt) · [Successful retry](evidence/security-triage-retry-success.txt)

## Model Release and Rollback

| Version | Release history |
| --- | --- |
| V1 | Passed synthetic evaluation and failed live container startup. [Evaluation](evidence/model-v1-evaluation.json) |
| V2 | Passed the quality gate and was registered by the cloud pipeline. Live container startup failed. [Pipeline execution](evidence/pipeline-execution.json) |
| V3 | Reused V2’s gated model artifact with corrected `PIP_BREAK_SYSTEM_PACKAGES` and `PYTHONPATH` settings. Manually approved and deployed successfully. The cloud pipeline definition was updated afterward. [Approval](evidence/approved-model-v3.json) · [Deployment run](https://github.com/DiloJan-26/AI-Incident-Triage/actions/runs/52913549593) |

The deployment workflow exchanges a GitHub OIDC token with audience `sts.amazonaws.com` for temporary AWS STS credentials. The immutable `main` subject has the form `repo:DiloJan-26@OWNER-ID/AI-Incident-Triage@REPO-ID:ref:refs/heads/main`. Confirm the exact IDs and condition in the role trust policy when reproducing deployment. Configure `AWS_DEPLOY_ROLE_ARN` and `SAGEMAKER_EXECUTION_ROLE_ARN` in GitHub Actions secrets, scope `iam:PassRole` to the execution role, and grant that role artifact and image access. [Deployment workflow](.github/workflows/deploy-model.yml) · [GitHub immutable subject format](https://docs.github.com/en/actions/reference/security/oidc#immutable-subject-claims)

For an authorized rollback, dispatch the workflow with an older approved version with verified container startup. Confirm `InService`, the expected endpoint configuration, and the exact package association, then run synthetic inference. The rollback regression used mocked AWS clients. Live rollback remains unverified. V1 and V2 are unsuitable because they failed startup. [Deployment tests](tests/test_deploy_model.py)

## Project Structure

| Path | Purpose |
| --- | --- |
| [`data/`](data/) · [`ml/`](ml/) | Synthetic dataset, generator, training, evaluation, and serving code. |
| [`pipelines/`](pipelines/) · [`scripts/`](scripts/) | Pipeline definition builder and version-specific deployment script. |
| [`app/`](app/) · [`tests/`](tests/) | API, runtime clients, safety policy, and regression tests. |
| [`.github/workflows/`](.github/workflows/) | CI and independent model deployment. |
| [`evidence/`](evidence/) · [`docs/`](docs/) | Centralized evidence, architecture, and the Technical Decision Note. |

## Supporting Evidence and Contributions

- The [17 evidence files](evidence/) include local evaluations and cloud and API captures. See the [architecture](docs/architecture.md) and the Technical Decision Note in [PDF](docs/technical-decision-note.pdf) or [Markdown](docs/technical-decision-note.md).
- Live smoke checks cover selected synthetic inputs. Prediction confidence is a model score and does not estimate real-world accuracy. The owner can retire project-owned endpoints and unused AWS resources after preserving evidence and checking dependencies and rollback needs.
- The project reuses pinned libraries, AWS managed services and the prebuilt scikit-learn image, and upstream GitHub Actions. Repository history records the project-specific dataset generator, classifier and gate, pipeline and deployment code, API, handover policy, and tests.
