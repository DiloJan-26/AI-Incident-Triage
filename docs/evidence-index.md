# Assessment evidence index

The root [`evidence/`](../evidence/) directory holds 17 files: 15 preserved cloud and API captures and two local model evaluation reports. Account identifiers in AWS metadata were already replaced with placeholders in the supplied extracts. Live captures record the tested requests and configurations. Mocked tests cover repeatable failure paths without changing AWS resources.

## Evidence inventory

| File | What it records |
| --- | --- |
| [model-v1-evaluation.json](../evidence/model-v1-evaluation.json) | V1 evaluation on 320 training and 80 evaluation samples. Accuracy and macro F1 were both 1.00. |
| [model-v2-evaluation.json](../evidence/model-v2-evaluation.json) | V2 evaluation with the same thresholds and metrics. The two supplied evaluation extracts are byte-for-byte identical. |
| [pipeline-execution.json](../evidence/pipeline-execution.json) | Successful `TrainEvaluate`, `QualityGate`, and `RegisterCandidate` steps. The recorded registration is V2. |
| [approved-model-v3.json](../evidence/approved-model-v3.json) | V3 package `Completed` and `Approved`, with the corrected inference environment. |
| [deployed-model.json](../evidence/deployed-model.json) | Deployed SageMaker model linked to registered package V3. |
| [endpoint-config.json](../evidence/endpoint-config.json) | V3 model with serverless memory of 2,048 MB and maximum concurrency of 1. |
| [endpoint-status.json](../evidence/endpoint-status.json) | Endpoint `InService` with the V3 endpoint configuration. |
| [live-classification-smoke-tests.json](../evidence/live-classification-smoke-tests.json) | Four synthetic inputs with matching Application, Database, Network, and Security predictions. |
| [classification-api-response.json](../evidence/classification-api-response.json) | Live `/classify` response with the Database prediction and confidence. |
| [bedrock-invocation.json](../evidence/bedrock-invocation.json) | Successful Bedrock response with `end_turn` and token usage. |
| [triage-integration-response.txt](../evidence/triage-integration-response.txt) | Earlier `/triage` HTTP 200 and a complete Database handover. The later policy results are recorded below. |
| [database-triage-validation.txt](../evidence/database-triage-validation.txt) | HTTP 200 Database handover with entries matching the enforced policy. |
| [security-triage-initial-failure.txt](../evidence/security-triage-initial-failure.txt) | Initial HTTP 502 with a sanitized classification error. The exact cause was not verified. |
| [security-triage-retry-success.txt](../evidence/security-triage-retry-success.txt) | Subsequent HTTP 200 with a Security handover matching the enforced policy. |
| [sensitive-data-blocking.txt](../evidence/sensitive-data-blocking.txt) | Generic HTTP 422 from both inference routes for sensitive input. Mocked tests verify that blocked input reaches neither AWS service. |
| [local_model_evaluation.json](../evidence/local_model_evaluation.json) | Local logistic evaluation and passing registration gate. |
| [local_rejected_model_evaluation.json](../evidence/local_rejected_model_evaluation.json) | Local dummy evaluation and failed registration gate. |

## Rubric coverage

Weights below are the assessment rubric. The mapping identifies available evidence and outstanding verification.

### A. Model Deployment and Inference — 50 marks

| Requirement | Marks | Supporting evidence and scope |
| --- | ---: | --- |
| Automated cloud ML pipeline | 10 | [Cloud execution](../evidence/pipeline-execution.json), [pipeline builder](../pipelines/build_pipeline.py), and [Processing entry point](../ml/processing_entrypoint.py). |
| Evaluation gate and failure test | 10 | [V2 evaluation](../evidence/model-v2-evaluation.json), [local dummy rejection](../evidence/local_rejected_model_evaluation.json), [threshold tests](../tests/test_model_gate.py), and [rejection branch tests](../tests/test_sagemaker_pipeline.py). The captured dummy rejection is local. |
| Model registry, versioning and approval | 10 | [V2 conditional registration](../evidence/pipeline-execution.json), [V3 approval and environment](../evidence/approved-model-v3.json), and [deployment approval tests](../tests/test_deploy_model.py). V3 reused V2's gated artifact and was manually approved. |
| Separate CI/CD deployment workflow | 10 | [CI](../.github/workflows/ci.yml), [manual OIDC deployment workflow](../.github/workflows/deploy-model.yml), and [V3 deployment run](https://github.com/DiloJan-26/AI-Incident-Triage/actions/runs/52913549593). The run link may require repository access. |
| Authenticated inference and model verification | 7 | [SageMaker client](../app/sagemaker_inference.py), [InService endpoint](../evidence/endpoint-status.json), [serverless configuration](../evidence/endpoint-config.json), [registered package association](../evidence/deployed-model.json), and [four live smoke cases](../evidence/live-classification-smoke-tests.json). |
| Rollback strategy and verification | 3 | [Rollback procedure](../README.md#rollback-and-cleanup) and [mocked rollback regression](../tests/test_deploy_model.py). Live rollback remains unverified. V1 and V2 failed startup. |

### B. Foundation Model Integration — 40 marks

| Requirement | Marks | Supporting evidence and scope |
| --- | ---: | --- |
| Successful managed FM integration | 10 | [Bedrock invocation](../evidence/bedrock-invocation.json), [live triage integration](../evidence/triage-integration-response.txt), and [Converse adapter](../app/bedrock_handover.py). |
| Output validation | 8 | [Schema and finish checks](../app/bedrock_handover.py), [malformed and truncated response tests](../tests/test_bedrock_handover.py), and [Database validation example](../evidence/database-triage-validation.txt). |
| Sensitive data protection | 8 | [Input and output screening](../app/safety.py), [live HTTP 422 responses](../evidence/sensitive-data-blocking.txt), and [mocked no-invocation assertions](../tests/test_api.py). Detection covers documented patterns. |
| Output safety and guardrails | 8 | [Category policy and output enforcement](../app/bedrock_handover.py), [unsafe-output and injection regression tests](../tests/test_api.py), and [Security handover](../evidence/security-triage-retry-success.txt). Free-text protections have limited scope. |
| Safe dependency failure handling | 6 | [API status mappings](../app/main.py), [mocked failure and timeout cases](../tests/test_api.py), and the [initial Security failure](../evidence/security-triage-initial-failure.txt) and [successful retry](../evidence/security-triage-retry-success.txt). The exact live failure cause was not verified. |

### C. Documentation and Reproducibility — 10 marks

| Requirement | Marks | Supporting evidence and scope |
| --- | ---: | --- |
| Architecture diagram | 3 | [Architecture and trust boundaries](architecture.md) and [static demo diagram](architecture.svg). |
| Repository and execution instructions | 3 | [Repository setup and commands](../README.md), [configuration example](../.env.example), and [technical decision note](technical-decision-note.pdf). |
| Demonstration and supporting evidence | 4 | The 15 cloud and API captures and two local evaluations support the demonstration. Recording is pending T13. |
