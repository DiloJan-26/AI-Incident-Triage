# Technical Decision Note

**AI Incident Triage — Applied AI Deployment**

## 1. Architecture and Implementation

TF-IDF with logistic regression was selected as a lightweight, reproducible baseline for four incident categories. SageMaker Processing provides automated cloud-based training and evaluation within available resource quotas.

SageMaker Serverless Inference supports intermittent traffic without a continuously provisioned serving instance. FastAPI provides typed JSON endpoints, while Amazon Nova Micro generates advisory handovers through Bedrock Converse.

GitHub Actions separates model deployment from training and uses OIDC for short-lived AWS deployment credentials.

## 2. Model Registration and Release

The pipeline requires accuracy and macro F1 of at least 0.85 as prototype acceptance thresholds, with manual approval before deployment. Macro F1 ensures that performance across all incident categories is considered.

- **Logistic regression:** 1.00 accuracy and 1.00 macro F1.
- **Dummy candidate:** Rejected with 0.25 accuracy and 0.10 macro F1.
- **Live inference:** Four out of four synthetic cases classified correctly.

Evaluation used a scenario-separated split of 320 training and 80 evaluation samples. These results do not establish real-world accuracy.

V3 reused V2’s quality-gated model artifact with corrected container settings and was manually approved and deployed successfully. The cloud pipeline definition was updated to incorporate these corrections.

## 3. Foundation Model Safety

Incident descriptions are treated as untrusted input. Sensitive-data screening runs before either model invocation, and generated handovers are validated before returning them to users.

The implemented controls include:

- Structured JSON validation.
- Category-specific team, action, and evidence policies.
- Sensitive-data and unsafe-directive screening.

Recommendations remain advisory and require human review. Pattern-based screening and prompt-injection protection have limited coverage.

## 4. Failure Handling

The API returns sanitized error responses without exposing raw provider details or submitted incident descriptions.

- **422:** Invalid or sensitive input.
- **502:** Unusable model responses.
- **503:** Unavailable dependencies or credentials.
- **504:** Upstream timeouts.

During live verification, a Security triage request returned 502 and subsequently succeeded with 200. The exact cause remains unverified.

## 5. Rollback and Verification

Rollback uses the manual deployment workflow to select an older approved model version with known-good startup.

Verify the active endpoint configuration and registered model package association, then run synthetic inference. Rollback was verified using mocked AWS clients.