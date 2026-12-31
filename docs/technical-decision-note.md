# Technical decision note

**AI Incident Triage · Applied AI Deployment assessment**

## Architecture and implementation

TF-IDF with logistic regression is a lightweight, reproducible baseline for four incident categories. SageMaker Processing fits and evaluates it in the cloud within the available quota. Serverless inference suits intermittent assessment traffic and avoids a continuously provisioned serving instance. FastAPI gives operators a small typed JSON API. Amazon Nova Micro generates concise handovers through managed Bedrock Converse, while SageMaker supplies the classification. GitHub Actions OIDC grants short-lived, branch-scoped deployment credentials.

## Registration and release

Both accuracy and macro F1 must reach 0.85 before the pipeline registers a candidate for manual approval. On the synthetic, scenario-separated 320/80 split, logistic regression scored 1.00/1.00 and the dummy candidate was rejected at 0.25/0.10. Four live synthetic smoke cases matched their expected categories. Confidence is a model score and does not estimate real-world accuracy. V1 and V2 failed container startup. V3 reused V2's gated artifact with corrected serving settings, was manually approved and deployed, and served successfully. The cloud pipeline definition was updated afterward.

## Foundation-model safety

Input screening rejects supported sensitive patterns before either model call. The app treats incident text as untrusted, validates handover JSON, enforces the category’s team and allowed actions and evidence, and screens generated text for supported sensitive values and recognized unsafe directives. Advice requires human review. Pattern-based screening and prompt-injection protections have limited coverage, and generated facts still need verification.

## Failure handling

Invalid or sensitive input returns `422`. Unusable model responses return `502`, dependency or credential unavailability returns `503`, and upstream timeouts return `504`. Errors omit raw provider details. One live Security triage request returned `502` and a subsequent request returned `200`. The exact cause was not verified.

## Rollback and verification

An authorized rollback selects an older approved version with known-good startup in the manual deployment workflow. Verify the active configuration and package association, then run synthetic inference. Rollback was verified with mocked AWS clients. A live rollback remains unverified, and V1 and V2 are unsuitable rollback targets.
