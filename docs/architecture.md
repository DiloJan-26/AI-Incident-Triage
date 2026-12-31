# Architecture

The release workflow delivers an approved version to the same serverless endpoint used by the local FastAPI runtime. The deployment workflow and the application authenticate separately. [Static diagram for the demonstration](architecture.svg)

```mermaid
flowchart LR
    subgraph LOCAL[Local development and application]
        direction TB
        DATA["Synthetic dataset and processing code"]
        USER(["Operator with a synthetic incident"])
        API["FastAPI · /health, /classify, /triage"]
        INPUT{"Request and sensitive-data validation"}
        ROUTE{"Route with validated category and confidence"}
        OUTPUT{"JSON schema and category-aware safety policy"}
        RESULT(["Incident handover"])
        CLASS(["Classification only"])
        BADINPUT["Sanitized HTTP 422"]
        BADOUTPUT["Sanitized HTTP 502"]
        USER --> API --> INPUT
        INPUT -->|Rejected| BADINPUT
        ROUTE -->|/classify| CLASS
        OUTPUT -->|Accepted| RESULT
        OUTPUT -->|Rejected| BADOUTPUT
    end

    subgraph GH[GitHub Actions]
        direction TB
        CI["CI · local tests with mocked AWS"]
        DEPLOY["Manual deployment · main · exact version"]
    end

    subgraph AWS[AWS account · ap-south-1 entry region]
        direction TB
        S3["S3 · versioned inputs and execution outputs"]
        PIPE["SageMaker Pipeline"]
        TRAIN["TrainEvaluate · SageMaker Processing"]
        GATE{"Accuracy ≥ 0.85 and macro F1 ≥ 0.85?"}
        REJECT["RejectCandidate · no package registered"]
        REG["Model Registry · PendingManualApproval"]
        APPROVE["Manual approval of the selected version"]
        STS["AWS STS · OIDC deploy role"]
        INFER["SageMaker Serverless · 2,048 MB · concurrency 1"]
        FM["Bedrock Converse · Nova Micro APAC profile"]
        S3 --> PIPE --> TRAIN --> GATE
        TRAIN -.->|Report and model artifact| S3
        GATE -->|Fail| REJECT
        GATE -->|Pass| REG --> APPROVE
        STS -->|Deploy and verify approved package| INFER
    end

    DATA --> S3
    APPROVE --> DEPLOY
    DEPLOY -->|GitHub OIDC token| STS
    INPUT -->|Valid · boto3 AWS identity| INFER
    INFER -->|Category and confidence| ROUTE
    ROUTE -->|/triage · boto3 AWS identity| FM
    FM -->|Generated JSON| OUTPUT

    classDef decision fill:#fff4dc,stroke:#a66519,color:#36220b
    classDef failed fill:#fce8e8,stroke:#a64040,color:#4a1c1c
    classDef service fill:#e5f2fb,stroke:#24638a,color:#102d42
    class GATE,INPUT,ROUTE,OUTPUT decision
    class REJECT,BADINPUT,BADOUTPUT failed
    class S3,PIPE,TRAIN,REG,STS,INFER,FM service
```

- **Release lineage.** The recorded pipeline run registered V2. V3 reused the quality-gated V2 artifact with corrected inference-container settings, was manually approved and deployed, and served inference. The pipeline definition was updated afterward. See the [release evidence](evidence-index.md).
- **Runtime boundary.** FastAPI uses the boto3 default credential chain for signed SageMaker Runtime and Bedrock Runtime calls. GitHub Actions assumes a separate deploy role through OIDC. `/health` checks only the local process.
- **Failure behavior.** A failed classification skips Bedrock. The API returns sanitized `502`, `503`, or `504` responses for unusable model output, unavailable dependencies, or upstream timeouts respectively. Handover advice requires human review.
