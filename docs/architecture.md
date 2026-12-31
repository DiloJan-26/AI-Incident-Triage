# System Architecture

## ML Model Lifecycle — Training, Registration and Deployment

An operator starts the automated SageMaker pipeline, which evaluates each candidate before conditional registration. A reviewer approves the selected package and dispatches the separate GitHub Actions deployment workflow.

```mermaid
flowchart TB
    subgraph LOCAL[Local development]
        direction LR
        SOURCE["Synthetic incident dataset and Processing code"]
        OPERATOR(["Operator"])
    end

    subgraph TRAINING[AWS · training and registration]
        direction TB
        INPUTS["S3 · versioned input data and code"]
        PIPELINE["SageMaker Pipeline"]
        TRAIN["TrainEvaluate · SageMaker Processing"]
        EVAL["S3 · evaluation report"]
        MODEL["S3 · model archive"]
        GATE{"Accuracy and macro F1 both ≥ 0.85?"}
        REJECT["Reject candidate · no registration"]
        REGISTER["Model Registry · PendingManualApproval"]
        APPROVAL["Reviewer approves the selected package"]

        PIPELINE --> TRAIN
        INPUTS -->|Read| TRAIN
        TRAIN -->|Write| EVAL
        TRAIN -->|Write| MODEL
        EVAL -->|Evaluation property file| GATE
        GATE -->|Fail| REJECT
        GATE -->|Pass| REGISTER
        MODEL -.->|Model archive reference| REGISTER
        REGISTER --> APPROVAL
    end

    subgraph ACTIONS[GitHub Actions · separate deployment workflow]
        direction TB
        DISPATCH["Manual dispatch on main · exact version"]
        DEPLOY["Verify approval · deploy and verify package"]
    end

    subgraph SERVING[AWS · authentication and serving]
        direction TB
        STS["AWS STS · assume deploy role"]
        ENDPOINT["SageMaker Serverless endpoint"]
    end

    SOURCE -->|Upload inputs| INPUTS
    OPERATOR -->|Start pipeline| PIPELINE
    APPROVAL -->|Select approved version| DISPATCH
    DISPATCH -->|GitHub OIDC token| STS
    STS -->|Temporary AWS credentials| DEPLOY
    DEPLOY -->|Deploy approved model| ENDPOINT

    classDef decision fill:#fff4dc,stroke:#a66519,color:#36220b
    classDef failure fill:#fce8e8,stroke:#a64040,color:#4a1c1c
    classDef service fill:#e5f2fb,stroke:#24638a,color:#102d42
    classDef action fill:#eee9f8,stroke:#705397,color:#302247
    class GATE,APPROVAL decision
    class REJECT failure
    class INPUTS,PIPELINE,TRAIN,EVAL,MODEL,REGISTER,STS,ENDPOINT service
    class DISPATCH,DEPLOY action
```

## Runtime Inference — Incident Classification and AI Handover

FastAPI consumes SageMaker and Bedrock models through authenticated runtime calls. The API screens input before inference, validates predictions and generated handovers, and returns sanitized errors when a call or validation fails.

```mermaid
flowchart TB
    subgraph LOCAL[Local application]
        direction TB
        OPERATOR(["Operator"])
        API{"FastAPI route"}
        HEALTH(["Local liveness · no AWS call"])
        INPUT{"Valid request and sensitive-data screening?"}
        BADINPUT["HTTP 422 · invalid or sensitive input"]
        PREDICTION{"Valid SageMaker prediction?"}
        CLASSIFICATION(["Category and confidence"])
        SCHEMA["Validate structured JSON"]
        POLICY["Enforce category team, allowed actions and evidence"]
        HANDOVER(["Prediction and advisory handover for human review"])
        BADOUTPUT["HTTP 502 · sanitized invalid-output error"]
        DEPENDENCY["Sanitized failure · 502 model error, 503 unavailable, 504 timeout"]

        OPERATOR --> API
        API -->|GET /health| HEALTH
        API -->|POST /classify or /triage| INPUT
        INPUT -->|Rejected| BADINPUT
        PREDICTION -->|Valid /classify| CLASSIFICATION
        PREDICTION -->|Failed · skip Bedrock| DEPENDENCY
        SCHEMA -->|Valid| POLICY
        SCHEMA -->|Invalid| BADOUTPUT
        POLICY -->|Accepted| HANDOVER
        POLICY -->|Rejected| BADOUTPUT
    end

    subgraph AWS[AWS · managed inference]
        direction LR
        ENDPOINT["SageMaker Serverless classification"]
        BEDROCK["Bedrock Converse · Nova Micro"]
    end

    INPUT -->|Accepted · signed boto3 call| ENDPOINT
    ENDPOINT -->|Prediction or failure| PREDICTION
    PREDICTION -->|Valid /triage · signed boto3 call| BEDROCK
    BEDROCK -->|Generated handover| SCHEMA
    BEDROCK -->|Invocation failure| DEPENDENCY

    classDef decision fill:#fff4dc,stroke:#a66519,color:#36220b
    classDef failure fill:#fce8e8,stroke:#a64040,color:#4a1c1c
    classDef service fill:#e5f2fb,stroke:#24638a,color:#102d42
    class API,INPUT,PREDICTION,SCHEMA,POLICY decision
    class BADINPUT,BADOUTPUT,DEPENDENCY failure
    class ENDPOINT,BEDROCK service
```
