"""FastAPI endpoints for incident classification and handover."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.bedrock_handover import BedrockHandover, Handover
from app.safety import contains_sensitive_data
from app.sagemaker_inference import (
    Classification,
    InferenceResponseError,
    InferenceTimeout,
    InferenceUnavailable,
    SageMakerInference,
)


app = FastAPI(title="AI Incident Triage")
inference = SageMakerInference()
handover_generator = BedrockHandover()


class IncidentDescription(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(strict=True, min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def validate_incident_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Incident text must not be blank.")
        if contains_sensitive_data(text):
            raise ValueError("Incident text contains a sensitive value.")
        return text


class TriageResult(Classification):
    handover: Handover


@app.exception_handler(400)
@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _error: Exception) -> JSONResponse:
    # Default validation details can include the submitted description.
    return JSONResponse(status_code=422, content={
        "detail": "Send a JSON object with nonblank text of at most 4000 characters and omit sensitive values.",
    })


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/classify")
def classify(incident: IncidentDescription) -> Classification:
    try:
        return inference.classify(incident.text)
    except InferenceResponseError:
        raise HTTPException(status_code=502, detail="The model did not return a valid classification.") from None
    except InferenceUnavailable:
        raise HTTPException(status_code=503, detail="The inference service is unavailable.") from None
    except InferenceTimeout:
        raise HTTPException(status_code=504, detail="The inference request timed out.") from None


@app.post("/triage")
def triage(incident: IncidentDescription) -> TriageResult:
    classification = classify(incident)
    try:
        handover = handover_generator.generate(incident.text, classification)
    except InferenceResponseError:
        raise HTTPException(status_code=502, detail="The model did not return a valid handover.") from None
    except InferenceUnavailable:
        raise HTTPException(status_code=503, detail="The handover service is unavailable.") from None
    except InferenceTimeout:
        raise HTTPException(status_code=504, detail="The handover request timed out.") from None
    return TriageResult(category=classification.category, confidence=classification.confidence, handover=handover)
