"""Single-incident JSON inference hooks for the SageMaker scikit-learn image."""

import json
from pathlib import Path

from joblib import load


JSON_CONTENT_TYPE = "application/json"


def model_fn(model_dir):
    return load(Path(model_dir) / "model.joblib")


def input_fn(request_body, content_type):
    if not content_type or content_type.partition(";")[0].strip().lower() != JSON_CONTENT_TYPE:
        raise ValueError("Content-Type must be application/json.")
    try:
        if isinstance(request_body, bytes):
            request_body = request_body.decode("utf-8")
        payload = json.loads(request_body)
    except (TypeError, ValueError) as error:
        raise ValueError("Request body must be valid UTF-8 JSON.") from error

    if not isinstance(payload, dict) or payload.keys() != {"text"}:
        raise ValueError("Request must be a JSON object containing only the 'text' field.")
    text = payload["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The 'text' field must be a non-empty string.")
    return [text.strip()]


def predict_fn(input_data, model):
    category = model.predict(input_data)[0]
    prediction = {"category": str(category)}
    if hasattr(model, "predict_proba"):
        class_index = list(model.classes_).index(category)
        prediction["confidence"] = float(model.predict_proba(input_data)[0, class_index])
    return prediction


def output_fn(prediction, accept):
    if accept not in (None, "", "*/*", JSON_CONTENT_TYPE):
        raise ValueError("Accept must allow application/json.")
    # The scikit-learn serving transformer converts this tuple into an HTTP response.
    return json.dumps(prediction, allow_nan=False), JSON_CONTENT_TYPE
