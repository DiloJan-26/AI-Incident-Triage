import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError, ConnectTimeoutError, NoCredentialsError, ReadTimeoutError
from fastapi.testclient import TestClient

from app import main
from app.sagemaker_inference import SageMakerInference


INCIDENT = "SQL queries stall while the invoice rows are locked."
PRIVATE_DETAIL = "synthetic private detail"
ENDPOINT_URL = "https://runtime.sagemaker.ap-south-1.amazonaws.com"


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("SAGEMAKER_ENDPOINT_NAME", "example-test-endpoint")
    runtime = Mock()
    create_client = Mock(return_value=runtime)
    monkeypatch.setattr("app.sagemaker_inference.boto3.client", create_client)
    monkeypatch.setattr(main, "inference", SageMakerInference())
    with TestClient(main.app) as client:
        yield client, create_client, runtime


def aws_error(code, status):
    return ClientError({
        "Error": {"Code": code, "Message": PRIVATE_DETAIL},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }, "InvokeEndpoint")


def test_health_is_application_liveness_only(api, monkeypatch):
    client, create_client, runtime = api
    monkeypatch.delenv("AWS_REGION")
    monkeypatch.delenv("SAGEMAKER_ENDPOINT_NAME")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    create_client.assert_not_called()
    runtime.invoke_endpoint.assert_not_called()


def test_classify_invokes_configured_endpoint_and_reuses_client(api):
    client, create_client, runtime = api
    first = BytesIO(b'{"category":"Database","confidence":0.91,"model_version":99}')
    second = BytesIO(b'{"category":"Database","confidence":1}')
    runtime.invoke_endpoint.side_effect = [{"Body": first}, {"Body": second}]

    response = client.post("/classify", json={"text": INCIDENT})
    assert response.status_code == 200
    assert response.json() == {"category": "Database", "confidence": 0.91}
    invocation = runtime.invoke_endpoint.call_args.kwargs
    assert invocation["EndpointName"] == "example-test-endpoint"
    assert invocation["ContentType"] == invocation["Accept"] == "application/json"
    assert json.loads(invocation["Body"]) == {"text": INCIDENT}

    response = client.post("/classify", json={"text": "é" * 4000})
    assert response.status_code == 200
    assert response.json() == {"category": "Database", "confidence": 1.0}
    assert runtime.invoke_endpoint.call_count == 2
    assert first.closed and second.closed
    assert create_client.call_count == 1
    assert create_client.call_args.args == ("sagemaker-runtime",)
    options = create_client.call_args.kwargs
    assert set(options) == {"region_name", "config"}
    assert options["region_name"] == "ap-south-1"
    assert options["config"].connect_timeout == 5
    assert options["config"].read_timeout == 70
    assert options["config"].retries["total_max_attempts"] == 1


@pytest.mark.parametrize("body", [
    b"", b"{", b"\xff", b"null", b"[]", b"{}", b'{"text":null}', b'{"text":42}',
    b'{"text":""}', b'{"text":" \\t\\n"}', json.dumps({"text": PRIVATE_DETAIL * 400}).encode(),
    json.dumps({"text": INCIDENT, "extra": PRIVATE_DETAIL}).encode(),
])
def test_invalid_request_returns_422_without_invoking_aws(api, body, caplog):
    client, create_client, runtime = api
    response = client.post("/classify", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert PRIVATE_DETAIL not in response.text
    assert INCIDENT not in response.text
    assert PRIVATE_DETAIL not in caplog.text
    assert INCIDENT not in caplog.text
    create_client.assert_not_called()
    runtime.invoke_endpoint.assert_not_called()


@pytest.mark.parametrize("body", [
    b"", b"not JSON", b"[]", b'{"category":"Other","confidence":0.5}', b'{"category":"Network"}',
    b'{"category":"Network","confidence":-0.1}', b'{"category":"Network","confidence":1.1}',
    b'{"category":"Network","confidence":NaN}', b'{"category":"Network","confidence":Infinity}',
    b'{"category":"Network","confidence":true}', b'{"category":"Network","confidence":"0.5"}',
])
def test_invalid_upstream_response_returns_502_and_closes_stream(api, body):
    client, _, runtime = api
    stream = BytesIO(body)
    runtime.invoke_endpoint.return_value = {"Body": stream}
    response = client.post("/classify", json={"text": INCIDENT})
    assert response.status_code == 502
    assert response.json() == {"detail": "The model did not return a valid classification."}
    assert stream.closed
    assert runtime.invoke_endpoint.call_count == 1


@pytest.mark.parametrize("error,status", [
    (aws_error("ModelError", 424), 502),
    (aws_error("ServiceUnavailable", 503), 503),
    (aws_error("ModelNotReadyException", 429), 503),
    (aws_error("AccessDeniedException", 403), 503),
    (NoCredentialsError(), 503),
    (ReadTimeoutError(endpoint_url=ENDPOINT_URL), 504),
    (ConnectTimeoutError(endpoint_url=ENDPOINT_URL), 504),
    (aws_error("GatewayTimeout", 504), 504),
])
def test_upstream_errors_are_sanitized_and_not_retried(api, error, status, caplog):
    client, _, runtime = api
    runtime.invoke_endpoint.side_effect = error
    response = client.post("/classify", json={"text": INCIDENT})
    assert response.status_code == status
    for sensitive in (PRIVATE_DETAIL, INCIDENT, ENDPOINT_URL):
        assert sensitive not in response.text
        assert sensitive not in caplog.text
    assert runtime.invoke_endpoint.call_count == 1


def test_timeout_reading_response_body_returns_504_and_closes_stream(api):
    client, _, runtime = api
    stream = Mock()
    stream.read.side_effect = ReadTimeoutError(endpoint_url=ENDPOINT_URL)
    runtime.invoke_endpoint.return_value = {"Body": stream}
    response = client.post("/classify", json={"text": INCIDENT})
    assert response.status_code == 504
    stream.close.assert_called_once_with()


@pytest.mark.parametrize("variable", ["AWS_REGION", "SAGEMAKER_ENDPOINT_NAME"])
def test_missing_configuration_returns_503_without_initializing_aws(api, monkeypatch, variable):
    client, create_client, runtime = api
    monkeypatch.delenv(variable)
    assert client.post("/classify", json={"text": INCIDENT}).status_code == 503
    create_client.assert_not_called()
    runtime.invoke_endpoint.assert_not_called()


def test_missing_credentials_at_client_creation_returns_503(api):
    client, create_client, runtime = api
    create_client.side_effect = NoCredentialsError()
    assert client.post("/classify", json={"text": INCIDENT}).status_code == 503
    runtime.invoke_endpoint.assert_not_called()
