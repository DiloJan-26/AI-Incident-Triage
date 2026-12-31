import json
from io import BytesIO
from unittest.mock import Mock, call

import pytest
from botocore.exceptions import ClientError, ConnectTimeoutError, NoCredentialsError, ReadTimeoutError
from fastapi.testclient import TestClient

from app import main
from app.bedrock_handover import BedrockHandover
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
    monkeypatch.setattr(main, "handover_generator", BedrockHandover())
    with TestClient(main.app) as client:
        yield client, create_client, runtime


@pytest.fixture
def triage_api(api, monkeypatch):
    client, create_client, sagemaker = api
    monkeypatch.setenv("BEDROCK_REGION", "ap-south-1")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "apac.amazon.nova-micro-v1:0")
    bedrock = Mock()

    def select_runtime(service_name, **_options):
        return {"sagemaker-runtime": sagemaker, "bedrock-runtime": bedrock}[service_name]

    create_client.side_effect = select_runtime
    return client, create_client, sagemaker, bedrock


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


@pytest.mark.parametrize("path", ["/classify", "/triage"])
@pytest.mark.parametrize("body", [
    b"", b"{", b"\xff", b"null", b"[]", b"{}", b'{"text":null}', b'{"text":42}',
    b'{"text":""}', b'{"text":" \\t\\n"}', json.dumps({"text": PRIVATE_DETAIL * 400}).encode(),
    json.dumps({"text": INCIDENT, "extra": PRIVATE_DETAIL}).encode(),
])
def test_invalid_request_returns_422_without_invoking_aws(api, path, body, caplog):
    client, create_client, runtime = api
    response = client.post(path, content=body, headers={"Content-Type": "application/json"})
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


def test_triage_preserves_sagemaker_prediction_and_generates_handover_in_order(triage_api):
    client, create_client, sagemaker, bedrock = triage_api
    trace = Mock()
    trace.attach_mock(sagemaker, "sagemaker")
    trace.attach_mock(bedrock, "bedrock")
    original_text = f"  {INCIDENT}\n"
    sagemaker.invoke_endpoint.return_value = {"Body": BytesIO(b'{"category":"Database","confidence":0.54}')}
    handover = {
        "summary": "Invoice queries are waiting on row locks.",
        "potential_impact": "Query delays are possible. The scope is unknown.",
        "responsible_team": "Database operations",
        "recommended_actions": ["Ask an operator to review lock waits."],
        "evidence_needed": ["Collect lock-wait logs."],
    }
    bedrock.converse.return_value = {"stopReason": "end_turn", "output": {"message": {
        "role": "assistant", "content": [{"text": json.dumps(handover)}],
    }}}
    response = client.post("/triage", json={"text": original_text})
    assert response.status_code == 200
    assert response.json() == {"category": "Database", "confidence": 0.54, "handover": handover}

    sagemaker.invoke_endpoint.assert_called_once()
    bedrock.converse.assert_called_once()
    assert [entry.args[0] for entry in create_client.call_args_list] == ["sagemaker-runtime", "bedrock-runtime"]
    invocation = sagemaker.invoke_endpoint.call_args.kwargs
    request = bedrock.converse.call_args.kwargs
    assert trace.mock_calls == [call.sagemaker.invoke_endpoint(**invocation), call.bedrock.converse(**request)]
    assert json.loads(invocation["Body"]) == {"text": original_text}
    assert json.loads(request["messages"][0]["content"][0]["text"]) == {
        "incident_description": original_text, "classification": {"category": "Database", "confidence": 0.54},
    }


@pytest.mark.parametrize("error,status", [
    (aws_error("ModelError", 424), 502), (aws_error("AccessDeniedException", 403), 503),
    (ReadTimeoutError(endpoint_url=ENDPOINT_URL), 504),
])
def test_triage_skips_bedrock_if_classification_fails(triage_api, error, status):
    client, create_client, sagemaker, bedrock = triage_api
    sagemaker.invoke_endpoint.side_effect = error
    response = client.post("/triage", json={"text": INCIDENT})
    assert response.status_code == status
    assert PRIVATE_DETAIL not in response.text
    assert create_client.call_count == 1
    bedrock.converse.assert_not_called()


@pytest.mark.parametrize("code,status,expected", [
    ("AccessDeniedException", 403, 503), ("ThrottlingException", 429, 503), ("ModelTimeoutException", 408, 504),
])
def test_triage_returns_sanitized_bedrock_errors(triage_api, code, status, expected, caplog):
    client, _, sagemaker, bedrock = triage_api
    sagemaker.invoke_endpoint.return_value = {"Body": BytesIO(b'{"category":"Database","confidence":0.54}')}
    bedrock.converse.side_effect = ClientError({
        "Error": {"Code": code, "Message": f"{PRIVATE_DETAIL} {INCIDENT}"},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }, "Converse")
    response = client.post("/triage", json={"text": INCIDENT})
    assert response.status_code == expected
    for sensitive in (PRIVATE_DETAIL, INCIDENT):
        assert sensitive not in response.text
        assert sensitive not in caplog.text
    sagemaker.invoke_endpoint.assert_called_once()
    bedrock.converse.assert_called_once()


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
def test_triage_rejects_unusable_handover(triage_api, stop_reason):
    client, _, sagemaker, bedrock = triage_api
    sagemaker.invoke_endpoint.return_value = {"Body": BytesIO(b'{"category":"Database","confidence":0.54}')}
    bedrock.converse.return_value = {"stopReason": stop_reason, "output": {"message": {
        "role": "assistant", "content": [{"text": '{"summary":"partial"}'}],
    }}}
    response = client.post("/triage", json={"text": INCIDENT})
    assert response.status_code == 502
    assert response.json() == {"detail": "The model did not return a valid handover."}
    bedrock.converse.assert_called_once()
