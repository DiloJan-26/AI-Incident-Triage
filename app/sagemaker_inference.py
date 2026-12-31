"""Invoke the configured SageMaker Runtime endpoint and validate its prediction."""

import json
import os
from contextlib import closing
from threading import Lock
from typing import Literal

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from pydantic import BaseModel, Field, ValidationError


class Classification(BaseModel):
    category: Literal["Application", "Database", "Network", "Security"]
    confidence: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)


class InferenceUnavailable(RuntimeError):
    """The endpoint or its credentials are unavailable."""


class InferenceTimeout(RuntimeError):
    """The request to the inference endpoint timed out."""


class InferenceResponseError(RuntimeError):
    """The model failed or did not return a valid prediction."""


class SageMakerInference:
    def __init__(self):
        self._connection = None
        self._connect_lock = Lock()

    def _connect(self):
        with self._connect_lock:
            if self._connection is None:
                region = os.environ.get("AWS_REGION", "").strip()
                endpoint = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "").strip()
                if not region or not endpoint:
                    raise InferenceUnavailable

                runtime = boto3.client(
                    "sagemaker-runtime",
                    region_name=region,
                    config=Config(connect_timeout=5, read_timeout=70,
                                  retries={"mode": "standard", "total_max_attempts": 1}),
                )
                self._connection = (runtime, endpoint)
            return self._connection

    def classify(self, text: str) -> Classification:
        try:
            runtime, endpoint = self._connect()
            response = runtime.invoke_endpoint(
                EndpointName=endpoint,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps({"text": text}).encode("utf-8"),
            )
            with closing(response["Body"]) as body:
                return Classification.model_validate_json(body.read())
        except (ConnectTimeoutError, ReadTimeoutError, TimeoutError):
            raise InferenceTimeout from None
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in {"ModelError", "ModelErrorException"}:
                raise InferenceResponseError from None
            if status in {408, 504} or code in {"RequestTimeout", "RequestTimeoutException", "GatewayTimeout"}:
                raise InferenceTimeout from None
            if status in {401, 403, 429, 500, 503, 530} or code in {
                "AccessDenied", "AccessDeniedException", "ExpiredToken", "ExpiredTokenException",
                "InternalFailure", "InternalDependencyException", "InvalidClientTokenId",
                "ModelNotReadyException", "ServiceUnavailable", "ServiceUnavailableException",
                "ThrottlingException", "UnrecognizedClientException",
            }:
                raise InferenceUnavailable from None
            raise InferenceResponseError from None
        except (AttributeError, KeyError, TypeError, ValidationError, IncompleteReadError, ResponseStreamingError):
            raise InferenceResponseError from None
        except BotoCoreError:
            raise InferenceUnavailable from None
