"""Deploy an explicitly selected, approved SageMaker model package version."""

import argparse
import json
import re
from hashlib import sha256
from time import monotonic, sleep

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


DEFAULT_REGION = "ap-south-1"
DEFAULT_GROUP = "AIIncidentTriage"
DEFAULT_ENDPOINT = "ai-incident-triage-endpoint"
SERVERLESS_CONFIG = {"MemorySizeInMB": 2048, "MaxConcurrency": 1}
NAME_PATTERN = r"[A-Za-z0-9]+(?:-+[A-Za-z0-9]+)*"
MISSING_MESSAGES = {
    "EndpointName": "Could not find endpoint",
    "EndpointConfigName": "Could not find endpoint configuration",
    "ModelName": "Could not find model",
}


class DeploymentError(RuntimeError):
    """The requested deployment could not safely be completed or verified."""


def describe_optional(describe, **identifier):
    try:
        return describe(**identifier)
    except ClientError as error:
        details = error.response["Error"]
        if details["Code"] in {"ResourceNotFound", "ResourceNotFoundException"}:
            return None
        # SageMaker also reports missing named resources as ValidationException.
        key, name = next(iter(identifier.items()))
        message = rf'{MISSING_MESSAGES[key]} "(?:arn:[^"\s]+/)?{re.escape(name)}"\.?'
        if details["Code"] == "ValidationException" and re.fullmatch(message, details.get("Message", "")):
            return None
        raise


def versioned_name(endpoint_name, version, resource):
    suffix = f"-v{version}-{resource}"
    if len(endpoint_name) + len(suffix) > 63:
        endpoint_hash = sha256(endpoint_name.encode("ascii")).hexdigest()[:12]
        endpoint_name = endpoint_name[: 63 - len(suffix) - len(endpoint_hash) - 1].rstrip("-")
        endpoint_name = f"{endpoint_name}-{endpoint_hash}"
    return endpoint_name + suffix


def verify_model(model, model_name, execution_role_arn, package):
    primary = model.get("PrimaryContainer")
    containers = model.get("Containers") or ([primary] if primary else [])
    if (model.get("ModelName") != model_name or model.get("ExecutionRoleArn") != execution_role_arn
            or len(containers) != 1 or (primary and primary != containers[0])
            or model.get("EnableNetworkIsolation") or model.get("VpcConfig")):
        raise DeploymentError("Version-specific model does not match the requested deployment.")

    container = containers[0]
    if container.get("ModelPackageName") != package["ModelPackageArn"]:
        raise DeploymentError("Model metadata does not identify the selected model package version.")

    registered_containers = package.get("InferenceSpecification", {}).get("Containers", [])
    registered = registered_containers[0] if len(registered_containers) == 1 else {}
    for field in ("Image", "ImageConfig", "Environment", "ModelDataUrl", "ModelDataSource", "AdditionalModelDataSources"):
        if container.get(field) and container[field] != registered.get(field):
            raise DeploymentError(f"Version-specific model has mismatched container metadata for {field}.")
    if container.get("InferenceSpecificationName") or container.get("Mode", "SingleModel") != "SingleModel":
        raise DeploymentError("Version-specific model has an unexpected inference specification.")


def verify_endpoint_config(config, config_name, variant):
    variants = config.get("ProductionVariants", [])
    if (config.get("EndpointConfigName") != config_name or len(variants) != 1
            or any(variants[0].get(field) != value for field, value in variant.items())
            or any(config.get(field) for field in (
                "ShadowProductionVariants", "DataCaptureConfig", "AsyncInferenceConfig", "ExplainerConfig", "KmsKeyId",
            ))):
        raise DeploymentError("Version-specific endpoint configuration does not match the requested deployment.")


def verify_new_endpoint_config(sagemaker, config_name, variant):
    # A newly created configuration can be temporarily absent due to eventual consistency.
    for attempt in range(3):
        config = describe_optional(sagemaker.describe_endpoint_config, EndpointConfigName=config_name)
        if config is not None:
            verify_endpoint_config(config, config_name, variant)
            return
        if attempt < 2:
            sleep(2)
    raise DeploymentError("The new endpoint configuration was not visible before deployment.")


def wait_for_endpoint(sagemaker, endpoint_name, config_name, previous_config):
    deadline = monotonic() + 900
    transitional_status = "Updating" if previous_config else "Creating"
    saw_transition = False
    while monotonic() < deadline:
        endpoint = describe_optional(sagemaker.describe_endpoint, EndpointName=endpoint_name)
        # A new endpoint can be temporarily absent while its metadata propagates.
        if endpoint is not None:
            status = endpoint.get("EndpointStatus")
            active_config = endpoint.get("EndpointConfigName")
            pending_config = (endpoint.get("PendingDeploymentSummary") or {}).get("EndpointConfigName")
            if (active_config not in (config_name, previous_config)
                    or pending_config not in (None, config_name)):
                raise DeploymentError("The endpoint reports an unrelated deployment configuration.")
            if status == "InService" and active_config == config_name:
                return endpoint
            if status == transitional_status:
                saw_transition = True
            elif status == "InService" and previous_config and active_config == previous_config:
                if saw_transition:
                    raise DeploymentError("Endpoint returned to its previous configuration during the update.")
            else:
                raise DeploymentError(f"Endpoint deployment reached unexpected status {status or 'unknown'}.")
        elif previous_config:
            raise DeploymentError("Endpoint was no longer found during the update.")
        sleep(min(10, max(0, deadline - monotonic())))
    raise DeploymentError("Timed out waiting for the selected endpoint configuration to become InService.")


def deploy(sts, sagemaker, *, region, model_package_group, model_version, execution_role_arn, endpoint_name):
    if type(model_version) is not int or not 1 <= model_version <= 2_147_483_647:
        raise DeploymentError("Specify a positive integer model package version.")
    for name in (model_package_group, endpoint_name):
        if len(name) > 63 or not re.fullmatch(NAME_PATTERN, name):
            raise DeploymentError("Endpoint and model package group names must be valid SageMaker names.")

    identity = sts.get_caller_identity()
    account = identity["Account"]
    partition = identity["Arn"].split(":")[1]
    if not re.fullmatch(rf"arn:{re.escape(partition)}:iam::{re.escape(account)}:role/[^\s]+", execution_role_arn):
        raise DeploymentError("Specify a SageMaker execution role ARN in the deployment account.")
    package_arn = f"arn:{partition}:sagemaker:{region}:{account}:model-package/{model_package_group}/{model_version}"
    package = sagemaker.describe_model_package(ModelPackageName=package_arn)
    if (package.get("ModelPackageArn") != package_arn or package.get("ModelPackageGroupName") != model_package_group
            or package.get("ModelPackageVersion") != model_version):
        raise DeploymentError("Registry metadata does not identify the selected model package version.")
    if package.get("ModelPackageStatus") != "Completed" or package.get("ModelApprovalStatus") != "Approved":
        raise DeploymentError("The selected model package must be Completed and Approved before deployment.")

    model_name = versioned_name(endpoint_name, model_version, "model")
    config_name = versioned_name(endpoint_name, model_version, "config")
    variant = {
        "VariantName": "AllTraffic", "ModelName": model_name, "InitialVariantWeight": 1.0,
        "ServerlessConfig": SERVERLESS_CONFIG.copy(),
    }
    endpoint = describe_optional(sagemaker.describe_endpoint, EndpointName=endpoint_name)
    previous_config = None
    if endpoint is not None:
        previous_config = endpoint.get("EndpointConfigName")
        if endpoint.get("EndpointStatus") != "InService" or not previous_config:
            raise DeploymentError("An existing endpoint must be InService with an active configuration before deployment.")
        if previous_config != config_name:
            current = sagemaker.describe_endpoint_config(EndpointConfigName=previous_config)
            variants = current.get("ProductionVariants", [])
            if len(variants) != 1 or not variants[0].get("ServerlessConfig") or current.get("ShadowProductionVariants"):
                raise DeploymentError("The existing endpoint must already use a single serverless variant.")

    model = describe_optional(sagemaker.describe_model, ModelName=model_name)
    config = describe_optional(sagemaker.describe_endpoint_config, EndpointConfigName=config_name)
    if model is not None:
        verify_model(model, model_name, execution_role_arn, package)
    if config is not None:
        verify_endpoint_config(config, config_name, variant)
        if model is None:
            raise DeploymentError("The existing endpoint configuration refers to a missing version-specific model.")
    if previous_config == config_name and config is None:
        raise DeploymentError("The active endpoint configuration could not be verified.")

    if model is None:
        sagemaker.create_model(ModelName=model_name, ExecutionRoleArn=execution_role_arn,
                               Containers=[{"ModelPackageName": package_arn}])
    if config is None:
        sagemaker.create_endpoint_config(EndpointConfigName=config_name, ProductionVariants=[variant])
        verify_new_endpoint_config(sagemaker, config_name, variant)

    if endpoint is None:
        sagemaker.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
    elif previous_config != config_name:
        current = sagemaker.describe_endpoint(EndpointName=endpoint_name)
        if current.get("EndpointStatus") != "InService" or current.get("EndpointConfigName") != previous_config:
            raise DeploymentError("The endpoint changed while preparing the deployment.")
        sagemaker.update_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)

    if previous_config != config_name:
        endpoint = wait_for_endpoint(sagemaker, endpoint_name, config_name, previous_config)
    else:
        endpoint = sagemaker.describe_endpoint(EndpointName=endpoint_name)
    if (endpoint.get("EndpointName") != endpoint_name or endpoint.get("EndpointConfigName") != config_name
            or endpoint.get("EndpointStatus") != "InService"):
        raise DeploymentError("The endpoint does not report the selected configuration as InService.")
    verify_endpoint_config(sagemaker.describe_endpoint_config(EndpointConfigName=config_name), config_name, variant)
    verify_model(sagemaker.describe_model(ModelName=model_name), model_name, execution_role_arn, package)
    return {
        "model_version": model_version,
        "endpoint_name": endpoint_name,
        "endpoint_config": endpoint["EndpointConfigName"],
        "endpoint_status": endpoint["EndpointStatus"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--model-package-group", default=DEFAULT_GROUP)
    parser.add_argument("--model-version", type=int, required=True)
    parser.add_argument("--execution-role-arn", required=True)
    parser.add_argument("--endpoint-name", default=DEFAULT_ENDPOINT)
    args = parser.parse_args()
    client_config = Config(connect_timeout=5, read_timeout=15, retries={"mode": "standard", "total_max_attempts": 3})
    try:
        sts = boto3.client("sts", region_name=args.region, config=client_config)
        sagemaker = boto3.client("sagemaker", region_name=args.region, config=client_config)
        result = deploy(sts, sagemaker, **vars(args))
    except DeploymentError as error:
        parser.exit(1, f"Deployment failed: {error}\n")
    except ClientError as error:
        parser.exit(1, f"Deployment failed: {error.operation_name} returned {error.response['Error']['Code']}.\n")
    except BotoCoreError as error:
        parser.exit(1, f"Deployment failed: {type(error).__name__}.\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
