from unittest.mock import Mock, call

import pytest
from botocore.exceptions import ClientError
from botocore.session import get_session
from botocore.validate import validate_parameters

from scripts import deploy_model


REGION = "ap-south-1"
GROUP = "AIIncidentTriage"
VERSION = 7
ENDPOINT = "ai-incident-triage-endpoint"
MODEL = f"{ENDPOINT}-v{VERSION}-model"
CONFIG = f"{ENDPOINT}-v{VERSION}-config"
PREVIOUS = f"{ENDPOINT}-v6-config"
ROLE = "arn:aws:iam::000000000000:role/example-execution-role"
PACKAGE = f"arn:aws:sagemaker:{REGION}:000000000000:model-package/{GROUP}/{VERSION}"
VARIANT = {
    "VariantName": "AllTraffic", "ModelName": MODEL, "InitialVariantWeight": 1.0,
    "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 1},
}


def endpoint(status="InService", config=CONFIG):
    return {"EndpointName": ENDPOINT, "EndpointStatus": status, "EndpointConfigName": config}


def service_error(operation, code, message):
    return ClientError({"Error": {"Code": code, "Message": message}}, operation)


@pytest.fixture
def clients(monkeypatch):
    monkeypatch.setattr(deploy_model, "sleep", Mock())
    sts = Mock()
    sts.get_caller_identity.return_value = {
        "Account": "000000000000", "Arn": "arn:aws:sts::000000000000:assumed-role/example-deployer/test",
    }
    sagemaker = Mock()
    sagemaker.describe_model_package.return_value = {
        "ModelPackageArn": PACKAGE, "ModelPackageGroupName": GROUP, "ModelPackageVersion": VERSION,
        "ModelPackageStatus": "Completed", "ModelApprovalStatus": "Approved",
    }
    sagemaker.describe_endpoint.side_effect = [
        service_error("DescribeEndpoint", "ValidationException", f'Could not find endpoint "{ENDPOINT}".'),
        service_error("DescribeEndpoint", "ResourceNotFound", "Metadata has not propagated"),
        endpoint("Creating"), endpoint(),
    ]
    sagemaker.describe_model.side_effect = [
        service_error("DescribeModel", "ValidationException", f'Could not find model "{MODEL}".'),
        {"ModelName": MODEL, "ExecutionRoleArn": ROLE, "Containers": [{"ModelPackageName": PACKAGE}]},
    ]
    config = {"EndpointConfigName": CONFIG, "ProductionVariants": [VARIANT]}
    sagemaker.describe_endpoint_config.side_effect = [
        service_error("DescribeEndpointConfig", "ValidationException",
                      f'Could not find endpoint configuration "{CONFIG}".'),
        config, config,
    ]
    return sts, sagemaker


def deploy(clients, version=VERSION):
    return deploy_model.deploy(*clients, region=REGION, model_package_group=GROUP, model_version=version,
                               execution_role_arn=ROLE, endpoint_name=ENDPOINT)


def assert_no_writes(sagemaker):
    sagemaker.create_model.assert_not_called()
    sagemaker.create_endpoint_config.assert_not_called()
    sagemaker.create_endpoint.assert_not_called()
    sagemaker.update_endpoint.assert_not_called()


def test_approved_exact_version_is_created_and_verified(clients):
    sts, sagemaker = clients
    assert deploy(clients) == {
        "model_version": VERSION, "endpoint_name": ENDPOINT, "endpoint_config": CONFIG, "endpoint_status": "InService",
    }
    sts.get_caller_identity.assert_called_once_with()
    sagemaker.describe_model_package.assert_called_once_with(ModelPackageName=PACKAGE)
    assert sagemaker.mock_calls[0] == call.describe_model_package(ModelPackageName=PACKAGE)
    sagemaker.create_model.assert_called_once_with(
        ModelName=MODEL, ExecutionRoleArn=ROLE, Containers=[{"ModelPackageName": PACKAGE}],
    )
    sagemaker.create_endpoint_config.assert_called_once_with(EndpointConfigName=CONFIG, ProductionVariants=[VARIANT])
    sagemaker.create_endpoint.assert_called_once_with(EndpointName=ENDPOINT, EndpointConfigName=CONFIG)
    sagemaker.describe_model.assert_called_with(ModelName=MODEL)
    sagemaker.describe_endpoint_config.assert_called_with(EndpointConfigName=CONFIG)
    sagemaker.update_endpoint.assert_not_called()

    service = get_session().get_service_model("sagemaker")
    for operation, request in (
        ("CreateModel", sagemaker.create_model.call_args.kwargs),
        ("CreateEndpointConfig", sagemaker.create_endpoint_config.call_args.kwargs),
        ("CreateEndpoint", sagemaker.create_endpoint.call_args.kwargs),
    ):
        validate_parameters(request, service.operation_model(operation).input_shape)


@pytest.mark.parametrize("field,value", [
    ("ModelApprovalStatus", "PendingManualApproval"),
    ("ModelApprovalStatus", "Rejected"),
    ("ModelPackageStatus", "InProgress"),
])
def test_requires_completed_and_approved_before_provisioning(clients, field, value):
    _, sagemaker = clients
    sagemaker.describe_model_package.return_value[field] = value
    with pytest.raises(deploy_model.DeploymentError, match="Completed and Approved"):
        deploy(clients)
    assert sagemaker.mock_calls == [call.describe_model_package(ModelPackageName=PACKAGE)]


@pytest.mark.parametrize("field,value", [
    ("ModelPackageArn", PACKAGE.replace(REGION, "us-east-1")),
    ("ModelPackageArn", PACKAGE.replace("000000000000", "111111111111")),
    ("ModelPackageGroupName", "AnotherGroup"),
    ("ModelPackageVersion", VERSION + 1),
])
def test_mismatched_package_metadata_is_rejected(clients, field, value):
    _, sagemaker = clients
    sagemaker.describe_model_package.return_value[field] = value
    with pytest.raises(deploy_model.DeploymentError, match="Registry metadata"):
        deploy(clients)
    assert_no_writes(sagemaker)


def test_missing_package_fails_before_provisioning(clients):
    _, sagemaker = clients
    sagemaker.describe_model_package.side_effect = service_error("DescribeModelPackage", "ResourceNotFound", "Missing")
    with pytest.raises(ClientError):
        deploy(clients)
    assert_no_writes(sagemaker)


@pytest.mark.parametrize("version", [0, -1, True, "latest"])
def test_requires_an_explicit_positive_integer(clients, version):
    sts, sagemaker = clients
    with pytest.raises(deploy_model.DeploymentError, match="positive integer"):
        deploy(clients, version)
    sts.get_caller_identity.assert_not_called()
    assert_no_writes(sagemaker)


@pytest.mark.parametrize("method,operation", [
    ("describe_model", "DescribeModel"), ("describe_endpoint_config", "DescribeEndpointConfig"),
    ("describe_endpoint", "DescribeEndpoint"),
])
@pytest.mark.parametrize("code", ["AccessDeniedException", "ValidationException"])
def test_permission_and_other_validation_errors_are_never_treated_as_missing(clients, method, operation, code):
    _, sagemaker = clients
    getattr(sagemaker, method).side_effect = service_error(operation, code, "Not authorized to access this resource")
    with pytest.raises(ClientError) as error:
        deploy(clients)
    assert error.value.response["Error"]["Code"] == code
    assert_no_writes(sagemaker)


def test_update_reuses_matching_resources_and_waits_for_selected_configuration(clients):
    _, sagemaker = clients
    existing = endpoint(config=PREVIOUS)
    sagemaker.describe_endpoint.side_effect = [existing, existing, existing, endpoint("Updating", PREVIOUS), endpoint()]
    config = {"EndpointConfigName": CONFIG, "ProductionVariants": [VARIANT]}
    previous = {"EndpointConfigName": PREVIOUS, "ProductionVariants": [VARIANT]}
    sagemaker.describe_endpoint_config.side_effect = [previous, config, config]
    sagemaker.describe_model.side_effect = None
    sagemaker.describe_model.return_value = {
        "ModelName": MODEL, "ExecutionRoleArn": ROLE, "PrimaryContainer": {"ModelPackageName": PACKAGE},
    }
    assert deploy(clients)["endpoint_config"] == CONFIG
    sagemaker.update_endpoint.assert_called_once_with(EndpointName=ENDPOINT, EndpointConfigName=CONFIG)
    sagemaker.create_endpoint.assert_not_called()
    sagemaker.create_endpoint_config.assert_not_called()
    sagemaker.create_model.assert_not_called()


def test_rollback_activates_an_older_approved_package(clients):
    _, sagemaker = clients
    newer_version = VERSION + 1
    newer_config = f"{ENDPOINT}-v{newer_version}-config"
    active = endpoint(config=newer_config)
    selected = endpoint()
    sagemaker.describe_endpoint.side_effect = [active, active, endpoint("Updating", newer_config), selected]
    rollback_config = {"EndpointConfigName": CONFIG, "ProductionVariants": [VARIANT]}
    sagemaker.describe_endpoint_config.side_effect = [
        {"EndpointConfigName": newer_config, "ProductionVariants": [{
            **VARIANT, "ModelName": f"{ENDPOINT}-v{newer_version}-model",
        }]},
        rollback_config,
        rollback_config,
    ]
    rollback_model = {"ModelName": MODEL, "ExecutionRoleArn": ROLE, "Containers": [{"ModelPackageName": PACKAGE}]}
    sagemaker.describe_model.side_effect = [rollback_model, rollback_model]

    assert deploy(clients) == {
        "model_version": VERSION, "endpoint_name": ENDPOINT, "endpoint_config": CONFIG, "endpoint_status": "InService",
    }
    sagemaker.describe_model_package.assert_called_once_with(ModelPackageName=PACKAGE)
    sagemaker.update_endpoint.assert_called_once_with(EndpointName=ENDPOINT, EndpointConfigName=CONFIG)
    assert sagemaker.mock_calls[-2:] == [
        call.describe_endpoint_config(EndpointConfigName=CONFIG), call.describe_model(ModelName=MODEL),
    ]
    sagemaker.create_endpoint.assert_not_called()
    sagemaker.create_endpoint_config.assert_not_called()
    sagemaker.create_model.assert_not_called()


def test_does_not_overwrite_mismatched_configuration(clients):
    _, sagemaker = clients
    variant = {**VARIANT, "ServerlessConfig": {**VARIANT["ServerlessConfig"], "ProvisionedConcurrency": 1}}
    sagemaker.describe_endpoint_config.side_effect = None
    sagemaker.describe_endpoint_config.return_value = {"EndpointConfigName": CONFIG, "ProductionVariants": [variant]}
    with pytest.raises(deploy_model.DeploymentError, match="endpoint configuration does not match"):
        deploy(clients)
    assert_no_writes(sagemaker)


def test_already_active_version_is_verified_without_changes(clients):
    _, sagemaker = clients
    sagemaker.describe_endpoint.side_effect = [endpoint(), endpoint()]
    sagemaker.describe_model.side_effect = None
    sagemaker.describe_model.return_value = {
        "ModelName": MODEL, "ExecutionRoleArn": ROLE, "Containers": [{"ModelPackageName": PACKAGE}],
    }
    sagemaker.describe_endpoint_config.side_effect = None
    sagemaker.describe_endpoint_config.return_value = {"EndpointConfigName": CONFIG, "ProductionVariants": [VARIANT]}
    assert deploy(clients)["model_version"] == VERSION
    assert_no_writes(sagemaker)


def test_waits_for_new_endpoint_configuration_before_creating_endpoint(clients):
    _, sagemaker = clients
    config = {"EndpointConfigName": CONFIG, "ProductionVariants": [VARIANT]}
    missing = service_error("DescribeEndpointConfig", "ResourceNotFound", "Missing")
    sagemaker.describe_endpoint_config.side_effect = [missing, missing, config, config]
    assert deploy(clients)["endpoint_status"] == "InService"
    deploy_model.sleep.assert_any_call(2)
    sagemaker.create_endpoint.assert_called_once()


def test_does_not_reuse_model_from_a_different_package(clients):
    _, sagemaker = clients
    sagemaker.describe_model.side_effect = None
    sagemaker.describe_model.return_value = {
        "ModelName": MODEL, "ExecutionRoleArn": ROLE, "Containers": [{"ModelPackageName": PACKAGE + "1"}],
    }
    with pytest.raises(deploy_model.DeploymentError, match="Model metadata"):
        deploy(clients)
    assert_no_writes(sagemaker)


def test_refuses_to_report_a_version_when_model_metadata_is_missing_after_deployment(clients):
    _, sagemaker = clients
    sagemaker.describe_model.side_effect = [
        service_error("DescribeModel", "ResourceNotFound", "Missing"),
        {"ModelName": MODEL, "ExecutionRoleArn": ROLE, "Containers": [{"Image": "image-from-registry"}]},
    ]
    with pytest.raises(deploy_model.DeploymentError, match="Model metadata"):
        deploy(clients)
    sagemaker.create_endpoint.assert_called_once()


@pytest.mark.parametrize("status", ["Failed", "RollingBack", "Deleting"])
def test_deployment_fails_on_unexpected_endpoint_status(clients, status):
    _, sagemaker = clients
    sagemaker.describe_endpoint.side_effect = [service_error("DescribeEndpoint", "ResourceNotFound", "Missing"),
                                              endpoint(status)]
    with pytest.raises(deploy_model.DeploymentError, match=status):
        deploy(clients)


def test_deployment_times_out(clients, monkeypatch):
    _, sagemaker = clients
    monkeypatch.setattr(deploy_model, "monotonic", Mock(side_effect=[0, 0, 895, 900]))
    sagemaker.describe_endpoint.side_effect = [service_error("DescribeEndpoint", "ResourceNotFound", "Missing"),
                                              endpoint("Creating")]
    with pytest.raises(deploy_model.DeploymentError, match="Timed out"):
        deploy(clients)
    deploy_model.sleep.assert_called_once_with(5)
