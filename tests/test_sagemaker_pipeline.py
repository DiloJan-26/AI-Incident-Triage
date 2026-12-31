import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from botocore.session import get_session
from botocore.validate import validate_parameters

from ml import inference
from pipelines.build_pipeline import build_definition


ROOT = Path(__file__).resolve().parents[1]
ROLE_ARN = "arn:aws:iam::000000000000:role/example-sagemaker-execution"
REQUEST = {"text": "SQL queries scan every row after an index change."}


@pytest.fixture
def definition():
    return build_definition(
        bucket="example-bucket", input_prefix="inputs/v1", execution_role_arn=ROLE_ARN,
        model_package_group="ExampleIncidentTriage", candidate_type="dummy",
    )


def test_processing_configuration(definition):
    assert definition["Version"] == "2020-12-01"
    assert definition["Parameters"] == [{"Name": "CandidateType", "Type": "String", "DefaultValue": "dummy"}]
    processing, gate = definition["Steps"]
    assert (processing["Name"], processing["Type"]) == ("TrainEvaluate", "Processing")
    assert (gate["Name"], gate["Type"], gate["DependsOn"]) == ("QualityGate", "Condition", ["TrainEvaluate"])
    args = processing["Arguments"]
    assert args["RoleArn"] == ROLE_ARN
    assert args["ProcessingResources"]["ClusterConfig"] == {
        "InstanceCount": 1, "InstanceType": "ml.t3.medium", "VolumeSizeInGB": 10,
    }
    assert args["StoppingCondition"]["MaxRuntimeInSeconds"] == 600
    assert args["AppSpecification"] == {
        "ImageUri": "720646828776.dkr.ecr.ap-south-1.amazonaws.com/sagemaker-scikit-learn:1.4-2-py312-cpu-py3",
        "ContainerEntrypoint": ["python3", "/opt/ml/processing/input/code/processing_entrypoint.py"],
        "ContainerArguments": ["--candidate-type", {"Get": "Parameters.CandidateType"}],
    }
    assert [(entry["InputName"], entry["S3Input"]["S3Uri"], entry["S3Input"]["LocalPath"])
            for entry in args["ProcessingInputs"]] == [
        ("data", "s3://example-bucket/inputs/v1/data/synthetic_incidents.csv", "/opt/ml/processing/input/data"),
        ("code", "s3://example-bucket/inputs/v1/code/", "/opt/ml/processing/input/code"),
    ]
    assert [output["OutputName"] for output in args["ProcessingOutputConfig"]["Outputs"]] == ["model", "evaluation"]
    for output in args["ProcessingOutputConfig"]["Outputs"]:
        name = output["OutputName"]
        assert output["S3Output"] == {
            "LocalPath": f"/opt/ml/processing/{name}",
            "S3Uri": {"Std:Join": {"On": "/", "Values": [
                "s3://example-bucket/pipeline-runs", {"Get": "Execution.PipelineExecutionId"}, name,
            ]}},
            "S3UploadMode": "EndOfJob",
        }


def test_gate_reads_both_metrics_from_the_report(definition):
    processing, gate = definition["Steps"]
    assert processing["PropertyFiles"] == [{
        "PropertyFileName": "CandidateEvaluation", "OutputName": "evaluation", "FilePath": "evaluation.json",
    }]
    assert gate["Arguments"]["Conditions"] == [
        {
            "Type": "GreaterThanOrEqualTo",
            "LeftValue": {"Std:JsonGet": {
                "PropertyFile": {"Get": "Steps.TrainEvaluate.PropertyFiles.CandidateEvaluation"},
                "Path": metric,
            }},
            "RightValue": 0.85,
        }
        for metric in ("accuracy", "macro_f1")
    ]


def test_registration_is_conditional(definition):
    processing, gate = definition["Steps"]
    register, = gate["Arguments"]["IfSteps"]
    reject, = gate["Arguments"]["ElseSteps"]
    assert (register["Name"], register["Type"]) == ("RegisterCandidate", "RegisterModel")
    assert (reject["Name"], reject["Type"]) == ("RejectCandidate", "Fail")
    assert "rejected by the quality gate" in reject["Arguments"]["ErrorMessage"]

    args = register["Arguments"]
    assert args["ModelPackageGroupName"] == "ExampleIncidentTriage"
    assert args["ModelApprovalStatus"] == "PendingManualApproval"
    spec = args["InferenceSpecification"]
    assert spec["SupportedContentTypes"] == spec["SupportedResponseMIMETypes"] == ["application/json"]
    container, = spec["Containers"]
    assert container["Image"] == processing["Arguments"]["AppSpecification"]["ImageUri"]

    model_join = container["ModelDataUrl"]["Std:Join"]
    metrics = args["ModelMetrics"]["ModelQuality"]["Statistics"]
    assert metrics["ContentType"] == "application/json"
    for channel, filename, join in (
        ("model", "model.tar.gz", model_join),
        ("evaluation", "evaluation.json", metrics["S3Uri"]["Std:Join"]),
    ):
        assert join == {"On": "/", "Values": [
            {"Get": f"Steps.TrainEvaluate.ProcessingOutputConfig.Outputs['{channel}'].S3Output.S3Uri"}, filename,
        ]}


def test_registered_inference_environment_supports_startup(definition):
    _, gate = definition["Steps"]
    register, = gate["Arguments"]["IfSteps"]
    container, = register["Arguments"]["InferenceSpecification"]["Containers"]
    assert container["Environment"] == {
        "SAGEMAKER_PROGRAM": "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
        "SAGEMAKER_REGION": "ap-south-1",
        "PIP_BREAK_SYSTEM_PACKAGES": "1",
        "PYTHONPATH": "/opt/ml/model/code:/opt/ml/code",
    }


def test_resolved_arguments_match_aws_api_shapes(definition):
    values = {
        "Execution.PipelineExecutionId": "example-execution",
        "Parameters.CandidateType": "dummy",
    }
    for channel in ("model", "evaluation"):
        values[f"Steps.TrainEvaluate.ProcessingOutputConfig.Outputs['{channel}'].S3Output.S3Uri"] = (
            f"s3://example-bucket/pipeline-runs/example-execution/{channel}"
        )

    def resolve(value):
        if isinstance(value, dict):
            if "Get" in value:
                return values[value["Get"]]
            if "Std:Join" in value:
                join = value["Std:Join"]
                return join["On"].join(resolve(join["Values"]))
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        return value

    processing, gate = definition["Steps"]
    processing_args = resolve(processing["Arguments"])
    processing_args["ProcessingJobName"] = "example-job"  # Added by Pipelines at execution time.
    model_args = resolve(gate["Arguments"]["IfSteps"][0]["Arguments"])

    service = get_session().get_service_model("sagemaker")
    validate_parameters(processing_args, service.operation_model("CreateProcessingJob").input_shape)
    validate_parameters(model_args, service.operation_model("CreateModelPackage").input_shape)


@pytest.fixture
def processing_layout(tmp_path):
    code = tmp_path / "input" / "code"
    data = tmp_path / "input" / "data"
    code.mkdir(parents=True)
    data.mkdir(parents=True)
    for filename in ("processing_entrypoint.py", "train_evaluate.py", "inference.py"):
        shutil.copyfile(ROOT / "ml" / filename, code / filename)
    dataset = data / "synthetic_incidents.csv"
    shutil.copyfile(ROOT / "data" / dataset.name, dataset)
    return tmp_path, code / "processing_entrypoint.py", dataset


def run_processing(layout, candidate, input_data):
    work, entrypoint, _ = layout
    return subprocess.run([
        sys.executable, "-E", str(entrypoint), "--candidate-type", candidate,
        "--input-data", str(input_data), "--model-output-dir", str(work / "model"),
        "--evaluation-output-dir", str(work / "evaluation"),
    ], cwd=work, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("candidate,gate_passed", [("logistic", True), ("dummy", False)])
def test_processing_archive_runs_inference_in_isolation(processing_layout, candidate, gate_passed):
    work, _, dataset = processing_layout
    result = run_processing(processing_layout, candidate, dataset)
    assert result.returncode == 0, result.stderr
    report = json.loads((work / "evaluation" / "evaluation.json").read_text(encoding="utf-8"))
    expected_report_name = {"logistic": "local_model_evaluation", "dummy": "local_rejected_model_evaluation"}[candidate]
    expected = json.loads((ROOT / "evidence" / f"{expected_report_name}.json").read_text(encoding="utf-8"))
    assert report["candidate_type"] == candidate
    assert report["dataset_sha256"] == expected["dataset_sha256"]
    assert report["registration_gate"]["passed"] is gate_passed
    for metric in ("accuracy", "macro_f1"):
        assert report[metric] == pytest.approx(expected[metric])

    model_dir = work / "unpacked"
    with tarfile.open(work / "model" / "model.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == {"model.joblib", "code/inference.py"}
        assert all(member.isfile() for member in archive.getmembers())
        archive.extractall(model_dir, filter="data")
    assert (model_dir / "code" / "inference.py").read_bytes() == (ROOT / "ml" / "inference.py").read_bytes()

    smoke_test = """
import sys
from pathlib import Path

model_dir = Path(sys.argv[1])
sys.path.insert(0, str(model_dir / 'code'))
from inference import input_fn, model_fn, output_fn, predict_fn

model = model_fn(model_dir)
prediction = predict_fn(input_fn(sys.argv[2], 'application/json'), model)
body, content_type = output_fn(prediction, 'application/json')
assert content_type == 'application/json'
print(body)
"""
    result = subprocess.run([sys.executable, "-I", "-c", smoke_test, str(model_dir), json.dumps(REQUEST)],
                            cwd=model_dir, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response["category"] == ("Database" if gate_passed else "Application")
    assert 0 <= response["confidence"] <= 1


def test_processing_errors_produce_nonzero_exit(processing_layout):
    work, _, dataset = processing_layout
    result = run_processing(processing_layout, "logistic", dataset.with_name("missing.csv"))
    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
    assert not (work / "evaluation" / "evaluation.json").exists()


def test_json_request_and_response_media_types():
    assert inference.input_fn(b'{"text":" SQL query timed out. "}', "application/json; charset=utf-8") == [
        "SQL query timed out.",
    ]
    body, content_type = inference.output_fn({"category": "Database"}, "*/*")
    assert json.loads(body) == {"category": "Database"}
    assert content_type == "application/json"
    with pytest.raises(ValueError, match="Accept"):
        inference.output_fn({}, "text/csv")


@pytest.mark.parametrize("body,content_type", [
    (b"", "application/json"), (b"{", "application/json"), (b"\xff", "application/json"),
    ("[]", "application/json"), ("{}", "application/json"), ('{"text": null}', "application/json"),
    ('{"text": "  "}', "application/json"), ('{"text": "Ping fails"}', "text/plain"),
])
def test_inference_rejects_invalid_requests(body, content_type):
    with pytest.raises(ValueError):
        inference.input_fn(body, content_type)
