"""Generate a native SageMaker pipeline definition without calling AWS."""

import argparse
import json
from pathlib import Path

from ml.train_evaluate import ACCURACY_THRESHOLD, MACRO_F1_THRESHOLD


DEFAULT_REGION = "ap-south-1"
# Public SageMaker SDK registry mapping for the matching processing and serving image.
DEFAULT_IMAGE = (
    f"720646828776.dkr.ecr.{DEFAULT_REGION}.amazonaws.com/"
    "sagemaker-scikit-learn:1.4-2-py312-cpu-py3"
)
PROCESSING_DIR = "/opt/ml/processing"
PROPERTY_FILE = "CandidateEvaluation"
EVALUATION_FILE = "evaluation.json"
MODEL_FILE = "model.tar.gz"


def join_s3_path(*parts):
    return {"Std:Join": {"On": "/", "Values": list(parts)}}


def processing_input(name, s3_uri, local_path):
    return {
        "InputName": name,
        "S3Input": {
            "S3Uri": s3_uri,
            "LocalPath": local_path,
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }


def output_file_uri(output_name, filename):
    output_path = {"Get": f"Steps.TrainEvaluate.ProcessingOutputConfig.Outputs['{output_name}'].S3Output.S3Uri"}
    return join_s3_path(output_path, filename)


def metric_condition(metric, threshold):
    return {
        "Type": "GreaterThanOrEqualTo",
        "LeftValue": {"Std:JsonGet": {
            "PropertyFile": {"Get": f"Steps.TrainEvaluate.PropertyFiles.{PROPERTY_FILE}"},
            "Path": metric,
        }},
        "RightValue": threshold,
    }


def build_definition(*, bucket, input_prefix, execution_role_arn, model_package_group,
                     region=DEFAULT_REGION, processing_image_uri=None, inference_image_uri=None,
                     candidate_type="logistic"):
    if region != DEFAULT_REGION and (not processing_image_uri or not inference_image_uri):
        raise ValueError("Specify both image URIs when using a region other than ap-south-1.")
    if candidate_type not in ("logistic", "dummy"):
        raise ValueError("Candidate type must be logistic or dummy.")
    input_prefix = input_prefix.strip("/")
    if not input_prefix:
        raise ValueError("A versioned S3 input prefix is required.")

    input_uri = f"s3://{bucket}/{input_prefix}"
    output_root = f"s3://{bucket}/pipeline-runs"
    execution_id = {"Get": "Execution.PipelineExecutionId"}
    processing = {
        "Name": "TrainEvaluate",
        "Type": "Processing",
        "Arguments": {
            "RoleArn": execution_role_arn,
            "AppSpecification": {
                "ImageUri": processing_image_uri or DEFAULT_IMAGE,
                "ContainerEntrypoint": ["python3", f"{PROCESSING_DIR}/input/code/processing_entrypoint.py"],
                "ContainerArguments": ["--candidate-type", {"Get": "Parameters.CandidateType"}],
            },
            "ProcessingResources": {"ClusterConfig": {
                "InstanceCount": 1, "InstanceType": "ml.t3.medium", "VolumeSizeInGB": 10,
            }},
            "StoppingCondition": {"MaxRuntimeInSeconds": 600},
            "ProcessingInputs": [
                processing_input("data", f"{input_uri}/data/synthetic_incidents.csv", f"{PROCESSING_DIR}/input/data"),
                processing_input("code", f"{input_uri}/code/", f"{PROCESSING_DIR}/input/code"),
            ],
            "ProcessingOutputConfig": {"Outputs": [
                {
                    "OutputName": name,
                    "S3Output": {
                        "LocalPath": f"{PROCESSING_DIR}/{name}",
                        "S3Uri": join_s3_path(output_root, execution_id, name),
                        "S3UploadMode": "EndOfJob",
                    },
                }
                for name in ("model", "evaluation")
            ]},
        },
        "PropertyFiles": [{
            "PropertyFileName": PROPERTY_FILE, "OutputName": "evaluation", "FilePath": EVALUATION_FILE,
        }],
    }

    register = {
        "Name": "RegisterCandidate",
        "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": model_package_group,
            "ModelApprovalStatus": "PendingManualApproval",
            "InferenceSpecification": {
                "Containers": [{
                    "Image": inference_image_uri or DEFAULT_IMAGE,
                    "ModelDataUrl": output_file_uri("model", MODEL_FILE),
                    "Environment": {
                        "SAGEMAKER_PROGRAM": "inference.py",
                        "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                        "SAGEMAKER_REGION": region,
                        "PIP_BREAK_SYSTEM_PACKAGES": "1",
                        "PYTHONPATH": "/opt/ml/model/code:/opt/ml/code",
                    },
                }],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
            },
            "ModelMetrics": {"ModelQuality": {"Statistics": {
                "ContentType": "application/json",
                "S3Uri": output_file_uri("evaluation", EVALUATION_FILE),
            }}},
        },
    }

    quality_gate = {
        "Name": "QualityGate",
        "Type": "Condition",
        "DependsOn": ["TrainEvaluate"],
        "Arguments": {
            "Conditions": [
                metric_condition("accuracy", ACCURACY_THRESHOLD),
                metric_condition("macro_f1", MACRO_F1_THRESHOLD),
            ],
            "IfSteps": [register],
            "ElseSteps": [{
                "Name": "RejectCandidate",
                "Type": "Fail",
                "Arguments": {"ErrorMessage": (
                    f"Candidate rejected by the quality gate. Required accuracy >= {ACCURACY_THRESHOLD} "
                    f"and macro F1 >= {MACRO_F1_THRESHOLD}. See TrainEvaluate evaluation.json."
                )},
            }],
        },
    }
    return {
        "Version": "2020-12-01",
        "Parameters": [{"Name": "CandidateType", "Type": "String", "DefaultValue": candidate_type}],
        "Steps": [processing, quality_gate],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--input-prefix", required=True)
    parser.add_argument("--execution-role-arn", required=True)
    parser.add_argument("--model-package-group", required=True)
    parser.add_argument("--processing-image-uri")
    parser.add_argument("--inference-image-uri")
    parser.add_argument("--candidate-type", choices=("logistic", "dummy"), default="logistic")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pipeline-definition.json"))
    args = parser.parse_args()

    definition = build_definition(
        bucket=args.bucket, input_prefix=args.input_prefix, execution_role_arn=args.execution_role_arn,
        model_package_group=args.model_package_group, region=args.region, processing_image_uri=args.processing_image_uri,
        inference_image_uri=args.inference_image_uri, candidate_type=args.candidate_type,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(definition, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
