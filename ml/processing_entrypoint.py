"""Train, evaluate, and package a candidate inside SageMaker Processing."""

import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from joblib import dump

from train_evaluate import train_and_evaluate


PROCESSING_DIR = Path("/opt/ml/processing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-data", type=Path,
                        default=PROCESSING_DIR / "input/data/synthetic_incidents.csv")
    parser.add_argument("--model-output-dir", type=Path, default=PROCESSING_DIR / "model")
    parser.add_argument("--evaluation-output-dir", type=Path, default=PROCESSING_DIR / "evaluation")
    parser.add_argument("--candidate-type", choices=("logistic", "dummy"), required=True)
    args = parser.parse_args()

    pipeline, report = train_and_evaluate(args.input_data, args.candidate_type)
    args.model_output_dir.mkdir(parents=True, exist_ok=True)
    args.evaluation_output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary_dir:
        model_path = Path(temporary_dir) / "model.joblib"
        dump(pipeline, model_path)
        with tarfile.open(args.model_output_dir / "model.tar.gz", "w:gz") as archive:
            archive.add(model_path, arcname="model.joblib")
            archive.add(Path(__file__).with_name("inference.py"), arcname="code/inference.py")

    # A weak candidate is a successful processing job. The pipeline owns the rejection decision.
    (args.evaluation_output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    main()
