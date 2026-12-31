"""Fit a text classifier on the training split and evaluate a registration candidate."""

import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from math import isfinite
from numbers import Real
from pathlib import Path

from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits


ACCURACY_THRESHOLD = 0.85
MACRO_F1_THRESHOLD = 0.85
DEPENDENCIES = ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")


def passes_registration_gate(accuracy=None, macro_f1=None):
    """Require both unrounded metrics to be finite scores meeting their thresholds."""
    for value, threshold in ((accuracy, ACCURACY_THRESHOLD), (macro_f1, MACRO_F1_THRESHOLD)):
        if isinstance(value, bool) or not isinstance(value, Real):
            return False
        if not (threshold <= value <= 1 and isfinite(value)):
            return False
    return True


def train_and_evaluate(input_data, candidate_type):
    dataset = input_data.read_bytes()
    reader = csv.DictReader(io.StringIO(dataset.decode("utf-8"), newline=""))
    if not {"text", "category", "split"}.issubset(reader.fieldnames or ()):
        raise ValueError("Input CSV must include text, category, and split columns.")

    splits = {"train": [], "evaluation": []}
    for row in reader:
        text, label, split = row["text"], row["category"], row["split"]
        if split not in splits or not text or not text.strip() or not label or not label.strip():
            raise ValueError(f"Invalid text, category, or split in CSV record ending on line {reader.line_num}.")
        splits[split].append((text, label))
    if not all(splits.values()):
        raise ValueError("Both training and evaluation splits must contain incidents.")

    train_text, train_labels = zip(*splits["train"])
    evaluation_text, evaluation_labels = zip(*splits["evaluation"])
    labels = sorted(set(train_labels))
    if len(labels) < 2 or set(evaluation_labels) != set(labels):
        raise ValueError("Both splits must contain the same two or more classes.")

    if candidate_type == "logistic":
        classifier = LogisticRegression(random_state=42, n_jobs=1)
    elif candidate_type == "dummy":
        classifier = DummyClassifier(strategy="most_frequent", random_state=42)
    else:
        raise ValueError(f"Unsupported candidate type: {candidate_type}")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", classifier),
    ])
    with threadpool_limits(limits=1):
        pipeline.fit(train_text, train_labels)
        predictions = pipeline.predict(evaluation_text)

    accuracy = float(accuracy_score(evaluation_labels, predictions))
    macro_f1 = float(f1_score(evaluation_labels, predictions, labels=labels, average="macro", zero_division=0))
    class_report = classification_report(
        evaluation_labels, predictions, labels=labels, output_dict=True, zero_division=0,
    )
    report = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_metrics": {label: class_report[label] for label in labels},
        "confusion_matrix": confusion_matrix(evaluation_labels, predictions, labels=labels).tolist(),
        "class_labels": labels,
        "train_count": len(train_text),
        "evaluation_count": len(evaluation_text),
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "candidate_type": candidate_type,
        "registration_gate": {
            "passed": passes_registration_gate(accuracy, macro_f1),
            "accuracy_threshold": ACCURACY_THRESHOLD,
            "macro_f1_threshold": MACRO_F1_THRESHOLD,
        },
        "dependency_versions": {name: version(name) for name in DEPENDENCIES},
    }
    return pipeline, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-data", type=Path, required=True)
    parser.add_argument("--model-output-dir", type=Path, required=True)
    parser.add_argument("--evaluation-output-dir", type=Path, required=True)
    parser.add_argument("--candidate-type", choices=("logistic", "dummy"), required=True)
    args = parser.parse_args()

    pipeline, report = train_and_evaluate(args.input_data, args.candidate_type)
    args.model_output_dir.mkdir(parents=True, exist_ok=True)
    args.evaluation_output_dir.mkdir(parents=True, exist_ok=True)
    dump(pipeline, args.model_output_dir / "model.joblib")
    with (args.evaluation_output_dir / "evaluation.json").open("w", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
