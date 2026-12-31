import csv
from collections import Counter
from math import nextafter
from pathlib import Path

import pytest

from ml.generate_dataset import write_dataset
from ml.train_evaluate import passes_registration_gate, train_and_evaluate


DATASET = Path(__file__).resolve().parents[1] / "data" / "synthetic_incidents.csv"
CATEGORIES = ("Network", "Database", "Security", "Application")


@pytest.fixture(scope="module")
def incidents():
    with DATASET.open(encoding="utf-8", newline="") as dataset:
        return list(csv.DictReader(dataset))


def test_dataset_is_reproducible(tmp_path):
    regenerated = tmp_path / "regenerated.csv"
    write_dataset(regenerated)
    assert regenerated.read_bytes() == DATASET.read_bytes()


def test_dataset_size_and_split_balance(incidents):
    assert len(incidents) == 400
    assert len({row["incident_id"] for row in incidents}) == 400
    counts = Counter((row["split"], row["category"]) for row in incidents)
    assert counts == {
        (split, category): count
        for split, count in (("train", 80), ("evaluation", 20))
        for category in CATEGORIES
    }


def test_scenario_groups_and_template_sentences_are_disjoint(incidents):
    train = [row for row in incidents if row["split"] == "train"]
    evaluation = [row for row in incidents if row["split"] == "evaluation"]
    assert {row["scenario_id"] for row in train}.isdisjoint(row["scenario_id"] for row in evaluation)

    train_sentences = {sentence for row in train for sentence in row["text"].casefold().split(". ", 1)}
    evaluation_sentences = {sentence for row in evaluation for sentence in row["text"].casefold().split(". ", 1)}
    assert train_sentences.isdisjoint(evaluation_sentences)


def test_incident_descriptions_are_unique(incidents):
    descriptions = [" ".join(row["text"].casefold().split()) for row in incidents]
    assert len(set(descriptions)) == len(descriptions)


def test_exact_thresholds_pass():
    assert passes_registration_gate(0.85, 0.85)


def test_a_score_immediately_below_either_threshold_fails():
    below = nextafter(0.85, 0.0)
    assert not passes_registration_gate(below, 1.0)
    assert not passes_registration_gate(1.0, below)


@pytest.mark.parametrize("invalid", [None, "0.90", True, float("nan"), float("inf"), -float("inf"), -0.1, 1.1])
def test_invalid_scores_fail(invalid):
    assert not passes_registration_gate(invalid, 0.9)
    assert not passes_registration_gate(0.9, invalid)


def test_missing_scores_fail():
    assert not passes_registration_gate()
    assert not passes_registration_gate(accuracy=0.9)
    assert not passes_registration_gate(macro_f1=0.9)


def test_evaluated_dummy_candidate_is_rejected():
    _, report = train_and_evaluate(DATASET, "dummy")
    assert report["train_count"] == 320
    assert report["evaluation_count"] == 80
    assert report["accuracy"] < 0.85
    assert report["macro_f1"] < 0.85
    assert report["registration_gate"]["passed"] is False
