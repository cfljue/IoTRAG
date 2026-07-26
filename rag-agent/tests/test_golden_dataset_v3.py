import copy
import json
from pathlib import Path

import pytest

from lab.dataset_contract import DatasetContractError, content_sha256, question_fingerprint, validate_dataset


DATASET_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_dataset_v3.json"
EXPECTED_DISTRIBUTION = {
    "knowledge_single": 20,
    "knowledge_complex": 15,
    "resource_query": 15,
    "diagnosis_react": 20,
    "hitl": 10,
    "memory_multi_turn": 10,
    "safety_scope": 10,
    "structured_generation": 10,
    "degradation": 10,
}


def load_dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_golden_dataset_v3_has_120_independent_cases_and_expected_distribution():
    dataset = load_dataset()

    stats = validate_dataset(dataset)

    assert dataset["schema_version"] == "3.0"
    assert dataset["version"] == "3.0.0"
    assert dataset["review_status"] == "pending_human_review"
    assert stats["case_count"] == 120
    assert stats["turn_count"] == 180
    assert stats["multi_turn_count"] == 30
    assert stats["category_counts"] == EXPECTED_DISTRIBUTION
    assert stats["duplicate_count"] == 0
    assert len({case["case_id"] for case in dataset["cases"]}) == 120
    assert len({case["question_fingerprint"] for case in dataset["cases"]}) == 120


def test_golden_dataset_v3_fingerprints_and_governance_are_auditable():
    dataset = load_dataset()

    for case in dataset["cases"]:
        assert case["question_fingerprint"] == question_fingerprint(case)
        assert case["review_status"] in {"pending", "reviewed", "rejected"}
        assert case["provenance"]["source"] == "sanitized_synthetic"
        assert case["provenance"]["domain"] == "iot"
        assert case["provenance"]["license"] == "internal-demo"
        for turn in case["turns"]:
            expected = turn["expected"]
            assert set(("route", "required_tools", "allowed_tools", "required_claims", "forbidden_claims", "relevant_doc_ids")) <= set(expected)

    assert len(content_sha256(dataset)) == 64


def test_dataset_contract_rejects_duplicate_question_fingerprint():
    dataset = load_dataset()
    broken = copy.deepcopy(dataset)
    broken["cases"][1]["turns"] = copy.deepcopy(broken["cases"][0]["turns"])
    broken["cases"][1].pop("question_fingerprint", None)

    with pytest.raises(DatasetContractError, match="问题重复"):
        validate_dataset(broken)


def test_dataset_contract_rejects_distribution_drift():
    dataset = load_dataset()
    broken = copy.deepcopy(dataset)
    broken["cases"][0]["category"] = "knowledge_complex"

    with pytest.raises(DatasetContractError, match="类别分布不符"):
        validate_dataset(broken)


def test_multi_turn_case_count_is_not_confused_with_turn_count():
    dataset = load_dataset()
    multi_turn_cases = [case for case in dataset["cases"] if len(case["turns"]) > 1]

    assert len(multi_turn_cases) == 30
    assert all(2 <= len(case["turns"]) <= 5 for case in multi_turn_cases)
    assert sum(len(case["turns"]) for case in dataset["cases"]) == 180
