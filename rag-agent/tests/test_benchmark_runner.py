import json
from pathlib import Path

from lab.benchmark_runner import (
    DEFAULT_RETRIEVAL_VARIANTS,
    _aggregate,
    _labeled_turns,
    _retrieval_metrics,
)


DATASET_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_dataset_v3.json"


def test_retrieval_metrics_use_golden_document_ids():
    metrics = _retrieval_metrics(["noise", "doc-a", "doc-b", "noise-2", "noise-3"], ["doc-a", "doc-b"])

    assert metrics == {
        "hit_rate_at_1": 0.0,
        "hit_rate_at_3": 1.0,
        "hit_rate_at_5": 1.0,
        "precision_at_5": 0.4,
        "recall_at_5": 1.0,
        "mrr_at_5": 0.5,
        "ndcg_at_5": 0.693426,
    }


def test_v3_retrieval_benchmark_only_uses_labeled_turns():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    labeled = _labeled_turns(dataset)

    assert len(labeled) == 5
    assert all(item["relevant_doc_ids"] for item in labeled)
    assert {item["case_id"] for item in labeled} == {
        "know_single_002",
        "know_single_003",
        "know_single_004",
        "know_single_006",
        "know_single_019",
    }


def test_retrieval_benchmark_has_three_explicit_variants():
    assert [(item["retrieval_mode"], item["rerank"]) for item in DEFAULT_RETRIEVAL_VARIANTS] == [
        ("lexical", False),
        ("hybrid", False),
        ("hybrid", True),
    ]


def test_aggregate_reports_labeled_query_count_latency_and_bootstrap_ci():
    rows = [
        {"variant": "bm25", "case_id": "c1", "turn_id": "t1", "latency_ms": 10, "metrics": {"hit_rate_at_5": 1.0}},
        {"variant": "bm25", "case_id": "c2", "turn_id": "t1", "latency_ms": 20, "metrics": {"hit_rate_at_5": 0.0}},
    ]

    result = _aggregate(rows)["bm25"]

    assert result["labeled_query_count"] == 2
    assert result["sample_count"] == 2
    assert result["metrics"]["hit_rate_at_5"] == 0.5
    assert result["metrics"]["latency_p50_ms"] == 10
    assert result["metrics"]["latency_p95_ms"] == 20
    assert result["bootstrap_95ci"]["hit_rate_at_5"] == [0.0, 1.0]
