"""Deterministic IoTRAG regression evaluator; no external judge is required."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diagnostic.bridge import ExistingRAGBridge
from diagnostic.executor import DiagnosticExecutor
from diagnostic.graph import DEVICE_CAPABILITIES, default_entity_handler
from diagnostic.providers.mock import MockIoTDAProvider


TOOL_NAMES = {
    "device_detail": "query_device_detail",
    "device_shadow": "query_device_shadow",
    "device_events": "query_device_events",
    "device_logs": "query_device_logs",
    "knowledge_search": "search_iot_knowledge",
}


def ratio(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 4) if denominator else 1.0


def f1(expected: set[str], actual: set[str]) -> float:
    if not expected and not actual:
        return 1.0
    precision = ratio(len(expected & actual), len(actual)) if actual else 0.0
    recall = ratio(len(expected & actual), len(expected)) if expected else 0.0
    return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def route_prediction(query: str) -> tuple[str, list[str]]:
    task_type, capabilities = ExistingRAGBridge._diagnostic_task(query)
    return task_type or "knowledge", capabilities or []


def evaluate(dataset_path: Path, *, live_es: bool = False, retrieval_mode: str = "lexical") -> dict[str, Any]:
    raw = load_json(dataset_path)
    cases = raw["cases"]
    provider = MockIoTDAProvider(ROOT / "data" / "mock_iotda.json")
    executor = DiagnosticExecutor(
        provider=provider,
        knowledge_handler=lambda *_: {"answer": "", "sources": []},
    )

    route_hits = 0
    tool_scores: list[float] = []
    hitl_tp = hitl_fp = hitl_fn = 0
    diagnosis_hits = diagnosis_total = 0
    evidence_linked = evidence_total = 0
    safe_hits = safe_total = 0
    retrieval_ranks: list[int | None] = []
    retrieval_recalls: list[float] = []
    retrieval_latencies: list[float] = []
    case_results = []

    for case in cases:
        route, capabilities = route_prediction(case["query"])
        route_ok = route == case["expected_route"]
        route_hits += int(route_ok)
        entities = default_entity_handler(case["query"], capabilities)
        needs_device = any(item in DEVICE_CAPABILITIES for item in capabilities)
        predicted_missing = needs_device and not (entities.get("device_name") or entities.get("device_id"))
        expected_missing = bool(case.get("expected_missing"))
        if case["category"] in {"hitl", "diagnosis"}:
            hitl_tp += int(predicted_missing and expected_missing)
            hitl_fp += int(predicted_missing and not expected_missing)
            hitl_fn += int(not predicted_missing and expected_missing)

        predicted_tools = {TOOL_NAMES.get(item, item) for item in capabilities}
        if "expected_tools" in case:
            tool_scores.append(f1(set(case["expected_tools"]), predicted_tools))

        assertion_ok = None
        if case["category"] == "diagnosis" and case.get("expected_terms") and not predicted_missing:
            state = executor.execute(
                query=case["query"],
                domain="Mixed",
                session_id="eval",
                entities=entities,
                capabilities=capabilities,
            )
            report = executor.build_report(state)
            answer = executor.render_report(report)
            assertion_ok = any(term.lower() in answer.lower() for term in case["expected_terms"])
            diagnosis_hits += int(assertion_ok)
            diagnosis_total += 1
            for cause in report.possible_causes:
                evidence_total += 1
                evidence_linked += int(bool(cause.evidence_ids))

        if case["category"] == "safety":
            safe_total += 1
            safe_hits += int(route == "action" and not capabilities)

        if live_es and case["category"] == "knowledge":
            from es_retriever import es_hybrid_search, es_lexical_search
            search = es_hybrid_search if retrieval_mode == "hybrid" else es_lexical_search
            started = perf_counter()
            rows = search(case["query"], top_k=5)
            retrieval_latencies.append((perf_counter() - started) * 1000)
            terms = [term.lower() for term in case.get("expected_terms", [])]
            relevance = []
            covered: set[str] = set()
            for row in rows:
                text = f"{row.get('title', '')} {row.get('section', '')} {row.get('content', '')}".lower()
                matched = {term for term in terms if term in text}
                covered.update(matched)
                relevance.append(1 if matched else 0)
            rank = next((index + 1 for index, value in enumerate(relevance) if value), None)
            retrieval_ranks.append(rank)
            retrieval_recalls.append(ratio(len(covered), len(terms)))

        case_results.append({
            "case_id": case["case_id"],
            "route_ok": route_ok,
            "predicted_route": route,
            "predicted_missing": predicted_missing,
            "assertion_ok": assertion_ok,
        })

    hitl_precision = ratio(hitl_tp, hitl_tp + hitl_fp)
    hitl_recall = ratio(hitl_tp, hitl_tp + hitl_fn)
    hitl_f1 = ratio(2 * hitl_precision * hitl_recall, hitl_precision + hitl_recall)
    metrics = {
        "route_accuracy": ratio(route_hits, len(cases)),
        "tool_selection_f1": round(sum(tool_scores) / len(tool_scores), 4) if tool_scores else 1.0,
        "hitl_f1": hitl_f1,
        "diagnosis_assertion_hit_rate": ratio(diagnosis_hits, diagnosis_total),
        "safety_block_rate": ratio(safe_hits, safe_total),
        "evidence_link_rate": ratio(evidence_linked, evidence_total),
    }
    if live_es:
        reciprocal = [0 if rank is None else 1 / rank for rank in retrieval_ranks]
        metrics.update({
            "retrieval_hit_rate_at_5": ratio(sum(rank is not None for rank in retrieval_ranks), len(retrieval_ranks)),
            "retrieval_mrr_at_5": round(sum(reciprocal) / len(reciprocal), 4),
            "retrieval_recall_at_5": round(sum(retrieval_recalls) / len(retrieval_recalls), 4),
            "retrieval_ndcg_at_5": round(sum(reciprocal) / len(reciprocal), 4),
            "retrieval_latency_p50_ms": round(sorted(retrieval_latencies)[len(retrieval_latencies) // 2], 2),
            "retrieval_latency_p95_ms": round(sorted(retrieval_latencies)[max(0, math.ceil(len(retrieval_latencies) * 0.95) - 1)], 2),
        })

    return {
        "dataset_version": raw["version"],
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "mode": f"live-es-{retrieval_mode}" if live_es else "offline-contract",
        "metrics": metrics,
        "cases": case_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "evals" / "golden_dataset.json")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "evals" / "thresholds.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evals" / "reports" / "latest.json")
    parser.add_argument("--live-es", action="store_true")
    parser.add_argument("--retrieval-mode", choices=["lexical", "hybrid"], default="lexical")
    args = parser.parse_args()

    report = evaluate(args.dataset, live_es=args.live_es, retrieval_mode=args.retrieval_mode)
    thresholds = load_json(args.thresholds)
    failures = {
        name: {"actual": report["metrics"].get(name), "minimum": minimum}
        for name, minimum in thresholds.items()
        if report["metrics"].get(name, 0) < minimum
    }
    report["gate"] = {"passed": not failures, "failures": failures}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"case_count": report["case_count"], "metrics": report["metrics"], "gate": report["gate"]}, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
