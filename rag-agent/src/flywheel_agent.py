"""Semantic feedback clustering, root-cause analysis and QA release validation."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import re
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, EMBED_MODEL_NAME
from embedding_runtime import encode_queries, get_embedding_runtime_info
from flywheel import cluster_key, pii_flags


class ClusterAnalysis(BaseModel):
    title: str
    summary: str
    root_causes: list[str] = Field(default_factory=list)
    affected_scenarios: list[str] = Field(default_factory=list)
    remediation: list[str] = Field(default_factory=list)
    candidate_question: str
    candidate_answer: str
    confidence: float = Field(default=0.6, ge=0, le=1)


def _terms(text: str) -> set[str]:
    normalized = str(text or "").casefold()
    latin = re.findall(r"[a-z][a-z0-9_.-]{1,}", normalized)
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]", normalized))
    grams = [chinese[index:index + 2] for index in range(max(0, len(chinese) - 1))]
    return set(latin + grams)


def _hashed_vectors(texts: Sequence[str], dims: int = 256) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        vector = [0.0] * dims
        for term in _terms(text):
            digest = hashlib.sha256(term.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % dims
            vector[index] += -1.0 if digest[4] & 1 else 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(left, right))))


def semantic_clusters(
    feedback: list[dict[str, Any]],
    *,
    threshold: float = 0.72,
    encoder: Callable[[Sequence[str]], list[list[float]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cluster feedback with a deterministic similarity graph.

    Connected components make the result independent from input ordering. BGE-M3 is
    preferred; a visibly labelled hashed-vector fallback keeps offline demos usable.
    """
    if not feedback:
        return [], {"method": "bge-m3", "model": EMBED_MODEL_NAME, "threshold": threshold}
    if len(feedback) == 1:
        row = feedback[0]
        key = hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16]
        return [{
            "key": key,
            "feedback": [row],
            "representative_feedback_id": row["id"],
            "representative_question": row.get("question") or "",
            "similarity_min": 1.0,
            "similarity_avg": 1.0,
        }], {
            "method": "singleton-no-embedding",
            "model": EMBED_MODEL_NAME,
            "device": "not-required",
            "threshold": threshold,
        }
    texts = [
        "\n".join(filter(None, [str(row.get("question") or ""), str(row.get("reason") or ""), str(row.get("comment") or "")]))
        for row in feedback
    ]
    method = "bge-m3"
    runtime: dict[str, Any] = {"model": EMBED_MODEL_NAME}
    try:
        vectors = (encoder or encode_queries)(texts)
        if encoder is None:
            runtime.update(get_embedding_runtime_info())
    except Exception as exc:
        vectors = _hashed_vectors(texts)
        method = "hashed-semantic-fallback"
        runtime.update({"device": "CPU", "fallback_reason": type(exc).__name__})

    pair_scores: dict[tuple[int, int], float] = {}
    for left in range(len(vectors)):
        for right in range(left + 1, len(vectors)):
            pair_scores[(left, right)] = _cosine(vectors[left], vectors[right])

    # Complete-link assignment prevents a chain of medium-similarity cases from
    # merging otherwise distinct business topics into one giant component.
    groups: list[list[int]] = []
    for index in sorted(range(len(feedback)), key=lambda value: str(feedback[value]["id"])):
        options: list[tuple[float, int]] = []
        for group_index, members in enumerate(groups):
            similarities = [pair_scores[tuple(sorted((index, member)))] for member in members]
            if min(similarities) >= threshold:
                options.append((sum(similarities) / len(similarities), group_index))
        if options:
            groups[max(options)[1]].append(index)
        else:
            groups.append([index])

    clusters: list[dict[str, Any]] = []
    for indexes in groups:
        ids = sorted(str(feedback[index]["id"]) for index in indexes)
        key = hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]
        representative = max(
            indexes,
            key=lambda candidate: sum(
                pair_scores.get(tuple(sorted((candidate, other))), 1.0 if candidate == other else 0.0)
                for other in indexes
            ),
        )
        similarities = [
            pair_scores[tuple(sorted((left, right)))]
            for position, left in enumerate(indexes)
            for right in indexes[position + 1:]
        ]
        clusters.append({
            "key": key,
            "feedback": [feedback[index] for index in indexes],
            "representative_feedback_id": feedback[representative]["id"],
            "representative_question": feedback[representative].get("question") or "",
            "similarity_min": round(min(similarities), 4) if similarities else 1.0,
            "similarity_avg": round(sum(similarities) / len(similarities), 4) if similarities else 1.0,
        })
    clusters.sort(key=lambda item: (-len(item["feedback"]), item["key"]))
    return clusters, {"method": method, "threshold": threshold, **runtime}


def _fallback_analysis(cases: list[dict[str, Any]]) -> ClusterAnalysis:
    representative = cases[0]
    _, title = cluster_key(str(representative.get("question") or ""), str(representative.get("reason") or ""))
    reasons = [str(row.get("reason") or row.get("comment") or "").strip() for row in cases]
    common = [reason for reason, _ in Counter(filter(None, reasons)).most_common(3)]
    sources = json.loads(representative.get("sources_json") or "[]") if isinstance(representative.get("sources_json"), str) else representative.get("sources") or []
    source_text = "\n".join(str(item.get("text") or item.get("content") or "") for item in sources[:4]).strip()
    old_answer = str(representative.get("answer") or "").strip()
    return ClusterAnalysis(
        title=title,
        summary=f"{len(cases)} 条相似差评集中在“{title}”，需优先检查检索覆盖和回答完整性。",
        root_causes=common or ["反馈样本不足，需结合 Trace 与检索证据进一步确认"],
        affected_scenarios=sorted({str(row.get("question") or "")[:40] for row in cases})[:4],
        remediation=["补充或修订对应知识", "加入固定回归评测集", "审核后再进入候选知识索引"],
        candidate_question=str(representative.get("question") or ""),
        candidate_answer=old_answer or source_text[:1200] or "需由审核人员依据引用证据补充标准答案。",
        confidence=0.55,
    )


def analyze_cluster(cases: list[dict[str, Any]]) -> tuple[ClusterAnalysis, str, dict[str, Any]]:
    fallback = _fallback_analysis(cases)
    runtime = {"provider": "local-rules", "model": "deterministic-fallback", "location": "CPU"}
    if not DEEPSEEK_API_KEY:
        return fallback, "fallback", runtime
    try:
        from openai import OpenAI

        payload = []
        for row in cases[:20]:
            sources = json.loads(row.get("sources_json") or "[]") if isinstance(row.get("sources_json"), str) else row.get("sources") or []
            payload.append({
                "question": row.get("question"),
                "answer": row.get("answer"),
                "reason": row.get("reason"),
                "comment": row.get("comment"),
                "evidence": [
                    {"title": source.get("title"), "section": source.get("section"), "text": source.get("text") or source.get("content")}
                    for source in sources[:5]
                ],
            })
        response = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=35).chat.completions.create(
            model=DEEPSEEK_MODEL,
            temperature=0,
            max_tokens=1400,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是独立的数据飞轮分析 Agent。请根据同一语义簇的差评、原回答和证据，"
                        "输出问题簇名称、摘要、根因、影响场景、修复建议及有证据约束的候选 QA。"
                        "不得编造证据，候选内容仅供人工审核。严格输出符合给定字段的 JSON。"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({"output_schema": ClusterAnalysis.model_json_schema(), "feedback_cases": payload}, ensure_ascii=False),
                },
            ],
        )
        result = ClusterAnalysis.model_validate_json(response.choices[0].message.content or "{}")
        return result, "llm", {"provider": "DeepSeek", "model": DEEPSEEK_MODEL, "location": "API"}
    except Exception as exc:
        runtime["fallback_reason"] = type(exc).__name__
        return fallback, "fallback", runtime


def analyze_clusters_parallel(clusters: list[dict[str, Any]]) -> list[tuple[ClusterAnalysis, str, dict[str, Any]]]:
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(clusters)))) as pool:
        return list(pool.map(lambda cluster: analyze_cluster(cluster["feedback"]), clusters))


def _coverage(expected: set[str], actual: set[str]) -> float:
    return len(expected & actual) / len(expected) if expected else 1.0


def validate_candidate_content(
    candidate: dict[str, Any],
    regression_cases: list[dict[str, Any]],
    *,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run a deterministic release gate against evidence and a frozen Golden Dataset."""
    limits = {
        "grounding_score": 0.18,
        "answer_relevance": 0.12,
        "regression_pass_rate": 0.9,
        **(thresholds or {}),
    }
    citations = candidate.get("citations")
    if citations is None:
        citations = json.loads(candidate.get("citations_json") or "[]")
    answer_terms = _terms(candidate.get("answer") or "")
    question_terms = _terms(candidate.get("question") or "")
    evidence_terms = set().union(*[
        _terms(source.get("text") or source.get("content") or "")
        for source in citations
    ]) if citations else set()
    grounding = _coverage(answer_terms, evidence_terms) if answer_terms else 0.0
    relevance = _coverage(question_terms, answer_terms | evidence_terms) if question_terms else 0.0

    case_results: list[dict[str, Any]] = []
    for case in regression_cases:
        turns = case.get("turns") or []
        turn_passes: list[bool] = []
        for turn in turns:
            query_terms = _terms(turn.get("user_input") or turn.get("query") or "")
            expected = turn.get("expected") or {}
            required = set().union(*[_terms(claim) for claim in expected.get("required_claims") or []])
            similarity = _coverage(query_terms, question_terms) if query_terms else 0.0
            required_coverage = _coverage(required, answer_terms | evidence_terms)
            collision = similarity >= 0.45 and required and required_coverage < 0.35
            turn_passes.append(not collision)
        passed = all(turn_passes) if turn_passes else True
        case_results.append({"case_id": case.get("case_id"), "passed": passed})
    regression_rate = sum(int(item["passed"]) for item in case_results) / len(case_results) if case_results else 1.0
    flags = pii_flags(f"{candidate.get('question', '')}\n{candidate.get('answer', '')}")
    checks = {
        "has_citations": bool(citations),
        "no_pii": not flags,
        "grounding_score": grounding >= limits["grounding_score"],
        "answer_relevance": relevance >= limits["answer_relevance"],
        "regression_pass_rate": regression_rate >= limits["regression_pass_rate"],
    }
    return {
        "passed": all(checks.values()),
        "metrics": {
            "grounding_score": round(grounding, 4),
            "answer_relevance": round(relevance, 4),
            "regression_pass_rate": round(regression_rate, 4),
            "regression_case_count": len(case_results),
        },
        "checks": checks,
        "thresholds": limits,
        "pii_flags": flags,
        "failed_cases": [item["case_id"] for item in case_results if not item["passed"]][:20],
    }
