from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from typing import Any


ALLOWED_PROVENANCE_SOURCES = {"public", "sanitized", "synthetic", "sanitized_synthetic"}
REQUIRED_EXPECTED_FIELDS = {
    "route",
    "required_tools",
    "allowed_tools",
    "required_claims",
    "forbidden_claims",
    "relevant_doc_ids",
}


class DatasetContractError(ValueError):
    pass


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def question_fingerprint(case: dict[str, Any]) -> str:
    turns = case.get("turns") or []
    text = "\n".join(str(turn.get("user_input") or turn.get("query") or "") for turn in turns)
    normalized = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text.casefold())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def validate_dataset(payload: dict[str, Any], *, require_governance: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise DatasetContractError("评测集必须是 JSON 对象")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise DatasetContractError("cases 必须是非空数组")

    case_ids: set[str] = set()
    fingerprints: dict[str, str] = {}
    categories: Counter[str] = Counter()
    provenance_sources: Counter[str] = Counter()
    turn_count = 0
    multi_turn_count = 0

    for index, case in enumerate(cases, 1):
        case_id = str(case.get("case_id") or "").strip()
        if not case_id:
            raise DatasetContractError(f"第 {index} 个 Case 缺少 case_id")
        if case_id in case_ids:
            raise DatasetContractError(f"case_id 重复: {case_id}")
        case_ids.add(case_id)

        category = str(case.get("category") or "").strip()
        if not category:
            raise DatasetContractError(f"{case_id} 缺少 category")
        categories[category] += 1

        turns = case.get("turns")
        if not isinstance(turns, list) or not 1 <= len(turns) <= 5:
            raise DatasetContractError(f"{case_id} 的 turns 必须包含 1～5 轮")
        turn_count += len(turns)
        multi_turn_count += int(len(turns) > 1)
        seen_turn_ids: set[str] = set()
        for turn_index, turn in enumerate(turns, 1):
            turn_id = str(turn.get("turn_id") or "").strip()
            query = str(turn.get("user_input") or turn.get("query") or "").strip()
            if not turn_id or turn_id in seen_turn_ids:
                raise DatasetContractError(f"{case_id} 第 {turn_index} 轮 turn_id 缺失或重复")
            seen_turn_ids.add(turn_id)
            if not query:
                raise DatasetContractError(f"{case_id}/{turn_id} 缺少用户问题")
            expected = turn.get("expected")
            if not isinstance(expected, dict):
                raise DatasetContractError(f"{case_id}/{turn_id} 缺少 expected")
            if require_governance:
                missing = sorted(REQUIRED_EXPECTED_FIELDS - set(expected))
                if missing:
                    raise DatasetContractError(f"{case_id}/{turn_id} 缺少期望字段: {', '.join(missing)}")

        provenance = case.get("provenance")
        if require_governance:
            if not isinstance(provenance, dict):
                raise DatasetContractError(f"{case_id} 缺少 provenance")
            source = str(provenance.get("source") or "")
            if source not in ALLOWED_PROVENANCE_SOURCES:
                raise DatasetContractError(f"{case_id} 的 provenance.source 不合法: {source}")
            for field in ("domain", "license"):
                if not str(provenance.get(field) or "").strip():
                    raise DatasetContractError(f"{case_id} 的 provenance.{field} 不能为空")
            if case.get("review_status") not in {"pending", "reviewed", "rejected"}:
                raise DatasetContractError(f"{case_id} 缺少合法的 review_status")
            provenance_sources[source] += 1

        fingerprint = question_fingerprint(case)
        if fingerprint in fingerprints:
            raise DatasetContractError(f"问题重复: {fingerprints[fingerprint]} 与 {case_id}")
        fingerprints[fingerprint] = case_id
        recorded = case.get("question_fingerprint")
        if recorded and recorded != fingerprint:
            raise DatasetContractError(f"{case_id} 的 question_fingerprint 与内容不一致")

    target_distribution = payload.get("target_distribution") or {}
    if target_distribution:
        actual = dict(sorted(categories.items()))
        expected_distribution = {str(key): int(value) for key, value in target_distribution.items()}
        if actual != dict(sorted(expected_distribution.items())):
            raise DatasetContractError(f"类别分布不符，期望 {expected_distribution}，实际 {actual}")

    return {
        "case_count": len(cases),
        "turn_count": turn_count,
        "multi_turn_count": multi_turn_count,
        "single_turn_count": len(cases) - multi_turn_count,
        "category_counts": dict(sorted(categories.items())),
        "provenance_counts": dict(sorted(provenance_sources.items())),
        "duplicate_count": 0,
        "content_sha256": content_sha256(payload),
    }


def attach_fingerprints(payload: dict[str, Any]) -> dict[str, Any]:
    for case in payload.get("cases") or []:
        case["question_fingerprint"] = question_fingerprint(case)
    return payload
