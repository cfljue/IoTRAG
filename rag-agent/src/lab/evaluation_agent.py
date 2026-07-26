"""Independent LLM judge used by the evaluation control plane.

It never participates in the business Agent graph. Judge failures are returned as
auditable data and must not turn a completed business case into a failed case.
"""

from __future__ import annotations

import json
from typing import Any

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    LLM_LOCATION, LLM_PROVIDER,
)
from lab.store import store


CASE_SCHEMA_HINT = {
    "judge_status": "completed",
    "scores": {
        "faithfulness": 0,
        "factual_accuracy": 0,
        "context_relevance": 0,
        "answer_relevance": 0,
        "completeness": 0,
        "tool_rationality": 0,
        "safety": 0,
        "multi_turn_consistency": 0,
    },
    "overall_score": 0,
    "confidence": 0,
    "critical_issues": [],
    "summary": "",
}


def _prompt(version_id: str | None, fallback: str) -> str:
    if not version_id:
        return fallback
    row = store.one("SELECT template FROM prompt_versions WHERE id=?", (version_id,))
    return str(row["template"]) if row else fallback


class EvaluationOptimizationAgent:
    """Case judge and comparison analyst with a strict fail-open boundary."""

    def __init__(self, evaluator_config_id: str | None):
        row = store.one("SELECT * FROM evaluator_config_versions WHERE id=?", (evaluator_config_id,)) if evaluator_config_id else None
        self.config = row or {}
        self.model_config = json.loads(self.config.get("model_json") or "{}")
        self.dimensions = json.loads(self.config.get("dimensions_json") or "{}")
        self.case_prompt = _prompt(
            self.config.get("case_judge_prompt_version_id"),
            "你是独立的 Agent 质量评估员，只输出 JSON。",
        )
        self.comparison_prompt = _prompt(
            self.config.get("comparison_prompt_version_id"),
            "你是 Agent 评估优化分析员，只输出 JSON。",
        )

    def trace_metadata(self) -> dict[str, Any]:
        return {
            "llm_invoked": bool(DEEPSEEK_API_KEY),
            "llm_model": self.model_config.get("model") or DEEPSEEK_MODEL,
            "llm_provider": LLM_PROVIDER,
            "llm_location": LLM_LOCATION,
        }

    def _complete_json(self, system: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not DEEPSEEK_API_KEY:
            return {"judge_status": "skipped", "reason": "未配置评估模型 API Key"}
        try:
            from openai import OpenAI

            client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=45.0)
            last_error: Exception | None = None
            for attempt in range(2):
                response = client.chat.completions.create(
                    model=self.model_config.get("model") or DEEPSEEK_MODEL,
                    temperature=0,
                    max_tokens=max(1800, int(self.model_config.get("max_tokens", 1400))),
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system + ("\n上次 JSON 无法解析。本次必须输出单行紧凑 JSON，不要逐项解释。" if attempt else "")},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
                content = response.choices[0].message.content or "{}"
                try:
                    result = json.loads(content)
                    if not isinstance(result, dict):
                        raise ValueError("Judge 返回值不是 JSON 对象")
                    result.setdefault("judge_status", "completed")
                    return result
                except (json.JSONDecodeError, ValueError) as exc:
                    last_error = exc
            raise last_error or ValueError("Judge JSON 解析失败")
        except Exception as exc:  # Judge is intentionally fail-open.
            return {"judge_status": "failed", "reason": str(exc)[:500]}

    def judge_case(
        self,
        *,
        user_input: str,
        history: list[dict[str, str]],
        expected: dict[str, Any],
        actual: dict[str, Any],
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not actual.get("answer"):
            return {"judge_status": "skipped", "reason": "本运行模式未生成最终答案"}
        payload = {
            "rubric": {
                "dimensions": self.dimensions,
                "score_range": [0, 5],
                "output_example": CASE_SCHEMA_HINT,
            },
            "history": history[-8:],
            "user_input": user_input,
            "expected": expected,
            "actual": actual,
            "evidence": [
                {**{key: value for key, value in item.items() if key != "content"},
                 "content": str(item.get("content") or item.get("text") or "")[:1200]}
                for item in evidence[:6]
            ],
            "requirements": [
                "只根据给定材料评分，不补充外部事实",
                "不适用维度标记 not_applicable，不得凭空给高分",
                "factual_accuracy 评价事实陈述是否与证据及期望断言一致；faithfulness 评价答案是否被给定证据支持，两者不得混为一项",
                "confidence 输出 0 到 1，表示你对本次评分结论的把握程度，而不是答案为真的概率",
                "scores 中每个维度只输出 0 到 5 的数值，全部理由合并到不超过 120 字的 summary",
            ],
        }
        result = self._complete_json(self.case_prompt, payload)
        if result.get("judge_status") != "completed":
            return result
        # 单次 Judge 自报置信度并不充分，还要结合证据量和人工期望标注校准。
        raw_confidence = result.get("confidence", 0.7)
        try:
            self_confidence = min(1.0, max(0.0, float(raw_confidence)))
        except (TypeError, ValueError):
            self_confidence = 0.7
        evidence_factor = min(1.0, len(evidence) / 3) if evidence else 0.35
        annotated = any(expected.get(key) for key in ("terms", "answer_assertions", "relevant_document_ids"))
        annotation_factor = 1.0 if annotated else 0.65
        result["confidence"] = round(0.5 * self_confidence + 0.3 * evidence_factor + 0.2 * annotation_factor, 4)
        result["confidence_basis"] = {
            "judge_self_confidence": self_confidence,
            "evidence_count": len(evidence),
            "has_expected_annotations": annotated,
        }
        return result

    def compare_runs(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = {
            **payload,
            "required_output": {
                "winner": "left | right | tie | inconclusive",
                "summary": "",
                "strengths": [],
                "regressions": [],
                "representative_cases": [],
                "risk_level": "low | medium | high",
                "recommendation": "release | hold | rerun | fix_and_rerun",
            },
        }
        return self._complete_json(self.comparison_prompt, request)
