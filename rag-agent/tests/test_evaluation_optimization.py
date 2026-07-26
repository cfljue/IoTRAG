import json
from pathlib import Path

from lab.evaluation_agent import EvaluationOptimizationAgent
from lab.evaluation_runner import (
    _answer_expectation_recall,
    _case_quality,
    _expected,
    _judge_metrics,
    _optimization_diff,
    _set_scores,
    _turns,
)


def test_golden_dataset_v2_has_multi_turn_coverage():
    path = Path(__file__).resolve().parents[1] / "evals" / "golden_dataset_v2.json"
    dataset = json.loads(path.read_text(encoding="utf-8"))

    assert dataset["schema_version"] == "2.0"
    assert len(dataset["cases"]) == 60
    assert sum(len(case["turns"]) for case in dataset["cases"]) == 94
    assert any(len(case["turns"]) > 1 for case in dataset["cases"])
    assert any(case.get("annotation_status") == "reviewed" for case in dataset["cases"])


def test_legacy_case_is_normalized_to_one_turn():
    case = {
        "case_id": "legacy",
        "query": "查看设备影子",
        "expected_route": "resource_query",
        "expected_tools": ["query_device_shadow"],
    }
    turns = _turns(case)
    expected = _expected(turns[0], case)

    assert len(turns) == 1
    assert expected["route"] == "resource_query"
    assert expected["tools"] == ["query_device_shadow"]


def test_tool_precision_recall_are_independent():
    precision, recall, f1 = _set_scores({"shadow", "knowledge"}, {"shadow", "logs"})

    assert precision == 0.5
    assert recall == 0.5
    assert f1 == 0.5


def test_judge_skips_contract_result_without_answer():
    result = EvaluationOptimizationAgent(None).judge_case(
        user_input="查看设备",
        history=[],
        expected={},
        actual={"answer": ""},
        evidence=[],
    )

    assert result["judge_status"] == "skipped"


def test_judge_calibrates_confidence_and_keeps_factual_accuracy(monkeypatch):
    agent = EvaluationOptimizationAgent(None)
    monkeypatch.setattr(agent, "_complete_json", lambda *_: {
        "judge_status": "completed",
        "scores": {"faithfulness": 4.0, "factual_accuracy": 3.5},
        "overall_score": 3.8,
        "confidence": 0.9,
    })
    result = agent.judge_case(
        user_input="参数有哪些", history=[], expected={"terms": ["ProductKey"]},
        actual={"answer": "包含 ProductKey"}, evidence=[{"title": "API"}, {"title": "参数"}, {"title": "示例"}],
    )

    assert result["scores"]["factual_accuracy"] == 3.5
    assert result["confidence"] == 0.95
    assert result["confidence_basis"]["has_expected_annotations"] is True


def test_answer_expectation_recall_reflects_prompt_output_content():
    expected = {"terms": ["ProductKey", "DeviceName"], "answer_assertions": ["控制台"]}

    assert _answer_expectation_recall("可在控制台填写 ProductKey 和 DeviceName", expected) == 1.0
    assert _answer_expectation_recall("只填写 ProductKey", expected) == 0.3333


def test_comparison_tracks_prompt_version_but_not_fake_llm_switch():
    left = {
        "target_prompt": {"prompt_version_id": "pv_v1", "version": 1},
        "requested_llm": {"provider": "DeepSeek", "model": "deepseek-v4-flash"},
        "effective_llm": {"provider": "DeepSeek", "model": "deepseek-v4-flash"},
    }
    right = {
        "target_prompt": {"prompt_version_id": "pv_v2", "version": 2},
        "requested_llm": {"provider": "阿里云", "model": "qwen3-32b"},
        "effective_llm": {"provider": "DeepSeek", "model": "deepseek-v4-flash"},
    }

    diff = _optimization_diff(left, right)

    assert diff["prompt_changed"] is True
    assert diff["llm_display_changed"] is True
    assert diff["effective_llm_same"] is True
    assert diff["llm_switch_effective"] is False


def test_case_win_uses_quality_score_instead_of_only_completion_status():
    low = {"status": "completed", "judge_result_json": json.dumps({"overall_score": 2.5}), "deterministic_metrics_json": "{}"}
    high = {"status": "completed", "judge_result_json": json.dumps({"overall_score": 4.5}), "deterministic_metrics_json": "{}"}

    assert _case_quality(high) > _case_quality(low)


def test_judge_dimensions_support_compact_and_legacy_nested_scores():
    result = {"scores": {"faithfulness": 4.5, "factual_accuracy": 4.2, "completeness": {"score": 3}}, "overall_score": 4.1, "confidence": 0.82}

    assert _judge_metrics(result) == {
        "judge_faithfulness": 4.5,
        "judge_factual_accuracy": 4.2,
        "judge_completeness": 3.0,
        "judge_overall_score": 4.1,
        "judge_confidence": 0.82,
    }
