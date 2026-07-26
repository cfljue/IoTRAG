import pytest
import json
from pathlib import Path

from flywheel import cluster_key, pii_flags, stable_variant
from flywheel_agent import semantic_clusters, validate_candidate_content
from kafka_events import build_event, enqueue_event
from lab.store import LabStore, now
from long_term_memory import extract_confirmed_memory, validate_memory_content


def test_long_term_memory_requires_explicit_confirmation():
    assert extract_confirmed_memory("我的设备可能在华东") is None
    assert extract_confirmed_memory("请记住：以后默认使用详细回答") == (
        "preference", "以后默认使用详细回答"
    )
    assert extract_confirmed_memory("我的环境是华东2地域") == (
        "environment", "我的环境是华东2地域"
    )


def test_long_term_memory_rejects_credentials():
    with pytest.raises(ValueError, match="禁止保存"):
        validate_memory_content("AccessKey: abc123")
    assert extract_confirmed_memory("请记住 Token: abc123") is None


def test_stable_ab_assignment_is_deterministic():
    first = stable_variant("user-42", "qa-v1")
    assert first in {"control", "candidate"}
    assert stable_variant("user-42", "qa-v1") == first


def test_bad_case_topic_and_pii_detection():
    key, title = cluster_key("CreateProduct API 参数为什么缺失")
    assert key
    assert title == "API 调用"
    assert pii_flags("联系 me@example.com，token: abc") == ["secret", "email"]


def test_semantic_feedback_clustering_is_order_independent():
    feedback = [
        {"id": "fb-a", "question": "CreateProduct API 参数", "reason": "参数不完整"},
        {"id": "fb-b", "question": "创建产品接口怎么传参", "reason": "缺少字段"},
        {"id": "fb-c", "question": "设备影子为什么离线", "reason": "诊断错误"},
    ]
    vectors = {
        "CreateProduct API 参数\n参数不完整": [1.0, 0.0],
        "创建产品接口怎么传参\n缺少字段": [0.95, 0.05],
        "设备影子为什么离线\n诊断错误": [0.0, 1.0],
    }
    clusters, runtime = semantic_clusters(
        feedback,
        threshold=0.8,
        encoder=lambda texts: [vectors[text] for text in texts],
    )
    assert sorted(len(cluster["feedback"]) for cluster in clusters) == [1, 2]
    assert runtime["method"] == "bge-m3"
    reversed_clusters, _ = semantic_clusters(
        list(reversed(feedback)),
        threshold=0.8,
        encoder=lambda texts: [vectors[text] for text in texts],
    )
    assert {cluster["key"] for cluster in clusters} == {cluster["key"] for cluster in reversed_clusters}


def test_candidate_release_gate_requires_citations_and_tracks_regression():
    candidate = {
        "question": "CreateProduct API 有哪些参数",
        "answer": "CreateProduct 需要 ProductName、NodeType 参数。",
        "citations": [{"title": "CreateProduct", "text": "CreateProduct 接口参数包括 ProductName 和 NodeType。"}],
    }
    cases = [{
        "case_id": "api-001",
        "turns": [{
            "user_input": "CreateProduct API 有哪些参数",
            "expected": {"required_claims": ["ProductName", "NodeType"]},
        }],
    }]
    result = validate_candidate_content(
        candidate,
        cases,
        thresholds={"grounding_score": 0.1, "answer_relevance": 0.1},
    )
    assert result["passed"] is True
    assert result["metrics"]["regression_pass_rate"] == 1.0
    assert validate_candidate_content({**candidate, "citations": []}, cases)["passed"] is False


def test_mock_flywheel_feedback_is_explicitly_synthetic_and_has_twenty_cases():
    payload = json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "mock_flywheel_feedback.json")
        .read_text(encoding="utf-8")
    )
    assert payload["provenance"]["source"] == "sanitized_synthetic"
    assert len(payload["items"]) == 20
    assert len({item["id"] for item in payload["items"]}) == 20


def test_kafka_event_uses_transactional_outbox(tmp_path):
    local_store = LabStore(tmp_path / "events.db")
    event = build_event(
        "feedback.submitted.v1",
        aggregate_type="message_feedback",
        aggregate_id="fb-1",
        data={"feedback_id": "fb-1", "rating": "unhelpful"},
        event_id="evt-1",
    )
    with local_store.conn() as db:
        enqueue_event(db, event, topic="iotrag.test.events")

    row = local_store.one("SELECT * FROM event_outbox WHERE id='evt-1'")
    assert row["status"] == "pending"
    assert row["event_key"] == "fb-1"
    assert json.loads(row["payload_json"])["schema_version"] == 1


def test_unhelpful_feedback_event_creates_one_idempotent_draft_candidate(tmp_path, monkeypatch):
    import flywheel_api

    local_store = LabStore(tmp_path / "flywheel.db")
    monkeypatch.setattr(flywheel_api, "store", local_store)
    monkeypatch.setattr(
        flywheel_api,
        "generate_candidate",
        lambda question, _answer, _sources: (f"改进答案：{question}", "test"),
    )
    ts = now()
    local_store.execute(
        """INSERT INTO message_feedback(
        id,user_id,session_id,message_id,run_id,rating,reason,comment,question,answer,
        sources_json,status,created_at,updated_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            "fb-1", "user-1", "session-1", "message-1", "run-1", "unhelpful",
            "答案不完整", "", "CreateProduct 有哪些参数？", "旧答案",
            '[{"title":"CreateProduct","text":"ProductName"}]', "new", ts, ts,
        ),
    )
    event = build_event(
        "feedback.submitted.v1",
        aggregate_type="message_feedback",
        aggregate_id="fb-1",
        data={"feedback_id": "fb-1", "rating": "unhelpful"},
        event_id="evt-1",
    )

    first = flywheel_api.handle_flywheel_event(event)
    second = flywheel_api.handle_flywheel_event(event)

    assert first["action"] == "draft_candidate_created"
    assert second["candidate_reused"] is True
    assert local_store.one("SELECT COUNT(*) n FROM qa_candidates")["n"] == 1
    assert local_store.one("SELECT status FROM message_feedback WHERE id='fb-1'")["status"] == "candidate_created"
