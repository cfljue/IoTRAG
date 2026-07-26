import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_rewrite import IntentRewriteAgent
from scope_guard import OUT_OF_SCOPE_ANSWER, obvious_out_of_scope


def test_examples_are_caught_without_llm_or_retrieval():
    for query in ("你好", "今天天气怎么样", "啊吧啊吧", "74ll还会"):
        routed = IntentRewriteAgent._fast_rewrite(query, call_id="test")
        assert routed["intent"] == "OutOfScope"
        assert routed["tasks"] == []
        assert routed["llm_invoked"] is False


def test_valid_short_iot_queries_are_not_rejected():
    for query in ("MQTT是什么", "设备离线", "CreateProduct API", "怎么配置物模型"):
        assert obvious_out_of_scope(query) is None


def test_greeting_with_iot_question_keeps_business_question():
    assert obvious_out_of_scope("你好，怎么配置 MQTT 设备？") is None


def test_llm_can_return_out_of_scope_for_semantic_cross_domain_question():
    routed = IntentRewriteAgent._normalize(
        {"intent": "OutOfScope", "reason": "问题属于餐饮领域", "tasks": []},
        "红烧肉怎么做",
        "call-test",
    )

    assert routed["intent"] == "OutOfScope"
    assert routed["tasks"] == []
    assert routed["router_mode"] == "llm_orchestrator"


def test_fallback_answer_explains_supported_scope():
    assert "阿里云物联网平台" in OUT_OF_SCOPE_ANSWER
    assert "API" in OUT_OF_SCOPE_ANSWER
    assert "设备状态" in OUT_OF_SCOPE_ANSWER
