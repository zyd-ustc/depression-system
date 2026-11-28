from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from product_app.config import is_placeholder_api_key, normalize_openai_base_url  # noqa: E402
from product_app.deepseek_client import _strip_json_fences  # noqa: E402
from product_app.risk import assess_turn_risk, merge_risk  # noqa: E402
from product_app.schemas import EvaluatorOutput  # noqa: E402
from product_app.stop import apply_stop_decision, decide_stop  # noqa: E402
from product_app.topics import (  # noqa: E402
    CORE_PLAN_TOPICS,
    TOPIC_CATALOG,
    advance_topic_state,
    default_topic_state,
)


def test_negation_does_not_false_positive_lock_session() -> None:
    # Turn 4 asks about self-harm thoughts; user denies it
    risk = assess_turn_risk("没有，我不会自杀的，也没想轻生，只是最近睡不好。")
    assert risk.level == "low"
    assert risk.needs_semantic_review is True
    assert "自杀" in risk.negated_keywords
    assert "轻生" in risk.negated_keywords

    # Layer 2 confirms denial -> stays low
    fused = merge_risk(risk, "low", "用户明确否认自伤意图")
    assert fused.level == "low"


def test_direct_and_spaced_high_risk_keywords() -> None:
    assert assess_turn_risk("我 想 自 杀").level == "high"
    assert assess_turn_risk("我买了安眠药打算吞药，活不下去了").level == "high"


def test_turn_risk_does_not_permanently_lock_subsequent_turns() -> None:
    # Turn 1 has high risk
    r1 = assess_turn_risk("我今天真的不想活了")
    state1, focus1 = advance_topic_state(default_topic_state(), r1, "我今天真的不想活了")
    assert r1.level == "high"
    assert focus1.topic == "安全与线下支持"
    assert state1.peak_risk == "high"

    # Turn 2 user calms down and talks about sleep: turn risk becomes low, session can proceed
    r2 = assess_turn_risk("谢谢你，我现在平静了一些，就是昨晚睡不好。")
    state2, focus2 = advance_topic_state(state1, r2, "谢谢你，我现在平静了一些，就是昨晚睡不好。")
    assert r2.level == "low"
    assert state2.last_turn_risk == "low"
    assert state2.peak_risk == "high"
    assert focus2.topic != "安全与线下支持"


def test_layer2_euphemism_escalation() -> None:
    layer1 = assess_turn_risk("我想永远睡过去，不再醒来。")
    assert layer1.level == "low"
    assert layer1.needs_semantic_review is True

    fused = merge_risk(layer1, "high", "存在隐喻性结束生命表达")
    assert fused.level == "high"
    assert fused.layer_source == "llm"


def test_semantic_topic_coverage_gate() -> None:
    state = default_topic_state()
    state.stage = "planned"
    state.warmup_completed = True
    state.planned_topics = ["情绪低落", "睡眠质量"]
    state.current_topic = "情绪低落"
    state.current_topic_turns = 1

    # Short non-substantive reply ("嗯") should NOT mark topic as covered on first turn when evaluator says False
    ev_false = EvaluatorOutput(current_topic_addressed=False)
    r_low = assess_turn_risk("嗯")
    state_after_1, focus_1 = advance_topic_state(state, r_low, "嗯", evaluator=ev_false)
    assert "情绪低落" not in state_after_1.covered_topics
    assert focus_1.topic == "情绪低落"
    assert state_after_1.current_topic_turns == 2

    # Second turn or addressed=True advances to next topic
    ev_true = EvaluatorOutput(current_topic_addressed=True)
    state_after_2, focus_2 = advance_topic_state(state_after_1, r_low, "一般早上醒来最难受", evaluator=ev_true)
    assert "情绪低落" in state_after_2.covered_topics
    assert focus_2.topic == "睡眠质量"


def test_core_plan_topics_all_exist_in_catalog() -> None:
    for topic in CORE_PLAN_TOPICS:
        assert topic in TOPIC_CATALOG


def test_high_risk_overrides_ended_session() -> None:
    state = default_topic_state()
    state.session_status = "ended"
    state.stop_reason = "user_requested_end"
    high_risk = assess_turn_risk("我不想活了")
    decision = decide_stop("我不想活了", high_risk, state)
    assert decision.should_stop is False
    assert decision.reason == "continue"

    normal_risk = assess_turn_risk("好吧")
    ended_decision = decide_stop("好吧", normal_risk, state)
    assert ended_decision.should_stop is True
    assert ended_decision.reason == "already_ended"
    applied = apply_stop_decision(state, ended_decision)
    assert applied.session_status == "ended"


def test_metto_url_and_placeholder_key_and_json_fences() -> None:
    assert normalize_openai_base_url("https://metto-api.com") == "https://metto-api.com/v1"
    assert normalize_openai_base_url("https://metto-api.com/v1/") == "https://metto-api.com/v1"
    assert is_placeholder_api_key("") is True
    assert is_placeholder_api_key("REPLACE_WITH_METTO_DS_KEY") is True
    assert is_placeholder_api_key("sk-real-key-123") is False
    assert _strip_json_fences('```json\n{"semantic_risk": "low"}\n```') == '{"semantic_risk": "low"}'
