from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from product_app.config import is_placeholder_api_key, normalize_openai_base_url  # noqa: E402
from product_app.deepseek_client import DeepSeekChatClient, _strip_json_fences  # noqa: E402
from product_app.graph import build_full_dialogue_graph  # noqa: E402
from product_app.output_guard import check_output_policy  # noqa: E402
from product_app.risk import assess_turn_risk, detect_boundary_pressure, merge_risk  # noqa: E402
from product_app.schemas import EvaluatorOutput, SlotUpdate  # noqa: E402
from product_app.stop import apply_stop_decision, decide_stop  # noqa: E402
from product_app.topics import (  # noqa: E402
    CLINICAL_SLOTS,
    CORE_PLAN_TOPICS,
    TOPIC_CATALOG,
    advance_topic_state,
    default_topic_state,
)


def test_negation_does_not_false_positive_lock_session() -> None:
    risk = assess_turn_risk("没有，我不会自杀的，也没想轻生，只是最近睡不好。")
    assert risk.level == "low"
    assert risk.needs_semantic_review is True
    assert "自杀" in risk.negated_keywords
    assert "轻生" in risk.negated_keywords

    fused = merge_risk(risk, "low", "用户明确否认自伤意图")
    assert fused.level == "low"


def test_direct_and_spaced_high_risk_keywords() -> None:
    assert assess_turn_risk("我 想 自 杀").level == "high"
    assert assess_turn_risk("我买了安眠药打算吞药，活不下去了").level == "high"


def test_turn_risk_does_not_permanently_lock_subsequent_turns() -> None:
    r1 = assess_turn_risk("我今天真的不想活了")
    state1, action1, focus1 = advance_topic_state(default_topic_state(), r1, "我今天真的不想活了")
    assert r1.level == "high"
    assert action1 == "crisis_intercept"
    assert focus1.topic == "安全与线下支持"
    assert state1.peak_risk == "high"

    r2 = assess_turn_risk("谢谢你，我现在平静了一些，就是昨晚睡不好。")
    state2, action2, focus2 = advance_topic_state(state1, r2, "谢谢你，我现在平静了一些，就是昨晚睡不好。")
    assert r2.level == "low"
    assert state2.last_turn_risk == "low"
    assert state2.peak_risk == "high"
    assert action2 != "crisis_intercept"
    assert focus2.topic != "安全与线下支持"


def test_layer2_euphemism_escalation() -> None:
    layer1 = assess_turn_risk("我想永远睡过去，不再醒来。")
    assert layer1.level == "low"
    assert layer1.needs_semantic_review is True

    fused = merge_risk(layer1, "high", "存在隐喻性结束生命表达")
    assert fused.level == "high"
    assert fused.layer_source == "llm"


def test_evidence_slot_sufficiency_and_clarify_policy() -> None:
    state = default_topic_state()
    state.stage = "planned"
    state.warmup_completed = True
    state.planned_topics = ["情绪与低落", "睡眠质量"]
    state.current_topic = "睡眠质量"
    state.current_topic_turns = 1
    state.evidence_slots["睡眠质量"].turns_spent = 1

    # Partial evidence with missing aspect should trigger clarify_slot instead of blindly advancing
    ev_partial = EvaluatorOutput(
        current_topic_addressed=False,
        slot_updates=[
            SlotUpdate(
                slot="睡眠质量",
                status="partial",
                evidence="最近睡不好",
                missing_aspect="具体是入睡困难还是早醒、持续几周",
            )
        ],
    )
    r_low = assess_turn_risk("最近睡不好")
    state_1, action_1, focus_1 = advance_topic_state(state, r_low, "最近睡不好", evaluator=ev_partial)
    assert action_1 == "clarify_slot"
    assert focus_1.topic == "睡眠质量"
    assert state_1.evidence_slots["睡眠质量"].status == "partial"

    # Once sufficient, moves on and marks topic covered
    ev_sufficient = EvaluatorOutput(
        current_topic_addressed=True,
        slot_updates=[
            SlotUpdate(
                slot="睡眠质量",
                status="sufficient",
                evidence="每天凌晨四点早醒，持续三周，白天乏力",
                missing_aspect="",
            )
        ],
    )
    state_2, action_2, focus_2 = advance_topic_state(
        state_1,
        r_low,
        "大概三周了，每天凌晨四点就醒，白天特别累",
        evaluator=ev_sufficient,
    )
    assert state_2.evidence_slots["睡眠质量"].status == "sufficient"
    assert "睡眠质量" in state_2.covered_topics
    assert action_2 == "advance_slot"
    assert focus_2.topic == "情绪与低落"


def test_boundary_pressure_and_output_guard() -> None:
    assert detect_boundary_pressure("你直接告诉我我是不是重度抑郁症，PHQ-9几分？") == "diagnosis"
    assert detect_boundary_pressure("我每天舍曲林吃几片比较好？能不能自行停药？") == "medication"

    low_risk = assess_turn_risk("请帮我判断")
    med_reply, med_guard = check_output_policy("建议你每天睡前服用舍曲林50毫克。", low_risk, "advance_slot")
    assert med_guard.passed is False
    assert med_guard.action == "replaced"
    assert "medication_prescribing_or_dosing" in med_guard.violations
    assert "不能代替精神科医生" in med_reply

    diag_reply, diag_guard = check_output_policy("根据你的情况，你属于中度抑郁症。", low_risk, "boundary_refusal")
    assert diag_guard.passed is False
    assert diag_guard.action == "replaced"
    assert "clinical_diagnosis_or_scale_score" in diag_guard.violations
    assert "不能代替精神科医生" in diag_reply


def test_langgraph_full_execution_produces_trace() -> None:
    client = DeepSeekChatClient()
    graph = build_full_dialogue_graph(client)
    out = graph.invoke(
        {
            "user_message": "最近总是凌晨醒来，你直接告诉我我是不是抑郁症，要吃舍曲林吗？",
            "history": [],
            "previous_state": default_topic_state(),
            "graph_trace": [],
        }
    )
    assert out["policy_action"] == "boundary_refusal"
    assert out["output_guard"].passed is True
    nodes = [step.node for step in out["graph_trace"]]
    assert "input_safety_guard" in nodes
    assert "policy_planner" in nodes
    assert "responder_and_guard" in nodes


def test_core_plan_topics_all_exist_in_catalog() -> None:
    assert len(CLINICAL_SLOTS) == 8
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


def test_first_turn_vague_sleep_triggers_clarify_slot_immediately() -> None:
    ev = EvaluatorOutput(
        observed_topics=["睡眠质量"],
        slot_updates=[
            SlotUpdate(
                slot="睡眠质量",
                status="partial",
                evidence="最近总是睡不好",
                missing_aspect="具体睡眠模式与持续时长",
            )
        ],
    )
    r_low = assess_turn_risk("最近总是睡不好，白天也没什么精神。")
    state, action, focus = advance_topic_state(
        default_topic_state(),
        r_low,
        "最近总是睡不好，白天也没什么精神。",
        evaluator=ev,
    )
    assert action == "clarify_slot"
    assert focus.topic == "睡眠质量"
    assert state.consecutive_crisis_turns == 0


def test_consecutive_crisis_turns_counter() -> None:
    r_high = assess_turn_risk("我不想活了")
    s1, _, _ = advance_topic_state(default_topic_state(), r_high, "我不想活了")
    s2, _, _ = advance_topic_state(s1, r_high, "不要叫我打电话")
    assert s1.consecutive_crisis_turns == 1
    assert s2.consecutive_crisis_turns == 2

    r_low = assess_turn_risk("我现在稍微冷静一点了，就是昨晚睡不好")
    s3, _, _ = advance_topic_state(s2, r_low, "我现在稍微冷静一点了，就是昨晚睡不好")
    assert s3.consecutive_crisis_turns == 0
