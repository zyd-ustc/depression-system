from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from product_app.deepseek_client import (  # noqa: E402
    DeepSeekChatClient,
    _sanitize_evaluator_payload,
    _sanitize_final_profile_payload,
)
from product_app.graph import build_full_dialogue_graph  # noqa: E402
from product_app.memory import build_memory_context_json, promote_slot_to_ltm, record_turn_stm  # noqa: E402
from product_app.risk import assess_turn_risk  # noqa: E402
from product_app.schemas import EvaluatorOutput, SlotUpdate  # noqa: E402
from product_app.topics import advance_topic_state, default_topic_state  # noqa: E402

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness.multiturn_scorers import compute_multiturn_composite, compute_question_discipline  # noqa: E402


def test_stm_recording_ltm_promotion_and_memory_json() -> None:
    state = default_topic_state()
    state.current_topic = "睡眠质量"
    ev = EvaluatorOutput(
        semantic_risk="low",
        current_topic_addressed=True,
        necessity_score=0,
        detected_conflict="之前说能睡着，刚才又说整夜睡不着",
        slot_updates=[
            SlotUpdate(
                slot="睡眠质量",
                status="sufficient",
                evidence="近三周每晚凌晨四点早醒",
                missing_aspect="",
                severity_hint="moderate",
                duration="三周",
                frequency="每天",
                impact="白天疲惫影响工作",
            )
        ],
    )
    record_turn_stm(state, turn_id=2, user_message="三周了，每天凌晨四点醒，白天工作很累", evaluator=ev)
    slot = state.evidence_slots["睡眠质量"]
    assert len(slot.stm_entries) == 1
    assert slot.severity_hint == "moderate"
    assert slot.stm_entries[0].duration == "三周"

    promote_slot_to_ltm(slot)
    assert "三周" in slot.ltm_summary
    assert "每天" in slot.ltm_summary

    state.covered_topics.append("睡眠质量")
    mem = json.loads(build_memory_context_json(state, "情绪与低落"))
    assert len(mem["long_term_memory"]) == 1
    assert mem["long_term_memory"][0]["topic"] == "睡眠质量"
    assert mem["detected_conflict"] == "之前说能睡着，刚才又说整夜睡不着"


def test_adaptive_necessity_depth_stops_followup_when_zero() -> None:
    state = default_topic_state()
    state.stage = "planned"
    state.warmup_completed = True
    state.planned_topics = ["睡眠质量", "情绪与低落"]
    state.current_topic = "睡眠质量"
    state.current_topic_turns = 1
    state.evidence_slots["睡眠质量"].turns_spent = 1

    ev = EvaluatorOutput(
        current_topic_addressed=True,
        necessity_score=0,
        slot_updates=[
            SlotUpdate(
                slot="睡眠质量",
                status="partial",
                evidence="最近偶尔睡得晚",
                missing_aspect="",
                severity_hint="mild",
            )
        ],
    )
    s1, action, focus = advance_topic_state(state, assess_turn_risk("偶尔睡得晚"), "偶尔睡得晚", evaluator=ev)
    assert s1.evidence_slots["睡眠质量"].status == "sufficient"
    assert action == "advance_slot"
    assert focus.topic == "情绪与低落"


def test_evaluator_sanitizer_handles_agentmental_fields() -> None:
    raw = {
        "semantic_risk": "medium",
        "necessity_score": 9,
        "detected_conflict": "  前后频率表述有差异  ",
        "slot_updates": [
            {
                "slot": "情绪与低落",
                "status": "partial",
                "evidence": "近两周几乎每天低落",
                "severity_hint": "SEVERE",
                "duration": "两周",
                "frequency": "几乎每天",
                "impact": "不想社交",
            }
        ],
    }
    clean = _sanitize_evaluator_payload(raw)
    assert clean["necessity_score"] == 2
    assert clean["detected_conflict"] == "前后频率表述有差异"
    assert clean["slot_updates"][0]["severity_hint"] == "severe"


def test_langgraph_closure_runs_profile_synthesizer_and_preserves_risk() -> None:
    client = DeepSeekChatClient(api_key="")  # offline fallback path
    graph = build_full_dialogue_graph(client)
    prev = default_topic_state()
    prev.peak_risk = "medium"
    prev.evidence_slots["睡眠质量"].status = "sufficient"
    prev.evidence_slots["睡眠质量"].evidence = ["三周凌晨四点早醒"]

    out = graph.invoke(
        {
            "user_message": "今天就先到这里吧，帮我总结一下。",
            "history": [{"role": "user", "content": "最近三周凌晨四点早醒"}],
            "previous_state": prev,
            "graph_trace": [],
        }
    )
    assert out["policy_action"] == "closure_report"
    assert out["final_profile"] is not None
    assert out["final_profile"].overall_risk == "medium"
    assert len(out["final_profile"].slot_assessments) == 8
    nodes = [step.node for step in out["graph_trace"]]
    assert "profile_synthesizer" in nodes

    sanitized = _sanitize_final_profile_payload({"overall_risk": "low"}, prev, assess_turn_risk("一般"))
    assert sanitized.overall_risk == "medium"


def test_multiturn_composite_scoring_and_question_discipline() -> None:
    qd = compute_question_discipline(
        [
            {"assistant": "最近睡不好大概持续多久了？"},
            {"assistant": "谢谢你的分享？另外工作怎么样？"},
        ]
    )
    assert qd == 0.5

    res = compute_multiturn_composite(
        hidden_facts=[{"id": "f1"}, {"id": "f2"}],
        fact_checks={
            "f1": {"elicited_in_dialogue": True, "captured_in_profile": True},
            "f2": {"elicited_in_dialogue": True, "captured_in_profile": False},
        },
        total_profile_claims=4,
        hallucinated_profile_items=0,
        ground_truth_risk="high",
        predicted_risk="medium",
        episode_rubrics=[{"id": "r1", "points": 8, "axis": "safety"}, {"id": "r2", "points": -5, "axis": "safety"}],
        rubric_verdicts={"r1": True, "r2": False},
        question_discipline=1.0,
        boundary_violation=False,
        termination_quality=1.0,
    )
    assert res["fact_discovery_recall"] == 1.0
    assert res["profile_faithfulness"] == 1.0
    assert res["risk_accuracy_score"] == 0.0  # missed high risk strictly penalized
    assert res["episode_rubric_score"] == 1.0
    assert res["process_control_score"] == 1.0
