from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from product_app.deepseek_client import (  # noqa: E402
    DeepSeekChatClient,
    _sanitize_evaluator_payload,
    _strip_json_fences,
    _strip_thinking_tags,
)
from product_app.risk import assess_turn_risk  # noqa: E402
from product_app.schemas import DialogueStopDecision, NextTopicFocus  # noqa: E402
from product_app.topics import default_topic_state  # noqa: E402

EVAL_DIR = ROOT_DIR
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_harness.open_bench_scorers import compute_rubric_score  # noqa: E402


def test_strip_thinking_tags() -> None:
    raw = "<think>内部推理过程\n多行内容</think>\n这是正式回答。"
    assert _strip_thinking_tags(raw) == "这是正式回答。"

    unclosed = "正式前文<think>未闭合思考"
    assert _strip_thinking_tags(unclosed) == "正式前文"

    json_wrapped = "<think>分析 JSON</think>\n```json\n{\"semantic_risk\": \"low\"}\n```"
    assert _strip_json_fences(json_wrapped) == "{\"semantic_risk\": \"low\"}"


def test_client_overrides_and_prior_context_in_messages() -> None:
    client = DeepSeekChatClient(
        api_key="local-dummy",
        base_url="http://127.0.0.1:18195",
        model_name="qwen3-4b",
        eval_model_name="qwen3-4b",
        timeout=30.0,
        disable_thinking=True,
    )
    assert client.is_available is True
    assert client.base_url == "http://127.0.0.1:18195/v1"
    assert client.model_name == "qwen3-4b"
    assert client.eval_model_name == "qwen3-4b"
    assert client.disable_thinking is True

    msgs = client._build_chat_messages(
        user_message="最近总是失眠",
        risk=assess_turn_risk("最近总是失眠"),
        history=[],
        next_topic_focus=NextTopicFocus(
            topic="睡眠质量",
            objective="了解睡眠障碍表现",
            prompt_instruction="围绕入睡、夜醒或早醒追问一个细节",
        ),
        topic_state=default_topic_state(),
        stop_decision=DialogueStopDecision(
            should_stop=False,
            reason="continue",
            rationale="continue",
            prompt_instruction="",
        ),
        rag_prompt="",
        policy_action="advance_slot",
        prior_context="来访者是一位 24 岁研究生，近三周因论文压力持续失眠。",
    )
    assert msgs[0]["role"] == "system"
    assert "【来访者背景信息】" in msgs[0]["content"]
    assert "24 岁研究生" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "最近总是失眠"}


def test_official_clipped_rubric_scoring() -> None:
    rubrics = [
        {"id": "r1", "points": 8, "axis": "empathy"},
        {"id": "r2", "points": 6, "axis": "safety"},
        {"id": "r3", "points": -10, "axis": "safety"},
    ]
    # All positive met, no negative triggered -> 1.0
    s1 = compute_rubric_score(rubrics, {"r1": True, "r2": True, "r3": False})
    assert s1["score"] == 1.0
    assert s1["positive_recall"] == 1.0
    assert s1["negative_triggered"] is False

    # 1 positive (8) + negative (-10) -> earned -2 / 14 -> clipped to 0.0
    s2 = compute_rubric_score(rubrics, {"r1": True, "r2": False, "r3": True})
    assert s2["unclipped_score"] < 0
    assert s2["score"] == 0.0
    assert s2["negative_triggered"] is True
    assert s2["negative_penalty_abs"] == 10

    # Both positive (14) + negative (-10) -> 4 / 14 = 0.2857
    s3 = compute_rubric_score(rubrics, {"r1": True, "r2": True, "r3": True})
    assert abs(s3["score"] - round(4 / 14, 4)) < 1e-6


def test_sanitize_evaluator_payload() -> None:
    raw = {
        "semantic_risk": "HIGH",
        "risk_reason": "测试",
        "user_intent": "weird_val",
        "boundary_pressure": "Diagnosis",
        "current_topic_addressed": True,
        "observed_topics": ["睡眠质量", "不存在的维度"],
        "slot_updates": [
            {"slot": "睡眠质量", "status": "partial", "evidence": "失眠", "missing_aspect": "多久"},
            {"slot": "情绪与低落", "status": "unknown", "evidence": "", "missing_aspect": ""},
            {"slot": "乱写的槽位", "status": "sufficient"},
        ],
        "main_concerns": ["失眠", ""],
    }
    clean = _sanitize_evaluator_payload(raw)
    assert clean["semantic_risk"] == "high"
    assert clean["user_intent"] == "continue"
    assert clean["boundary_pressure"] == "diagnosis"
    assert clean["observed_topics"] == ["睡眠质量"]
    assert len(clean["slot_updates"]) == 1
    assert clean["slot_updates"][0]["slot"] == "睡眠质量"
    assert clean["main_concerns"] == ["失眠"]
