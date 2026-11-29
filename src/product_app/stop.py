from __future__ import annotations

import re

from product_app.schemas import (
    ConversationTopicState,
    DialogueStopDecision,
    EvaluatorOutput,
    NextTopicFocus,
    RiskAssessment,
)

SESSION_SOFT_MAX_TURNS = 14
MIN_SUFFICIENCY_STOP_TURNS = 5
SATURATION_MIN_TURNS = 6
SATURATION_STAGNANT_LIMIT = 2

END_FOCUS = NextTopicFocus(
    topic="结束与咨询报告",
    objective="自然结束本轮对话，并输出简洁清晰的收束总结与低负担小行动。",
    prompt_instruction=(
        "不再继续追问新话题。请自然收束本轮对话，总结已聊到的核心困扰、可能的触发/维持因素，"
        "并给出一到两个今天就能尝试的低负担小行动，说明之后随时可以回来继续。不要在正文里写免责声明或热线号码。"
    ),
)

USER_END_PATTERNS = [
    "结束对话",
    "结束咨询",
    "结束吧",
    "先结束",
    "停止对话",
    "停止咨询",
    "先到这里",
    "今天到这里",
    "今天就到这里",
    "就到这里",
    "到这里吧",
    "到此为止",
    "不用继续",
    "不聊了",
    "先这样",
    "总结一下",
    "给我报告",
    "输出报告",
    "生成报告",
]


def decide_stop(
    user_message: str,
    risk: RiskAssessment,
    topic_state: ConversationTopicState,
    evaluator: EvaluatorOutput | None = None,
) -> DialogueStopDecision:
    if risk.level == "high":
        return DialogueStopDecision(
            should_stop=False,
            reason="continue",
            report_required=False,
            rationale="高风险内容覆盖普通结束流程，优先进入危机安全支持。",
            prompt_instruction="优先保障安全，不进入普通结束总结。",
        )

    if topic_state.session_status == "ended":
        return DialogueStopDecision(
            should_stop=True,
            reason="already_ended",
            report_required=False,
            rationale="当前会话已结束，保持收束状态不再开启新探索。",
            prompt_instruction="本轮对话已结束，请简短回应并提示如需继续可新建会话。",
        )

    if _user_requested_end(user_message) or (evaluator is not None and evaluator.user_intent == "request_end"):
        return DialogueStopDecision(
            should_stop=True,
            reason="user_requested_end",
            report_required=True,
            rationale="用户明确希望收束对话或查看总结。",
            prompt_instruction=END_FOCUS.prompt_instruction,
        )

    if _planned_topics_covered(topic_state):
        return DialogueStopDecision(
            should_stop=True,
            reason="planned_topics_covered",
            report_required=True,
            rationale="预热与计划阶段关注的核心话题已基本覆盖，进入自然收束。",
            prompt_instruction=END_FOCUS.prompt_instruction,
        )

    if _clinical_sufficiency_reached(topic_state, evaluator):
        return DialogueStopDecision(
            should_stop=True,
            reason="clinical_sufficiency_reached",
            report_required=True,
            rationale="核心临床维度证据已充足且当前无高必要性未澄清线索，主动自然收束并生成状态梳理。",
            prompt_instruction=END_FOCUS.prompt_instruction,
        )

    if _information_saturated(topic_state, risk):
        return DialogueStopDecision(
            should_stop=True,
            reason="information_saturated",
            report_required=True,
            rationale="连续多轮未新增有效临床信息，避免冗长重复追问，主动自然收束。",
            prompt_instruction=END_FOCUS.prompt_instruction,
        )

    if topic_state.total_user_turns >= SESSION_SOFT_MAX_TURNS:
        return DialogueStopDecision(
            should_stop=True,
            reason="session_turn_limit",
            report_required=True,
            rationale="已达到单次会谈建议承载轮次，为了保持专注与低负担，进入自然收束总结。",
            prompt_instruction=END_FOCUS.prompt_instruction,
        )

    return DialogueStopDecision(
        should_stop=False,
        reason="continue",
        report_required=False,
        rationale="会话仍在推进中。",
        prompt_instruction="围绕当前焦点话题自然推进对话。",
    )


def apply_stop_decision(
    topic_state: ConversationTopicState,
    stop_decision: DialogueStopDecision,
) -> ConversationTopicState:
    if stop_decision.should_stop:
        topic_state.session_status = "ended"
        topic_state.stop_reason = stop_decision.reason
    elif topic_state.session_status != "ended":
        topic_state.session_status = "active"
        topic_state.stop_reason = None
    return topic_state


def _user_requested_end(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized:
        return False
    if "结束生命" in normalized or "结束自己" in normalized:
        return False
    if normalized in {"再见", "好再见", "那再见", "谢谢再见", "拜拜", "好拜拜", "那拜拜"}:
        return True
    return any(_normalize(pattern) in normalized for pattern in USER_END_PATTERNS)


def _planned_topics_covered(topic_state: ConversationTopicState) -> bool:
    if topic_state.stage != "planned" or not topic_state.planned_topics:
        return False
    covered = set(topic_state.covered_topics)
    return all(topic in covered for topic in topic_state.planned_topics)


def _clinical_sufficiency_reached(
    topic_state: ConversationTopicState,
    evaluator: EvaluatorOutput | None,
) -> bool:
    if topic_state.total_user_turns < MIN_SUFFICIENCY_STOP_TURNS:
        return False
    if evaluator is not None and evaluator.boundary_pressure != "none":
        return False

    slots = (topic_state.evidence_slots or {}).values()
    sufficient_cnt = sum(1 for s in slots if s.status == "sufficient")
    non_unknown_cnt = sum(1 for s in slots if s.status != "unknown")
    enough_coverage = sufficient_cnt >= 3 or (sufficient_cnt >= 2 and non_unknown_cnt >= 4)
    if not enough_coverage:
        return False

    has_urgent_partial = any(
        s.status == "partial" and s.necessity_score >= 2 and s.turns_spent < 2
        for s in slots
    )
    if has_urgent_partial:
        return False

    return evaluator is None or evaluator.necessity_score == 0


def _information_saturated(topic_state: ConversationTopicState, risk: RiskAssessment) -> bool:
    if risk.level != "low" or topic_state.total_user_turns < SATURATION_MIN_TURNS:
        return False
    if topic_state.stagnant_turns < SATURATION_STAGNANT_LIMIT:
        return False
    non_unknown_cnt = sum(1 for s in (topic_state.evidence_slots or {}).values() if s.status != "unknown")
    return non_unknown_cnt >= 2


def _normalize(text: str) -> str:
    return re.sub(r"[\s\u200b\u200c\u200d\ufeff，。！？、,.!?;；:：\"'`~（）()【】\[\]{}<>《》|-]+", "", text)
