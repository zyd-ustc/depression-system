from __future__ import annotations

import json
from typing import Any

from product_app.risk import extract_rule_topics, max_risk_level
from product_app.schemas import (
    ConversationTopicState,
    EvaluatorOutput,
    NextTopicFocus,
    PatientProfile,
    RiskAssessment,
)

WARMUP_MAX_TURNS = 5

WARMUP_SEQUENCE: list[NextTopicFocus] = [
    NextTopicFocus(
        topic="最近最困扰的一件具体事",
        objective="建立来访者当前困扰的具体场景和触发点。",
        prompt_instruction="先简短承接情绪，再自然邀请对方聊聊最近最困扰的一件具体事情。",
    ),
    NextTopicFocus(
        topic="持续时间与生活影响",
        objective="了解困扰持续多久，以及对日常学习、工作或生活节律的影响。",
        prompt_instruction="自然承接刚才说的内容，只问一个关于持续时间或现实影响的问题。",
    ),
    NextTopicFocus(
        topic="睡眠与身体状态",
        objective="了解睡眠、精力和身体恢复状态。",
        prompt_instruction="围绕睡眠、疲惫感或身体状态，自然切入并问一个具体问题。",
    ),
    NextTopicFocus(
        topic="支持系统与安全确认",
        objective="了解身边可联系的支持对象，并温和确认安全边界。",
        prompt_instruction="温和询问身边是否有人可以倾诉，并自然确认近期有没有感到彻底撑不住或伤害自己的念头。",
    ),
]

TOPIC_CATALOG: dict[str, NextTopicFocus] = {
    "情绪低落": NextTopicFocus(
        topic="情绪低落",
        objective="了解低落或空虚感在一天中的波动与触发情境。",
        prompt_instruction="围绕情绪低落什么时候最重、或什么情境下容易被触发，提一个自然的问题。",
    ),
    "兴趣与动力": NextTopicFocus(
        topic="兴趣与动力",
        objective="了解愉悦感与日常启动能力是否下降。",
        prompt_instruction="询问以前还能让人稍微放松的小事，最近是否还有动力去做。",
    ),
    "睡眠质量": NextTopicFocus(
        topic="睡眠质量",
        objective="了解入睡困难、早醒、多梦或睡眠恢复感。",
        prompt_instruction="围绕近期睡眠里最困扰的一环（入睡、夜醒、早醒或醒后疲惫）追问一个细节。",
    ),
    "精力与注意力": NextTopicFocus(
        topic="精力与注意力",
        objective="了解疲惫感、精力不足与专注维持情况。",
        prompt_instruction="了解疲惫或难以集中注意力最先卡住日常哪类事务。",
    ),
    "自我评价与压力": NextTopicFocus(
        topic="自我评价与压力",
        objective="了解自责、内疚、无价值感或现实压力源。",
        prompt_instruction="温和探索压力大时，对方是否容易把问题归咎于自己，或有哪些现实负担在拉扯。",
    ),
    "焦虑与躯体反应": NextTopicFocus(
        topic="焦虑与躯体反应",
        objective="了解紧张、心慌、胸闷等焦虑触发与躯体感受。",
        prompt_instruction="围绕近期最容易引起紧张或心慌的时刻，追问当时的想法或身体反应。",
    ),
    "人际与现实支持": NextTopicFocus(
        topic="人际与现实支持",
        objective="了解家庭、朋友或专业支持的可及性。",
        prompt_instruction="了解身边有没有相对安全、愿意听几句近况的人，或者曾经尝试过哪些求助方式。",
    ),
}

CORE_PLAN_TOPICS = [
    "情绪低落",
    "兴趣与动力",
    "睡眠质量",
    "精力与注意力",
    "自我评价与压力",
    "焦虑与躯体反应",
    "人际与现实支持",
]

SAFETY_FOCUS = NextTopicFocus(
    topic="安全与线下支持",
    objective="优先确认即时安全，引导联系现实支持与紧急热线。",
    prompt_instruction="暂停普通话题探索，优先确认即时安全并引导联系现实支持与热线。",
)

SUMMARY_FOCUS = NextTopicFocus(
    topic="总结与低负担行动",
    objective="收束本轮对话并给出 1-2 个可执行的小行动。",
    prompt_instruction="整理本轮核心线索，给出一到两个低负担的下一步小行动。",
)

SPECIAL_TOPICS = {SAFETY_FOCUS.topic, SUMMARY_FOCUS.topic, "结束与咨询报告"}


def default_topic_state() -> ConversationTopicState:
    return ConversationTopicState()


def parse_topic_state(raw: str | None) -> ConversationTopicState:
    if not raw:
        return default_topic_state()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return default_topic_state()
    if not isinstance(payload, dict):
        return default_topic_state()
    try:
        return ConversationTopicState.model_validate(payload)
    except Exception:
        return default_topic_state()


def dump_topic_state(state: ConversationTopicState) -> str:
    return json.dumps(state.model_dump(), ensure_ascii=False)


def advance_topic_state(
    previous_state: ConversationTopicState,
    risk: RiskAssessment,
    user_message: str,
    evaluator: EvaluatorOutput | None = None,
) -> tuple[ConversationTopicState, NextTopicFocus]:
    state = previous_state.model_copy(deep=True)
    state.last_turn_risk = risk.level
    state.peak_risk = max_risk_level(state.peak_risk, risk.level)

    rule_topics = extract_rule_topics(user_message)
    eval_topics = [topic for topic in (evaluator.observed_topics if evaluator else []) if topic in TOPIC_CATALOG]
    state.observed_topics = _merge_unique(state.observed_topics, [*eval_topics, *rule_topics])

    if evaluator is not None:
        state.patient_profile = _merge_profile(state.patient_profile, evaluator)

    _update_topic_coverage(state, evaluator)

    if risk.level == "high":
        state.current_topic = SAFETY_FOCUS.topic
        state.current_topic_turns = 0
        return state, SAFETY_FOCUS

    if state.stage == "warmup":
        state.warmup_turns = min(state.warmup_turns + 1, WARMUP_MAX_TURNS)
        if state.warmup_turns >= WARMUP_MAX_TURNS:
            state.stage = "planned"
            state.warmup_completed = True
            state.planned_topics = _build_topic_plan(state)
            focus = _next_uncovered_topic(state)
            _set_current_focus(state, focus.topic)
            return state, focus

        focus = _choose_warmup_focus(state)
        _set_current_focus(state, focus.topic)
        return state, focus

    if not state.planned_topics:
        state.planned_topics = _build_topic_plan(state)

    focus = _next_uncovered_topic(state)
    _set_current_focus(state, focus.topic)
    return state, focus


def _update_topic_coverage(state: ConversationTopicState, evaluator: EvaluatorOutput | None) -> None:
    topic = state.current_topic
    if not topic or topic in SPECIAL_TOPICS:
        return

    if evaluator is None:
        # Fallback mode without evaluator: advance one topic per user reply.
        state.covered_topics = _merge_unique(state.covered_topics, [topic])
        return

    if evaluator.current_topic_addressed or state.current_topic_turns >= 2:
        state.covered_topics = _merge_unique(state.covered_topics, [topic])


def _set_current_focus(state: ConversationTopicState, topic: str) -> None:
    if state.current_topic == topic:
        state.current_topic_turns += 1
    else:
        state.current_topic = topic
        state.current_topic_turns = 1


def _choose_warmup_focus(state: ConversationTopicState) -> NextTopicFocus:
    index = min(max(state.warmup_turns - 1, 0), len(WARMUP_SEQUENCE) - 1)
    return WARMUP_SEQUENCE[index]


def _build_topic_plan(state: ConversationTopicState) -> list[str]:
    prioritized = _merge_unique([], state.observed_topics)
    merged = _merge_unique(prioritized, CORE_PLAN_TOPICS)
    return [topic for topic in merged if topic in TOPIC_CATALOG][:5]


def _next_uncovered_topic(state: ConversationTopicState) -> NextTopicFocus:
    covered = set(state.covered_topics)
    if state.current_topic and state.current_topic in state.planned_topics and state.current_topic not in covered:
        return TOPIC_CATALOG[state.current_topic]

    for topic in state.planned_topics:
        if topic not in covered and topic in TOPIC_CATALOG:
            return TOPIC_CATALOG[topic]
    return SUMMARY_FOCUS


def _merge_profile(profile: PatientProfile, evaluator: EvaluatorOutput) -> PatientProfile:
    return PatientProfile(
        stated_context=_merge_unique(profile.stated_context, evaluator.stated_context)[-8:],
        main_concerns=_merge_unique(profile.main_concerns, evaluator.main_concerns)[-8:],
        functional_impacts=_merge_unique(profile.functional_impacts, evaluator.functional_impacts)[-8:],
        support_context=_merge_unique(profile.support_context, evaluator.support_context)[-8:],
        working_observations=_merge_unique(profile.working_observations, evaluator.working_observations)[-8:],
    )


def _merge_unique(existing: list[str], incoming: list[str]) -> list[str]:
    merged: list[str] = []
    for item in [*existing, *incoming]:
        text = str(item or "").strip()
        if text and text not in merged:
            merged.append(text)
    return merged


def _as_dict(value: Any) -> dict[str, Any]:
    return value.model_dump() if hasattr(value, "model_dump") else dict(value)
