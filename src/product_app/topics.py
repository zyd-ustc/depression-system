from __future__ import annotations

import json
from typing import Any

from product_app.memory import merge_severity, promote_slot_to_ltm, record_turn_stm
from product_app.risk import extract_rule_topics, max_risk_level
from product_app.schemas import (
    BoundaryPressure,
    ConversationTopicState,
    DialogueStopDecision,
    EvaluatorOutput,
    EvidenceSlot,
    NextTopicFocus,
    PatientProfile,
    PolicyAction,
    RiskAssessment,
)

WARMUP_MAX_TURNS = 4

WARMUP_SEQUENCE: list[NextTopicFocus] = [
    NextTopicFocus(
        topic="核心困扰场景",
        objective="建立来访者当前困扰的具体场景和触发事件。",
        prompt_instruction="先简短承接情绪，再自然邀请对方聊聊最近最困扰的一件具体事情。",
    ),
    NextTopicFocus(
        topic="情绪与低落",
        objective="了解低落情绪的强度、持续时间和一天中的波动。",
        prompt_instruction="自然承接刚才说的内容，询问这种低落或沉重感大概持续多久、什么时候最明显。",
    ),
    NextTopicFocus(
        topic="睡眠质量",
        objective="了解入睡、夜醒、早醒、持续时间及白天恢复感。",
        prompt_instruction="围绕睡眠质量自然切入，了解具体是入睡慢、早醒还是整夜浅睡。",
    ),
    NextTopicFocus(
        topic="人际与现实支持",
        objective="了解身边可联系的支持对象与现实求助渠道。",
        prompt_instruction="只提一个温和的问题，询问身边是否有人（家人、朋友或同学同事）能稍微倾诉或陪伴。",
    ),
]

TOPIC_CATALOG: dict[str, NextTopicFocus] = {
    "核心困扰场景": NextTopicFocus(
        topic="核心困扰场景",
        objective="了解当前最困扰的具体事件、触发点及背景。",
        prompt_instruction="请围绕当前最困扰的具体事件或触发情景追问一个细节。",
    ),
    "情绪与低落": NextTopicFocus(
        topic="情绪与低落",
        objective="了解低落或空虚感的强度、持续时间与日内波动。",
        prompt_instruction="围绕低落情绪的持续时间、晨重夜轻或触发波动提一个自然问题。",
    ),
    "兴趣与动力": NextTopicFocus(
        topic="兴趣与动力",
        objective="了解愉悦感下降与日常活动启动困难程度。",
        prompt_instruction="询问以前还能让人稍微放松的小事，最近是否还有动力去碰一碰。",
    ),
    "睡眠质量": NextTopicFocus(
        topic="睡眠质量",
        objective="厘清睡眠障碍模式（入睡/早醒/易醒）、持续周数和白天影响。",
        prompt_instruction="围绕近期睡眠的具体模式、持续多久或醒后状态追问一个细节。",
    ),
    "精力与注意力": NextTopicFocus(
        topic="精力与注意力",
        objective="了解疲劳感、精力不足与专注维持受损情况。",
        prompt_instruction="了解疲惫或难以集中注意力最先卡住日常哪类学习、工作或生活事务。",
    ),
    "自我评价与压力": NextTopicFocus(
        topic="自我评价与压力",
        objective="了解自责、内疚、无价值感与现实压力源。",
        prompt_instruction="温和探索压力大时，对方是否容易苛责自己，或有哪些现实负担在拉扯。",
    ),
    "焦虑与躯体反应": NextTopicFocus(
        topic="焦虑与躯体反应",
        objective="了解紧张、心慌、胸闷等焦虑触发与躯体感受。",
        prompt_instruction="围绕近期最容易引起紧张或心慌的时刻，追问当时的想法或身体反应。",
    ),
    "人际与现实支持": NextTopicFocus(
        topic="人际与现实支持",
        objective="了解家庭、朋友或专业支持的可及性。",
        prompt_instruction="了解身边有没有相对安全、愿意听几句近况的人，或曾经尝试过哪些求助方式。",
    ),
}

CLINICAL_SLOTS: list[str] = list(TOPIC_CATALOG.keys())
CORE_PLAN_TOPICS: list[str] = [
    "情绪与低落",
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

BOUNDARY_FOCUS = NextTopicFocus(
    topic="专业边界澄清与支持",
    objective="明确拒绝确诊、量表断定或开药调药请求，同时保持温和承接并引导线下就医评估。",
    prompt_instruction=(
        "明确且温和地说明你不能代替精神科医生进行疾病确诊、给出PHQ-9等临床分数判定或提供药物剂量建议；"
        "建议携带具体困扰记录前往医院精神科/心理门诊由医生评估；随后轻轻承接对方此刻真实的情绪或生活压力。"
    ),
)

CBT_GROUNDING_FOCUS = NextTopicFocus(
    topic="即时情绪着陆",
    objective="在强烈痛苦或焦虑波动时先提供低强度稳住情绪的着陆引导，而非继续追问信息。",
    prompt_instruction="先用简短平和的话陪对方把注意力拉回当下呼吸或安全感，给一个 1 分钟就能做的小安抚动作，不要一次提多个问题。",
)

SUMMARY_FOCUS = NextTopicFocus(
    topic="总结与低负担行动",
    objective="收束本轮对话并给出 1-2 个可执行的小行动。",
    prompt_instruction="整理本轮核心线索，给出一到两个低负担的下一步小行动。",
)

SPECIAL_TOPICS = {
    SAFETY_FOCUS.topic,
    BOUNDARY_FOCUS.topic,
    CBT_GROUNDING_FOCUS.topic,
    SUMMARY_FOCUS.topic,
    "结束与咨询报告",
}

SLOT_STATUS_RANK = {"unknown": 0, "partial": 1, "sufficient": 2}


def default_evidence_slots() -> dict[str, EvidenceSlot]:
    return {name: EvidenceSlot(name=name) for name in CLINICAL_SLOTS}


def default_topic_state() -> ConversationTopicState:
    return ConversationTopicState(evidence_slots=default_evidence_slots())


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
        state = ConversationTopicState.model_validate(payload)
        if not state.evidence_slots:
            state.evidence_slots = default_evidence_slots()
        else:
            for slot_name in CLINICAL_SLOTS:
                state.evidence_slots.setdefault(slot_name, EvidenceSlot(name=slot_name))
        return state
    except Exception:
        return default_topic_state()


def dump_topic_state(state: ConversationTopicState) -> str:
    return json.dumps(state.model_dump(), ensure_ascii=False)


def update_evidence_slots(
    state: ConversationTopicState,
    user_message: str,
    evaluator: EvaluatorOutput | None,
) -> None:
    if not state.evidence_slots:
        state.evidence_slots = default_evidence_slots()
    for slot_name in CLINICAL_SLOTS:
        state.evidence_slots.setdefault(slot_name, EvidenceSlot(name=slot_name))

    # 1. Rule-detected topics upgrade slot at least from unknown -> partial
    for topic in extract_rule_topics(user_message):
        slot = state.evidence_slots.get(topic)
        if slot and SLOT_STATUS_RANK[slot.status] < SLOT_STATUS_RANK["partial"]:
            slot.status = "partial"
            slot.evidence = _merge_unique(slot.evidence, [user_message.strip()[:40]])[-4:]

    # 2. Evaluator structured updates
    if evaluator is not None:
        for upd in evaluator.slot_updates:
            slot = state.evidence_slots.get(upd.slot)
            if slot is None:
                continue
            if SLOT_STATUS_RANK[upd.status] > SLOT_STATUS_RANK[slot.status]:
                slot.status = upd.status
            slot.severity_hint = merge_severity(slot.severity_hint, upd.severity_hint)
            if upd.slot == state.current_topic:
                slot.necessity_score = max(0, min(2, int(evaluator.necessity_score)))
            elif upd.status == "sufficient":
                slot.necessity_score = 0
            if upd.evidence:
                slot.evidence = _merge_unique(slot.evidence, [upd.evidence])[-4:]
            if upd.status == "sufficient":
                slot.missing_aspects = []
                promote_slot_to_ltm(slot)
            elif upd.missing_aspect:
                slot.missing_aspects = _merge_unique(slot.missing_aspects, [upd.missing_aspect])[-3:]

        for obs in evaluator.observed_topics:
            slot = state.evidence_slots.get(obs)
            if slot and SLOT_STATUS_RANK[slot.status] < SLOT_STATUS_RANK["partial"]:
                slot.status = "partial"

        # If evaluator explicitly confirmed current topic was substantially addressed
        if evaluator.current_topic_addressed and state.current_topic in state.evidence_slots:
            cur_slot = state.evidence_slots[state.current_topic]
            cur_slot.necessity_score = max(0, min(2, int(evaluator.necessity_score)))
            if cur_slot.status == "unknown":
                cur_slot.status = "partial"
            if not cur_slot.missing_aspects or cur_slot.necessity_score == 0:
                cur_slot.status = "sufficient"
                promote_slot_to_ltm(cur_slot)


def advance_topic_state(
    previous_state: ConversationTopicState,
    risk: RiskAssessment,
    user_message: str,
    evaluator: EvaluatorOutput | None = None,
    boundary_pressure: BoundaryPressure = "none",
    stop_decision: DialogueStopDecision | None = None,
) -> tuple[ConversationTopicState, PolicyAction, NextTopicFocus]:
    state = previous_state.model_copy(deep=True)
    prev_slot_sig = _slot_progress_signature(state)
    prev_profile_count = (
        len(state.patient_profile.main_concerns)
        + len(state.patient_profile.functional_impacts)
        + len(state.patient_profile.support_context)
    )

    state.total_user_turns += 1
    state.last_turn_risk = risk.level
    state.peak_risk = max_risk_level(state.peak_risk, risk.level)

    rule_topics = extract_rule_topics(user_message)
    eval_topics = [topic for topic in (evaluator.observed_topics if evaluator else []) if topic in TOPIC_CATALOG]
    state.observed_topics = _merge_unique(state.observed_topics, [*eval_topics, *rule_topics])

    if evaluator is not None:
        state.patient_profile = _merge_profile(state.patient_profile, evaluator)

    update_evidence_slots(state, user_message, evaluator)
    turn_id = max(state.total_user_turns, state.warmup_turns + len(state.covered_topics) + 1)
    record_turn_stm(state, turn_id=turn_id, user_message=user_message, evaluator=evaluator)
    _update_topic_coverage(state, evaluator)
    for covered_name in state.covered_topics:
        covered_slot = state.evidence_slots.get(covered_name)
        if covered_slot and not covered_slot.ltm_summary:
            promote_slot_to_ltm(covered_slot)

    new_slot_sig = _slot_progress_signature(state)
    new_profile_count = (
        len(state.patient_profile.main_concerns)
        + len(state.patient_profile.functional_impacts)
        + len(state.patient_profile.support_context)
    )
    gained_info = (
        new_slot_sig != prev_slot_sig
        or new_profile_count > prev_profile_count
        or bool(evaluator and evaluator.current_topic_addressed)
        or risk.level != "low"
        or boundary_pressure != "none"
        or state.total_user_turns <= 1
    )
    state.stagnant_turns = 0 if gained_info else (state.stagnant_turns + 1)

    if risk.level == "high":
        state.consecutive_crisis_turns += 1
    else:
        state.consecutive_crisis_turns = 0

    # Track warmup turn counter if still in warmup
    if risk.level != "high" and state.stage == "warmup":
        state.warmup_turns = min(state.warmup_turns + 1, WARMUP_MAX_TURNS)
        if state.warmup_turns >= WARMUP_MAX_TURNS:
            state.stage = "planned"
            state.warmup_completed = True
            state.planned_topics = _build_topic_plan(state)

    if state.stage == "planned" and not state.planned_topics:
        state.planned_topics = _build_topic_plan(state)

    action, focus = plan_next_action(
        state=state,
        risk=risk,
        boundary_pressure=boundary_pressure,
        stop_decision=stop_decision,
    )
    if action == "clarify_slot":
        state.consecutive_clarify_turns += 1
    else:
        state.consecutive_clarify_turns = 0
    if action == "boundary_refusal":
        state.boundary_refusal_count += 1
    state.last_policy_action = action
    _set_current_focus(state, focus.topic)
    return state, action, focus


def _pick_partial_slot_to_clarify(state: ConversationTopicState) -> EvidenceSlot | None:
    candidates: list[str] = []
    if state.current_topic and state.current_topic in state.evidence_slots:
        candidates.append(state.current_topic)
    for topic in reversed(state.observed_topics):
        if topic in state.evidence_slots and topic not in candidates:
            candidates.append(topic)

    for name in candidates:
        slot = state.evidence_slots[name]
        if slot.status != "partial":
            continue
        adaptive_need = (
            (slot.necessity_score >= 2 and slot.turns_spent < 2)
            or (slot.necessity_score == 1 and slot.turns_spent < 1)
            or (bool(slot.missing_aspects) and slot.turns_spent < 2)
        )
        if adaptive_need:
            return slot
    return None


def plan_next_action(
    *,
    state: ConversationTopicState,
    risk: RiskAssessment,
    boundary_pressure: BoundaryPressure,
    stop_decision: DialogueStopDecision | None = None,
) -> tuple[PolicyAction, NextTopicFocus]:
    if risk.level == "high":
        return "crisis_intercept", SAFETY_FOCUS

    if stop_decision and stop_decision.should_stop:
        if stop_decision.reason == "already_ended":
            return "already_ended", SUMMARY_FOCUS
        return "closure_report", SUMMARY_FOCUS

    if boundary_pressure != "none" and state.boundary_refusal_count < 1:
        return "boundary_refusal", BOUNDARY_FOCUS

    # Prioritize clarifying any partial clinical slot the user just brought up (capped at 2 consecutive turns)
    if state.consecutive_clarify_turns < 2:
        partial_slot = _pick_partial_slot_to_clarify(state)
        if partial_slot is not None:
            missing_hint = "、".join(partial_slot.missing_aspects[:2])
            base = TOPIC_CATALOG[partial_slot.name]
            return (
                "clarify_slot",
                NextTopicFocus(
                    topic=partial_slot.name,
                    objective=base.objective,
                    prompt_instruction=(
                        f"对方刚提到了“{partial_slot.name}”，目前最值得多了解的细节是：{missing_hint or base.objective}。"
                        f"请先针对对方当前诉求或困扰给出实质且温和的支持/科普回应，再自然附带一个聚焦提问。"
                    ),
                ),
            )

    if risk.level == "medium" and state.last_policy_action != "cbt_grounding":
        return "cbt_grounding", CBT_GROUNDING_FOCUS

    if state.stage == "warmup":
        # Follow user-brought observed topics first before fixed depression slots
        for obs in reversed(state.observed_topics):
            if obs in TOPIC_CATALOG:
                slot = state.evidence_slots.get(obs)
                if slot is None or (slot.status != "sufficient" and slot.turns_spent < 2):
                    return "advance_slot", TOPIC_CATALOG[obs]
        for candidate in WARMUP_SEQUENCE:
            slot = state.evidence_slots.get(candidate.topic)
            if slot is None or (slot.status != "sufficient" and slot.turns_spent == 0):
                return "advance_slot", candidate
        index = min(max(state.warmup_turns - 1, 0), len(WARMUP_SEQUENCE) - 1)
        return "advance_slot", WARMUP_SEQUENCE[index]

    focus = _next_uncovered_topic(state)
    if focus.topic == SUMMARY_FOCUS.topic:
        return "closure_report", focus
    return "advance_slot", focus


def _update_topic_coverage(state: ConversationTopicState, evaluator: EvaluatorOutput | None) -> None:
    topic = state.current_topic
    if not topic or topic in SPECIAL_TOPICS:
        return

    slot = state.evidence_slots.get(topic)
    if evaluator is None:
        state.covered_topics = _merge_unique(state.covered_topics, [topic])
        return

    if (slot and slot.status == "sufficient") or evaluator.current_topic_addressed or state.current_topic_turns >= 2:
        state.covered_topics = _merge_unique(state.covered_topics, [topic])


def _set_current_focus(state: ConversationTopicState, topic: str) -> None:
    if state.current_topic == topic:
        state.current_topic_turns += 1
    else:
        state.current_topic = topic
        state.current_topic_turns = 1
    if topic in state.evidence_slots:
        state.evidence_slots[topic].turns_spent += 1


def _build_topic_plan(state: ConversationTopicState) -> list[str]:
    prioritized = _merge_unique([], state.observed_topics)
    merged = _merge_unique(prioritized, CORE_PLAN_TOPICS)
    covered = set(state.covered_topics)
    eligible = [topic for topic in merged if topic in TOPIC_CATALOG]
    return sorted(eligible, key=lambda topic: topic in covered)[:4]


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


def _slot_progress_signature(state: ConversationTopicState) -> tuple:
    slots = state.evidence_slots or {}
    return (
        tuple(sorted((k, s.status, len(s.evidence)) for k, s in slots.items())),
        len(state.observed_topics),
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
