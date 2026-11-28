from __future__ import annotations

import json

from product_app.schemas import (
    ConversationTopicState,
    EvaluatorOutput,
    EvidenceSlot,
    MemoryStatement,
    SeverityHint,
)

SEVERITY_RANK: dict[SeverityHint, int] = {
    "unknown": 0,
    "none": 1,
    "mild": 2,
    "moderate": 3,
    "severe": 4,
}


def merge_severity(existing: SeverityHint, incoming: SeverityHint) -> SeverityHint:
    if incoming == "unknown":
        return existing
    if SEVERITY_RANK.get(incoming, 0) >= SEVERITY_RANK.get(existing, 0):
        return incoming
    return existing


def promote_slot_to_ltm(slot: EvidenceSlot) -> None:
    """Consolidate STM entries and evidence into a concise LTM summary for a completed slot."""
    parts: list[str] = []
    durations = [entry.duration for entry in slot.stm_entries if entry.duration]
    freqs = [entry.frequency for entry in slot.stm_entries if entry.frequency]
    impacts = [imp for entry in slot.stm_entries for imp in entry.impact if imp]
    summaries = [entry.summary for entry in slot.stm_entries if entry.summary]

    if slot.evidence:
        parts.append("；".join(slot.evidence[-3:]))
    elif summaries:
        parts.append("；".join(summaries[-2:]))

    meta_bits: list[str] = []
    if durations:
        meta_bits.append(f"持续:{durations[-1]}")
    if freqs:
        meta_bits.append(f"频次:{freqs[-1]}")
    if impacts:
        meta_bits.append(f"影响:{'、'.join(dict.fromkeys(impacts))}")
    if slot.severity_hint != "unknown":
        meta_bits.append(f"程度:{slot.severity_hint}")

    if meta_bits:
        parts.append("（" + "，".join(meta_bits) + "）")

    slot.ltm_summary = "".join(parts)[:240]


def record_turn_stm(
    state: ConversationTopicState,
    *,
    turn_id: int,
    user_message: str,
    evaluator: EvaluatorOutput | None,
) -> None:
    """Attach AgentMental-style structured STM statements onto active evidence slots."""
    if evaluator is None:
        target = state.current_topic
        if target and target in state.evidence_slots:
            slot = state.evidence_slots[target]
            snippet = " ".join(user_message.strip().split())[:48]
            if snippet:
                slot.stm_entries.append(MemoryStatement(turn_id=turn_id, summary=snippet))
                slot.stm_entries = slot.stm_entries[-4:]
        return

    if evaluator.detected_conflict:
        state.last_conflict = evaluator.detected_conflict.strip()[:160]
    else:
        state.last_conflict = ""

    touched: set[str] = set()
    for upd in evaluator.slot_updates:
        slot = state.evidence_slots.get(upd.slot)
        if slot is None:
            continue
        touched.add(upd.slot)
        slot.severity_hint = merge_severity(slot.severity_hint, upd.severity_hint)
        stmt = MemoryStatement(
            turn_id=turn_id,
            emotion=[],
            frequency=upd.frequency.strip(),
            symptom=[upd.evidence.strip()] if upd.evidence.strip() else [],
            duration=upd.duration.strip(),
            impact=[upd.impact.strip()] if upd.impact.strip() else list(evaluator.functional_impacts[:2]),
            summary=upd.evidence.strip()[:80],
        )
        if any([stmt.summary, stmt.duration, stmt.frequency, stmt.impact]):
            slot.stm_entries.append(stmt)
            slot.stm_entries = slot.stm_entries[-4:]

    # Fallback attachment to current_topic when evaluator noticed facts without explicit slot_update
    if not touched and state.current_topic and state.current_topic in state.evidence_slots:
        if evaluator.main_concerns or evaluator.functional_impacts:
            slot = state.evidence_slots[state.current_topic]
            stmt = MemoryStatement(
                turn_id=turn_id,
                symptom=list(evaluator.main_concerns[:3]),
                impact=list(evaluator.functional_impacts[:2]),
                summary="；".join(evaluator.main_concerns[:2])[:80],
            )
            slot.stm_entries.append(stmt)
            slot.stm_entries = slot.stm_entries[-4:]


def build_memory_context_json(state: ConversationTopicState, current_topic: str) -> str:
    """Render structured LTM/STM memory JSON mirroring AgentMental's get_context_for_prompt."""
    ltm: list[dict[str, str]] = []
    uncovered: list[str] = []
    stm: list[dict] = []

    for name, slot in (state.evidence_slots or {}).items():
        if name == current_topic:
            for entry in slot.stm_entries[-3:]:
                stm.append(
                    {
                        "turn_id": entry.turn_id,
                        "summary": entry.summary,
                        "duration": entry.duration,
                        "frequency": entry.frequency,
                        "impact": entry.impact,
                    }
                )
        elif slot.status == "sufficient" or name in state.covered_topics or slot.ltm_summary:
            summary = slot.ltm_summary or "；".join(slot.evidence[-2:]) or "已初步了解"
            ltm.append(
                {
                    "topic": name,
                    "status": slot.status,
                    "severity": slot.severity_hint,
                    "summary": summary,
                }
            )
        elif slot.status == "unknown":
            uncovered.append(name)

    payload = {
        "long_term_memory": ltm,
        "short_term_memory": stm,
        "uncovered_slots": uncovered,
        "detected_conflict": state.last_conflict,
    }
    return json.dumps(payload, ensure_ascii=False)
