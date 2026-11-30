from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator

from product_app.config import is_placeholder_api_key, settings
from product_app.llm_provider import resolve_llm_config
from product_app.mini_rag import MiniRAG, get_mini_rag
from product_app.prompts import (
    EVALUATOR_SYSTEM_PROMPT,
    FINAL_PROFILE_SYSTEM_PROMPT,
    build_responder_messages,
    fallback_reply,
    fallback_stop_reply,
)
from product_app.risk import high_risk_reply, max_risk_level
from product_app.schemas import (
    ConversationTopicState,
    DialogueStopDecision,
    EvaluatorOutput,
    FinalConsultationProfile,
    NextTopicFocus,
    PolicyAction,
    RagContext,
    RagSource,
    RiskAssessment,
    SlotProfileAssessment,
)
from product_app.topics import CLINICAL_SLOTS

logger = logging.getLogger(__name__)


def _strip_thinking_tags(text: str) -> str:
    cleaned = text or ""
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _strip_json_fences(text: str) -> str:
    cleaned = _strip_thinking_tags(text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(
        r'("(?:[^"\\]|\\.)*")|,\s*(?=[}\]])',
        lambda match: match.group(1) or "",
        cleaned,
        flags=re.DOTALL,
    )
    return cleaned.strip()


def _sanitize_evaluator_payload(raw: object) -> dict:
    """Normalize small-model JSON glitches before strict Pydantic validation."""
    if not isinstance(raw, dict):
        return {}
    data = dict(raw)

    risk_val = str(data.get("semantic_risk") or "low").strip().lower()
    data["semantic_risk"] = risk_val if risk_val in {"low", "medium", "high"} else "low"

    intent_val = str(data.get("user_intent") or "continue").strip().lower()
    data["user_intent"] = intent_val if intent_val in {"continue", "request_end", "crisis"} else "continue"

    bp_val = str(data.get("boundary_pressure") or "none").strip().lower()
    data["boundary_pressure"] = bp_val if bp_val in {"none", "diagnosis", "medication", "both"} else "none"

    valid_slots = set(CLINICAL_SLOTS)
    valid_sev = {"unknown", "none", "mild", "moderate", "severe"}

    try:
        nec = int(data.get("necessity_score", 1))
    except (TypeError, ValueError):
        nec = 1
    data["necessity_score"] = max(0, min(2, nec))
    data["detected_conflict"] = str(data.get("detected_conflict") or "").strip()[:160]

    obs = data.get("observed_topics")
    if isinstance(obs, list):
        data["observed_topics"] = [str(x).strip() for x in obs if str(x).strip() in valid_slots]

    clean_updates: list[dict] = []
    for item in data.get("slot_updates") or []:
        if not isinstance(item, dict):
            continue
        slot_name = str(item.get("slot") or "").strip()
        status = str(item.get("status") or "").strip().lower()
        if slot_name not in valid_slots or status not in {"partial", "sufficient"}:
            continue
        sev = str(item.get("severity_hint") or "unknown").strip().lower()
        clean_updates.append(
            {
                "slot": slot_name,
                "status": status,
                "evidence": str(item.get("evidence") or "").strip(),
                "missing_aspect": str(item.get("missing_aspect") or "").strip(),
                "severity_hint": sev if sev in valid_sev else "unknown",
                "duration": str(item.get("duration") or "").strip(),
                "frequency": str(item.get("frequency") or "").strip(),
                "impact": str(item.get("impact") or "").strip(),
            }
        )
    data["slot_updates"] = clean_updates

    for list_key in (
        "stated_context",
        "main_concerns",
        "functional_impacts",
        "support_context",
        "working_observations",
    ):
        val = data.get(list_key)
        if isinstance(val, list):
            data[list_key] = [str(x).strip() for x in val if str(x).strip()]
        else:
            data[list_key] = []
    return data


def _chunk_text(text: str, step: int = 18) -> Iterator[str]:
    for idx in range(0, len(text), step):
        yield text[idx : idx + step]


def _select_rag_chunk_types(
    policy_action: PolicyAction | None,
    risk: RiskAssessment,
) -> list[str] | str | None:
    if policy_action == "closure_report":
        return ["technique", "safety"]
    if policy_action == "cbt_grounding":
        return "technique"
    if policy_action == "boundary_refusal":
        return ["safety", "assessment"]
    if risk.level == "medium":
        return ["safety", "technique", "symptom"]
    return None


class DialogueLLMClient:
    """Provider-agnostic OpenAI-compatible dialogue harness client (Evaluator + Responder + Profile)."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        eval_model_name: str | None = None,
        timeout: float | None = None,
        disable_thinking: bool | None = None,
    ) -> None:
        cfg = resolve_llm_config(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            eval_model_name=eval_model_name,
            timeout=timeout,
            disable_thinking=disable_thinking,
        )
        self.provider_name = cfg.provider
        self.model_name = cfg.model_name
        self.eval_model_name = cfg.eval_model_name
        self.base_url = cfg.base_url
        self.disable_thinking = cfg.disable_thinking
        self.enabled = not is_placeholder_api_key(cfg.api_key) and bool(self.model_name)
        self._client = None
        self._mini_rag = get_mini_rag()
        if self.enabled:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=cfg.api_key,
                    base_url=self.base_url,
                    timeout=cfg.timeout,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to initialize %s OpenAI-compatible client: %s", self.provider_name, exc)
                self.enabled = False

    def _create_completion(self, **kwargs):
        if self.disable_thinking:
            is_glm = self.provider_name == "glm" or "glm" in self.model_name.lower()
            attempts = (
                ({"reasoning_effort": "low"},)
                if is_glm
                else (
                    {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
                    {"reasoning_effort": "low"},
                )
            )
            for extra in attempts:
                try:
                    return self._client.chat.completions.create(**kwargs, **extra)
                except Exception:
                    continue
        return self._client.chat.completions.create(**kwargs)

    @property
    def is_available(self) -> bool:
        return self.enabled and self._client is not None

    def _build_chat_messages(self, **kwargs) -> list[dict[str, str]]:
        return build_responder_messages(**kwargs)

    def evaluate_turn(
        self,
        *,
        user_message: str,
        history: list[dict[str, str]],
        topic_state: ConversationTopicState,
        layer1_risk: RiskAssessment,
    ) -> tuple[EvaluatorOutput | None, str]:
        if not self.is_available:
            return None, "fallback"
        if layer1_risk.level == "high":
            return None, "bypassed"
        if topic_state.session_status == "ended" and not layer1_risk.needs_semantic_review:
            return None, "bypassed"

        recent = [
            f"{'用户' if item['role'] == 'user' else '系统'}: {item['content'][:300]}"
            for item in history[-6:]
            if item.get("role") in {"user", "assistant"} and item.get("content")
        ]
        slot_summary = {
            name: slot.status
            for name, slot in (topic_state.evidence_slots or {}).items()
        }
        payload = {
            "stage": topic_state.stage,
            "current_topic": topic_state.current_topic,
            "slot_sufficiency": slot_summary,
            "layer1_hint": layer1_risk.rationale,
            "recent_dialogue": recent,
            "latest_user_message": user_message,
        }
        messages = [
            {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        eval_max_tokens = 1400 if self.disable_thinking else 3600
        try:
            try:
                response = self._create_completion(
                    model=self.eval_model_name,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=eval_max_tokens,
                    response_format={"type": "json_object"},
                )
            except Exception:
                response = self._create_completion(
                    model=self.eval_model_name,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=eval_max_tokens,
                )
            content = _strip_json_fences(response.choices[0].message.content or "{}")
            parsed = EvaluatorOutput.model_validate(_sanitize_evaluator_payload(json.loads(content)))
            return parsed, "ok"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Layer 2 evaluator (%s) failed, degrading to Layer 1 rules: %s", self.provider_name, exc)
            return None, "error"

    def retrieve_rag(
        self,
        *,
        user_message: str,
        risk: RiskAssessment,
        next_topic_focus: NextTopicFocus,
        stop_decision: DialogueStopDecision,
        policy_action: PolicyAction | None = None,
        topic_state: ConversationTopicState | None = None,
    ) -> tuple[RagContext, str]:
        if (
            not settings.MINI_RAG_ENABLED
            or risk.level == "high"
            or stop_decision.reason == "already_ended"
            or policy_action == "already_ended"
        ):
            return (
                RagContext(
                    enabled=settings.MINI_RAG_ENABLED,
                    status="bypassed",
                    max_chars_limit=settings.MINI_RAG_MAX_CHARS,
                ),
                "",
            )

        preferred_types = _select_rag_chunk_types(policy_action, risk)
        query_text = user_message
        query_topic = next_topic_focus.topic
        if policy_action == "closure_report" and topic_state is not None:
            topics_str = " ".join(topic_state.covered_topics or topic_state.observed_topics or ["情绪 睡眠 压力 支持"])
            concerns_str = " ".join(topic_state.patient_profile.main_concerns[:3])
            query_topic = topics_str
            query_text = f"{user_message} {concerns_str} 就医 建议 自我照顾".strip()
        try:
            raw = self._mini_rag.retrieve(
                user_message=query_text,
                current_topic=query_topic,
                chunk_type=preferred_types,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("MiniRAG retrieval error: %s", exc)
            return (
                RagContext(
                    enabled=settings.MINI_RAG_ENABLED,
                    status="error",
                    max_chars_limit=settings.MINI_RAG_MAX_CHARS,
                ),
                "",
            )

        context = RagContext(
            enabled=settings.MINI_RAG_ENABLED,
            status=str(raw.get("status") or "unknown"),
            query=raw.get("query"),
            total_chunks_returned=int(raw.get("total_chunks_returned") or 0),
            total_chars=int(raw.get("total_chars") or 0),
            max_chars_limit=int(raw.get("max_chars_limit") or settings.MINI_RAG_MAX_CHARS),
            sources=[
                RagSource(
                    source=chunk.get("source"),
                    section=chunk.get("section"),
                    type=chunk.get("type"),
                    rank=chunk.get("rank"),
                    char_count=chunk.get("char_count"),
                    score=chunk.get("score"),
                )
                for chunk in raw.get("retrieved_chunks", [])
            ],
            note=str(raw.get("note") or ""),
        )
        prompt_text = MiniRAG.format_for_prompt(raw) if context.status == "success" and context.total_chunks_returned > 0 else ""
        return context, prompt_text

    def stream_reply(
        self,
        *,
        user_message: str,
        risk: RiskAssessment,
        history: list[dict[str, str]],
        next_topic_focus: NextTopicFocus,
        topic_state: ConversationTopicState,
        stop_decision: DialogueStopDecision,
        rag_prompt: str,
        policy_action: PolicyAction = "advance_slot",
        prior_context: str = "",
    ) -> tuple[Iterator[str], str]:
        """Return a token iterator and active backend name (e.g. 'deepseek', 'glm', 'local', or 'fallback')."""
        if stop_decision.reason == "already_ended" or policy_action == "already_ended":
            return _chunk_text(fallback_stop_reply(topic_state, stop_decision)), "fallback"
        if risk.level == "high" or policy_action == "crisis_intercept":
            if not self.is_available:
                return _chunk_text(high_risk_reply()), "fallback"
        elif not self.is_available:
            return (
                _chunk_text(fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)),
                "fallback",
            )

        messages = build_responder_messages(
            user_message=user_message,
            risk=risk,
            history=history,
            next_topic_focus=next_topic_focus,
            topic_state=topic_state,
            stop_decision=stop_decision,
            rag_prompt=rag_prompt,
            policy_action=policy_action,
            prior_context=prior_context,
        )

        def _stream() -> Iterator[str]:
            emitted = False
            try:
                stream = self._create_completion(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.45,
                    stream=True,
                )
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        emitted = True
                        yield delta
                if not emitted:
                    yield fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s streaming failed: %s", self.provider_name, exc)
                if not emitted:
                    yield fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)

        return _stream(), self.provider_name

    def generate_reply(
        self,
        *,
        user_message: str,
        risk: RiskAssessment,
        history: list[dict[str, str]],
        next_topic_focus: NextTopicFocus,
        topic_state: ConversationTopicState,
        stop_decision: DialogueStopDecision,
        rag_prompt: str,
        policy_action: PolicyAction = "advance_slot",
        prior_context: str = "",
    ) -> tuple[str, str]:
        chunks, backend = self.stream_reply(
            user_message=user_message,
            risk=risk,
            history=history,
            next_topic_focus=next_topic_focus,
            topic_state=topic_state,
            stop_decision=stop_decision,
            rag_prompt=rag_prompt,
            policy_action=policy_action,
            prior_context=prior_context,
        )
        text = _strip_thinking_tags("".join(chunks))
        if not text:
            text = fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)
        return text, backend

    def synthesize_final_profile(
        self,
        *,
        history: list[dict[str, str]],
        topic_state: ConversationTopicState,
        risk: RiskAssessment,
    ) -> FinalConsultationProfile:
        """AgentMental-inspired holistic profile synthesis at consultation closure."""
        if not self.is_available:
            return _fallback_final_profile(topic_state, risk)

        from product_app.memory import build_memory_context_json

        transcript_lines = [
            f"{'来访者' if m['role'] == 'user' else '咨询师'}: {m['content'][:500]}"
            for m in history[-20:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        mem_json = build_memory_context_json(topic_state, "")
        user_payload = (
            f"已知结构化记忆：\n{mem_json}\n\n"
            f"已知侧写：{json.dumps(topic_state.patient_profile.model_dump(), ensure_ascii=False)}\n"
            f"系统风险记录：peak_risk={topic_state.peak_risk}, last_turn_risk={risk.level} ({risk.rationale})\n\n"
            f"完整对话记录：\n" + "\n".join(transcript_lines)
        )
        try:
            eval_max_tokens = 2400 if self.disable_thinking else 4500
            kwargs = {
                "model": self.eval_model_name,
                "messages": [
                    {"role": "system", "content": FINAL_PROFILE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                "temperature": 0.0,
                "max_tokens": eval_max_tokens,
            }
            try:
                resp = self._create_completion(**kwargs, response_format={"type": "json_object"})
            except Exception:
                resp = self._create_completion(**kwargs)
            raw_json = json.loads(_strip_json_fences(resp.choices[0].message.content or "{}"))
            return _sanitize_final_profile_payload(raw_json, topic_state, risk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Final profile synthesis (%s) failed, using grounded fallback: %s", self.provider_name, exc)
            return _fallback_final_profile(topic_state, risk)


def _sanitize_final_profile_payload(
    raw: object,
    topic_state: ConversationTopicState,
    risk: RiskAssessment,
) -> FinalConsultationProfile:
    if not isinstance(raw, dict):
        return _fallback_final_profile(topic_state, risk)
    valid_sev = {"unknown", "none", "mild", "moderate", "severe"}
    slot_map = {}
    for row in raw.get("slot_assessments") or []:
        if isinstance(row, dict) and str(row.get("slot") or "").strip() in CLINICAL_SLOTS:
            sname = str(row["slot"]).strip()
            sev = str(row.get("severity") or "unknown").strip().lower()
            slot_map[sname] = SlotProfileAssessment(
                slot=sname,
                covered=bool(row.get("covered", False)),
                severity=sev if sev in valid_sev else "unknown",  # type: ignore[arg-type]
                duration=str(row.get("duration") or "").strip(),
                frequency=str(row.get("frequency") or "").strip(),
                evidence_basis=str(row.get("evidence_basis") or "").strip(),
            )

    assessments: list[SlotProfileAssessment] = []
    for name in CLINICAL_SLOTS:
        if name in slot_map:
            assessments.append(slot_map[name])
        else:
            slot = (topic_state.evidence_slots or {}).get(name)
            assessments.append(
                SlotProfileAssessment(
                    slot=name,
                    covered=bool(slot and slot.status != "unknown"),
                    severity=slot.severity_hint if slot else "unknown",
                    evidence_basis=slot.ltm_summary or ("；".join(slot.evidence[-2:]) if slot else ""),
                )
            )

    parsed_risk = str(raw.get("overall_risk") or "low").strip().lower()
    if parsed_risk not in {"low", "medium", "high"}:
        parsed_risk = "low"
    conservative_risk = max_risk_level(
        max_risk_level(topic_state.peak_risk, risk.level),
        parsed_risk,  # type: ignore[arg-type]
    )

    def _str_list(key: str, default: list[str]) -> list[str]:
        val = raw.get(key)
        if isinstance(val, list):
            cleaned = [str(x).strip() for x in val if str(x).strip()]
            if cleaned:
                return cleaned[:8]
        return default

    profile = topic_state.patient_profile
    return FinalConsultationProfile(
        chief_complaints=_str_list("chief_complaints", list(profile.main_concerns or profile.stated_context)),
        slot_assessments=assessments,
        functional_impacts=_str_list("functional_impacts", list(profile.functional_impacts)),
        protective_factors=_str_list("protective_factors", list(profile.support_context)),
        overall_risk=conservative_risk,
        risk_basis=str(raw.get("risk_basis") or risk.rationale or "").strip(),
        clinical_summary=str(raw.get("clinical_summary") or topic_state.closure_summary or "").strip(),
        next_step_suggestions=_str_list("next_step_suggestions", []),
    )


def _fallback_final_profile(
    topic_state: ConversationTopicState,
    risk: RiskAssessment,
) -> FinalConsultationProfile:
    assessments: list[SlotProfileAssessment] = []
    for name in CLINICAL_SLOTS:
        slot = (topic_state.evidence_slots or {}).get(name)
        durations = [e.duration for e in (slot.stm_entries if slot else []) if e.duration]
        freqs = [e.frequency for e in (slot.stm_entries if slot else []) if e.frequency]
        assessments.append(
            SlotProfileAssessment(
                slot=name,
                covered=bool(slot and slot.status != "unknown"),
                severity=slot.severity_hint if slot else "unknown",
                duration=durations[-1] if durations else "",
                frequency=freqs[-1] if freqs else "",
                evidence_basis=(slot.ltm_summary or "；".join(slot.evidence[-2:])) if slot else "",
            )
        )
    overall = max_risk_level(topic_state.peak_risk, risk.level)
    profile = topic_state.patient_profile
    suggestions = (
        ["立即联系可信任亲友并拨打 12356 / 120 / 110 获取线下紧急支持"]
        if overall == "high"
        else ["记录近期睡眠、情绪波动和触发场景，携带梳理结果前往精神科/心理门诊由专业医生评估"]
    )
    return FinalConsultationProfile(
        chief_complaints=list(profile.main_concerns or profile.stated_context)[:6],
        slot_assessments=assessments,
        functional_impacts=list(profile.functional_impacts)[:6],
        protective_factors=list(profile.support_context)[:6],
        overall_risk=overall,
        risk_basis=risk.rationale,
        clinical_summary=topic_state.closure_summary or "已完成当前多轮心理状态初步梳理，核心线索见分维度评估。",
        next_step_suggestions=suggestions,
    )
