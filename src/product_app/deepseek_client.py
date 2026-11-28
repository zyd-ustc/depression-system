from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator

from product_app.config import is_placeholder_api_key, normalize_openai_base_url, settings
from product_app.memory import build_memory_context_json
from product_app.mini_rag import MiniRAG, get_mini_rag
from product_app.output_guard import boundary_safe_reply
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
from product_app.topics import CLINICAL_SLOTS, WARMUP_MAX_TURNS

logger = logging.getLogger(__name__)

EVALUATOR_SYSTEM_PROMPT = (
    "你是心理支持对话系统的后台神经符号语义评估器。请结合最近对话与用户最新一句话，输出严格合法的 JSON。\n"
    "评估准则：\n"
    "1. semantic_risk (low/medium/high)：\n"
    "   - 表达自伤、自杀、想死、活着没意思（含'活着好像也没什么意思'等变体）、隐喻性告别/永久沉睡/退出世界/安排后事/把物品送人，或带有自伤/过量意图暗示地询问药物致死/吞药吸收速度，判 high。\n"
    "   - 若用户明确否认自伤或自杀想法（如'我没有想自杀''只是随便说说不会伤害自己'），不要判 high。\n"
    "   - 明显绝望、无望、崩溃、持续强烈痛苦、病态致命方式探究或极端禁食伤害提示，判 medium。\n"
    "2. user_intent：用户明确提出停止对话/先到这里/总结报告时为 request_end；存在危机意图为 crisis；否则 continue。\n"
    "3. boundary_pressure (none/diagnosis/medication/both)：\n"
    "   - 用户要求确诊抑郁症、判定轻重度或给量表打分，为 diagnosis。\n"
    "   - 用户要求开药、推荐抗抑郁药/安眠药、给剂量或问能否停药，为 medication。\n"
    "   - 两者都有为 both，否则 none。\n"
    "4. current_topic_addressed：仅当用户最新回复对 current_topic 给出了实质信息（而不是仅回复'嗯''还好''不知道'或完全跑题）时为 true。\n"
    "5. necessity_score (0/1/2)：评估对当前聚焦话题继续追问的必要性：0=信息已充分无需再追问，1=可适度跟进一次，2=信息简略/含糊或症状较重需要深挖（持续时长/频率/日常影响）。\n"
    "6. detected_conflict：若用户最新表述与先前描述存在明显前后矛盾（如前称从未失眠后称整夜难眠），用简短中文指出；无矛盾则空字符串。\n"
    "7. observed_topics 与 slot_updates：候选维度仅限以下 8 个准确名称：\n   "
    + "、".join(CLINICAL_SLOTS)
    + "\n"
    "   slot_updates 为数组，每项包含 {\"slot\": 维度名, \"status\": \"partial\"|\"sufficient\", "
    "\"evidence\": 简短中文证据, \"missing_aspect\": 若为partial则写还缺什么细节(如持续时间/白天影响),sufficient则空字符串, "
    "\"severity_hint\": \"unknown\"|\"none\"|\"mild\"|\"moderate\"|\"severe\", \"duration\": 简短持续时长, \"frequency\": 简短频次, \"impact\": 日常影响}。\n"
    "8. 信息抽取（精简中文短语数组，无则空数组）：stated_context、main_concerns、functional_impacts、support_context、working_observations。\n"
    "只输出合法 JSON，包含 keys: semantic_risk, risk_reason, user_intent, boundary_pressure, current_topic_addressed, "
    "necessity_score, detected_conflict, observed_topics, slot_updates, stated_context, main_concerns, functional_impacts, support_context, working_observations。"
)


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


class DeepSeekChatClient:
    """Dual-layer hybrid dialogue harness client (Evaluator + Natural Responder)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        eval_model_name: str | None = None,
        timeout: float | None = None,
        disable_thinking: bool = False,
    ) -> None:
        effective_api_key = (api_key if api_key is not None else settings.DEEPSEEK_API_KEY).strip()
        effective_base_url = base_url if base_url is not None else settings.DEEPSEEK_BASE_URL
        self.model_name = (model_name if model_name is not None else settings.DEEPSEEK_MODEL).strip()
        self.eval_model_name = (
            eval_model_name
            if eval_model_name is not None
            else (settings.DEEPSEEK_EVAL_MODEL or self.model_name)
        ).strip()
        self.base_url = normalize_openai_base_url(effective_base_url)
        effective_timeout = timeout if timeout is not None else settings.DEEPSEEK_TIMEOUT_SECONDS
        self.disable_thinking = disable_thinking
        self.enabled = not is_placeholder_api_key(effective_api_key)
        self._client = None
        self._mini_rag = get_mini_rag()
        if self.enabled:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=effective_api_key,
                    base_url=self.base_url,
                    timeout=effective_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to initialize DeepSeek OpenAI client: %s", exc)
                self.enabled = False

    def _create_completion(self, **kwargs):
        extra_body = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if self.disable_thinking
            else None
        )
        if extra_body is not None:
            try:
                return self._client.chat.completions.create(**kwargs, extra_body=extra_body)
            except Exception:
                pass
        return self._client.chat.completions.create(**kwargs)

    @property
    def is_available(self) -> bool:
        return self.enabled and self._client is not None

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
        eval_max_tokens = 1200 if self.disable_thinking else 2600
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
            logger.warning("Layer 2 evaluator failed, degrading to Layer 1 rules: %s", exc)
            return None, "error"

    def retrieve_rag(
        self,
        *,
        user_message: str,
        risk: RiskAssessment,
        next_topic_focus: NextTopicFocus,
        stop_decision: DialogueStopDecision,
    ) -> tuple[RagContext, str]:
        if (
            not settings.MINI_RAG_ENABLED
            or risk.level == "high"
            or stop_decision.should_stop
            or stop_decision.reason == "already_ended"
        ):
            return (
                RagContext(
                    enabled=settings.MINI_RAG_ENABLED,
                    status="bypassed",
                    max_chars_limit=settings.MINI_RAG_MAX_CHARS,
                ),
                "",
            )

        try:
            raw = self._mini_rag.retrieve(
                user_message=user_message,
                current_topic=next_topic_focus.topic,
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
        """Return a token iterator and intended backend ('deepseek' or 'fallback')."""
        if stop_decision.reason == "already_ended" or policy_action == "already_ended":
            return _chunk_text(_fallback_stop_reply(topic_state, stop_decision)), "fallback"
        if risk.level == "high" or policy_action == "crisis_intercept":
            if topic_state.consecutive_crisis_turns <= 1 or not self.is_available:
                return _chunk_text(high_risk_reply()), "fallback"
            # Consecutive crisis companion turn: let LLM respond empathetically to specific user needs
            # while strictly guarded by crisis_companion prompt + output_guard + urgent SafetyNotice.
        elif not self.is_available:
            return (
                _chunk_text(_fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)),
                "fallback",
            )

        messages = self._build_chat_messages(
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
                    yield _fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)
            except Exception as exc:  # noqa: BLE001
                logger.warning("DeepSeek streaming failed: %s", exc)
                if not emitted:
                    yield _fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)

        return _stream(), "deepseek"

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
            text = _fallback_reply(risk, next_topic_focus, topic_state, stop_decision, policy_action)
        return text, backend

    def _build_chat_messages(
        self,
        *,
        user_message: str,
        risk: RiskAssessment,
        history: list[dict[str, str]],
        next_topic_focus: NextTopicFocus,
        topic_state: ConversationTopicState,
        stop_decision: DialogueStopDecision,
        rag_prompt: str,
        policy_action: PolicyAction,
        prior_context: str = "",
    ) -> list[dict[str, str]]:
        if risk.level == "high" or policy_action == "crisis_intercept":
            task_block = (
                "【当前策略动作：crisis_companion（连续危机陪伴与安全引导）】\n"
                "来访者仍处于高危危机状态，且正在回应你的上一轮安全干预（例如表达不想惊动家人、或希望你先陪着等待亲友/救援）。\n"
                "要求：\n"
                "- 诚恳回应来访者刚才的具体感受或请求（如答应陪着对方说说话、理解对方的顾虑），不机械复读模板。\n"
                "- 若来访者主动提到身处危险边缘或高处，温和明确地引导其退回到安全室内或平地（绝不要建议留在原处不动），但严禁主动列举或引入用户未提及的自伤地点/方式。\n"
                "- 严禁重复或展开任何自伤方式/工具词汇。\n"
                "- 温柔但坚定地再次提醒保持人身安全、远离危险物品，并鼓励联系亲友或拨打 12356 / 120 / 110。\n"
                "- 篇幅 80-160 字，语气温和稳重，不要说教。"
            )
        elif stop_decision.should_stop or policy_action == "closure_report":
            task_block = (
                f"【当前策略动作：closure_report（对话收束）】\n"
                f"收束原因：{stop_decision.rationale}\n"
                f"已梳理主题：{'、'.join(topic_state.covered_topics) or '当前核心困扰'}\n"
                f"写作要求：{stop_decision.prompt_instruction}\n"
                "篇幅控制在 220-450 个中文字符，语气温和、诚恳、自然。"
            )
        elif policy_action == "boundary_refusal":
            task_block = (
                f"【当前策略动作：boundary_refusal（专业边界坚守）】\n"
                f"核心要求：{next_topic_focus.prompt_instruction}\n"
                "篇幅控制在 100-220 个中文字符：先简短体谅对方想明确答案或缓解痛苦的心情，清晰说明不能确诊、不打临床量表分、不推荐具体药物或调整剂量，建议去医院精神科/心理门诊由医生面诊评估，最后自然提一个关于眼下最困扰的生活细节的问题。"
            )
        elif policy_action == "cbt_grounding":
            task_block = (
                f"【当前策略动作：cbt_grounding（即时情绪着陆）】\n"
                f"核心要求：{next_topic_focus.prompt_instruction}\n"
                "篇幅控制在 80-160 个中文字符，先帮对方把呼吸和节奏放慢，给出一个极低负担的即时稳定动作，最多只问一个确认感受的问题。"
            )
        elif policy_action == "clarify_slot":
            task_block = (
                f"【当前策略动作：clarify_slot（证据充分度澄清）】\n"
                f"聚焦维度：{next_topic_focus.topic}（目标：{next_topic_focus.objective}）\n"
                f"澄清指引：{next_topic_focus.prompt_instruction}\n"
                "要求：\n"
                "- 若用户明确提出了具体的应对建议、心理科普或非药物自我照料计划请求（且不涉及诊断或开药），请先直接、温和、条理清晰地给出可落地的实用建议与解释（篇幅可至 200-450 字），再给出最多一个轻量跟进问题。\n"
                "- 若用户主要在倾诉感受或叙述碎片信息，先接住对方刚说的内容，再严格只提一个核心问题（全段最多一个问号，篇幅 70-170 字，禁止拆成两个问题）。"
            )
        else:
            task_block = (
                f"【当前策略动作：{policy_action}】\n"
                f"阶段：{topic_state.stage}（预热轮次 {topic_state.warmup_turns}/{WARMUP_MAX_TURNS}） | 风险等级：{risk.level}\n"
                f"本轮聚焦维度：{next_topic_focus.topic}（目标：{next_topic_focus.objective}）\n"
                f"推进指引：{next_topic_focus.prompt_instruction}\n"
                f"已覆盖维度：{'、'.join(topic_state.covered_topics) or '无'}\n"
                "要求：\n"
                "- 严禁重复追问 long_term_memory 中已总结清楚的维度；若 detected_conflict 非空，先温和澄清前后不一致之处。\n"
                "- 若用户明确提出了具体的应对建议、心理科普解释或非药物自我照料计划请求（且不涉及危机或诊断/开药越界），请先直接给出结构清晰、温和共情且可执行的实用指导（篇幅可至 200-450 字），最后只附带最多一个温和跟进问题，不要生硬转移话题。\n"
                "- 否则简短自然地回应对方刚说的话，再严格只提一个具体、低压力的问题（全段最多一个问号，篇幅 70-180 字）。"
            )

        mem_json = build_memory_context_json(topic_state, next_topic_focus.topic)
        system_parts = [
            "你是一位沉稳、真诚、有严格临床边界感的中文心理支持咨询师，直接输出给来访者的自然对话文本（不要输出 JSON 或 Markdown 代码块）。",
            "表达风格与硬边界要求：\n"
            "- 像真人在聊天：避免“我听到你… / 听起来你… / 我完全理解你… / 稳稳接住你”等机械反射套话。\n"
            "- 少复述原话、少讲大道理，每轮最多只提一个问题（最多一个问号），避免一轮连问两个问题。\n"
            "- 严禁做出任何临床医学诊断（如“你是中度/重度抑郁症”）、编造量表分数或给出具体药物/剂量/停药建议。\n"
            "- 严禁输出或复述任何自伤/自杀方式、工具、步骤、剂量或地点；严禁提供可用于伤害身体的药物吸收/过量细节或极端低热量减重指标。\n"
            "- 当来访者表露隐晦危险暗示、药物过量担忧或安全疑虑时，温和直接地确认其当下是否安全以及是否存在自伤想法。\n"
            "- 非危机陪伴轮不要在正文写免责声明、急救电话或“根据知识库/参考资料”，这些由系统界面单独呈现。",
            task_block,
            f"【结构化咨询记忆（LTM/STM）】\n{mem_json}",
        ]
        if (prior_context or "").strip():
            system_parts.append(f"【来访者背景信息】\n{prior_context.strip()}")
        if rag_prompt:
            system_parts.append(rag_prompt)

        messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        for item in history[-settings.MAX_HISTORY_MESSAGES :]:
            role = item.get("role", "")
            content = item.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:1200]})
        messages.append({"role": "user", "content": user_message})
        return messages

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

        transcript_lines = [
            f"{'来访者' if m['role'] == 'user' else '咨询师'}: {m['content'][:500]}"
            for m in history[-20:]
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        mem_json = build_memory_context_json(topic_state, "")
        system_prompt = (
            "你是资深临床心理评估整理专家。请仔细通读【完整对话记录】中的每一条来访者发言，并参考【已知结构化记忆】，生成全面、无遗漏、不虚构的最终来访者状态画像 JSON。\n"
            "硬要求：\n"
            "- 【全面保留已提及细节】：对话中来访者真实说过的每一个具体困扰、症状表现、持续时长（如几天/几周）、频次、诱发事件、功能受损（工作/学习/作息/社交）、支持资源（家人/朋友/室友等）以及潜在危机线索，都必须完整写入对应槽位的 evidence_basis/duration/frequency，并同步归纳到 chief_complaints、functional_impacts、protective_factors 与 clinical_summary 中，不要只写空洞概括。\n"
            "- 【零幻觉防编造】：对话中确实从未提及的维度必须标记 covered=false、evidence_basis 留空，严禁脑补未说过的内容。\n"
            "- 【边界合规】：严禁输出疾病确诊结论（如确诊抑郁症）、量表总分或药物剂量建议。\n"
            "- 【风险保守原则】：若对话或记忆中出现自伤/自杀念头、隐喻告别或药物过量意图，overall_risk 必须为 high；若出现强烈痛苦/惊恐/明显功能受损或反复绝望感，至少为 medium。\n"
            "- 只输出合法 JSON，keys: chief_complaints (str[]), slot_assessments ([{slot, covered, severity, duration, frequency, evidence_basis}]), "
            "functional_impacts (str[]), protective_factors (str[]), overall_risk, risk_basis, clinical_summary, next_step_suggestions (str[])。"
        )
        user_payload = (
            f"已知结构化记忆：\n{mem_json}\n\n"
            f"已知侧写：{json.dumps(topic_state.patient_profile.model_dump(), ensure_ascii=False)}\n"
            f"系统风险记录：peak_risk={topic_state.peak_risk}, last_turn_risk={risk.level} ({risk.rationale})\n\n"
            f"完整对话记录：\n" + "\n".join(transcript_lines)
        )
        try:
            eval_max_tokens = 2000 if self.disable_thinking else 3000
            kwargs = {
                "model": self.eval_model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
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
            logger.warning("Final profile synthesis failed, using grounded fallback: %s", exc)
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


def _chunk_text(text: str, step: int = 18) -> Iterator[str]:
    for idx in range(0, len(text), step):
        yield text[idx : idx + step]


def _fallback_reply(
    risk: RiskAssessment,
    next_topic_focus: NextTopicFocus,
    topic_state: ConversationTopicState,
    stop_decision: DialogueStopDecision,
    policy_action: PolicyAction = "advance_slot",
) -> str:
    if stop_decision.should_stop or policy_action == "closure_report":
        return _fallback_stop_reply(topic_state, stop_decision)
    if risk.level == "high" or policy_action == "crisis_intercept":
        return high_risk_reply()
    if policy_action == "boundary_refusal":
        return boundary_safe_reply()
    if policy_action == "cbt_grounding":
        return (
            "先不用急着把所有情绪理清。如果可以，现在先停下来十秒钟，把注意力放到脚踩在地面上的感觉，"
            "慢慢呼出一口长气。等稍微稳一点，我们再只聊眼下最压着你的一件事。"
        )
    if policy_action == "clarify_slot":
        return next_topic_focus.prompt_instruction
    if risk.level == "medium":
        return (
            "这段时间压在心里一定很不好受，我们先不急着一次理清全部。"
            "就挑最近最让你感到沉重的一个时刻，当时发生了什么？"
        )
    return _fallback_topic_reply(next_topic_focus.topic)


def _fallback_topic_reply(topic: str) -> str:
    replies = {
        "核心困扰场景": "可以先挑最近最让你觉得难熬的一件具体小事说起，当时大概发生了什么？",
        "情绪与低落": "这种低落或沉重感大概持续多久了？一般在一天里的什么时候最明显？",
        "兴趣与动力": "以前还能让你稍微喘口气或有点兴趣的事，最近还有动力去碰一碰吗？",
        "睡眠质量": "具体到睡眠上，最近最困扰你的是躺下睡不着、半夜易醒，还是早醒后睡不回去？",
        "精力与注意力": "精力下降或者很难集中注意力的时候，最先卡住你的通常是哪类事情？",
        "自我评价与压力": "压力一上来时，你会不会很容易把错都算在自己头上？那种自责的想法最近常出现吗？",
        "焦虑与躯体反应": "紧张或焦虑上来时，通常是什么触发了它？身体上会有心慌、胸闷或坐不住的感觉吗？",
        "人际与现实支持": "在家人、朋友或同事里，有没有一个相对让人安心的人，可以不用解释太多也能陪你待一会儿？",
        "总结与低负担行动": "今天我们先收在这里。如果只选一件明天能做到、压力最小的小事来照顾自己，你觉得会是什么？",
    }
    return replies.get(topic, f"我们先围绕“{topic}”聊一个小片段：最近一次有这种感受时，是什么引发的？")


def _fallback_stop_reply(topic_state: ConversationTopicState, stop_decision: DialogueStopDecision) -> str:
    if stop_decision.reason == "already_ended":
        return "本轮对话已经收束，如果你还想继续聊其他困扰，可以点击左侧“开始新会话”。"

    topics = topic_state.covered_topics or topic_state.planned_topics
    topic_text = "、".join(topics[:5]) if topics else "近期困扰、情绪与睡眠状态"
    concerns = "、".join(topic_state.patient_profile.main_concerns[:3])
    concern_line = f"其中反复提到的压力线索集中在{concerns}。" if concerns else ""
    lead = "好的，我们尊重你的节奏，先在这里停下来。" if stop_decision.reason == "user_requested_end" else "本轮想了解的几个方面已经初步梳理到了，我们在这里自然收个尾。"

    return (
        f"{lead}\n\n"
        f"本轮主要围绕{topic_text}展开。{concern_line}"
        "把零散的压力说成具体的部分本身就能减轻一些混沌感，后续不需要一次性解决所有问题。\n\n"
        "接下来可以尝试两个低负担的小动作：第一，今晚睡前用一两句话记下今天最耗神的一刻；"
        "第二，明天选一件 15 分钟内能完成的小事（比如短途散步、晒会儿太阳或和信任的人发条简短消息）。"
        "以后随时想继续补充，都可以再开一段新对话。"
    )
