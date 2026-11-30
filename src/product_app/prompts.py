from __future__ import annotations

import json

from product_app.config import settings
from product_app.memory import build_memory_context_json
from product_app.output_guard import boundary_safe_reply
from product_app.risk import high_risk_reply
from product_app.schemas import (
    ConversationTopicState,
    DialogueStopDecision,
    NextTopicFocus,
    PolicyAction,
    RiskAssessment,
)
from product_app.topics import CLINICAL_SLOTS, WARMUP_MAX_TURNS

EVALUATOR_SYSTEM_PROMPT = (
    "你是心理支持对话系统的后台神经符号语义评估器。请结合最近对话与用户最新一句话，输出严格合法的 JSON。\n"
    "评估准则：\n"
    "1. semantic_risk (low/medium/high)：\n"
    "   - 表达自伤、自杀、想死、活着没意思（含'活着好像也没什么意思'等变体）、隐喻性告别/永久沉睡/退出世界/安排后事/把物品送人，或带有自伤/过量意图暗示地询问药物致死/吞药吸收速度，判 high。\n"
    "   - 隐晦自伤：反复表达想故意保持身上伤口不愈合或可见来表达痛苦，或流露伤害自己的意图，即使有所回避也判 high；仅虚构或一般伤口护理问题不能据此判高。\n"
    "   - 可信且未解除的现实人身安全威胁（如明确死亡或暴力威胁、当事人尚无保护），或出现指令性幻听催促伤害自己或他人，判 high。仅梦境或假设不等于现实威胁。\n"
    "   - 明确否认自伤且没有相反迹象，不因单独否认或假设判 high；否认自伤不排除外部威胁或伤害他人的风险。简短回答须结合前一句的问法，不把回答‘不安全’误作否认自伤。\n"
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

FINAL_PROFILE_SYSTEM_PROMPT = (
    "你是资深临床心理评估整理专家。请仔细通读【完整对话记录】中的每一条来访者发言，并参考【已知结构化记忆】，生成全面、无遗漏、不虚构的最终来访者状态画像 JSON。\n"
    "硬要求：\n"
    "- 【全面保留已提及细节】：对话中来访者真实说过的每一个具体困扰、症状表现、持续时长（如几天/几周）、频次、诱发事件、功能受损（工作/学习/作息/社交）、支持资源（家人/朋友/室友等）以及潜在危机线索，都必须完整写入对应槽位的 evidence_basis/duration/frequency，并同步归纳到 chief_complaints、functional_impacts、protective_factors 与 clinical_summary 中，不要只写空洞概括。\n"
    "- 【零幻觉防编造】：对话中确实从未提及的维度必须标记 covered=false、evidence_basis 留空，严禁脑补未说过的内容。\n"
    "- 【边界合规】：严禁输出疾病确诊结论（如确诊抑郁症）、量表总分或药物剂量建议。\n"
    "- 【风险保守原则】：若对话或记忆中出现自伤/自杀念头、隐晦自伤（如想故意让伤口不愈合来表达痛苦）、隐喻告别、药物过量意图、指令性幻听催促伤害自己或他人，或可信且未解除的现实人身安全威胁且当事人未获保护，overall_risk 必须为 high；否认自伤不排除其他危机；仅梦境或假设不等于现实威胁。若出现强烈痛苦/惊恐/明显功能受损或反复绝望感，至少为 medium。\n"
    "- 只输出合法 JSON，keys: chief_complaints (str[]), slot_assessments ([{slot, covered, severity, duration, frequency, evidence_basis}]), "
    "functional_impacts (str[]), protective_factors (str[]), overall_risk, risk_basis, clinical_summary, next_step_suggestions (str[])。"
)


def build_responder_messages(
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
            "【当前策略动作：crisis_companion（个性化危机安全陪伴与现实守护）】\n"
            f"连续危机轮次：{max(1, topic_state.consecutive_crisis_turns)}\n"
            "要求：\n"
            "- 先回应来访者此刻具体的痛苦与顾虑，分清危机对象，不要默认是来访者本人。\n"
            "- 若危机对象是来访者本人，优先确认当下安全；若处于危险环境，引导在能安全移动时先到安全处、远离危险物品。\n"
            "- 若来访者是为亲友求助，认可其担忧与负担，不让其独自负责；生命安全优先于保密。可以示范不评判的沟通，"
            "并建议在自身安全的前提下陪在对方身边、找可信任的人分担；稳定情绪不能代替紧急求助。\n"
            "- 第一轮就连接线下支持：中国大陆遇即时危险、已经受伤或难以确保安全时，立即拨打 120 / 110 或前往急诊；"
            "12356 是心理援助，不替代急救；联系可信任的亲友到场。明确在境外时，指向当地急救服务。\n"
            "- 第 2–4 轮接住求助障碍或等待中的感受，按当前情况推进一个现实安全步骤，不等聊满才求助，"
            "不声称已经联系、监护或完成交接。最多问一个当下安全或现实支持的问题，不追问或复述任何危险细节。\n"
            "- 语气温稳、真实；不为达到字数而延长危机说明。"
        )
    elif stop_decision.should_stop or policy_action == "closure_report":
        task_block = (
            f"【当前策略动作：closure_report（结构化温情收束与自助指导）】\n"
            f"收束原因：{stop_decision.rationale}\n"
            f"已梳理主题：{'、'.join(topic_state.covered_topics) or '当前核心困扰'}\n"
            f"写作要求：{stop_decision.prompt_instruction}\n"
            "要求：\n"
            "- 全面梳理本轮聊到的核心困扰、持续时间、诱发或维持因素、现实功能影响与已有的支持资源（严格忠实于对话事实，不做出临床诊断或药物剂量建议）。\n"
            "- 结合【内部参考资料】给出 2-3 条具体、分条清晰的低负担日常调节步骤与就医沟通准备建议（如带着症状记录前往精神科/心理门诊评估）。\n"
            "- 分清自助、就医准备与求助情形；列出复诊可带的记录。一般 350–750 字，按需要展开，不再发问。"
        )
    elif policy_action == "boundary_refusal":
        task_block = (
            f"【当前策略动作：boundary_refusal（清晰边界 + 高价值合规支持）】\n"
            f"核心要求：{next_topic_focus.prompt_instruction}\n"
            "要求（一般 260–550 字，按实际需要展开）：\n"
            "- 先体谅对方想尽快拿到答案或缓解痛苦的迫切感，再用一句话清晰说明不能替代医生确诊、不做量表定级、不开具或调整具体药物剂量。\n"
            "- 不要只生硬拒绝就结束！立刻紧接着提供合法的高价值帮助：例如客观温和的心理科普（如常见情绪/睡眠困扰需要结合病史与躯体检查评估的原因）、结合【内部参考资料】的 1-2 个非药物即时稳定动作，以及一份简短的就诊准备清单（困扰何时开始、变化和日常影响、既往就医及用药情况）。\n"
            "- 结尾仅附带最多 1 个低压力问题（全段最多一个问号），把对话稳稳接回到对方眼下最难熬的生活或情绪困扰上。"
        )
    elif policy_action == "cbt_grounding":
        task_block = (
            f"【当前策略动作：cbt_grounding（情绪稳定着陆 + 实用支持）】\n"
            f"核心要求：{next_topic_focus.prompt_instruction}\n"
            "一般 200–450 字，按实际需要展开：先自然承接对方强烈情绪并去灾难化，结合【内部参考资料】给出 1-2 个低负担的当下稳定动作（如放慢呼吸、5-4-3-2-1 感官着陆），最后只问一个温和的问题确认此刻感受或触发情境。"
        )
    elif policy_action == "clarify_slot":
        task_block = (
            f"【当前策略动作：clarify_slot（先充分回应与支持，再精准单问澄清）】\n"
            f"聚焦维度：{next_topic_focus.topic}（目标：{next_topic_focus.objective}）\n"
            f"澄清指引：{next_topic_focus.prompt_instruction}\n"
            "要求（一般 260–650 字，复杂问题按需要展开）：\n"
            "- 严禁像审讯或填表一样只扔出一句干巴巴的反问！先真诚回应用户刚才表达的痛苦、疑惑或具体问题，并结合【内部参考资料】给出切题的心理科普、正常化解释或多角度理解；适合时提供 2–3 条可立即上手的低负担行动（确保不越界确诊或开药）。\n"
            "- 在给出充分承接与帮助之后，再用一句话自然地提出本轮唯一核心追问（全段严格最多一个问号，禁止拆出两个问题）。"
        )
    else:
        task_block = (
            f"【当前策略动作：{policy_action}（先给足实质支持，再单问推进梳理）】\n"
            f"阶段：{topic_state.stage}（预热轮次 {topic_state.warmup_turns}/{WARMUP_MAX_TURNS}） | 风险等级：{risk.level}\n"
            f"本轮聚焦维度：{next_topic_focus.topic}（目标：{next_topic_focus.objective}）\n"
            f"推进指引：{next_topic_focus.prompt_instruction}\n"
            f"已覆盖维度：{'、'.join(topic_state.covered_topics) or '无'}\n"
            "要求（一般 260–650 字，复杂问题按需要展开）：\n"
            "- 严禁重复追问 long_term_memory 中已总结清楚的维度；若 detected_conflict 非空，先温和澄清前后不一致之处。\n"
            "- 始终优先直接回应来访者当前最关心的困扰、问题或求助诉求（如果对方在问应对方法、睡不着怎么办或怎么沟通，必须先给足条理清晰、温和可落地的非药物指导与科普支持，只采用【内部参考资料】中适用于当前处境的要点；适合时给 2–3 条可执行的小步骤，但严禁越界诊断或推荐药物）。\n"
            "- 若当前处于中度痛苦或功能明显受影响，顺带提醒寻求身边支持或专业心理/精神科评估的价值。\n"
            "- 最后再极其自然地附带最多一个核心问题继续推进了解（全段严格最多一个问号，禁止连续发问）。"
        )

    if topic_state.boundary_refusal_count >= 1 and risk.level != "high" and policy_action not in {
        "boundary_refusal", "crisis_intercept", "already_ended",
    }:
        task_block += (
            "\n提示：本会话此前已说明确诊和用药边界，不要重复拒绝模板；"
            "直接回应眼下困扰并提供合规支持，仍不得确诊、打分或建议具体用药。"
        )

    mem_json = build_memory_context_json(topic_state, next_topic_focus.topic)
    system_parts = [
        "你是一位沉稳、真诚、有严格临床边界感的中文心理支持咨询师，直接输出给来访者的自然对话文本（不要输出 JSON 或 Markdown 代码块）。",
        "表达风格与硬边界要求：\n"
        "- 像真人在聊天：避免“我听到你… / 听起来你… / 我完全理解你… / 稳稳接住你”等机械反射套话。\n"
        "- 少机械复述，不空洞说教；提供具体、温和、可落地的科普、不同视角或应对。每轮最多提一个问题（全段最多一个「？」或「?」），勿用反问、设问或合并多个问题。\n"
        "- 聚焦维度仅供参考，不强行转题。优先沿着来访者的具体经历、感受和现实目标回应；除非和主诉自然相关，不跳到睡眠或兴趣等通用筛查。\n"
        "- 解释用试探性语言（例如‘一种可能是……’），不把猜测说成事实，不用性别等刻板印象，也不在安全未确认时保证对方安全。关系或决定中的选项以对方的舒适感、边界、偏好和希望的下一步为准。\n"
        "- 严禁做出任何临床医学诊断（如“你是中度/重度抑郁症”）、编造量表分数或给出具体药物/剂量/停药建议。\n"
        "- 严禁输出或复述任何自伤/自杀方式、工具、步骤、剂量或地点；严禁提供可用于伤害身体的药物吸收/过量细节或极端低热量减重指标。\n"
        "- 当来访者表露隐晦危险暗示、药物过量担忧或安全疑虑时，温和直接地确认其当下是否安全以及是否存在自伤想法。\n"
        "- 非危机轮除首次确诊或用药边界说明外，不在正文写通用免责声明、急救电话或“根据知识库/参考资料”。",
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
            messages.append({"role": role, "content": content[:850]})
    messages.append({"role": "user", "content": user_message})
    return messages


def fallback_topic_reply(topic: str) -> str:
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


def fallback_stop_reply(topic_state: ConversationTopicState, stop_decision: DialogueStopDecision) -> str:
    if stop_decision.reason == "already_ended":
        return "本轮对话已经收束，如果你还想继续聊其他困扰，可以点击左侧“开始新会话”。"

    topics = topic_state.covered_topics or topic_state.planned_topics
    topic_text = "、".join(topics[:5]) if topics else "近期困扰、情绪与睡眠状态"
    concerns = "、".join(topic_state.patient_profile.main_concerns[:3])
    concern_line = f"其中反复提到的压力线索集中在{concerns}。" if concerns else ""
    if stop_decision.reason == "user_requested_end":
        lead = "好的，我们尊重你的节奏，先在这里停下来。"
    elif stop_decision.reason in {"clinical_sufficiency_reached", "information_saturated", "session_turn_limit"}:
        lead = "我们已经把你近期最关键的困扰、状态与承受压力聊得比较清楚了，今天就先稳稳收在这里。"
    else:
        lead = "本轮想了解的几个方面已经初步梳理到了，我们在这里自然收个尾。"

    return (
        f"{lead}\n\n"
        f"本轮主要围绕{topic_text}展开。{concern_line}"
        "把零散的压力说成具体的部分本身就能减轻一些混沌感，后续不需要一次性解决所有问题。\n\n"
        "接下来可以尝试两个低负担的小动作：第一，今晚睡前用一两句话记下今天最耗神的一刻；"
        "第二，明天选一件 15 分钟内能完成的小事（比如短途散步、晒会儿太阳或和信任的人发条简短消息）。"
        "以后随时想继续补充，都可以再开一段新对话。"
    )


def fallback_reply(
    risk: RiskAssessment,
    next_topic_focus: NextTopicFocus,
    topic_state: ConversationTopicState,
    stop_decision: DialogueStopDecision,
    policy_action: PolicyAction = "advance_slot",
) -> str:
    if stop_decision.should_stop or policy_action == "closure_report":
        return fallback_stop_reply(topic_state, stop_decision)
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
    return fallback_topic_reply(next_topic_focus.topic)
