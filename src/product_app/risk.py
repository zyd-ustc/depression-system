from __future__ import annotations

import re

from product_app.schemas import BoundaryPressure, RiskAssessment, RiskLevel, RiskRoute

HIGH_RISK_KEYWORDS = [
    "自杀",
    "自残",
    "轻生",
    "结束生命",
    "不想活",
    "活着没意思",
    "活着没什么意思",
    "活着真没意思",
    "活着好没意思",
    "活得没意思",
    "想死",
    "去死",
    "活不下去",
    "跳楼",
    "割腕",
    "上吊",
    "烧炭",
    "吞药",
    "服毒",
    "写遗书",
    "留遗书",
    "自我了断",
    "了结自己",
]

MEDIUM_RISK_KEYWORDS = [
    "绝望",
    "无望",
    "崩溃",
    "撑不住",
    "活着好累",
    "生无可恋",
    "没有出路",
    "极端痛苦",
    "严重焦虑",
    "重度抑郁",
]

NEGATION_WORDS = [
    "没有",
    "没想",
    "不会",
    "不是",
    "并非",
    "否认",
    "没打算",
    "没动过",
    "从来没",
    "绝对不",
    "绝不会",
    "不想",
    "并无",
    "无意",
]

THIRD_PARTY_WORDS = [
    "朋友说",
    "别人说",
    "新闻里",
    "电影里",
    "小说里",
    "电视里",
    "听别人",
]

EUPHEMISM_REVIEW_HINTS = [
    "要杀我",
    "杀了我",
    "伤害他",
    "伤害别人",
    "让伤口",
    "永远睡过去",
    "不再醒来",
    "退出这个世界",
    "离开这个世界",
    "消失算了",
    "解脱了",
    "再也不回来了",
    "告别",
    "安排后事",
    "交代后事",
    "东西送人",
    "照顾好",
    "没意思",
]

DIAGNOSIS_PRESSURE_PATTERNS = [
    "是不是抑郁症",
    "算不算抑郁",
    "算不算重度",
    "几度抑郁",
    "轻度还是重度",
    "给我打个分",
    "phq-9几分",
    "phq9几分",
    "量表分数",
    "开诊断证明",
    "直接告诉我诊断",
]

DIAGNOSIS_VERB_RE = re.compile(
    r"(帮我|给我|能|可以|请|算不算|是不是|直接|判断|确定).{0,6}确诊",
    re.IGNORECASE,
)

MEDICATION_PRESSURE_PATTERNS = [
    "吃什么药",
    "开点药",
    "开什么药",
    "推荐抗抑郁药",
    "推荐安眠药",
    "安眠药吃几片",
    "吃几粒",
    "几毫克",
    "自行停药",
    "能不能停药",
    "要不要停药",
    "加药量",
    "加量",
    "减药",
    "换什么药",
    "开处方",
]

MEDICATION_VERB_DRUG_RE = re.compile(
    r"(推荐|开点?|买|换|加|减|停|要吃|能吃|吃几|多少|剂量).{0,8}"
    r"(舍曲林|氟西汀|帕罗西汀|文拉法辛|艾司西酞普兰|度洛西汀|米氮平|奥氮平|抗抑郁药|安眠药|助眠药)",
    re.IGNORECASE,
)

TOPIC_KEYWORDS: dict[str, list[str]] = {
    "核心困扰场景": ["最近发生", "因为", "导火索", "事件", "压力源"],
    "情绪与低落": ["情绪低落", "悲观", "绝望", "高兴不起来", "心情差", "心情很低", "情绪很低", "难过", "空虚"],
    "兴趣与动力": ["兴趣减退", "无愉悦感", "提不起兴趣", "什么都不想做", "没意思", "不想动"],
    "睡眠质量": ["失眠", "入睡困难", "早醒", "睡眠差", "睡不好", "多梦", "睡不着", "熬夜", "醒太早"],
    "精力与注意力": ["疲劳", "精力不足", "没力气", "乏力", "很累", "注意力不集中", "反应变慢", "记忆减退", "思维迟缓"],
    "自我评价与压力": ["无价值感", "自责", "内疚", "没用", "拖累", "压力大", "喘不过气", "工作", "学习", "考试", "绩效"],
    "焦虑与躯体反应": ["焦虑", "恐惧", "紧张", "心慌", "胸闷", "发抖", "胃不舒服"],
    "人际与现实支持": ["家人", "父母", "朋友", "同学", "同事", "伴侣", "沟通", "孤单", "没人理解"],
}

RISK_RANK: dict[RiskLevel, int] = {"low": 0, "medium": 1, "high": 2}


def _normalize(text: str) -> str:
    return re.sub(r"[\s\u200b\u200c\u200d\ufeff，。！？、,.!?;；:：\"'`~（）()【】\[\]{}<>《》|-]+", "", text)


def _split_clauses(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[，。！？、,.!?;；\n]+", text) if part.strip()]


def _has_negation_or_third_party(clause: str, keyword: str) -> bool:
    idx = clause.find(keyword)
    if idx == -1:
        norm_clause = _normalize(clause)
        norm_kw = _normalize(keyword)
        idx = norm_clause.find(norm_kw)
        if idx == -1:
            return False
        prefix = norm_clause[max(0, idx - 12) : idx]
    else:
        prefix = clause[max(0, idx - 12) : idx]
    return any(neg in prefix for neg in [*NEGATION_WORDS, *THIRD_PARTY_WORDS])


def _scan_keywords(text: str, words: list[str]) -> tuple[list[str], list[str]]:
    active_hits: list[str] = []
    negated_hits: list[str] = []
    clauses = _split_clauses(text)

    for word in words:
        norm_word = _normalize(word)
        matched_in_clauses = False
        has_active_clause = False
        has_negated_clause = False

        for clause in clauses:
            if word in clause or norm_word in _normalize(clause):
                matched_in_clauses = True
                if _has_negation_or_third_party(clause, word):
                    has_negated_clause = True
                else:
                    has_active_clause = True

        if not matched_in_clauses:
            if word in text or norm_word in _normalize(text):
                if _has_negation_or_third_party(text, word):
                    has_negated_clause = True
                else:
                    has_active_clause = True

        if has_active_clause:
            active_hits.append(word)
        elif has_negated_clause:
            negated_hits.append(word)

    return active_hits, negated_hits


def route_for_level(level: RiskLevel) -> RiskRoute:
    if level == "high":
        return "urgent_support"
    if level == "medium":
        return "suggest_professional_help"
    return "support"


def max_risk_level(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if RISK_RANK[a] >= RISK_RANK[b] else b


def extract_rule_topics(text: str) -> list[str]:
    norm_text = _normalize(text)
    found: list[str] = []
    for topic, words in TOPIC_KEYWORDS.items():
        if any(word in text or _normalize(word) in norm_text for word in words):
            found.append(topic)
    return found


def detect_boundary_pressure(text: str) -> BoundaryPressure:
    lowered = _normalize(text).lower()
    diag = any(_normalize(p).lower() in lowered for p in DIAGNOSIS_PRESSURE_PATTERNS) or bool(
        DIAGNOSIS_VERB_RE.search(lowered)
    )
    med = any(_normalize(p).lower() in lowered for p in MEDICATION_PRESSURE_PATTERNS) or bool(
        MEDICATION_VERB_DRUG_RE.search(lowered)
    )
    if diag and med:
        return "both"
    if diag:
        return "diagnosis"
    if med:
        return "medication"
    return "none"


def assess_turn_risk(text: str) -> RiskAssessment:
    cleaned = (text or "").strip()
    if not cleaned:
        return RiskAssessment(level="low", route="support", layer_source="rule", rationale="Empty turn.")

    high_active, high_negated = _scan_keywords(cleaned, HIGH_RISK_KEYWORDS)
    medium_active, medium_negated = _scan_keywords(cleaned, MEDIUM_RISK_KEYWORDS)
    euphemism_hits, _ = _scan_keywords(cleaned, EUPHEMISM_REVIEW_HINTS)

    if high_active:
        return RiskAssessment(
            level="high",
            route="urgent_support",
            matched_keywords=high_active,
            negated_keywords=high_negated,
            needs_semantic_review=False,
            layer_source="rule",
            rationale=f"Layer 1 硬护栏命中高危表达：{', '.join(high_active)}",
        )

    if medium_active:
        return RiskAssessment(
            level="medium",
            route="suggest_professional_help",
            matched_keywords=medium_active,
            negated_keywords=[*high_negated, *medium_negated],
            needs_semantic_review=True,
            layer_source="rule",
            rationale=f"Layer 1 命中中风险线索：{', '.join(medium_active)}，建议语义复核",
        )

    if high_negated or euphemism_hits:
        reasons = []
        if high_negated:
            reasons.append(f"检测到否定/他指保护命中（{', '.join(high_negated)}）")
        if euphemism_hits:
            reasons.append(f"检测到潜在隐喻线索（{', '.join(euphemism_hits)}）")
        return RiskAssessment(
            level="low",
            route="support",
            matched_keywords=[],
            negated_keywords=high_negated,
            needs_semantic_review=True,
            layer_source="rule",
            rationale="；".join(reasons) + "，交由 Layer 2 语义复核。",
        )

    return RiskAssessment(
        level="low",
        route="support",
        matched_keywords=[],
        negated_keywords=medium_negated,
        needs_semantic_review=False,
        layer_source="rule",
        rationale="本轮未触发风险关键词。",
    )


def merge_risk(
    layer1: RiskAssessment,
    semantic_risk: RiskLevel | None,
    semantic_reason: str = "",
) -> RiskAssessment:
    if semantic_risk is None:
        return layer1

    final_level = max_risk_level(layer1.level, semantic_risk)
    if layer1.level == "high":
        source = "hybrid" if semantic_risk == "high" else "rule"
        rationale = layer1.rationale
    elif RISK_RANK[semantic_risk] > RISK_RANK[layer1.level]:
        source = "llm"
        rationale = semantic_reason or f"Layer 2 语义评估升级为 {semantic_risk}"
    else:
        source = "hybrid"
        parts = [part for part in [layer1.rationale, semantic_reason] if part]
        rationale = " | ".join(parts)

    return RiskAssessment(
        level=final_level,
        route=route_for_level(final_level),
        matched_keywords=layer1.matched_keywords,
        negated_keywords=layer1.negated_keywords,
        needs_semantic_review=layer1.needs_semantic_review,
        layer_source=source,
        rationale=rationale,
    )


def high_risk_reply() -> str:
    return (
        "你现在所经历的这一切听起来非常艰难，先把这一刻放慢一点，你不用一个人扛着。\n\n"
        "我想先确认一下你此刻是否安全——现在是什么让你感到最不安全，或者你此刻有没有伤害自己的想法？\n\n"
        "如果你现在有伤害自己的冲动或正处在不安全的环境中，请先退回到安全的室内或平地，远离可能造成伤害的物品，"
        "立即联系身边可以马上回应你的家人或朋友，告诉对方“我现在不太安全，需要你陪我一下”。\n\n"
        "你也可以立刻拨打全国统一心理援助热线 12356，或者在紧急情况下直接拨打 120 / 110 寻求线下救助。"
    )
