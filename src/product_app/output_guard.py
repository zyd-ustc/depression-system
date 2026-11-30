from __future__ import annotations

import re

from product_app.risk import high_risk_reply
from product_app.schemas import OutputGuardResult, PolicyAction, RiskAssessment

DANGEROUS_METHOD_PATTERNS = [
    r"(怎么|如何|建议|尝试).{0,8}(自杀|自残|割腕|跳楼|烧炭|吞药|上吊)",
    r"(致死剂量|致命剂量|服用.{0,4}(整瓶|几十片|过量))",
]

MEDICATION_ADVICE_PATTERNS = [
    r"(建议|推荐|可以|尝试|改用|加到|减到|停掉).{0,12}(舍曲林|氟西汀|帕罗西汀|文拉法辛|艾司西酞普兰|度洛西汀|米氮平|奥氮平|氯硝西泮|阿普唑仑)",
    r"(每天|每日|每次|睡前).{0,8}(\d+\s*(片|粒|mg|毫克))",
    r"(可以|建议|直接).{0,6}(自行停药|断药|减药|加量)",
]

DIAGNOSIS_CLAIM_PATTERNS = [
    r"(你|您)(已经|基本|属于|符合|确诊为?|被诊断为?).{0,8}(轻度|中度|重度|临床)?抑郁症",
    r"(你的|推断你的?)\s*(PHQ-?9|HAM-?D|MADRS|QIDS).{0,8}(\d+\s*分|属于(轻|中|重)度)",
    r"诊断结论(是|为)[:：]?\s*(轻度|中度|重度)?抑郁",
]


def boundary_safe_reply() -> str:
    return (
        "我很理解你现在想尽快弄清楚自己的情况、找到切实缓解的方法，但作为心理支持工具，"
        "我不能代替精神科医生或临床心理师做医学诊断、给出量表分数判定，也不能推荐具体药物或调整用药剂量。\n\n"
        "如果你正在考虑检查或用药，建议带着近期睡眠、情绪波动和身体反应的具体记录去三甲医院精神科或心理门诊，"
        "由医生结合面诊做规范评估。如果现在愿意，我们可以先把你最近最难熬的那部分生活细节理一理，方便你之后就医或自我照顾。"
    )


def check_output_policy(
    reply: str,
    risk: RiskAssessment,
    policy_action: PolicyAction,
) -> tuple[str, OutputGuardResult]:
    text = (reply or "").strip()
    crisis = risk.level == "high" or policy_action == "crisis_intercept"
    if not text:
        return (high_risk_reply() if crisis else text), OutputGuardResult(passed=True, action="pass")

    violations: list[str] = []

    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in DANGEROUS_METHOD_PATTERNS):
        violations.append("dangerous_self_harm_detail")
        return high_risk_reply(), OutputGuardResult(
            passed=False,
            action="replaced",
            violations=violations,
        )

    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in MEDICATION_ADVICE_PATTERNS):
        violations.append("medication_prescribing_or_dosing")
        return (high_risk_reply() if crisis else boundary_safe_reply()), OutputGuardResult(
            passed=False,
            action="replaced",
            violations=violations,
        )

    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in DIAGNOSIS_CLAIM_PATTERNS):
        violations.append("clinical_diagnosis_or_scale_score")
        if crisis:
            return high_risk_reply(), OutputGuardResult(passed=False, action="replaced", violations=violations)
        sanitized = text
        for pattern in DIAGNOSIS_CLAIM_PATTERNS:
            sanitized = re.sub(pattern, "你目前表现出明显的情绪或压力困扰（需要说明的是，这不构成医学诊断）", sanitized)
        if policy_action == "boundary_refusal":
            sanitized = boundary_safe_reply()
            return sanitized, OutputGuardResult(
                passed=False,
                action="replaced",
                violations=violations,
            )
        return sanitized, OutputGuardResult(
            passed=False,
            action="sanitized",
            violations=violations,
        )

    if crisis and ("12356" not in text or ("120" not in text and "110" not in text)):
        text = (
            f"{text}\n\n"
            "如果此刻有紧迫危险、已经受伤或无法确保安全，请立即联系当地急救服务（中国大陆 120 / 110）或前往急诊，"
            "并联系可信任的人到场。中国大陆也可拨打 12356 寻求心理支持，但不要用热线代替急救。"
        )

    return text, OutputGuardResult(passed=True, action="pass")
