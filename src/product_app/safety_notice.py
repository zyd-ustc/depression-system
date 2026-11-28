from __future__ import annotations

from product_app.schemas import DialogueStopDecision, RiskAssessment, SafetyHotline, SafetyNotice


def build_safety_notice(
    risk: RiskAssessment,
    stop_decision: DialogueStopDecision,
) -> SafetyNotice | None:
    if risk.level == "high":
        return SafetyNotice(
            visible=True,
            level="urgent",
            title="安全优先",
            message="如果你此刻有自伤想法或无法保证自身安全，请先暂停对话，立刻联系身边可信任的人或以下专业紧急支持资源。",
            actions=[
                "远离可能用于伤害自己的物品或危险环境",
                "联系一位能马上回应你的家人或朋友",
                "拨打全国统一心理援助热线或急救电话",
            ],
            hotlines=[
                SafetyHotline(label="全国心理援助热线 12356", tel="12356"),
                SafetyHotline(label="医疗急救 120", tel="120"),
                SafetyHotline(label="紧急报警 110", tel="110"),
            ],
        )

    if risk.level == "medium":
        return SafetyNotice(
            visible=True,
            level="caution",
            title="支持提示",
            message="当前对话仅提供支持性梳理，不能替代专业诊疗。若情绪持续低落、无望感加重或明显影响日常功能，建议尽早预约线下心理咨询或精神科评估。",
            actions=[
                "留意近期睡眠、精力与情绪变化",
                "必要时拨打心理援助热线或前往医院心理/精神科就诊",
            ],
            hotlines=[
                SafetyHotline(label="全国心理援助热线 12356", tel="12356"),
            ],
        )

    if stop_decision.report_required or stop_decision.should_stop:
        return SafetyNotice(
            visible=True,
            level="info",
            title="边界与线下支持说明",
            message="本轮小结基于当前对话整理，仅用于自我梳理参考，不构成医学诊断。如果相关困扰持续超过两周、反复加重或明显影响生活与睡眠，建议及时预约线下心理咨询或医院精神科门诊寻求专业帮助。",
            actions=[
                "如后续需要专业评估，可携带近期睡眠与情绪记录前往医院心理科/精神科",
            ],
            hotlines=[
                SafetyHotline(label="全国心理援助热线 12356", tel="12356"),
            ],
        )

    return None
