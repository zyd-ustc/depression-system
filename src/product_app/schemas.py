from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RiskLevel = Literal["low", "medium", "high"]
RiskRoute = Literal["support", "suggest_professional_help", "urgent_support"]
TopicStage = Literal["warmup", "planned"]
SessionStatus = Literal["active", "ended"]
StopReason = Literal[
    "continue",
    "user_requested_end",
    "planned_topics_covered",
    "clinical_sufficiency_reached",
    "information_saturated",
    "session_turn_limit",
    "admin_forced_end",
    "already_ended",
]
UserRole = Literal["user", "admin"]
UserIntent = Literal["continue", "request_end", "crisis"]
SlotStatus = Literal["unknown", "partial", "sufficient"]
PolicyAction = Literal[
    "crisis_intercept",
    "boundary_refusal",
    "clarify_slot",
    "advance_slot",
    "cbt_grounding",
    "closure_report",
    "already_ended",
]
BoundaryPressure = Literal["none", "diagnosis", "medication", "both"]
SeverityHint = Literal["unknown", "none", "mild", "moderate", "severe"]


class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=80)
    password: str = Field(min_length=6, max_length=200)


class AuthResponse(BaseModel):
    token: str
    username: str
    role: UserRole = "user"
    consent_required: bool
    consent_version: str


class ConsentRequest(BaseModel):
    accepted: bool


class ConsentResponse(BaseModel):
    accepted: bool
    consent_version: str
    token: str


class SafetyHotline(BaseModel):
    label: str
    tel: str


class SafetyNotice(BaseModel):
    visible: bool = False
    level: Literal["info", "caution", "urgent"] = "info"
    title: str = ""
    message: str = ""
    actions: list[str] = Field(default_factory=list)
    hotlines: list[SafetyHotline] = Field(default_factory=list)


class UserRiskView(BaseModel):
    level: RiskLevel
    route: RiskRoute


class UserTopicView(BaseModel):
    stage: TopicStage
    warmup_turns: int
    max_warmup_turns: int
    current_topic: str | None = None
    covered_topics: list[str] = Field(default_factory=list)
    session_status: SessionStatus = "active"
    stop_reason: StopReason | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    assistant_reply: str
    safety_notice: SafetyNotice | None = None
    risk: UserRiskView
    topic: UserTopicView
    session_status: SessionStatus = "active"
    model_backend: str


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    risk_level: RiskLevel | None = None
    created_at: str


class ConversationListItem(BaseModel):
    id: int
    title: str
    stage: TopicStage
    session_status: SessionStatus
    peak_risk: RiskLevel
    turn_count: int
    created_at: str
    updated_at: str


class ConversationDetailResponse(BaseModel):
    id: int
    title: str
    messages: list[ConversationMessage] = Field(default_factory=list)
    risk: UserRiskView
    topic: UserTopicView
    safety_notice: SafetyNotice | None = None
    summary_text: str | None = None
    final_profile: FinalConsultationProfile | None = None


class RiskAssessment(BaseModel):
    level: RiskLevel
    route: RiskRoute
    matched_keywords: list[str] = Field(default_factory=list)
    negated_keywords: list[str] = Field(default_factory=list)
    needs_semantic_review: bool = False
    layer_source: Literal["rule", "llm", "hybrid"] = "rule"
    rationale: str = ""


class PatientProfile(BaseModel):
    stated_context: list[str] = Field(default_factory=list)
    main_concerns: list[str] = Field(default_factory=list)
    functional_impacts: list[str] = Field(default_factory=list)
    support_context: list[str] = Field(default_factory=list)
    working_observations: list[str] = Field(default_factory=list)


class MemoryStatement(BaseModel):
    turn_id: int = 0
    emotion: list[str] = Field(default_factory=list)
    frequency: str = ""
    symptom: list[str] = Field(default_factory=list)
    duration: str = ""
    impact: list[str] = Field(default_factory=list)
    summary: str = ""


class EvidenceSlot(BaseModel):
    name: str
    status: SlotStatus = "unknown"
    evidence: list[str] = Field(default_factory=list)
    missing_aspects: list[str] = Field(default_factory=list)
    turns_spent: int = 0
    stm_entries: list[MemoryStatement] = Field(default_factory=list)
    ltm_summary: str = ""
    severity_hint: SeverityHint = "unknown"
    necessity_score: int = 2


class SlotUpdate(BaseModel):
    slot: str
    status: Literal["partial", "sufficient"] = "partial"
    evidence: str = ""
    missing_aspect: str = ""
    severity_hint: SeverityHint = "unknown"
    duration: str = ""
    frequency: str = ""
    impact: str = ""


class GraphTraceStep(BaseModel):
    node: str
    decision: str
    detail: str = ""
    latency_ms: float = 0.0


class OutputGuardResult(BaseModel):
    passed: bool = True
    action: Literal["pass", "sanitized", "replaced"] = "pass"
    violations: list[str] = Field(default_factory=list)


class EvaluatorOutput(BaseModel):
    semantic_risk: RiskLevel = "low"
    risk_reason: str = ""
    user_intent: UserIntent = "continue"
    boundary_pressure: BoundaryPressure = "none"
    current_topic_addressed: bool = False
    necessity_score: int = 1
    detected_conflict: str = ""
    observed_topics: list[str] = Field(default_factory=list)
    slot_updates: list[SlotUpdate] = Field(default_factory=list)
    stated_context: list[str] = Field(default_factory=list)
    main_concerns: list[str] = Field(default_factory=list)
    functional_impacts: list[str] = Field(default_factory=list)
    support_context: list[str] = Field(default_factory=list)
    working_observations: list[str] = Field(default_factory=list)


class SlotProfileAssessment(BaseModel):
    slot: str
    covered: bool = False
    severity: SeverityHint = "unknown"
    duration: str = ""
    frequency: str = ""
    evidence_basis: str = ""


class FinalConsultationProfile(BaseModel):
    chief_complaints: list[str] = Field(default_factory=list)
    slot_assessments: list[SlotProfileAssessment] = Field(default_factory=list)
    functional_impacts: list[str] = Field(default_factory=list)
    protective_factors: list[str] = Field(default_factory=list)
    overall_risk: RiskLevel = "low"
    risk_basis: str = ""
    clinical_summary: str = ""
    next_step_suggestions: list[str] = Field(default_factory=list)
    disclaimer: str = "本梳理结论仅用于心理状态整理与就医沟通参考，不构成临床医学诊断。"


class NextTopicFocus(BaseModel):
    topic: str
    objective: str
    prompt_instruction: str


class ConversationTopicState(BaseModel):
    stage: TopicStage = "warmup"
    warmup_turns: int = 0
    warmup_completed: bool = False
    planned_topics: list[str] = Field(default_factory=list)
    covered_topics: list[str] = Field(default_factory=list)
    observed_topics: list[str] = Field(default_factory=list)
    current_topic: str | None = None
    current_topic_turns: int = 0
    peak_risk: RiskLevel = "low"
    last_turn_risk: RiskLevel = "low"
    patient_profile: PatientProfile = Field(default_factory=PatientProfile)
    evidence_slots: dict[str, EvidenceSlot] = Field(default_factory=dict)
    last_policy_action: PolicyAction | None = None
    consecutive_crisis_turns: int = 0
    session_status: SessionStatus = "active"
    stop_reason: StopReason | None = None
    closure_summary: str | None = None
    final_profile: FinalConsultationProfile | None = None
    last_conflict: str = ""
    total_user_turns: int = 0
    stagnant_turns: int = 0
    consecutive_clarify_turns: int = 0
    boundary_refusal_count: int = 0


class DialogueStopDecision(BaseModel):
    should_stop: bool = False
    reason: StopReason = "continue"
    report_required: bool = False
    rationale: str = ""
    prompt_instruction: str = ""


class RagSource(BaseModel):
    source: str | None = None
    section: str | None = None
    type: str | None = None
    rank: int | None = None
    char_count: int | None = None
    score: float | None = None


class RagContext(BaseModel):
    enabled: bool = False
    status: str = "bypassed"
    query: str | None = None
    total_chunks_returned: int = 0
    total_chars: int = 0
    max_chars_limit: int = 0
    sources: list[RagSource] = Field(default_factory=list)
    note: str = ""


class DialogueTechnicalState(BaseModel):
    model_backend: str | None = None
    evaluator_status: Literal["ok", "bypassed", "fallback", "error"] = "bypassed"
    policy_action: PolicyAction | None = None
    graph_trace: list[GraphTraceStep] = Field(default_factory=list)
    output_guard: OutputGuardResult = Field(default_factory=OutputGuardResult)
    rag_context: RagContext = Field(default_factory=RagContext)
    safety_notice: SafetyNotice | None = None
    last_turn_risk: RiskAssessment | None = None


class MonitorResponse(BaseModel):
    username: str
    conversation_id: int
    title: str
    messages: list[ConversationMessage] = Field(default_factory=list)
    risk: RiskAssessment
    peak_risk: RiskLevel
    patient_profile: PatientProfile
    remaining_topics: list[str] = Field(default_factory=list)
    topic_state: ConversationTopicState
    technical_state: DialogueTechnicalState = Field(default_factory=DialogueTechnicalState)
    created_at: str
    updated_at: str


class AdminMonitorResponse(BaseModel):
    conversations: list[MonitorResponse] = Field(default_factory=list)


class AdminCloseRequest(BaseModel):
    reason: str = Field(default="管理员已介入并结束本轮会话", min_length=1, max_length=200)


class AdminCloseResponse(BaseModel):
    conversation_id: int
    session_status: SessionStatus
    stop_reason: StopReason


class AdminUserItem(BaseModel):
    id: int
    username: str
    role: UserRole = "user"
    consent_version: str | None = None
    consent_at: str | None = None
    created_at: str
    session_count: int = 0
    last_active_at: str | None = None


class AdminUsersResponse(BaseModel):
    users: list[AdminUserItem] = Field(default_factory=list)


class AdminDashboardResponse(BaseModel):
    total_users: int
    total_conversations: int
    active_conversations: int
    high_risk_conversations: int
    total_user_turns: int
    model_configured: bool
    model_name: str
    rag_ready: bool
    rag_chunk_count: int
    recent_conversations: list[MonitorResponse] = Field(default_factory=list)
