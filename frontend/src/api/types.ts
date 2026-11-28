export type RiskLevel = 'low' | 'medium' | 'high';
export type RiskRoute = 'support' | 'suggest_professional_help' | 'urgent_support';
export type TopicStage = 'warmup' | 'planned';
export type SessionStatus = 'active' | 'ended';
export type StopReason =
  | 'continue'
  | 'user_requested_end'
  | 'planned_topics_covered'
  | 'admin_forced_end'
  | 'already_ended';
export type UserRole = 'user' | 'admin';

export interface AuthResponse {
  token: string;
  username: string;
  role: UserRole;
  consent_required: boolean;
  consent_version: string;
}

export interface ConsentResponse {
  accepted: boolean;
  consent_version: string;
  token: string;
}

export interface SafetyHotline {
  label: string;
  tel: string;
}

export interface SafetyNotice {
  visible: boolean;
  level: 'info' | 'caution' | 'urgent';
  title: string;
  message: string;
  actions: string[];
  hotlines: SafetyHotline[];
}

export interface UserRiskView {
  level: RiskLevel;
  route: RiskRoute;
}

export interface UserTopicView {
  stage: TopicStage;
  warmup_turns: number;
  max_warmup_turns: number;
  current_topic: string | null;
  covered_topics: string[];
  session_status: SessionStatus;
  stop_reason: StopReason | null;
}

export interface ChatResponse {
  conversation_id: number;
  assistant_reply: string;
  safety_notice: SafetyNotice | null;
  risk: UserRiskView;
  topic: UserTopicView;
  session_status: SessionStatus;
  model_backend: 'deepseek' | 'fallback';
}

export interface ChatStreamMeta {
  conversation_id: number;
  risk: UserRiskView;
  topic: UserTopicView;
  safety_notice: SafetyNotice | null;
  model_backend: 'deepseek' | 'fallback';
}

export interface ConversationMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
  risk_level: RiskLevel | null;
  created_at: string;
}

export interface ConversationListItem {
  id: number;
  title: string;
  stage: TopicStage;
  session_status: SessionStatus;
  peak_risk: RiskLevel;
  turn_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetailResponse {
  id: number;
  title: string;
  messages: ConversationMessage[];
  risk: UserRiskView;
  topic: UserTopicView;
  safety_notice: SafetyNotice | null;
  summary_text: string | null;
}

export interface RiskAssessment {
  level: RiskLevel;
  route: RiskRoute;
  matched_keywords: string[];
  negated_keywords: string[];
  needs_semantic_review: boolean;
  layer_source: 'rule' | 'llm' | 'hybrid';
  rationale: string;
}

export interface PatientProfile {
  stated_context: string[];
  main_concerns: string[];
  functional_impacts: string[];
  support_context: string[];
  working_observations: string[];
}

export type SlotStatus = 'unknown' | 'partial' | 'sufficient';
export type PolicyAction =
  | 'crisis_intercept'
  | 'boundary_refusal'
  | 'clarify_slot'
  | 'advance_slot'
  | 'cbt_grounding'
  | 'closure_report'
  | 'already_ended';

export interface EvidenceSlot {
  name: string;
  status: SlotStatus;
  evidence: string[];
  missing_aspects: string[];
  turns_spent: number;
}

export interface GraphTraceStep {
  node: string;
  decision: string;
  detail: string;
  latency_ms: number;
}

export interface OutputGuardResult {
  passed: boolean;
  action: 'pass' | 'sanitized' | 'replaced';
  violations: string[];
}

export interface ConversationTopicState {
  stage: TopicStage;
  warmup_turns: number;
  warmup_completed: boolean;
  planned_topics: string[];
  covered_topics: string[];
  observed_topics: string[];
  current_topic: string | null;
  current_topic_turns: number;
  peak_risk: RiskLevel;
  last_turn_risk: RiskLevel;
  patient_profile: PatientProfile;
  evidence_slots: Record<string, EvidenceSlot>;
  last_policy_action: PolicyAction | null;
  session_status: SessionStatus;
  stop_reason: StopReason | null;
  closure_summary: string | null;
}

export interface RagSource {
  source: string | null;
  section: string | null;
  type: string | null;
  rank: number | null;
  char_count: number | null;
  score: number | null;
}

export interface RagContext {
  enabled: boolean;
  status: string;
  query: string | null;
  total_chunks_returned: number;
  total_chars: number;
  max_chars_limit: number;
  sources: RagSource[];
  note: string;
}

export interface DialogueTechnicalState {
  model_backend: 'deepseek' | 'fallback' | null;
  evaluator_status: 'ok' | 'bypassed' | 'fallback' | 'error';
  policy_action: PolicyAction | null;
  graph_trace: GraphTraceStep[];
  output_guard: OutputGuardResult;
  rag_context: RagContext;
  safety_notice: SafetyNotice | null;
  last_turn_risk: RiskAssessment | null;
}

export interface MonitorResponse {
  username: string;
  conversation_id: number;
  title: string;
  messages: ConversationMessage[];
  risk: RiskAssessment;
  peak_risk: RiskLevel;
  patient_profile: PatientProfile;
  remaining_topics: string[];
  topic_state: ConversationTopicState;
  technical_state: DialogueTechnicalState;
  created_at: string;
  updated_at: string;
}

export interface AdminMonitorResponse {
  conversations: MonitorResponse[];
}

export interface AdminCloseResponse {
  conversation_id: number;
  session_status: SessionStatus;
  stop_reason: StopReason;
}

export interface AdminUserItem {
  id: number;
  username: string;
  role: UserRole;
  consent_version: string | null;
  consent_at: string | null;
  created_at: string;
  session_count: number;
  last_active_at: string | null;
}

export interface AdminUsersResponse {
  users: AdminUserItem[];
}

export interface AdminDashboardResponse {
  total_users: number;
  total_conversations: number;
  active_conversations: number;
  high_risk_conversations: number;
  total_user_turns: number;
  model_configured: boolean;
  model_name: string;
  rag_ready: boolean;
  rag_chunk_count: number;
  recent_conversations: MonitorResponse[];
}
