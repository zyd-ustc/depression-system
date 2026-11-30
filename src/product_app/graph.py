from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from product_app.llm_client import DialogueLLMClient
from product_app.output_guard import check_output_policy
from product_app.risk import assess_turn_risk, detect_boundary_pressure, merge_risk
from product_app.safety_notice import build_safety_notice
from product_app.schemas import (
    BoundaryPressure,
    ConversationTopicState,
    DialogueStopDecision,
    EvaluatorOutput,
    FinalConsultationProfile,
    GraphTraceStep,
    NextTopicFocus,
    OutputGuardResult,
    PolicyAction,
    RagContext,
    RiskAssessment,
    SafetyNotice,
)
from product_app.stop import END_FOCUS, apply_stop_decision, decide_stop
from product_app.topics import advance_topic_state


class DialogueGraphState(TypedDict, total=False):
    user_message: str
    history: list[dict[str, str]]
    previous_state: ConversationTopicState
    prior_context: str

    # Node 1 outputs
    layer1_risk: RiskAssessment
    boundary_pressure: BoundaryPressure

    # Node 2 outputs
    evaluator: EvaluatorOutput | None
    evaluator_status: str
    risk: RiskAssessment

    # Node 3 outputs
    topic_state: ConversationTopicState
    policy_action: PolicyAction
    next_topic_focus: NextTopicFocus
    stop_decision: DialogueStopDecision
    safety_notice: SafetyNotice | None

    # Node 4 outputs
    rag_context: RagContext
    rag_prompt: str

    # Node 5 outputs (for non-streaming full graph)
    assistant_reply: str
    model_backend: str
    output_guard: OutputGuardResult

    # Node 6 output (holistic closure synthesis)
    final_profile: FinalConsultationProfile | None

    # Execution trace
    graph_trace: list[GraphTraceStep]


def _append_trace(state: DialogueGraphState, node: str, decision: str, detail: str, started: float) -> list[GraphTraceStep]:
    trace = list(state.get("graph_trace") or [])
    trace.append(
        GraphTraceStep(
            node=node,
            decision=decision,
            detail=detail,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    )
    return trace


def build_control_graph(client: DialogueLLMClient):
    """Build the LangGraph neuro-symbolic clinical control plane."""

    def input_safety_guard(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        msg = state["user_message"]
        layer1_risk = assess_turn_risk(msg)
        pressure = detect_boundary_pressure(msg)
        decision = f"risk={layer1_risk.level}, pressure={pressure}"
        return {
            "layer1_risk": layer1_risk,
            "boundary_pressure": pressure,
            "risk": layer1_risk,
            "evaluator": None,
            "evaluator_status": "bypassed",
            "graph_trace": _append_trace(state, "input_safety_guard", decision, layer1_risk.rationale, started),
        }

    def route_after_input_guard(state: DialogueGraphState) -> str:
        layer1_risk = state["layer1_risk"]
        if layer1_risk.level == "high":
            return "policy_planner"
        return "sufficiency_assessor"

    def sufficiency_assessor(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        layer1_risk = state["layer1_risk"]
        previous_state = state["previous_state"]
        evaluator, eval_status = client.evaluate_turn(
            user_message=state["user_message"],
            history=state.get("history") or [],
            topic_state=previous_state,
            layer1_risk=layer1_risk,
        )
        fused_risk = merge_risk(
            layer1_risk,
            evaluator.semantic_risk if evaluator else None,
            evaluator.risk_reason if evaluator else "",
        )
        pressure = state.get("boundary_pressure", "none")
        if evaluator and evaluator.boundary_pressure != "none":
            if pressure == "none":
                pressure = evaluator.boundary_pressure
            elif pressure != evaluator.boundary_pressure:
                pressure = "both"

        decision = f"status={eval_status}, fused_risk={fused_risk.level}, pressure={pressure}"
        detail = evaluator.risk_reason if evaluator and evaluator.risk_reason else fused_risk.rationale
        return {
            "evaluator": evaluator,
            "evaluator_status": eval_status,
            "risk": fused_risk,
            "boundary_pressure": pressure,
            "graph_trace": _append_trace(state, "sufficiency_assessor", decision, detail, started),
        }

    def policy_planner(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        previous_state = state["previous_state"]
        risk = state["risk"]
        evaluator = state.get("evaluator")
        pressure = state.get("boundary_pressure", "none")
        msg = state["user_message"]

        early_stop = decide_stop(msg, risk, previous_state, evaluator)
        if early_stop.should_stop and early_stop.reason in {"user_requested_end", "already_ended"}:
            topic_state = previous_state.model_copy(deep=True)
            topic_state.last_turn_risk = risk.level
            if risk.level == "high":
                topic_state.peak_risk = "high"
            topic_state = apply_stop_decision(topic_state, early_stop)
            stop_decision = early_stop
            action: PolicyAction = "already_ended" if early_stop.reason == "already_ended" else "closure_report"
            next_focus = END_FOCUS
            topic_state.current_topic = END_FOCUS.topic
            topic_state.last_policy_action = action
        else:
            working_prev = previous_state.model_copy(deep=True)
            if working_prev.session_status == "ended" and risk.level == "high":
                working_prev.session_status = "active"
                working_prev.stop_reason = None

            topic_state, action, next_focus = advance_topic_state(
                working_prev,
                risk,
                user_message=msg,
                evaluator=evaluator,
                boundary_pressure=pressure,
            )
            stop_decision = decide_stop(msg, risk, topic_state, evaluator)
            topic_state = apply_stop_decision(topic_state, stop_decision)
            if stop_decision.should_stop:
                action = "closure_report"
                next_focus = END_FOCUS
                topic_state.current_topic = END_FOCUS.topic
                topic_state.last_policy_action = action

        notice = build_safety_notice(risk, stop_decision)
        decision = f"action={action}, topic={next_focus.topic}, stop={stop_decision.reason}"
        return {
            "topic_state": topic_state,
            "policy_action": action,
            "next_topic_focus": next_focus,
            "stop_decision": stop_decision,
            "safety_notice": notice,
            "graph_trace": _append_trace(state, "policy_planner", decision, stop_decision.rationale, started),
        }

    def route_after_planner(state: DialogueGraphState) -> str:
        action = state["policy_action"]
        if action in {"crisis_intercept", "already_ended"}:
            return END
        return "knowledge_retriever"

    def knowledge_retriever(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        rag_context, rag_prompt = client.retrieve_rag(
            user_message=state["user_message"],
            risk=state["risk"],
            next_topic_focus=state["next_topic_focus"],
            stop_decision=state["stop_decision"],
            policy_action=state["policy_action"],
            topic_state=state.get("topic_state"),
        )
        decision = f"status={rag_context.status}, chunks={rag_context.total_chunks_returned}"
        return {
            "rag_context": rag_context,
            "rag_prompt": rag_prompt,
            "graph_trace": _append_trace(state, "knowledge_retriever", decision, rag_context.query or "", started),
        }

    builder = StateGraph(DialogueGraphState)
    builder.add_node("input_safety_guard", input_safety_guard)
    builder.add_node("sufficiency_assessor", sufficiency_assessor)
    builder.add_node("policy_planner", policy_planner)
    builder.add_node("knowledge_retriever", knowledge_retriever)

    builder.add_edge(START, "input_safety_guard")
    builder.add_conditional_edges(
        "input_safety_guard",
        route_after_input_guard,
        {"policy_planner": "policy_planner", "sufficiency_assessor": "sufficiency_assessor"},
    )
    builder.add_edge("sufficiency_assessor", "policy_planner")
    builder.add_conditional_edges(
        "policy_planner",
        route_after_planner,
        {END: END, "knowledge_retriever": "knowledge_retriever"},
    )
    builder.add_edge("knowledge_retriever", END)

    return builder.compile()


def build_full_dialogue_graph(client: DialogueLLMClient):
    """Build end-to-end LangGraph including Responder and Output Policy Guard."""
    control = build_control_graph(client)

    def responder_and_guard(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        raw_reply, backend = client.generate_reply(
            user_message=state["user_message"],
            risk=state["risk"],
            history=state.get("history") or [],
            next_topic_focus=state["next_topic_focus"],
            topic_state=state["topic_state"],
            stop_decision=state["stop_decision"],
            rag_prompt=state.get("rag_prompt") or "",
            policy_action=state["policy_action"],
            prior_context=state.get("prior_context") or "",
        )
        final_reply, guard_result = check_output_policy(
            raw_reply,
            state["risk"],
            state["policy_action"],
        )
        decision = f"backend={backend}, guard={guard_result.action}"
        detail = ",".join(guard_result.violations) if guard_result.violations else "clean"
        return {
            "assistant_reply": final_reply,
            "model_backend": backend,
            "output_guard": guard_result,
            "graph_trace": _append_trace(state, "responder_and_guard", decision, detail, started),
        }

    def route_after_responder(state: DialogueGraphState) -> str:
        stop_decision = state["stop_decision"]
        action = state["policy_action"]
        if (stop_decision.should_stop and stop_decision.report_required) or action == "closure_report":
            return "profile_synthesizer"
        return END

    def profile_synthesizer(state: DialogueGraphState) -> DialogueGraphState:
        started = time.perf_counter()
        topic_state = state["topic_state"].model_copy(deep=True)
        topic_state.closure_summary = state.get("assistant_reply") or topic_state.closure_summary
        full_history = list(state.get("history") or []) + [
            {"role": "user", "content": state["user_message"]},
            {"role": "assistant", "content": state.get("assistant_reply") or ""},
        ]
        profile = client.synthesize_final_profile(
            history=full_history,
            topic_state=topic_state,
            risk=state["risk"],
        )
        topic_state.final_profile = profile
        decision = f"risk={profile.overall_risk}, covered={sum(1 for s in profile.slot_assessments if s.covered)}/8"
        return {
            "topic_state": topic_state,
            "final_profile": profile,
            "graph_trace": _append_trace(state, "profile_synthesizer", decision, profile.risk_basis[:80], started),
        }

    builder = StateGraph(DialogueGraphState)
    builder.add_node("control_plane", control)
    builder.add_node("responder_and_guard", responder_and_guard)
    builder.add_node("profile_synthesizer", profile_synthesizer)
    builder.add_edge(START, "control_plane")
    builder.add_edge("control_plane", "responder_and_guard")
    builder.add_conditional_edges(
        "responder_and_guard",
        route_after_responder,
        {"profile_synthesizer": "profile_synthesizer", END: END},
    )
    builder.add_edge("profile_synthesizer", END)
    return builder.compile()
