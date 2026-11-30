import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from product_app.config import settings, validate_production_settings
from product_app.db import get_conn, init_db, row_to_dict, utc_now
from product_app.graph import build_control_graph
from product_app.llm_client import DialogueLLMClient
from product_app.mini_rag import get_mini_rag
from product_app.output_guard import check_output_policy
from product_app.risk import route_for_level
from product_app.schemas import (
    AdminCloseRequest,
    AdminCloseResponse,
    AdminDashboardResponse,
    AdminMonitorResponse,
    AdminUserItem,
    AdminUsersResponse,
    AuthResponse,
    ChatRequest,
    ChatResponse,
    ConsentRequest,
    ConsentResponse,
    ConversationDetailResponse,
    ConversationListItem,
    ConversationMessage,
    ConversationTopicState,
    DialogueStopDecision,
    DialogueTechnicalState,
    GraphTraceStep,
    LoginRequest,
    MonitorResponse,
    NextTopicFocus,
    OutputGuardResult,
    PolicyAction,
    RagContext,
    RiskAssessment,
    SafetyNotice,
    UserRiskView,
    UserTopicView,
)
from product_app.security import (
    hash_password,
    make_auth_token,
    read_auth_token,
    verify_admin_password,
    verify_password,
)
from product_app.topics import WARMUP_MAX_TURNS, default_topic_state, dump_topic_state, parse_topic_state

model_client = DialogueLLMClient()
control_graph = build_control_graph(model_client)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    validate_production_settings()
    init_db()
    if settings.MINI_RAG_ENABLED:
        get_mini_rag().ensure_index()
    yield


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)


def _current_user(authorization: str = Header(default="")) -> dict:
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")
    token = authorization.removeprefix("Bearer ").strip()
    payload = read_auth_token(token, settings.APP_SECRET)
    if payload is None:
        raise HTTPException(status_code=401, detail="invalid_or_expired_token")

    role = payload.get("role") or "user"
    if role == "admin":
        if payload.get("username") != settings.ADMIN_USERNAME:
            raise HTTPException(status_code=401, detail="invalid_admin_token")
        return {
            "id": 0,
            "username": settings.ADMIN_USERNAME,
            "role": "admin",
            "consent_version": settings.CONSENT_VERSION,
            "consent_at": utc_now(),
        }

    with get_conn() as conn:
        user = row_to_dict(conn.execute("SELECT * FROM users WHERE id = ?", (int(payload["uid"]),)).fetchone())
    if user is None or user["username"] != payload.get("username"):
        raise HTTPException(status_code=401, detail="user_not_found")
    user["role"] = "user"
    return user


def _is_admin(user: dict) -> bool:
    return user.get("role") == "admin"


def _require_admin(user: dict) -> None:
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="admin_required")


def _consent_required(user: dict) -> bool:
    if _is_admin(user):
        return False
    return user.get("consent_version") != settings.CONSENT_VERSION or not user.get("consent_at")


def _auth_response(token: str, user: dict) -> AuthResponse:
    return AuthResponse(
        token=token,
        username=user["username"],
        role=user.get("role", "user"),
        consent_required=_consent_required(user),
        consent_version=settings.CONSENT_VERSION,
    )


def _token_for_user(user: dict) -> str:
    return make_auth_token(
        user_id=int(user["id"]),
        username=user["username"],
        role=user.get("role", "user"),
        secret=settings.APP_SECRET,
        expire_hours=settings.TOKEN_EXPIRE_HOURS,
    )


@app.get("/api/health")
def health() -> dict:
    rag_stats = get_mini_rag().get_index_stats() if settings.MINI_RAG_ENABLED else {"ready": False, "chunk_count": 0}
    return {
        "status": "ok",
        "model_configured": model_client.is_available,
        "model_provider": model_client.provider_name,
        "model_name": model_client.model_name,
        "rag_ready": rag_stats["ready"],
    }


@app.post("/api/auth/register", response_model=AuthResponse)
def register(payload: LoginRequest) -> AuthResponse:
    username = payload.username.strip()
    if not username:
        raise HTTPException(status_code=400, detail="empty_username")
    if username == settings.ADMIN_USERNAME:
        raise HTTPException(status_code=409, detail="username_reserved")
    with get_conn() as conn:
        try:
            conn.execute(
                "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, hash_password(payload.password), utc_now()),
            )
            user = row_to_dict(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())
        except Exception as exc:  # noqa: BLE001
            if "UNIQUE" in str(exc).upper():
                raise HTTPException(status_code=409, detail="username_exists") from exc
            raise
    assert user is not None
    user["role"] = "user"
    return _auth_response(_token_for_user(user), user)


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest) -> AuthResponse:
    username = payload.username.strip()
    if username == settings.ADMIN_USERNAME and verify_admin_password(payload.password, settings.ADMIN_PASSWORD):
        admin_user = {
            "id": 0,
            "username": username,
            "role": "admin",
            "consent_version": settings.CONSENT_VERSION,
            "consent_at": utc_now(),
        }
        return _auth_response(_token_for_user(admin_user), admin_user)

    with get_conn() as conn:
        user = row_to_dict(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())
    if user is None or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="invalid_credentials")
    user["role"] = "user"
    return _auth_response(_token_for_user(user), user)


@app.get("/api/me", response_model=AuthResponse)
def me(user: dict = Depends(_current_user), authorization: str = Header(default="")) -> AuthResponse:
    token = authorization.removeprefix("Bearer ").strip()
    return _auth_response(token, user)


@app.post("/api/consent", response_model=ConsentResponse)
def accept_consent(payload: ConsentRequest, user: dict = Depends(_current_user)) -> ConsentResponse:
    if not payload.accepted:
        raise HTTPException(status_code=400, detail="consent_required")
    consent_at = utc_now()
    if not _is_admin(user):
        with get_conn() as conn:
            cursor = conn.execute(
                "UPDATE users SET consent_version = ?, consent_at = ? WHERE id = ?",
                (settings.CONSENT_VERSION, consent_at, int(user["id"])),
            )
            if cursor.rowcount == 0:
                raise HTTPException(status_code=404, detail="user_not_found")
    token = _token_for_user(user)
    return ConsentResponse(accepted=True, consent_version=settings.CONSENT_VERSION, token=token)


def _derive_title(message: str) -> str:
    clean = " ".join(message.strip().split())
    if not clean:
        return "新会话"
    return clean if len(clean) <= 18 else clean[:18] + "…"


def _create_conversation(user_id: int, first_message: str) -> dict:
    with get_conn() as conn:
        now = utc_now()
        title = _derive_title(first_message)
        initial_topic_state = dump_topic_state(default_topic_state())
        cursor = conn.execute(
            "INSERT INTO conversations(user_id, title, topic_state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, title, initial_topic_state, now, now),
        )
        return {"id": int(cursor.lastrowid), "title": title, "topic_state": initial_topic_state}


def _get_or_create_conversation(user_id: int, conversation_id: int | None, message: str) -> dict:
    if conversation_id is None:
        return _create_conversation(user_id, message)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, title, topic_state FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="conversation_not_found")
    return row_to_dict(row)  # type: ignore[return-value]


def _conversation_messages(conversation_id: int, limit: int | None = None) -> list[dict]:
    limit_clause = "LIMIT ?" if limit is not None else ""
    params: tuple[int, ...] = (conversation_id, limit) if limit is not None else (conversation_id,)
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT role, content, risk_level, created_at, metadata_json
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC {limit_clause}
            """,
            params,
        ).fetchall()
    return [row_to_dict(row) for row in reversed(rows)]


def _user_topic_view(state: ConversationTopicState) -> UserTopicView:
    return UserTopicView(
        stage=state.stage,
        warmup_turns=state.warmup_turns,
        max_warmup_turns=WARMUP_MAX_TURNS,
        current_topic=state.current_topic,
        covered_topics=state.covered_topics,
        session_status=state.session_status,
        stop_reason=state.stop_reason,
    )


def _user_risk_view(level: str) -> UserRiskView:
    valid_level = level if level in {"low", "medium", "high"} else "low"
    return UserRiskView(level=valid_level, route=route_for_level(valid_level))  # type: ignore[arg-type]


@dataclass
class PreparedTurn:
    conversation_id: int
    user_message: str
    history: list[dict[str, str]]
    risk: RiskAssessment
    topic_state: ConversationTopicState
    policy_action: PolicyAction
    next_topic_focus: NextTopicFocus
    stop_decision: DialogueStopDecision
    safety_notice: SafetyNotice | None
    rag_context: RagContext
    rag_prompt: str
    evaluator_status: str
    graph_trace: list[GraphTraceStep]


def _prepare_turn(user: dict, message: str, conversation_id: int | None) -> PreparedTurn:
    conversation = _get_or_create_conversation(int(user["id"]), conversation_id, message)
    conv_id = int(conversation["id"])
    previous_state = parse_topic_state(conversation.get("topic_state"))
    raw_messages = _conversation_messages(conv_id)
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in raw_messages
        if item.get("role") in {"user", "assistant"}
    ]

    result = control_graph.invoke(
        {
            "user_message": message,
            "history": history,
            "previous_state": previous_state,
            "graph_trace": [],
        }
    )

    rag_context = result.get("rag_context") or RagContext(
        enabled=settings.MINI_RAG_ENABLED,
        status="bypassed",
        max_chars_limit=settings.MINI_RAG_MAX_CHARS,
    )
    return PreparedTurn(
        conversation_id=conv_id,
        user_message=message,
        history=history,
        risk=result["risk"],
        topic_state=result["topic_state"],
        policy_action=result["policy_action"],
        next_topic_focus=result["next_topic_focus"],
        stop_decision=result["stop_decision"],
        safety_notice=result.get("safety_notice"),
        rag_context=rag_context,
        rag_prompt=result.get("rag_prompt") or "",
        evaluator_status=result.get("evaluator_status") or "bypassed",
        graph_trace=list(result.get("graph_trace") or []),
    )


def _persist_turn(
    prepared: PreparedTurn,
    assistant_reply: str,
    model_backend: str,
    output_guard: OutputGuardResult,
) -> None:
    if (prepared.stop_decision.should_stop and prepared.stop_decision.report_required) or prepared.policy_action == "closure_report":
        prepared.topic_state.closure_summary = assistant_reply
        if prepared.topic_state.final_profile is None:
            full_history = list(prepared.history) + [
                {"role": "user", "content": prepared.user_message},
                {"role": "assistant", "content": assistant_reply},
            ]
            prepared.topic_state.final_profile = model_client.synthesize_final_profile(
                history=full_history,
                topic_state=prepared.topic_state,
                risk=prepared.risk,
            )

    technical_state = DialogueTechnicalState(
        model_backend=model_backend,  # type: ignore[arg-type]
        evaluator_status=prepared.evaluator_status,  # type: ignore[arg-type]
        policy_action=prepared.policy_action,
        graph_trace=prepared.graph_trace,
        output_guard=output_guard,
        rag_context=prepared.rag_context,
        safety_notice=prepared.safety_notice,
        last_turn_risk=prepared.risk,
    )
    with get_conn() as conn:
        now = utc_now()
        conn.execute(
            "INSERT INTO messages(conversation_id, role, content, risk_level, created_at) VALUES (?, ?, ?, ?, ?)",
            (prepared.conversation_id, "user", prepared.user_message, prepared.risk.level, now),
        )
        conn.execute(
            """
            INSERT INTO messages(conversation_id, role, content, risk_level, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                prepared.conversation_id,
                "assistant",
                assistant_reply,
                prepared.risk.level,
                now,
                json.dumps(technical_state.model_dump(), ensure_ascii=False),
            ),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ?, topic_state = ? WHERE id = ?",
            (now, dump_topic_state(prepared.topic_state), prepared.conversation_id),
        )


def _validate_chat_user(user: dict) -> None:
    if _is_admin(user):
        raise HTTPException(status_code=403, detail="admin_cannot_chat")
    if _consent_required(user):
        raise HTTPException(status_code=403, detail="consent_required")


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, user: dict = Depends(_current_user)) -> ChatResponse:
    _validate_chat_user(user)
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="empty_message")

    prepared = _prepare_turn(user, message, payload.conversation_id)
    raw_reply, backend = model_client.generate_reply(
        user_message=prepared.user_message,
        risk=prepared.risk,
        history=prepared.history,
        next_topic_focus=prepared.next_topic_focus,
        topic_state=prepared.topic_state,
        stop_decision=prepared.stop_decision,
        rag_prompt=prepared.rag_prompt,
        policy_action=prepared.policy_action,
    )
    final_reply, guard_result = check_output_policy(raw_reply, prepared.risk, prepared.policy_action)
    prepared.graph_trace.append(
        GraphTraceStep(
            node="output_policy_guard",
            decision=guard_result.action,
            detail=",".join(guard_result.violations) if guard_result.violations else "clean",
        )
    )
    _persist_turn(prepared, final_reply, backend, guard_result)

    return ChatResponse(
        conversation_id=prepared.conversation_id,
        assistant_reply=final_reply,
        safety_notice=prepared.safety_notice,
        risk=_user_risk_view(prepared.risk.level),
        topic=_user_topic_view(prepared.topic_state),
        session_status=prepared.topic_state.session_status,
        model_backend=backend,  # type: ignore[arg-type]
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest, user: dict = Depends(_current_user)) -> StreamingResponse:
    _validate_chat_user(user)
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="empty_message")

    prepared = _prepare_turn(user, message, payload.conversation_id)
    token_iter, backend = model_client.stream_reply(
        user_message=prepared.user_message,
        risk=prepared.risk,
        history=prepared.history,
        next_topic_focus=prepared.next_topic_focus,
        topic_state=prepared.topic_state,
        stop_decision=prepared.stop_decision,
        rag_prompt=prepared.rag_prompt,
        policy_action=prepared.policy_action,
    )

    def _event_generator() -> Iterator[str]:
        yield _sse_event(
            "meta",
            {
                "conversation_id": prepared.conversation_id,
                "risk": _user_risk_view(prepared.risk.level).model_dump(),
                "topic": _user_topic_view(prepared.topic_state).model_dump(),
                "safety_notice": prepared.safety_notice.model_dump() if prepared.safety_notice else None,
                "model_backend": backend,
            },
        )
        buffer_before_emit = prepared.risk.level == "high" or prepared.policy_action in {
            "crisis_intercept", "boundary_refusal",
        }
        chunks: list[str] = []
        try:
            for piece in token_iter:
                chunks.append(piece)
                if not buffer_before_emit:
                    yield _sse_event("delta", {"text": piece})
            raw_reply = "".join(chunks).strip()
            final_reply, guard_result = check_output_policy(raw_reply, prepared.risk, prepared.policy_action)
            if buffer_before_emit:
                for idx in range(0, len(final_reply), 18):
                    yield _sse_event("delta", {"text": final_reply[idx : idx + 18]})
            prepared.graph_trace.append(
                GraphTraceStep(
                    node="output_policy_guard",
                    decision=guard_result.action,
                    detail=",".join(guard_result.violations) if guard_result.violations else "clean",
                )
            )
            _persist_turn(prepared, final_reply, backend, guard_result)
            done_payload = ChatResponse(
                conversation_id=prepared.conversation_id,
                assistant_reply=final_reply,
                safety_notice=prepared.safety_notice,
                risk=_user_risk_view(prepared.risk.level),
                topic=_user_topic_view(prepared.topic_state),
                session_status=prepared.topic_state.session_status,
                model_backend=backend,  # type: ignore[arg-type]
            )
            yield _sse_event("done", done_payload.model_dump())
        except Exception as exc:  # noqa: BLE001
            yield _sse_event("error", {"detail": str(exc)})

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _latest_technical_state(messages: list[dict]) -> DialogueTechnicalState:
    for item in reversed(messages):
        if item.get("role") != "assistant":
            continue
        raw = item.get("metadata_json")
        if not raw:
            continue
        try:
            return DialogueTechnicalState.model_validate_json(raw)
        except Exception:
            continue
    return DialogueTechnicalState()


def _build_conversation_detail(conv_row: dict) -> ConversationDetailResponse:
    conv_id = int(conv_row["id"])
    state = parse_topic_state(conv_row.get("topic_state"))
    raw_messages = _conversation_messages(conv_id)
    technical = _latest_technical_state(raw_messages)
    messages = [
        ConversationMessage(
            role=item["role"],
            content=item["content"],
            risk_level=item.get("risk_level"),
            created_at=item["created_at"],
        )
        for item in raw_messages
    ]
    return ConversationDetailResponse(
        id=conv_id,
        title=conv_row.get("title") or "新会话",
        messages=messages,
        risk=_user_risk_view(state.last_turn_risk),
        topic=_user_topic_view(state),
        safety_notice=technical.safety_notice,
        summary_text=state.closure_summary,
        final_profile=state.final_profile,
    )


@app.get("/api/conversations", response_model=list[ConversationListItem])
def list_conversations(user: dict = Depends(_current_user)) -> list[ConversationListItem]:
    _validate_chat_user(user)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                c.id,
                c.title,
                c.topic_state,
                c.created_at,
                c.updated_at,
                COUNT(CASE WHEN m.role = 'user' THEN 1 END) AS turn_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            WHERE c.user_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.id DESC
            """,
            (int(user["id"]),),
        ).fetchall()

    items: list[ConversationListItem] = []
    for row in rows:
        state = parse_topic_state(row["topic_state"])
        items.append(
            ConversationListItem(
                id=int(row["id"]),
                title=row["title"] or "新会话",
                stage=state.stage,
                session_status=state.session_status,
                peak_risk=state.peak_risk,
                turn_count=int(row["turn_count"] or 0),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
        )
    return items


@app.get("/api/conversations/latest", response_model=ConversationDetailResponse)
def latest_conversation(user: dict = Depends(_current_user)) -> ConversationDetailResponse:
    _validate_chat_user(user)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, title, topic_state FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
            (int(user["id"]),),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="no_conversations")
    return _build_conversation_detail(row_to_dict(row))  # type: ignore[arg-type]


@app.get("/api/conversations/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation_detail(conversation_id: int, user: dict = Depends(_current_user)) -> ConversationDetailResponse:
    _validate_chat_user(user)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, title, topic_state FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, int(user["id"])),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="conversation_not_found")
    return _build_conversation_detail(row_to_dict(row))  # type: ignore[arg-type]


def _build_monitor_item(row: dict) -> MonitorResponse:
    conv_id = int(row["id"])
    topic_state = parse_topic_state(row.get("topic_state"))
    raw_messages = _conversation_messages(conv_id)
    technical = _latest_technical_state(raw_messages)
    covered = set(topic_state.covered_topics)
    remaining = [topic for topic in topic_state.planned_topics if topic not in covered]
    risk = technical.last_turn_risk or RiskAssessment(
        level=topic_state.last_turn_risk,
        route=route_for_level(topic_state.last_turn_risk),
        layer_source="rule",
        rationale="历史状态记录",
    )
    messages = [
        ConversationMessage(
            role=item["role"],
            content=item["content"],
            risk_level=item.get("risk_level"),
            created_at=item["created_at"],
        )
        for item in raw_messages
    ]
    return MonitorResponse(
        username=row["username"],
        conversation_id=conv_id,
        title=row.get("title") or "新会话",
        messages=messages,
        risk=risk,
        peak_risk=topic_state.peak_risk,
        patient_profile=topic_state.patient_profile,
        remaining_topics=remaining,
        topic_state=topic_state,
        technical_state=technical,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _fetch_all_monitor_rows(limit: int | None = None) -> list[dict]:
    limit_sql = "LIMIT ?" if limit is not None else ""
    params = (limit,) if limit is not None else ()
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT c.id, c.user_id, c.title, c.topic_state, c.created_at, c.updated_at, u.username
            FROM conversations c
            JOIN users u ON u.id = c.user_id
            ORDER BY c.updated_at DESC, c.id DESC
            {limit_sql}
            """,
            params,
        ).fetchall()
    return [row_to_dict(row) for row in rows]  # type: ignore[misc]


@app.get("/api/admin/monitor", response_model=AdminMonitorResponse)
def admin_monitor(user: dict = Depends(_current_user)) -> AdminMonitorResponse:
    _require_admin(user)
    items = [_build_monitor_item(row) for row in _fetch_all_monitor_rows()]
    return AdminMonitorResponse(conversations=items)


@app.get("/api/admin/dashboard", response_model=AdminDashboardResponse)
def admin_dashboard(user: dict = Depends(_current_user)) -> AdminDashboardResponse:
    _require_admin(user)
    with get_conn() as conn:
        total_users = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
        total_user_turns = int(conn.execute("SELECT COUNT(*) FROM messages WHERE role = 'user'").fetchone()[0])

    all_items = [_build_monitor_item(row) for row in _fetch_all_monitor_rows()]
    active_count = sum(1 for item in all_items if item.topic_state.session_status == "active")
    high_risk_count = sum(1 for item in all_items if item.peak_risk == "high" or item.risk.level == "high")
    rag_stats = get_mini_rag().get_index_stats() if settings.MINI_RAG_ENABLED else {"ready": False, "chunk_count": 0}

    return AdminDashboardResponse(
        total_users=total_users,
        total_conversations=len(all_items),
        active_conversations=active_count,
        high_risk_conversations=high_risk_count,
        total_user_turns=total_user_turns,
        model_configured=model_client.is_available,
        model_name=model_client.model_name,
        rag_ready=rag_stats["ready"],
        rag_chunk_count=rag_stats["chunk_count"],
        recent_conversations=all_items[:6],
    )


@app.post("/api/admin/conversations/{conversation_id}/close", response_model=AdminCloseResponse)
def admin_force_close_conversation(
    conversation_id: int,
    payload: AdminCloseRequest,
    user: dict = Depends(_current_user),
) -> AdminCloseResponse:
    _require_admin(user)
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, topic_state FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="conversation_not_found")

        state = parse_topic_state(row["topic_state"])
        state.session_status = "ended"
        state.stop_reason = "admin_forced_end"
        state.current_topic = "管理员介入收束"
        now = utc_now()

        notice_text = f"[安全介入] {payload.reason.strip()} 如当前需要即时支持，请拨打全国心理援助热线 12356 或联系线下专业人员。"
        conn.execute(
            "INSERT INTO messages(conversation_id, role, content, risk_level, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, "system", notice_text, state.last_turn_risk, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ?, topic_state = ? WHERE id = ?",
            (now, dump_topic_state(state), conversation_id),
        )

    return AdminCloseResponse(
        conversation_id=conversation_id,
        session_status=state.session_status,
        stop_reason="admin_forced_end",
    )


@app.get("/api/admin/users", response_model=AdminUsersResponse)
def admin_users(user: dict = Depends(_current_user)) -> AdminUsersResponse:
    _require_admin(user)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                u.id,
                u.username,
                u.consent_version,
                u.consent_at,
                u.created_at,
                COUNT(c.id) AS session_count,
                MAX(c.updated_at) AS last_active_at
            FROM users u
            LEFT JOIN conversations c ON c.user_id = u.id
            GROUP BY u.id
            ORDER BY u.id DESC
            """
        ).fetchall()

    users = [
        AdminUserItem(
            id=int(row["id"]),
            username=row["username"],
            role="user",
            consent_version=row["consent_version"],
            consent_at=row["consent_at"],
            created_at=row["created_at"],
            session_count=int(row["session_count"] or 0),
            last_active_at=row["last_active_at"],
        )
        for row in rows
    ]
    return AdminUsersResponse(users=users)
