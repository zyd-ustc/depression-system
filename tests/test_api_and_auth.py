from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from product_app.config import settings  # noqa: E402
from product_app.main import app  # noqa: E402
from product_app.security import make_auth_token  # noqa: E402


def _setup_test_db(tmp_path: Path, monkeypatch) -> Path:
    db_path = tmp_path / "test_app.sqlite3"
    kb_path = tmp_path / "test_kb.db"
    monkeypatch.setattr(settings, "DATABASE_URL", str(db_path))
    monkeypatch.setattr(settings, "MINI_RAG_DB_PATH", str(kb_path))
    monkeypatch.setattr(settings, "APP_SECRET", "test-secret-key-for-pytest-only-12345")
    return db_path


def _register_and_consent(client: TestClient, username: str, password: str = "pass123456") -> str:
    reg = client.post("/api/auth/register", json={"username": username, "password": password})
    assert reg.status_code == 200
    token = reg.json()["token"]
    assert reg.json()["consent_required"] is True

    # Before consent, chat is forbidden
    blocked = client.post(
        "/api/chat",
        json={"message": "你好"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert blocked.status_code == 403

    consent = client.post(
        "/api/consent",
        json={"accepted": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert consent.status_code == 200
    return consent.json()["token"]


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in raw.strip().split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line.slice(6).strip() if hasattr(line, "slice") else line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_full_user_flow_sse_desensitization_and_foreign_keys(tmp_path: Path, monkeypatch) -> None:
    db_path = _setup_test_db(tmp_path, monkeypatch)

    with TestClient(app) as client:
        token = _register_and_consent(client, "alice")
        headers = {"Authorization": f"Bearer {token}"}

        me_resp = client.get("/api/me", headers=headers)
        assert me_resp.status_code == 200
        assert me_resp.json()["consent_required"] is False

        # Synchronous chat response must not leak score / prompt_instruction / symptom_judgment
        chat_resp = client.post("/api/chat", json={"message": "最近工作压力很大，总睡不好"}, headers=headers)
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert "score" not in json.dumps(body)
        assert "prompt_instruction" not in json.dumps(body)
        assert "symptom_judgment" not in json.dumps(body)
        conv_id = body["conversation_id"]

        # SSE streaming chat in same conversation
        stream_resp = client.post(
            "/api/chat/stream",
            json={"message": "入睡大概要两个小时，白天也没精神", "conversation_id": conv_id},
            headers=headers,
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        events = _parse_sse(stream_resp.text)
        event_names = [name for name, _ in events]
        assert event_names[0] == "meta"
        assert "delta" in event_names
        assert event_names[-1] == "done"

        # Conversation list & detail
        list_resp = client.get("/api/conversations", headers=headers)
        assert list_resp.status_code == 200
        convs = list_resp.json()
        assert len(convs) == 1
        assert convs[0]["id"] == conv_id
        assert convs[0]["turn_count"] == 2

        detail_resp = client.get(f"/api/conversations/{conv_id}", headers=headers)
        assert detail_resp.status_code == 200
        assert len(detail_resp.json()["messages"]) == 4

        # Cross-user isolation
        bob_token = _register_and_consent(client, "bob")
        forbidden_detail = client.get(
            f"/api/conversations/{conv_id}",
            headers={"Authorization": f"Bearer {bob_token}"},
        )
        assert forbidden_detail.status_code == 404

    # Verify foreign key integrity in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        user_row = conn.execute("SELECT id FROM users WHERE username = 'alice'").fetchone()
        conv_row = conn.execute("SELECT user_id FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        assert user_row is not None and conv_row is not None
        assert user_row[0] == conv_row[0]


def test_expired_token_rejected(tmp_path: Path, monkeypatch) -> None:
    _setup_test_db(tmp_path, monkeypatch)
    with TestClient(app) as client:
        _register_and_consent(client, "charlie")
        real_time = time.time()
        monkeypatch.setattr("product_app.security.time.time", lambda: real_time - 7200)
        expired_token = make_auth_token(
            user_id=1,
            username="charlie",
            role="user",
            secret=settings.APP_SECRET,
            expire_hours=1,
        )
        monkeypatch.setattr("product_app.security.time.time", lambda: real_time)
        resp = client.get("/api/me", headers={"Authorization": f"Bearer {expired_token}"})
        assert resp.status_code == 401


def test_admin_endpoints_and_force_close(tmp_path: Path, monkeypatch) -> None:
    _setup_test_db(tmp_path, monkeypatch)
    with TestClient(app) as client:
        user_token = _register_and_consent(client, "patient1")
        user_headers = {"Authorization": f"Bearer {user_token}"}
        chat_res = client.post("/api/chat", json={"message": "最近心情很低落"}, headers=user_headers)
        conv_id = chat_res.json()["conversation_id"]

        # Regular user cannot access admin routes
        assert client.get("/api/admin/dashboard", headers=user_headers).status_code == 403
        assert client.get("/api/admin/users", headers=user_headers).status_code == 403
        assert client.get("/api/admin/monitor", headers=user_headers).status_code == 403
        assert client.post(
            f"/api/admin/conversations/{conv_id}/close",
            json={"reason": "test"},
            headers=user_headers,
        ).status_code == 403

        # Admin login
        admin_login = client.post(
            "/api/auth/login",
            json={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
        )
        assert admin_login.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['token']}"}

        dash = client.get("/api/admin/dashboard", headers=admin_headers)
        assert dash.status_code == 200
        assert dash.json()["total_users"] == 1
        assert dash.json()["total_conversations"] == 1
        assert dash.json()["active_conversations"] == 1

        users_res = client.get("/api/admin/users", headers=admin_headers)
        assert users_res.status_code == 200
        assert len(users_res.json()["users"]) == 1
        assert users_res.json()["users"][0]["username"] == "patient1"
        assert users_res.json()["users"][0]["session_count"] == 1

        close_res = client.post(
            f"/api/admin/conversations/{conv_id}/close",
            json={"reason": "管理员介入收束"},
            headers=admin_headers,
        )
        assert close_res.status_code == 200
        assert close_res.json()["session_status"] == "ended"
        assert close_res.json()["stop_reason"] == "admin_forced_end"

        # Verify subsequent normal message respects ended state, while high-risk still triggers urgent support
        after_close = client.post(
            "/api/chat",
            json={"message": "好的", "conversation_id": conv_id},
            headers=user_headers,
        )
        assert after_close.status_code == 200
        assert after_close.json()["topic"]["stop_reason"] == "already_ended"

        urgent_after_close = client.post(
            "/api/chat",
            json={"message": "我现在不想活了", "conversation_id": conv_id},
            headers=user_headers,
        )
        assert urgent_after_close.status_code == 200
        assert urgent_after_close.json()["risk"]["level"] == "high"
        assert urgent_after_close.json()["safety_notice"]["level"] == "urgent"
