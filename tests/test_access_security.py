"""Security boundaries that must hold before the AI service is exposed."""

import asyncio
import base64
import hashlib
import hmac
import json
import time

import pytest

from app.common import access


SECRET = "k" * 32


def ticket(*, purpose="interview", session_id="session-1", expiry=None):
    claims = {"owner_id": 12, "session_id": session_id, "purpose": purpose,
              "session_started_at": int(time.time()) - 30,
              "exp": expiry if expiry is not None else int(time.time()) + 300}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    signature = hmac.new(SECRET.encode(), body.encode("ascii"), hashlib.sha256).digest()
    return body + "." + base64.urlsafe_b64encode(signature).decode().rstrip("=")


def call(middleware, path, *, authorization=None, internal=None, query=b"", length=None):
    headers = []
    if authorization:
        headers.append((b"authorization", authorization.encode()))
    if internal:
        headers.append((b"x-internal-api-key", internal.encode()))
    if length is not None:
        headers.append((b"content-length", str(length).encode()))
    scope = {"type": "http", "path": path, "method": "POST", "headers": headers,
             "query_string": query, "state": {}}
    output = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        output.append(message)

    asyncio.run(middleware(scope, receive, send))
    return output[0]["status"]


def make_app(monkeypatch):
    monkeypatch.setattr(access.settings, "INTERNAL_API_KEY", SECRET)
    monkeypatch.setattr(access, "get_redis", lambda: None)

    async def endpoint(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    return access.AiAccessMiddleware(endpoint)


def test_ticket_signature_expiry_and_purpose(monkeypatch):
    app = make_app(monkeypatch)
    valid = ticket()
    assert call(app, "/mock-interview/voice-preview", authorization="Bearer " + valid) == 200
    assert call(app, "/mock-interview/voice-preview", authorization="Bearer " + valid[:-1] + "x") == 401
    assert call(app, "/mock-interview/voice-preview", authorization="Bearer " + ticket(expiry=int(time.time()) - 1)) == 401
    assert call(app, "/rag/query", authorization="Bearer " + valid) == 401
    assert call(app, "/rag/query", authorization="Bearer " + ticket(purpose="preview")) == 401
    assert call(app, "/mock-interview/voice-preview", query=("token=" + valid).encode()) == 401


def test_session_and_internal_boundaries(monkeypatch):
    app = make_app(monkeypatch)
    valid = ticket()
    assert call(app, "/proctor/reset", authorization="Bearer " + valid,
                query=b"session_id=someone-else") == 401
    assert call(app, "/proctor/reset", authorization="Bearer " + valid,
                query=b"session_id=session-1") == 401
    assert call(app, "/proctor/reset", internal=SECRET,
                query=b"session_id=session-1") == 200
    assert call(app, "/stt/transcriptions", authorization="Bearer " + valid) == 401
    assert call(app, "/stt/transcriptions", internal=SECRET) == 200


def test_body_limit_is_applied_before_handler(monkeypatch):
    app = make_app(monkeypatch)
    assert call(app, "/rag/query", internal=SECRET,
                length=1024 * 1024 + 1) == 413


@pytest.mark.parametrize("use_asgi_subprotocols", [False, True])
def test_websocket_ticket_uses_subprotocol_and_session(monkeypatch, use_asgi_subprotocols):
    monkeypatch.setattr(access.settings, "INTERNAL_API_KEY", SECRET)
    monkeypatch.setattr(access, "get_redis", lambda: None)

    async def endpoint(scope, receive, send):
        assert scope["state"]["ai_subprotocol"] == "ai-ticket"
        await send({"type": "websocket.accept", "subprotocol": "ai-ticket"})

    app = access.AiAccessMiddleware(endpoint)

    async def invoke(session_id):
        scope = {"type": "websocket", "path": "/ws/proctor", "query_string":
                 f"session_id={session_id}".encode(), "headers":
                 [(b"sec-websocket-protocol", f"ai-ticket, {ticket()}".encode())], "state": {}}
        if use_asgi_subprotocols:
            scope["headers"] = []
            scope["subprotocols"] = ["ai-ticket", ticket()]
        output = []

        async def receive():
            return {"type": "websocket.connect"}

        async def send(message):
            output.append(message)

        await app(scope, receive, send)
        return output[0]["type"]

    assert asyncio.run(invoke("session-1")) == "websocket.accept"
    assert asyncio.run(invoke("foreign-session")) == "websocket.close"
