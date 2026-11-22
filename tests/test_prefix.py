"""Cloudflare preserves /ai while private service calls have no prefix."""

import asyncio

from fastapi.testclient import TestClient

from app.common.prefix import AiPrefixMiddleware
from app.main import app


def capture_scope(scope):
    seen = []

    async def endpoint(inner_scope, receive, send):
        seen.append(inner_scope)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        pass

    asyncio.run(AiPrefixMiddleware(endpoint)(scope, receive, send))
    return seen[0]


def test_http_prefix_and_private_path():
    public = capture_scope({"type": "http", "path": "/ai/health/live", "raw_path": b"/ai/health/live"})
    assert public["path"] == "/health/live"
    assert public["raw_path"] == b"/health/live"
    private = capture_scope({"type": "http", "path": "/health/live", "raw_path": b"/health/live"})
    assert private["path"] == "/health/live"
    assert private["raw_path"] == b"/health/live"


def test_websocket_prefix():
    scope = capture_scope({"type": "websocket", "path": "/ai/ws/proctor", "raw_path": b"/ai/ws/proctor"})
    assert scope["path"] == "/ws/proctor"
    assert scope["raw_path"] == b"/ws/proctor"


def test_real_health_routes():
    client = TestClient(app)
    assert client.get("/ai/health/live").status_code == 200
    assert client.get("/health/live").status_code == 200
