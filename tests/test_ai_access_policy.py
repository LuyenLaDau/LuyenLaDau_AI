import asyncio
from unittest.mock import AsyncMock
import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from app.common import access
from app.common.access import require_media_access as check_media_access
from app.main import app
from app.common.config import settings
from tests.test_mock_interview import ticket


def test_media_access_checks_backend_for_every_request_and_keeps_key_server_side(monkeypatch):
    response = httpx.Response(200, json={"allowed": True})
    get = AsyncMock(return_value=response)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    asyncio.run(check_media_access({"owner_id": 42}))
    asyncio.run(check_media_access({"owner_id": 42}))
    assert get.call_count == 2
    assert get.call_args.args[0] == settings.BACKEND_INTERNAL_URL.rstrip("/") + "/internal/ai-access/42"
    assert get.call_args.kwargs["headers"]["X-Internal-API-Key"] == settings.INTERNAL_API_KEY


@pytest.mark.parametrize("status,payload,expected", [(200, {"allowed": False}, 403), (200, {}, 503),
                                                    (401, {}, 503), (404, {}, 503), (503, {}, 503)])
def test_media_policy_fails_closed_for_disabled_or_unverifiable_access(monkeypatch, status, payload, expected):
    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(return_value=httpx.Response(status, json=payload)))
    with pytest.raises(HTTPException) as failure:
        asyncio.run(check_media_access({"owner_id": 42}))
    assert failure.value.status_code == expected


def test_backend_outage_never_turns_into_media_permission(monkeypatch):
    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(side_effect=httpx.ConnectError("unavailable")))
    with pytest.raises(HTTPException) as failure:
        asyncio.run(check_media_access({"owner_id": 42}))
    assert failure.value.status_code == 503


@pytest.mark.parametrize("path", ["/mock-interview/voice-preview", "/mock-interview/tts", "/mock-interview/tts-stream", "/proctor/config"])
def test_a_previously_issued_ticket_cannot_bypass_disabled_access(monkeypatch, path):
    monkeypatch.setattr(access, "require_media_access", AsyncMock(side_effect=HTTPException(403, "AI access disabled")))
    with TestClient(app) as browser:
        response = browser.get(path, headers={"Authorization": "Bearer " + ticket()})
    assert response.status_code == 403


def test_proctor_websocket_refuses_a_valid_ticket_after_policy_is_disabled(monkeypatch):
    monkeypatch.setattr(access, "require_media_access", AsyncMock(side_effect=HTTPException(403, "AI access disabled")))
    with TestClient(app) as browser, pytest.raises(WebSocketDisconnect) as failure:
        with browser.websocket_connect("/ws/proctor?session_id=owned-session-42&token=" + ticket()):
            pytest.fail("A disabled user must not open a media connection")
    assert failure.value.code == 4401
