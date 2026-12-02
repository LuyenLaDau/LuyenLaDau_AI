"""Authentication and bounded request bodies for the public AI service."""

import base64
import asyncio
import binascii
import hashlib
import hmac
import json
import time
import threading
from collections import defaultdict
from urllib.parse import parse_qs

import httpx
from fastapi import HTTPException
from app.common.config import settings
from app.common.redis_client import get_redis


def _decode_urlsafe(value: str) -> bytes:
    decoded = base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != value:
        raise ValueError("Non-canonical base64url")
    return decoded


def _ticket_claims(token: str) -> dict | None:
    """Verify the HMAC-SHA256 ticket emitted by the Java AiAccessService."""
    if len(settings.INTERNAL_API_KEY) < 32 or len(token) > 4096:
        return None
    try:
        body, signature = token.split(".")
        expected = hmac.new(settings.INTERNAL_API_KEY.encode(), body.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(_decode_urlsafe(signature), expected):
            return None
        claims = json.loads(_decode_urlsafe(body))
        if not isinstance(claims, dict):
            return None
        if not isinstance(claims.get("owner_id"), int) or isinstance(claims["owner_id"], bool) or claims["owner_id"] < 1:
            return None
        if not isinstance(claims.get("session_id"), str) or not claims["session_id"]:
            return None
        if claims.get("purpose") not in {"preview", "interview"}:
            return None
        if not isinstance(claims.get("exp"), int) or not time.time() < claims["exp"] <= time.time() + 7500:
            return None
        if not isinstance(claims.get("session_started_at"), int):
            return None
        return claims
    except (ValueError, UnicodeError, TypeError, KeyError, OverflowError, binascii.Error):
        return None


def secret() -> bytes:
    key = settings.INTERNAL_API_KEY
    if not key or len(key) < 32 or key == "internal-secret-key":
        raise HTTPException(503, "AI authentication is not configured")
    return key.encode("utf-8")


def internal_access(headers) -> bool:
    supplied = headers.get("x-internal-api-key", "")
    return bool(supplied) and hmac.compare_digest(supplied.encode(), secret())


def verify_ticket(token: str, purposes=("preview", "interview")) -> dict:
    claims = _ticket_claims(token)
    if claims is None or claims["purpose"] not in purposes:
        raise HTTPException(401, "Invalid or expired AI access ticket")
    return claims


def bearer_token(headers, query) -> str:
    auth = headers.get("authorization", "")
    return auth[7:] if auth.lower().startswith("bearer ") else query.get("token", "")


async def require_media_access(claims: dict):
    """Recheck persisted policy so already-issued tickets cannot bypass AI suspension."""
    try:
        owner = int(claims["owner_id"])
        if owner < 1:
            raise ValueError("Invalid owner")
        async with httpx.AsyncClient(timeout=3.0, follow_redirects=False) as client:
            response = await client.get(
                settings.BACKEND_INTERNAL_URL.rstrip("/") + f"/internal/ai-access/{owner}",
                headers={"X-Internal-API-Key": secret().decode("utf-8")},
            )
        if response.status_code == 200 and response.json().get("allowed") is True:
            return
        if response.status_code == 200 and response.json().get("allowed") is False:
            raise HTTPException(403, "AI access is disabled for this account or system")
    except HTTPException:
        raise
    except Exception:
        pass
    raise HTTPException(503, "AI access could not be verified; please retry")


def _header(scope: dict, name: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return ""


class AiAccessMiddleware:
    PUBLIC_PATHS = {"/", "/health/live", "/health/ready"}
    PREVIEW_PATHS = {
        "/mock-interview/persona-voice-preview", "/mock-interview/voice-preview",
        "/mock-interview/tts-stream", "/mock-interview/tts-audio", "/mock-interview/tts", "/proctor/config",
    }
    CV_PATHS = {"/evaluate/cv", "/cv/rate", "/mock-interview/parse-cv", "/cv/parse"}

    def __init__(self, app):
        self.app = app
        self._lock = threading.Lock()
        self._local_counts = defaultdict(int)
        self._active_websockets = defaultdict(int)
        self._heavy_slots = asyncio.Semaphore(max(1, settings.AI_HEAVY_CONCURRENCY))
        self._cv_slots = asyncio.Semaphore(max(1, settings.AI_CV_CONCURRENCY))
        self._tts_slots = asyncio.Semaphore(max(1, settings.AI_TTS_CONCURRENCY))

    def _within_quota(self, owner: str, path: str) -> bool:
        if path in self.CV_PATHS:
            group, window, limit = "cv", 3600, 10
        elif path.startswith("/mock-interview/tts") or "voice-preview" in path:
            group, window, limit = "tts", 60, 60
        elif path.startswith(("/mock-interview", "/evaluate", "/rag", "/hallucination")):
            group, window, limit = "llm", 60, 30
        else:
            group, window, limit = "other", 60, 120
        if owner == "internal":
            limit *= 4
        slot = int(time.time()) // window
        key = f"ai:quota:{group}:{owner}:{slot}"
        client = get_redis()
        if client is not None:
            pipeline = client.pipeline(transaction=True)
            pipeline.incr(key)
            pipeline.expire(key, window * 2)
            return pipeline.execute()[0] <= limit
        with self._lock:
            if len(self._local_counts) > 10000:
                self._local_counts.clear()
            self._local_counts[key] += 1
            return self._local_counts[key] <= limit

    async def _reject(self, scope, send, status: int, detail: str):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
            return
        body = json.dumps({"detail": detail}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        public_docs = settings.ENVIRONMENT not in {"prod", "production"} and path in {"/docs", "/redoc", "/openapi.json"}
        if scope["type"] == "http" and (path in self.PUBLIC_PATHS or public_docs or scope.get("method") == "OPTIONS"):
            await self.app(scope, receive, send)
            return

        internal = _header(scope, b"x-internal-api-key")
        if len(settings.INTERNAL_API_KEY) >= 32 and internal and hmac.compare_digest(internal.encode("utf-8"), settings.INTERNAL_API_KEY.encode("utf-8")):
            claims = {"purpose": "internal"}
        else:
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            # Backend owns business calls; browser tickets only authorize media.
            if path not in self.PREVIEW_PATHS and path != "/ws/proctor":
                await self._reject(scope, send, 401, "Internal authentication required")
                return
            authorization = _header(scope, b"authorization")
            token = authorization[7:] if authorization.lower().startswith("bearer ") else ""
            if scope["type"] == "websocket":
                protocols = scope.get("subprotocols")
                if protocols is None:
                    protocols = [item.strip() for item in _header(scope, b"sec-websocket-protocol").split(",")]
                if len(protocols) == 2 and protocols[0] == "ai-ticket":
                    token = protocols[1]
                    scope.setdefault("state", {})["ai_subprotocol"] = "ai-ticket"
                elif not token:
                    token = query.get("token", [""])[0]
            try:
                claims = verify_ticket(token)
                if path == "/ws/proctor":
                    calibration = query.get("mode") == ["calibration"]
                    if claims["purpose"] != ("preview" if calibration else "interview"):
                        raise HTTPException(403, "Ticket purpose is not allowed")
                    if not calibration and query.get("session_id", [""])[0] != claims["session_id"]:
                        raise HTTPException(403, "Session does not match ticket")
                await require_media_access(claims)
            except HTTPException as error:
                await self._reject(scope, send, error.status_code, error.detail)
                return

        scope.setdefault("state", {})["ai_claims"] = claims
        owner = str(claims.get("owner_id", "internal"))
        try:
            allowed = self._within_quota(owner, path)
        except Exception:
            await self._reject(scope, send, 503, "AI quota service is unavailable")
            return
        if not allowed:
            await self._reject(scope, send, 429, "AI request quota exceeded")
            return
        if scope["type"] == "websocket":
            with self._lock:
                too_many = self._active_websockets.get(owner, 0) >= 3 or sum(self._active_websockets.values()) >= 12
                if not too_many:
                    self._active_websockets[owner] += 1
            if too_many:
                await self._reject(scope, send, 429, "Too many AI connections")
                return
            try:
                await self.app(scope, receive, send)
            finally:
                with self._lock:
                    self._active_websockets[owner] -= 1
                    if self._active_websockets[owner] == 0:
                        del self._active_websockets[owner]
            return

        limit = 12 * 1024 * 1024 if path in self.CV_PATHS or path == "/stt/transcriptions" else 1024 * 1024
        length = _header(scope, b"content-length")
        if length.isdecimal() and int(length) > limit:
            await self._reject(scope, send, 413, "Request body is too large")
            return
        pending = []
        total = 0
        while True:
            message = await receive()
            pending.append(message)
            if message["type"] != "http.request":
                break
            total += len(message.get("body", b""))
            if total > limit:
                await self._reject(scope, send, 413, "Request body is too large")
                return
            if not message.get("more_body", False):
                break

        async def replay_receive():
            return pending.pop(0) if pending else await receive()

        if path in self.CV_PATHS:
            slots = self._cv_slots
        elif path.startswith("/mock-interview/tts") or "voice-preview" in path:
            slots = self._tts_slots
        elif path.startswith(("/mock-interview", "/evaluate", "/rag", "/hallucination")):
            slots = self._heavy_slots
        else:
            slots = None
        if slots is None:
            await self.app(scope, replay_receive, send)
            return
        try:
            await asyncio.wait_for(slots.acquire(), timeout=0.05)
        except asyncio.TimeoutError:
            await self._reject(scope, send, 429, "AI service is busy")
            return
        try:
            await self.app(scope, replay_receive, send)
        finally:
            slots.release()
