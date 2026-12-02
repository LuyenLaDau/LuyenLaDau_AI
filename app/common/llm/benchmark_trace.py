"""Opt-in local interview tracing. Disabled unless LLM_TRACE_DIR is set.

Pure ASGI middleware keeps request context alive through StreamingResponse.
Only model payloads and interview data are recorded, never HTTP auth headers.
"""
import copy
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import inspect
import json
import logging
import os
from pathlib import Path
import threading
import time
from datetime import timedelta
from urllib.parse import urlsplit
import uuid
from app.common.config import settings

logger = logging.getLogger(__name__)
_scope = ContextVar("interview_trace", default=None)
_lock = threading.Lock()
_paths = {}
_sensitive_names = ("payload", "messages", "answer", "cv", "prompt", "history", "body", "text", "output", "document")


def _redact(value):
    if isinstance(value, dict):
        return {key: ("[redacted]" if any(name in str(key).lower() for name in _sensitive_names)
                      else _redact(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


def enabled():
    return settings.ENVIRONMENT not in {"prod", "production"} and bool(os.environ.get("LLM_TRACE_DIR", "").strip())


def emit(event, **fields):
    if not enabled():
        return
    try:
        folder = Path(os.environ["LLM_TRACE_DIR"]).expanduser().resolve()
        row = {"trace_version": 1, "event": event,
               "utc": datetime.now(timezone.utc).isoformat(),
               **(_scope.get() or {}), **_redact(fields)}
        # Runtime-only correlation state must not be serialized.
        row.pop("last_call_id", None)
        with _lock:
            if folder not in _paths:
                folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                if os.name == "posix":
                    folder.chmod(0o700)
                cutoff = datetime.now(timezone.utc) - timedelta(days=7)
                for old in folder.glob("interview-*.jsonl"):
                    if datetime.fromtimestamp(old.stat().st_mtime, timezone.utc) < cutoff:
                        old.unlink()
                _paths[folder] = folder / ("interview-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                                          + f"-{os.getpid()}-{uuid.uuid4().hex[:6]}.jsonl")
                logger.info("[LLM trace] Recording locally: %s", _paths[folder])
            fd = os.open(_paths[folder], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        # An evaluation observer must not break the interview.
        logger.warning("[LLM trace] Cannot write trace; interview continues", exc_info=False)


class ModelCall:
    def __init__(self, payload, endpoint):
        self.active = enabled()
        self.started = time.perf_counter()
        self.first_token_s = None
        self.id = uuid.uuid4().hex
        self.finished = False
        if not self.active:
            return
        current = _scope.get()
        if current is not None:
            current["last_call_id"] = self.id
        parsed = urlsplit(endpoint)
        # Drop query, fragment and userinfo, which could contain credentials.
        host = parsed.hostname or ""
        if parsed.port:
            host += ":" + str(parsed.port)
        safe_endpoint = f"{parsed.scheme}://{host}{parsed.path}"
        allowed = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens",
                   "stream", "response_format", "top_p", "seed", "stop", "stream_options"}
        request = {k: copy.deepcopy(v) for k, v in payload.items() if k in allowed}
        emit("model_request", call_id=self.id, endpoint=safe_endpoint, payload=request)

    def token(self):
        if self.first_token_s is None:
            self.first_token_s = time.perf_counter() - self.started

    def finish(self, text="", usage=None, finish_reason=None, error=None, http_status=None):
        if self.finished or not self.active:
            return
        self.finished = True
        emit("model_response", call_id=self.id, raw_text=text, usage=usage or {},
             finish_reason=finish_reason, error=error, http_status=http_status,
             latency_s=time.perf_counter() - self.started, ttft_s=self.first_token_s)


def mark_fallback(reason, output):
    emit("fallback", reason=reason, processed_output=output,
         call_id=(_scope.get() or {}).get("last_call_id"))


def traced(stage):
    """Observe service input/output without changing signature or behavior."""
    def decorate(function):
        def enter(args, kwargs):
            values = inspect.signature(function).bind_partial(*args, **kwargs).arguments
            context = dict(_scope.get() or {})
            context.update(stage=stage, stage_id=uuid.uuid4().hex)
            context.pop("last_call_id", None)
            token = _scope.set(context)
            keys = ("persona_prompt", "target_role", "seniority_level", "history_text",
                    "candidate_answer", "job_description", "cv_summary", "context_docs",
                    "is_off_topic", "phase", "remaining_seconds")
            emit("service_input", inputs={k: values[k] for k in keys if k in values})
            return token

        if inspect.isasyncgenfunction(function):
            @wraps(function)
            async def stream_wrapper(*args, **kwargs):
                if not enabled():
                    async for item in function(*args, **kwargs):
                        yield item
                    return
                token = enter(args, kwargs)
                parts = []
                try:
                    async for item in function(*args, **kwargs):
                        parts.append(item)
                        yield item
                    emit("service_result", processed_output="".join(parts))
                finally:
                    _scope.reset(token)
            return stream_wrapper

        @wraps(function)
        def wrapper(*args, **kwargs):
            if not enabled():
                return function(*args, **kwargs)
            token = enter(args, kwargs)
            try:
                result = function(*args, **kwargs)
                if isinstance(result, dict) and result.get("is_fallback"):
                    mark_fallback("service_returned_fallback", result)
                emit("service_result", processed_output=result)
                return result
            finally:
                _scope.reset(token)
        return wrapper
    return decorate


class InterviewTraceMiddleware:
    PATHS = {"/mock-interview/start", "/mock-interview/turn", "/mock-interview/turn-stream",
             "/mock-interview/finalize-feedback"}

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not enabled() or scope.get("type") != "http" or scope.get("path") not in self.PATHS:
            await self.app(scope, receive, send)
            return
        pending = []
        body = bytearray()
        while True:
            message = await receive()
            pending.append(message)
            if message["type"] != "http.request":
                break
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        try:
            request = json.loads(body) if body else {}
            if not isinstance(request, dict):
                request = {}
        except ValueError:
            request = {}
        token = _scope.set({"request_id": uuid.uuid4().hex, "path": scope["path"],
                            "session_id": request.get("session_id"), "phase": request.get("phase")})
        allowed = {"session_id", "persona", "target_role", "seniority_level", "history",
                   "candidate_answer", "job_description", "context_documents", "cv_summary",
                   "phase", "remaining_seconds", "language"}
        emit("http_request", body={k: v for k, v in request.items() if k in allowed})

        async def replay_receive():
            if pending:
                return pending.pop(0)
            return await receive()

        try:
            await self.app(scope, replay_receive, send)
        finally:
            emit("http_request_finished")
            _scope.reset(token)
