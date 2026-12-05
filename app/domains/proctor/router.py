"""Camera monitoring isolated by authenticated session tickets."""
import asyncio
import base64
import io
import json
import threading
import time
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Query
from app.common.access import verify_ticket, bearer_token
from app.common import access as ai_access
from app.domains.proctor.tracker import TwoStageViolationTracker
from app.common.config import settings
from app.common.redis_client import get_redis
from app.domains.proctor.store import load_tracker, save_tracker

proctor_router = APIRouter(prefix="/proctor", tags=["Interview Proctoring"])
ws_proctor_router = APIRouter(tags=["WebSocket Proctoring"])
engine = None
_engine_lock = threading.Lock()
session_trackers = {}
_tracker_lock = threading.RLock()
MAX_FRAME_BYTES = 512 * 1024
MAX_FRAME_PIXELS = 1920 * 1080


def get_engine():
    global engine
    if engine is None:
        with _engine_lock:
            if engine is None:
                from app.domains.proctor.engine import FaceProctorEngine
                engine = FaceProctorEngine()
    return engine


def get_tracker(session_id: str, started_at=None):
    if not session_id:
        raise HTTPException(422, "session_id is required")
    now = time.time()
    with _tracker_lock:
        for key, tracker in list(session_trackers.items()):
            if now - tracker.last_frame_at > 7500:
                session_trackers.pop(key, None)
        if session_id not in session_trackers:
            if len(session_trackers) >= 1000:
                raise HTTPException(503, "Monitoring service is at capacity")
            tracker = TwoStageViolationTracker()
            if started_at is not None:
                tracker.session_start_time = min(now, float(started_at))
                tracker.last_frame_at = tracker.session_start_time
            session_trackers[session_id] = load_tracker(session_id, tracker)
        return session_trackers[session_id]


@proctor_router.get("/config")
def get_config():
    try:
        return {"status": "success", "config": get_engine().config.model_dump()}
    except Exception:
        raise HTTPException(503, "Camera model is unavailable")


@proctor_router.get("/audit-report")
def get_audit_report(session_id: str = Query(...)):
    tracker = session_trackers.get(session_id)
    if tracker is None:
        cache = get_redis()
        if cache is None or not cache.exists("ai:proctor:" + session_id):
            raise HTTPException(404, "No monitoring data for this interview")
        tracker = get_tracker(session_id)
    return tracker.get_audit_report()


@proctor_router.post("/reset")
def reset_proctor_session(session_id: str = Query(...)):
    # This route is service-key only; browsers cannot reset or erase interview evidence.
    with _tracker_lock:
        tracker = get_tracker(session_id)
        if tracker.frames_received:
            raise HTTPException(409, "An active monitoring session cannot be reset")
        save_tracker(session_id, tracker)
    return {"status": "success"}


def process_image(raw, tracker):
    import cv2
    import numpy as np
    from PIL import Image
    if not raw or len(raw) > MAX_FRAME_BYTES:
        raise ValueError("Camera frame too large")
    # Inspect dimensions before OpenCV allocates the decoded image.
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > MAX_FRAME_PIXELS:
            raise ValueError("Invalid camera dimensions")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0] > 1080 or frame.shape[1] > 1920:
        raise ValueError("Invalid camera image")
    face_engine = get_engine()
    with _engine_lock:
        return face_engine.process_frame(frame, timestamp=time.time(), tracker=tracker)


@ws_proctor_router.websocket("/ws/proctor")
async def websocket_proctor_endpoint(websocket: WebSocket, session_id: Optional[str] = Query(None), mode: Optional[str] = Query(None)):
    try:
        origin = websocket.headers.get("origin")
        if origin and origin not in {value.strip() for value in settings.CORS_ALLOWED_ORIGINS.split(",")}:
            raise HTTPException(403, "Origin is not allowed")
        claims = websocket.scope.get("state", {}).get("ai_claims")
        if not claims or claims.get("purpose") == "internal":
            claims = verify_ticket(bearer_token(websocket.headers, websocket.query_params),
                                   ("preview",) if mode == "calibration" else ("interview",))
        sid = claims["session_id"]
        if mode != "calibration" and session_id != sid:
            raise HTTPException(403, "Session mismatch")
        await ai_access.require_media_access(claims)
    except HTTPException:
        await websocket.close(code=4401)
        return
    await websocket.accept(subprotocol=websocket.scope.get("state", {}).get("ai_subprotocol"))
    policy_checked_at = time.monotonic()
    try:
        tracker = TwoStageViolationTracker() if mode == "calibration" else await asyncio.to_thread(
            get_tracker, sid, claims.get("session_started_at"))
        await asyncio.to_thread(get_engine)
        last_frame_at = 0.0
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if claims["exp"] <= time.time():
                await websocket.close(code=4401)
                return
            if time.monotonic() - policy_checked_at >= 5:
                await ai_access.require_media_access(claims)
                policy_checked_at = time.monotonic()
            raw = message.get("bytes")
            if raw is None:
                if len(message.get("text", "")) > MAX_FRAME_BYTES * 2:
                    await websocket.close(code=1009)
                    return
                data = json.loads(message.get("text", "{}"))
                if data.get("action"):
                    await websocket.close(code=1008, reason="Control actions are not permitted")
                    return
                encoded = data.get("image", "").split(",")[-1]
                raw = base64.b64decode(encoded, validate=True)
            if len(raw) > MAX_FRAME_BYTES:
                await websocket.close(code=1009)
                return
            now = time.monotonic()
            if now - last_frame_at < 0.1:
                # A client may wait for this reply before sending its next frame.
                # Pace inference without silently dropping the outstanding request.
                await asyncio.sleep(0.1 - (now - last_frame_at))
            last_frame_at = time.monotonic()
            result = await asyncio.to_thread(process_image, raw, tracker)
            if mode != "calibration":
                await asyncio.to_thread(save_tracker, sid, tracker)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.send_json({"type": "error", "message": "Camera monitoring unavailable"})
            await websocket.close(code=1011)
        except RuntimeError:
            pass
