"""Camera monitoring isolated by authenticated session tickets."""
import asyncio
import base64
import json
import threading
import time
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Query
from app.common.access import verify_ticket, bearer_token
from app.common import access as ai_access
from app.domains.proctor.tracker import TwoStageViolationTracker

proctor_router = APIRouter(prefix="/proctor", tags=["Interview Proctoring"])
ws_proctor_router = APIRouter(tags=["WebSocket Proctoring"])
engine = None
_engine_lock = threading.Lock()
session_trackers = {}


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
    for key, tracker in list(session_trackers.items()):
        if now - tracker.last_frame_at > 7500:
            session_trackers.pop(key, None)
    if session_id not in session_trackers:
        if len(session_trackers) >= 1000:
            raise HTTPException(503, "Monitoring service is at capacity")
        session_trackers[session_id] = TwoStageViolationTracker()
        if started_at is not None:
            tracker = session_trackers[session_id]
            tracker.session_start_time = min(now, float(started_at))
            tracker.last_frame_at = tracker.session_start_time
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
        raise HTTPException(404, "No monitoring data for this interview")
    return tracker.get_audit_report()


@proctor_router.post("/reset")
def reset_proctor_session(session_id: str = Query(...)):
    # This route is service-key only; browsers cannot reset or erase interview evidence.
    tracker = session_trackers.get(session_id)
    if tracker and tracker.frames_received:
        raise HTTPException(409, "An active monitoring session cannot be reset")
    get_tracker(session_id)
    return {"status": "success"}


def process_image(raw, tracker):
    import cv2
    import numpy as np
    if len(raw) > 1_000_000:
        raise ValueError("Camera frame too large")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0] > 1080 or frame.shape[1] > 1920:
        raise ValueError("Invalid camera image")
    face_engine = get_engine()
    with _engine_lock:
        return face_engine.process_frame(frame, timestamp=time.time(), tracker=tracker)


@ws_proctor_router.websocket("/ws/proctor")
async def websocket_proctor_endpoint(websocket: WebSocket, session_id: Optional[str] = Query(None), mode: Optional[str] = Query(None)):
    try:
        claims = verify_ticket(bearer_token(websocket.headers, websocket.query_params),
                               ("preview",) if mode == "calibration" else ("interview",))
        sid = claims["session_id"]
        if mode != "calibration" and session_id != sid:
            raise HTTPException(403, "Session mismatch")
        await ai_access.require_media_access(claims)
    except HTTPException:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    policy_checked_at = time.monotonic()
    tracker = TwoStageViolationTracker() if mode == "calibration" else get_tracker(sid, claims.get("session_started_at"))
    try:
        await asyncio.to_thread(get_engine)
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if time.monotonic() - policy_checked_at >= 5:
                await ai_access.require_media_access(claims)
                policy_checked_at = time.monotonic()
            raw = message.get("bytes")
            if raw is None:
                data = json.loads(message.get("text", "{}"))
                if data.get("action"):
                    await websocket.close(code=1008, reason="Control actions are not permitted")
                    return
                encoded = data.get("image", "").split(",")[-1]
                raw = base64.b64decode(encoded, validate=True)
            result = await asyncio.to_thread(process_image, raw, tracker)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.send_json({"type": "error", "message": "Camera monitoring unavailable"})
            await websocket.close(code=1011)
        except RuntimeError:
            pass
