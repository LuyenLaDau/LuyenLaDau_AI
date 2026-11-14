"""
FastAPI Router & WebSocket Endpoint for Live Anti-Fraud Interview Proctoring.
"""

import sys
import time
import json
import base64
import io
import logging
import threading
import cv2
import numpy as np
from PIL import Image
from typing import Optional, Dict
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.responses import JSONResponse

from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel, ProctorAuditReport
from app.domains.proctor.tracker import TwoStageViolationTracker
from app.common.config import settings
from app.common.redis_client import get_redis
from app.domains.proctor.store import load_tracker, save_tracker

logger = logging.getLogger(__name__)

# Router for REST endpoints
proctor_router = APIRouter(prefix="/proctor", tags=["Interview Proctoring"])

# Standalone Router for WebSocket
ws_proctor_router = APIRouter(tags=["WebSocket Proctoring"])

# Singleton engine instance (stateless detector)
engine: FaceProctorEngine = None

# Multi-session trackers registry: session_id -> TwoStageViolationTracker
session_trackers: Dict[str, TwoStageViolationTracker] = {}
tracker_last_seen: Dict[str, float] = {}
tracker_lock = threading.Lock()
TRACKER_TTL_SECONDS = 3 * 60 * 60
MAX_TRACKERS = 1000
MAX_FRAME_BYTES = 512 * 1024
MAX_FRAME_PIXELS = 1920 * 1080
MIN_FRAME_INTERVAL = 0.1


def decode_frame(raw_bytes: bytes):
    if not raw_bytes or len(raw_bytes) > MAX_FRAME_BYTES:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            if image.width * image.height > MAX_FRAME_PIXELS:
                return None
        frame = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
            return None
        return frame
    except (ValueError, OSError):
        return None


def get_engine() -> FaceProctorEngine:
    global engine
    if engine is None:
        engine = FaceProctorEngine()
    return engine


def get_tracker(session_id: Optional[str] = None, mode: Optional[str] = None) -> TwoStageViolationTracker:
    """
    Returns an isolated TwoStageViolationTracker for each session_id.
    Mode 'calibration' uses an isolated, ephemeral preview tracker that does not affect interview reports.
    """
    global session_trackers
    eng = get_engine()

    if not session_id:
        raise ValueError("session_id is required")
    sid = f"calibration_{session_id}" if mode == "calibration" else session_id
    now = time.monotonic()
    with tracker_lock:
        expired = [key for key, seen in tracker_last_seen.items() if now - seen > TRACKER_TTL_SECONDS]
        for key in expired:
            session_trackers.pop(key, None)
            tracker_last_seen.pop(key, None)
        if sid not in session_trackers:
            if len(session_trackers) >= MAX_TRACKERS:
                raise HTTPException(status_code=429, detail="Too many active proctor sessions")
            session_trackers[sid] = load_tracker(sid, TwoStageViolationTracker(
                warning_seconds=eng.config.warning_duration_seconds,
                penalty_seconds=eng.config.penalty_duration_seconds,
                penalty_rate=eng.config.penalty_rate,
            ))
        tracker_last_seen[sid] = now
        return session_trackers[sid]


@proctor_router.get("/config")
def get_config():
    """Lấy các ngưỡng cấu hình giám sát camera hiện tại."""
    eng = get_engine()
    cfg = eng.config
    return {
        "status": "success",
        "config": cfg.model_dump()
    }


@proctor_router.get("/audit-report", response_model=ProctorAuditReport)
def get_audit_report(session_id: str = Query(..., min_length=1, max_length=128)):
    """Lấy biên bản trung thực tổng kết của phiên phỏng vấn theo session_id."""
    if session_id not in session_trackers:
        cache = get_redis()
        if cache is None or not cache.exists("ai:proctor:" + session_id):
            raise HTTPException(status_code=404, detail="Proctor session not found")
    tracker = get_tracker(session_id)
    return tracker.get_audit_report()


@proctor_router.post("/reset")
def reset_proctor_session(session_id: str = Query(..., min_length=1, max_length=128)):
    """Đặt lại trạng thái giám sát và điểm trung thực cho phiên phỏng vấn mới."""
    tracker = get_tracker(session_id)
    tracker.reset()
    save_tracker(session_id, tracker)
    return {
        "status": "success",
        "message": "Đã đặt lại trạng thái giám sát trung thực thành công."
    }


@ws_proctor_router.websocket("/ws/proctor")
async def websocket_proctor_endpoint(
    websocket: WebSocket,
    session_id: Optional[str] = Query(None),
    mode: Optional[str] = Query(None)
):
    """
    WebSocket endpoint tốc độ cao tiếp nhận khung hình camera từ React client.
    Hỗ trợ query parameters:
      - session_id: Định danh phiên phỏng vấn cô lập.
      - mode: 'interview' hoặc 'calibration' (căn chỉnh không phạt điểm).
    """
    origin = websocket.headers.get("origin")
    allowed_origins = {value.strip() for value in settings.CORS_ALLOWED_ORIGINS.split(",")}
    if origin and origin not in allowed_origins:
        await websocket.close(code=1008)
        return
    if not session_id and mode != "calibration":
        await websocket.close(code=1008)
        return
    if mode == "calibration":
        claims = websocket.scope.get("state", {}).get("ai_claims", {})
        if claims.get("purpose") != "internal":
            session_id = claims.get("session_id")
    await websocket.accept(subprotocol=websocket.scope.get("state", {}).get("ai_subprotocol"))
    eng = get_engine()
    active_tracker = get_tracker(session_id, mode)

    # For calibration preview connections, automatically start fresh
    if mode == "calibration":
        active_tracker.reset()

    prev_time = time.monotonic() - MIN_FRAME_INTERVAL
    server_fps = 0.0

    try:
        while True:
            message = await websocket.receive()
            frame = None

            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]
                if len(raw_bytes) > MAX_FRAME_BYTES:
                    await websocket.close(code=1009)
                    break
                frame = decode_frame(raw_bytes)

            elif "text" in message and message["text"]:
                text_data = message["text"]
                if len(text_data) > MAX_FRAME_BYTES * 2:
                    await websocket.close(code=1009)
                    break
                try:
                    payload = json.loads(text_data)
                    action = payload.get("action")
                    if action == "reset":
                        if mode != "calibration":
                            await websocket.close(code=1008)
                            break
                        active_tracker.reset()
                        await websocket.send_text(json.dumps({
                            "type": "reset_ack",
                            "message": "Đã đặt lại trạng thái giám sát"
                        }))
                        continue

                    img_data = payload.get("image", "")
                    if img_data.startswith("data:"):
                        img_data = img_data.split(",", 1)[1]
                    raw_bytes = base64.b64decode(img_data, validate=True)
                    frame = decode_frame(raw_bytes)
                except Exception as parse_ex:
                    logger.warning("WebSocket proctor frame rejected: %s", type(parse_ex).__name__)

            if frame is None:
                await websocket.send_text(json.dumps({"error": "Dữ liệu khung hình không hợp lệ"}))
                continue

            now = time.monotonic()
            if now - prev_time < MIN_FRAME_INTERVAL:
                continue
            dt = max(0.001, now - prev_time)
            server_fps = 0.85 * server_fps + 0.15 * (1.0 / dt)
            prev_time = now

            result = eng.process_frame(frame, timestamp=time.time(), tracker=active_tracker)
            save_tracker(f"calibration_{session_id}" if mode == "calibration" else session_id, active_tracker)
            result["server_fps"] = round(server_fps, 1)

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        logger.info("[WS Proctor] Client ngắt kết nối WebSocket proctor.")
    except Exception as e:
        logger.error("WebSocket proctor failed: %s", type(e).__name__)
