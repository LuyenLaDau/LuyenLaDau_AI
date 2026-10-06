"""
FastAPI Router & WebSocket Endpoint for Live Anti-Fraud Interview Proctoring.
"""

import sys
import time
import json
import base64
import logging
import cv2
import numpy as np
from typing import Optional, Dict
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.responses import JSONResponse

from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel, ProctorAuditReport
from app.domains.proctor.tracker import TwoStageViolationTracker

logger = logging.getLogger(__name__)

# Router for REST endpoints
proctor_router = APIRouter(prefix="/proctor", tags=["Interview Proctoring"])

# Standalone Router for WebSocket
ws_proctor_router = APIRouter(tags=["WebSocket Proctoring"])

# Singleton engine instance (stateless detector)
engine: FaceProctorEngine = None

# Multi-session trackers registry: session_id -> TwoStageViolationTracker
session_trackers: Dict[str, TwoStageViolationTracker] = {}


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

    if mode == "calibration":
        calib_key = f"calibration_{session_id or 'preview'}"
        if calib_key not in session_trackers:
            session_trackers[calib_key] = TwoStageViolationTracker(
                warning_seconds=eng.config.warning_duration_seconds,
                penalty_seconds=eng.config.penalty_duration_seconds,
                penalty_rate=eng.config.penalty_rate
            )
        return session_trackers[calib_key]

    sid = session_id or "default"
    if sid not in session_trackers:
        session_trackers[sid] = TwoStageViolationTracker(
            warning_seconds=eng.config.warning_duration_seconds,
            penalty_seconds=eng.config.penalty_duration_seconds,
            penalty_rate=eng.config.penalty_rate
        )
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
def get_audit_report(session_id: Optional[str] = Query(None)):
    """Lấy biên bản liêm chính tổng kết của phiên phỏng vấn theo session_id."""
    tracker = get_tracker(session_id)
    return tracker.get_audit_report()


@proctor_router.post("/reset")
def reset_proctor_session(session_id: Optional[str] = Query(None)):
    """Đặt lại trạng thái giám sát và điểm liêm chính cho phiên phỏng vấn mới."""
    if session_id:
        tracker = get_tracker(session_id)
        tracker.reset()
    else:
        eng = get_engine()
        eng.tracker.reset()
        for tr in session_trackers.values():
            tr.reset()
    return {
        "status": "success",
        "message": "Đã đặt lại trạng thái giám sát liêm chính thành công."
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
    await websocket.accept()
    eng = get_engine()
    active_tracker = get_tracker(session_id, mode)

    # For calibration preview connections, automatically start fresh
    if mode == "calibration":
        active_tracker.reset()

    prev_time = time.time()
    server_fps = 0.0

    try:
        while True:
            message = await websocket.receive()
            frame = None

            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]
                nparr = np.frombuffer(raw_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            elif "text" in message and message["text"]:
                text_data = message["text"]
                try:
                    payload = json.loads(text_data)
                    action = payload.get("action")
                    if action == "reset":
                        active_tracker.reset()
                        await websocket.send_text(json.dumps({
                            "type": "reset_ack",
                            "message": "Đã đặt lại trạng thái giám sát"
                        }))
                        continue

                    img_data = payload.get("image", "")
                    if img_data.startswith("data:"):
                        img_data = img_data.split(",", 1)[1]
                    raw_bytes = base64.b64decode(img_data)
                    nparr = np.frombuffer(raw_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except Exception as parse_ex:
                    logger.warning(f"[WS Proctor Parse Warning] {parse_ex}")

            if frame is None:
                await websocket.send_text(json.dumps({"error": "Dữ liệu khung hình không hợp lệ"}))
                continue

            now = time.time()
            dt = max(0.001, now - prev_time)
            server_fps = 0.85 * server_fps + 0.15 * (1.0 / dt)
            prev_time = now

            result = eng.process_frame(frame, timestamp=now, tracker=active_tracker)
            result["server_fps"] = round(server_fps, 1)

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        logger.info("[WS Proctor] Client ngắt kết nối WebSocket proctor.")
    except Exception as e:
        logger.error(f"[WS Proctor Error] {e}", exc_info=True)
