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
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse

from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel, ProctorAuditReport

logger = logging.getLogger(__name__)

# Router for REST endpoints
proctor_router = APIRouter(prefix="/proctor", tags=["Interview Proctoring"])

# Standalone Router for WebSocket
ws_proctor_router = APIRouter(tags=["WebSocket Proctoring"])

# Singleton engine instance
engine: FaceProctorEngine = None


def get_engine() -> FaceProctorEngine:
    global engine
    if engine is None:
        engine = FaceProctorEngine()
    return engine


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
def get_audit_report():
    """Lấy biên bản liêm chính tổng kết của phiên phỏng vấn."""
    eng = get_engine()
    return eng.tracker.get_audit_report()


@proctor_router.post("/reset")
def reset_proctor_session():
    """Đặt lại trạng thái giám sát và điểm liêm chính cho phiên phỏng vấn mới."""
    eng = get_engine()
    eng.tracker.reset()
    return {
        "status": "success",
        "message": "Đã đặt lại trạng thái giám sát liêm chính thành công."
    }


@ws_proctor_router.websocket("/ws/proctor")
async def websocket_proctor_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint tốc độ cao tiếp nhận khung hình camera từ React client.
    Chấp nhận:
      - Binary bytes: Khung hình JPEG/PNG được mã hóa trực tiếp từ HTML5 Canvas.
      - Text string: JSON chứa ảnh Base64 hoặc lệnh {"action": "reset"}.
    Trả về:
      - JSON telemetry phân tích hình ảnh, trạng thái cảnh báo 2 giai đoạn và điểm liêm chính.
    """
    await websocket.accept()
    eng = get_engine()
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
                        eng.tracker.reset()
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

            result = eng.process_frame(frame, timestamp=now)
            result["server_fps"] = round(server_fps, 1)

            await websocket.send_text(json.dumps(result))

    except WebSocketDisconnect:
        logger.info("[WS Proctor] Client ngắt kết nối WebSocket proctor.")
    except Exception as e:
        logger.error(f"[WS Proctor Error] {e}", exc_info=True)
