"""Internal STT API; browser requests are authorized by the Java backend."""

import logging
import secrets
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from app.common.config import settings
from .service import MAX_BYTES, SttBusy, stt_service

logger = logging.getLogger(__name__)


def require_internal_key(x_internal_api_key: str = Header(default="")):
    if len(settings.INTERNAL_API_KEY) < 32:
        raise HTTPException(503, "STT internal authentication is not configured")
    if not secrets.compare_digest(x_internal_api_key, settings.INTERNAL_API_KEY):
        raise HTTPException(401, "Invalid internal API key")


router = APIRouter(prefix="/stt", tags=["Speech to text"], dependencies=[Depends(require_internal_key)])


@router.get("/status")
def status():
    return stt_service.status()


@router.post("/transcriptions")
async def transcribe(file: UploadFile = File(...), language: str = Form("vi")):
    try:
        audio = await file.read(MAX_BYTES + 1)
        if len(audio) > MAX_BYTES:
            raise HTTPException(413, "Audio exceeds 10 MiB")
        return await run_in_threadpool(stt_service.transcribe, audio, language)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except SttBusy as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "2"}) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Whisper transcription unavailable: %s", type(exc).__name__)
        raise HTTPException(503, "Speech transcription is unavailable; preserve your draft and retry") from exc
    finally:
        await file.close()
