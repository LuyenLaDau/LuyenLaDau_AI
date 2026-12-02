"""Internal diagnostics for the backend's administrator console."""
from threading import Lock
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StringConstraints

from app.common.llm.client import api_llm_client

router = APIRouter(prefix="/admin", tags=["Internal administration"])
_test_lock = Lock()


class InferenceTestRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


@router.post("/test")
def test_inference(request: InferenceTestRequest):
    if not _test_lock.acquire(blocking=False):
        raise HTTPException(429, "An AI diagnostic is already running")
    try:
        started = perf_counter()
        provider = "local" if api_llm_client.is_local else "cloud"
        model = api_llm_client.model
        response = api_llm_client.generate(request.prompt, temperature=0.0, max_tokens=192)
        if not response or not response.strip():
            raise ValueError("Empty inference response")
        return {"provider": provider, "model": model, "response": response.strip(),
                "duration_ms": round((perf_counter() - started) * 1000)}
    except Exception:
        raise HTTPException(503, "AI diagnostic failed. Check the inference service and retry.") from None
    finally:
        _test_lock.release()
