from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.common.config import settings
from app.common.deployment import validate_deployment
from app.common.access import AiAccessMiddleware
from app.common.prefix import AiPrefixMiddleware
from app.domains.stt.router import router as stt_router
from app.common.llm.benchmark_trace import InterviewTraceMiddleware
from app.domains.interview.router import (
    interview_router,
    ws_router,
    evaluate_answer_router,
    rag_router,
    hallucination_router
)
from app.domains.cv.router import cv_router
from app.domains.proctor.router import proctor_router, ws_proctor_router
from app.routers.admin import router as admin_router
from app.routers.knowledge import router as knowledge_router

# FastAPI Microservice Entrypoint for AI Candidate Answer Evaluation, Mock Interview & CV Rating
validate_deployment(settings)
app = FastAPI(
    docs_url=None if settings.ENVIRONMENT in {"prod", "production"} else "/docs",
    redoc_url=None if settings.ENVIRONMENT in {"prod", "production"} else "/redoc",
    openapi_url=None if settings.ENVIRONMENT in {"prod", "production"} else "/openapi.json",
    title="Luyện Là Đậu - AI Interview & CV Rating Microservice",
    description="Microservice AI cho Khóa Luận Tốt Nghiệp: Groq API (Qwen 3.8 / OpenAI-compatible), RAG, BERT Score, Answer Relevance, NLI DeBERTa, CV Rating, Anti-Fraud Face Proctoring.",
    version="2.2.0"
)

# Authenticate and bound requests before optional tracing buffers their content.
app.add_middleware(InterviewTraceMiddleware)
app.add_middleware(AiAccessMiddleware)

# CORS middleware for Java Backend / React Frontend cross-origin calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(AiPrefixMiddleware)

# Register Domain Routers
# 1. Interview Domain
app.include_router(interview_router)
app.include_router(ws_router)
app.include_router(evaluate_answer_router)
app.include_router(rag_router)
app.include_router(hallucination_router)

# 2. CV Domain
app.include_router(cv_router)

# 3. Proctoring Domain
app.include_router(proctor_router)
app.include_router(ws_proctor_router)
app.include_router(admin_router)
app.include_router(knowledge_router)
app.include_router(stt_router)


@app.get("/")
def root_health_check():
    return {
        "status": "online",
        "service": "AI Interview & CV Rating Microservice",
        "version": app.version,
        "architecture": "Domain-Driven Clean Architecture (interview, cv, common)"
    }


@app.get("/health/status")
def internal_service_status():
    from app.common.llm.client import api_llm_client
    from app.common.ml.embeddings import embedding_engine
    return {
        "provider": "local" if api_llm_client.is_local else "cloud",
        "model": api_llm_client.model,
        "embedding_loaded": embedding_engine._model is not None,
        "inference_tested": False,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "context_window": api_llm_client.get_context_window_info()["context_window"],
        "hybrid_memory_enabled": settings.ENABLE_HYBRID_MEMORY,
        "recent_turns": settings.HYBRID_MEMORY_RECENT_TURNS,
    }


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():
    from app.common.ml.vector_store import vector_store
    from app.common.redis_client import get_redis
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    model_available = any(Path(path).is_file() for path in (
        project_root / "models" / "face_detection_yunet_2023mar.onnx",
        project_root / "face_detection_yunet_2023mar.onnx",
        Path(__file__).resolve().parent / "domains" / "proctor" / "assets" / "face_detection_yunet_2023mar.onnx",
    ))
    connection = vector_store.get_connection()
    database_available = connection is not None
    vector_available = False
    if connection is not None:
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT to_regclass('document_embeddings')")
                vector_available = cursor.fetchone()[0] is not None
        except Exception:
            vector_available = False
        connection.close()
    cache = get_redis()
    try:
        redis_available = cache is None or bool(cache.ping())
    except Exception:
        redis_available = False
    if not model_available or not database_available or not vector_available or not redis_available:
        return JSONResponse(status_code=503, content={"status": "not_ready",
                                                     "model": model_available, "database": database_available,
                                                     "vector_table": vector_available,
                                                     "redis": redis_available})
    return {"status": "ready"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
