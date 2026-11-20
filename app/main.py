from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi import HTTPException
from app.common.config import settings
from app.common.deployment import validate_deployment
from app.common.access import internal_access, verify_ticket, bearer_token
from app.common import access as ai_access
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

# CORS middleware for Java Backend / React Frontend cross-origin calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def authenticate_ai(request, call_next):
    if request.method == "OPTIONS" or request.url.path in ("/", "/docs", "/openapi.json", "/redoc"):
        return await call_next(request)
    try:
        if not internal_access(request.headers):
            media_routes = {"/mock-interview/tts-stream", "/mock-interview/tts", "/mock-interview/voice-preview", "/proctor/config"}
            if request.url.path not in media_routes:
                raise HTTPException(401, "Internal API authentication required")
            request.state.ai_claims = verify_ticket(bearer_token(request.headers, request.query_params))
            await ai_access.require_media_access(request.state.ai_claims)
    except HTTPException as error:
        return JSONResponse({"detail": error.detail}, status_code=error.status_code)
    return await call_next(request)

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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
