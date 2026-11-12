from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.domains.interview.router import (
    interview_router,
    ws_router,
    evaluate_answer_router,
    rag_router,
    hallucination_router
)
from app.domains.cv.router import cv_router
from app.domains.proctor.router import proctor_router, ws_proctor_router
from app.domains.stt.router import router as stt_router
from app.common.llm.benchmark_trace import InterviewTraceMiddleware

# FastAPI Microservice Entrypoint for AI Candidate Answer Evaluation, Mock Interview & CV Rating
app = FastAPI(
    title="Luyện Là Đậu - AI Interview & CV Rating Microservice",
    description="Microservice AI cho Khóa Luận Tốt Nghiệp: Groq API (Qwen 3.8 / OpenAI-compatible), RAG, BERT Score, Answer Relevance, NLI DeBERTa, CV Rating, Anti-Fraud Face Proctoring.",
    version="2.2.0"
)

# CORS middleware for Java Backend / React Frontend cross-origin calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(InterviewTraceMiddleware)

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
app.include_router(stt_router)


@app.get("/")
def root_health_check():
    return {
        "status": "online",
        "service": "AI Interview & CV Rating Microservice",
        "version": "2.1.0",
        "architecture": "Domain-Driven Clean Architecture (interview, cv, common)"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
