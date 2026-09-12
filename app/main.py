from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import evaluate, rag, hallucination, interview

# FastAPI Microservice Entrypoint for AI Answer Evaluation & Mock Interview Flow
app = FastAPI(
    title="AI Candidate Answer Evaluation & Hallucination Control API",
    description="Microservice AI cho Khóa Luận Tốt Nghiệp: Llama 3.2 3B, RAG, BERT Score, Answer Relevance, NLI DeBERTa.",
    version="2.0.1"
)


# CORS middleware for Java Backend / React Frontend cross-origin calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register Routers
app.include_router(evaluate.router)
app.include_router(rag.router)
app.include_router(hallucination.router)
app.include_router(interview.router)


@app.get("/")
def root_health_check():
    return {
        "status": "online",
        "service": "AI Answer Evaluation Microservice",
        "version": "2.0.0",
        "architecture": "Clean Router-Core Pattern"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
