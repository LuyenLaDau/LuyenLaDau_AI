from fastapi import APIRouter, HTTPException
from app.schemas import (
    ScenarioARequest, ScenarioAResponse,
    ScenarioBRequest, ScenarioBResponse,
    ComprehensiveEvalRequest, ComprehensiveEvalResponse
)
from app.core.embeddings import embedding_engine
from app.core.ollama_client import ollama_client
from app.core.personas import get_persona_prompt
from app.core.evaluator import composite_evaluator

router = APIRouter(prefix="/evaluate", tags=["Evaluation"])

@router.post("/first-scenario", response_model=ScenarioAResponse)
def evaluate_scenario_a(req: ScenarioARequest):
    """
    Kịch bản A: Có sẵn đáp án chuẩn của chuyên gia.
    Đánh giá Recall (độ bao phủ ý), Precision (độ đi thẳng trọng tâm) và F1-Score.
    """
    try:
        res = embedding_engine.evaluate_scenario_a(req.candidate_answer, req.reference_answer)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đánh giá Kịch bản A: {str(e)}")

@router.post("/second-scenario", response_model=ScenarioBResponse)
def evaluate_scenario_b(req: ScenarioBRequest):
    """
    Kịch bản B: Không có đáp án chuẩn (Answer Relevance - AR).
    Dùng Llama 3.2 3B sinh 3 câu hỏi giả định -> Tính Cosine Similarity với câu hỏi gốc qua MiniLM.
    """
    try:
        persona_prompt = get_persona_prompt(req.persona)
        
        # 1. Ollama (Llama 3.2 3B) sinh 3 câu hỏi giả định
        hypo_questions = ollama_client.generate_hypothetical_questions(req.candidate_answer)
        
        # 2. MiniLM tính Cosine Similarity giữa 3 câu hỏi giả định với câu hỏi gốc
        res = embedding_engine.evaluate_answer_relevance(req.original_question, hypo_questions)
        
        return {
            "answer_relevance_score": res["answer_relevance_score"],
            "generated_questions": hypo_questions,
            "similarities": res["similarities"],
            "rating": res["rating"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đánh giá Kịch bản B: {str(e)}")

@router.post("/comprehensive", response_model=ComprehensiveEvalResponse)
def evaluate_comprehensive(req: ComprehensiveEvalRequest):
    """
    Đánh giá Tổng hợp Toàn diện (Comprehensive Evaluation):
    Kết hợp 60% LLM Judge (SFT+DPO), 25% MiniLM Concept F1, 15% Answer Relevance, DeBERTa NLI Multiplier và Phạt luật.
    """
    try:
        res = composite_evaluator.evaluate(req)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đánh giá Tổng hợp: {str(e)}")

from fastapi import UploadFile, File, Form
from typing import Optional
from app.schemas import CvRateResponse
from app.core.cv_grader import cv_grader

@router.post("/cv", response_model=CvRateResponse)
async def evaluate_cv(
    file: UploadFile = File(...),
    target_role: str = Form(default="Software Engineer"),
    job_description: Optional[str] = Form(default=None)
):
    """
    Đánh giá CV tự động (End-to-End Rate CV):
    - Microsoft MarkItDown chuyển PDF/DOCX thành Markdown.
    - MiniLM BERT đối sánh danh sách Skills với JD (40% điểm Hard Skill).
    - Llama 3.2 3B đánh giá chiều sâu kinh nghiệm/dự án (60% điểm) và sinh chú thích bút đỏ Rough.js.
    """
    try:
        filename = file.filename or "cv_upload.pdf"
        file_bytes = await file.read()
        res = cv_grader.rate_cv(
            file_bytes=file_bytes,
            filename=filename,
            target_role=target_role,
            job_description=job_description
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi trong quá trình chấm điểm CV: {str(e)}")

