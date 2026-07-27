from fastapi import APIRouter, HTTPException
from app.schemas import (
    ScenarioARequest, ScenarioAResponse,
    ScenarioBRequest, ScenarioBResponse
)
from app.core.embeddings import embedding_engine
from app.core.ollama_client import ollama_client
from app.core.personas import get_persona_prompt

router = APIRouter(prefix="/api/v1/evaluate", tags=["Evaluation"])

@router.post("/scenario-a", response_model=ScenarioAResponse)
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

@router.post("/scenario-b", response_model=ScenarioBResponse)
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
