from fastapi import APIRouter, HTTPException
from app.schemas import (
    InterviewStartRequest, InterviewStartResponse,
    InterviewTurnRequest, InterviewTurnResponse,
    InterviewFinalizeRequest, InterviewFinalizeResponse,
    InterviewFinalizeData, PersonaEnum
)
from app.core.personas import get_persona_prompt
from app.core.ollama_client import ollama_client
from app.core.config import settings

router = APIRouter(prefix="/mock-interview", tags=["Mock Interview Flow"])

def _resolve_rating(score: float) -> str:
    score_val = min(100.0, max(0.0, float(score)))
    for (low, high), rating in settings.COMPREHENSIVE_RATING.items():
        if low <= score_val <= high + 0.001:
            return rating
    return "Đạt / Tạm ổn"

@router.post("/start", response_model=InterviewStartResponse)
def start_interview(req: InterviewStartRequest):
    """
    Bắt đầu buổi phỏng vấn thử:
    Sinh lời chào mở đầu và câu hỏi phỏng vấn đầu tiên dựa trên Persona, vị trí ứng tuyển & cấp độ kinh nghiệm.
    """
    try:
        persona = req.persona or PersonaEnum.STRICT_TECH_LEAD
        persona_val = persona.value if hasattr(persona, "value") else str(persona)
        persona_prompt = get_persona_prompt(persona_val)
        target_role = req.target_role or "Software Engineer"
        seniority = req.seniority_level.value if req.seniority_level and hasattr(req.seniority_level, "value") else str(req.seniority_level or "junior")

        res = ollama_client.generate_interview_start(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority,
            job_description=req.job_description,
            cv_summary=req.cv_summary
        )

        return {
            "status": "success",
            "persona_used": persona_val,
            "target_role": target_role,
            "seniority_level": seniority,
            "greeting": res["greeting"],
            "first_question": res["first_question"]
        }
    except Exception as e:
        print(f"[Start Interview Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi khởi tạo phỏng vấn: {str(e)}")

@router.post("/turn", response_model=InterviewTurnResponse)
def process_interview_turn(req: InterviewTurnRequest):
    """
    Xử lý một lượt trao đổi phỏng vấn:
    Nhận lịch sử thoại và câu trả lời mới nhất của ứng viên, sinh lời phản hồi/câu hỏi đào sâu tiếp theo.
    """
    try:
        persona = req.persona or PersonaEnum.STRICT_TECH_LEAD
        persona_val = persona.value if hasattr(persona, "value") else str(persona)
        persona_prompt = get_persona_prompt(persona_val)
        target_role = req.target_role or "Software Engineer"
        seniority = req.seniority_level.value if req.seniority_level and hasattr(req.seniority_level, "value") else str(req.seniority_level or "junior")

        # Format conversation history
        history_lines = []
        for msg in req.history:
            sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
            history_lines.append(f"{sender_tag}: {msg.content}")
        history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

        # RAG Retrieval via pgvector / MiniLM with role-scoped query guard
        retrieved_docs = list(req.context_documents) if req.context_documents else []
        ans_clean = req.candidate_answer.strip().lower()
        is_meta_cmd = any(phrase in ans_clean for phrase in ["đổi câu hỏi", "chuyển câu", "qua câu", "không biết", "hi", "hello"]) or len(ans_clean) < 15
        
        if not retrieved_docs and not is_meta_cmd:
            try:
                from app.core.embeddings import embedding_engine
                from app.core.vector_store import vector_store
                scoped_query = f"{target_role} {req.candidate_answer}"
                query_vector = embedding_engine.encode([scoped_query])[0].cpu().tolist()
                vector_results = vector_store.similarity_search(query_vector, top_k=2)
                if vector_results:
                    retrieved_docs.extend([r["content"] for r in vector_results])
            except Exception as e:
                print(f"[RAG Retrieval Warning] {e}")

        interviewer_reply = ollama_client.generate_interview_turn(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority,
            history_text=history_text,
            candidate_answer=req.candidate_answer,
            job_description=req.job_description,
            context_docs=retrieved_docs
        )

        return {
            "status": "success",
            "persona_used": persona_val,
            "interviewer_reply": interviewer_reply,
            "is_followup": True
        }
    except Exception as e:
        print(f"[Interview Turn Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý lượt phỏng vấn: {str(e)}")

@router.post("/finalize-feedback", response_model=InterviewFinalizeResponse)
def finalize_interview_feedback(req: InterviewFinalizeRequest):
    """
    Tổng kết và đánh giá toàn bộ buổi phỏng vấn:
    Phân tích nhật ký các lượt thoại, tính overall score và sinh nhận xét chi tiết.
    """
    try:
        persona = req.persona or PersonaEnum.STRICT_TECH_LEAD
        persona_val = persona.value if hasattr(persona, "value") else str(persona)
        persona_prompt = get_persona_prompt(persona_val)
        target_role = req.target_role or "Software Engineer"
        seniority = req.seniority_level.value if req.seniority_level and hasattr(req.seniority_level, "value") else str(req.seniority_level or "junior")

        history_lines = []
        for msg in req.history:
            sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
            history_lines.append(f"{sender_tag}: {msg.content}")
        history_text = "\n".join(history_lines) if history_lines else "Không có cuộc hội thoại để đánh giá."

        summary_res = ollama_client.generate_interview_finalize(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority,
            history_text=history_text
        )

        score = min(100.0, max(0.0, float(summary_res["overall_score"])))
        rating = _resolve_rating(score)

        return {
            "status": "success",
            "data": InterviewFinalizeData(
                overall_score=score,
                overall_rating=rating,
                technical_score=summary_res.get("technical_score"),
                communication_score=summary_res.get("communication_score"),
                problem_solving_score=summary_res.get("problem_solving_score"),
                system_design_score=summary_res.get("system_design_score"),
                confidence_score=summary_res.get("confidence_score"),
                culture_fit_score=summary_res.get("culture_fit_score"),
                rubrics=summary_res.get("rubrics", []),
                strengths=summary_res["strengths"],
                weaknesses=summary_res["weaknesses"],
                recommendations=summary_res["recommendations"],
                summary_comment=summary_res["summary_comment"]
            )
        }
    except Exception as e:
        print(f"[Finalize Feedback Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi tổng kết phỏng vấn: {str(e)}")

