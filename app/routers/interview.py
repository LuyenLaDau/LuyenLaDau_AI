from fastapi import APIRouter, HTTPException, UploadFile, File
from app.schemas import (
    InterviewStartRequest, InterviewStartResponse,
    InterviewTurnRequest, InterviewTurnResponse,
    InterviewFinalizeRequest, InterviewFinalizeResponse,
    InterviewFinalizeData, PersonaEnum, CvParseResponse
)
from app.core.personas import get_persona_prompt
from app.core.ollama_client import ollama_client
from app.core.config import settings
from app.core.doc_parser import doc_parser
from app.core.rating import resolve_rating

router = APIRouter(prefix="/mock-interview", tags=["Mock Interview Flow"])

@router.post("/parse-cv", response_model=CvParseResponse)
async def parse_cv_to_markdown(file: UploadFile = File(...)):
    """
    Nhận file CV (PDF hoặc DOCX) và chuyển đổi sang định dạng Markdown
    bằng Microsoft MarkItDown — giúp LLM hiểu cấu trúc CV tốt hơn.
    """
    try:
        filename = file.filename or "upload"
        file_bytes = await file.read()
        markdown_text = doc_parser.parse_bytes_to_markdown(file_bytes, filename)
        return CvParseResponse(status="success", markdown_text=markdown_text)
    except (ValueError, RuntimeError) as e:
        # Known validation/parsing errors — return structured error, not HTTP 500
        return CvParseResponse(status="error", markdown_text=None, message=str(e))
    except Exception as e:
        print(f"[Parse CV Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi không xác định khi phân tích CV: {str(e)}")


# _resolve_rating function removed - using shared resolver from app.core.rating

@router.post("/start", response_model=InterviewStartResponse)
def start_interview(req: InterviewStartRequest):
    """
    Bắt đầu buổi phỏng vấn thử:
    Sinh lời chào mở đầu và câu hỏi phỏng vấn đầu tiên dựa trên Persona, vị trí ứng tuyển & cấp độ kinh nghiệm.
    """
    try:
        from app.core.utils import resolve_request_context
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        res = ollama_client.generate_interview_start(
            persona_prompt=context.persona_prompt,
            target_role=context.target_role,
            seniority_level=context.seniority,
            job_description=req.job_description,
            cv_summary=req.cv_summary
        )

        return {
            "status": "success",
            "persona_used": context.persona_val,
            "target_role": context.target_role,
            "seniority_level": context.seniority,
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
        from app.core.utils import resolve_request_context
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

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
                scoped_query = f"{context.target_role} {req.candidate_answer}"
                query_vector = embedding_engine.encode([scoped_query])[0].cpu().tolist()
                vector_results = vector_store.similarity_search(query_vector, top_k=2)
                if vector_results:
                    retrieved_docs.extend([r["content"] for r in vector_results])
            except Exception as e:
                print(f"[RAG Retrieval Warning] {e}")

        interviewer_reply = ollama_client.generate_interview_turn(
            persona_prompt=context.persona_prompt,
            target_role=context.target_role,
            seniority_level=context.seniority,
            history_text=history_text,
            candidate_answer=req.candidate_answer,
            job_description=req.job_description,
            context_docs=retrieved_docs
        )

        return {
            "status": "success",
            "persona_used": context.persona_val,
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
        from app.core.utils import resolve_request_context
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        history_lines = []
        for msg in req.history:
            sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
            history_lines.append(f"{sender_tag}: {msg.content}")
        history_text = "\n".join(history_lines) if history_lines else "Không có cuộc hội thoại để đánh giá."

        summary_res = ollama_client.generate_interview_finalize(
            persona_prompt=context.persona_prompt,
            target_role=context.target_role,
            seniority_level=context.seniority,
            history_text=history_text
        )

        score = min(100.0, max(0.0, float(summary_res["overall_score"])))
        rating = resolve_rating(score, settings.COMPREHENSIVE_RATING)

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

