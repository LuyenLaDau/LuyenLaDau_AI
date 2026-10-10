import json
import logging
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from app.common.config import settings
from app.common.rating import resolve_rating
from app.common.ml.embeddings import embedding_engine
from app.common.ml.vector_store import vector_store
from app.common.ml.nli import nli_engine
from app.domains.interview.schemas import (
    InterviewStartRequest, InterviewStartResponse,
    InterviewTurnRequest, InterviewTurnResponse,
    InterviewFinalizeRequest, InterviewFinalizeResponse,
    InterviewFinalizeData,
    ScenarioARequest, ScenarioAResponse,
    ScenarioBRequest, ScenarioBResponse,
    ComprehensiveEvalRequest, ComprehensiveEvalResponse,
    RAGQueryRequest, RAGQueryResponse,
    HallucinationRequest, HallucinationResponse
)
from app.domains.interview.personas import get_persona_prompt, PersonaType
from app.domains.interview.context import resolve_request_context
from app.domains.interview.service import interview_service
from app.domains.interview.evaluator import composite_evaluator

logger = logging.getLogger(__name__)

# Router for /mock-interview endpoints
interview_router = APIRouter(prefix="/mock-interview", tags=["Mock Interview Flow"])

# Standalone Router for Root WebSocket endpoints (e.g. /ws/interview/turn)
ws_router = APIRouter(tags=["WebSocket Interview"])

@interview_router.post("/start", response_model=InterviewStartResponse)
def start_interview(req: InterviewStartRequest):
    """
    Bắt đầu buổi phỏng vấn thử:
    Sinh lời chào mở đầu và câu hỏi phỏng vấn đầu tiên dựa trên Persona, vị trí ứng tuyển & cấp độ kinh nghiệm.
    """
    try:
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        res = interview_service.generate_interview_start(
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


@interview_router.post("/turn", response_model=InterviewTurnResponse)
def process_interview_turn(req: InterviewTurnRequest):
    """
    Xử lý một lượt trao đổi phỏng vấn:
    Nhận lịch sử thoại và câu trả lời mới nhất của ứng viên, sinh lời phản hồi/câu hỏi đào sâu tiếp theo.
    """
    try:
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        history_lines = []
        for msg in req.history:
            sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
            history_lines.append(f"{sender_tag}: {msg.content}")
        history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

        retrieved_docs = list(req.context_documents) if req.context_documents else []
        ans_clean = req.candidate_answer.strip().lower()
        is_meta_cmd = any(phrase in ans_clean for phrase in ["đổi câu hỏi", "chuyển câu", "qua câu", "không biết", "hi", "hello"]) or len(ans_clean) < 15

        from app.common.constants import SIMILARITY_THRESHOLD_RAG, RELEVANCE_STEERING_THRESHOLD
        
        # 1. Tier 1: Vector Search with Adaptive Similarity Gating
        is_off_topic = False
        if not retrieved_docs and not is_meta_cmd:
            try:
                scoped_query = f"{context.target_role} {req.candidate_answer}"
                query_vector = embedding_engine.encode([scoped_query])[0].cpu().tolist()
                vector_results = vector_store.similarity_search(query_vector, top_k=2)
                if vector_results:
                    # Chặn tài liệu rác nếu similarity < SIMILARITY_THRESHOLD_RAG (0.65)
                    gated_docs = [
                        r["content"] for r in vector_results
                        if float(r.get("similarity", 0.0)) >= SIMILARITY_THRESHOLD_RAG
                    ]
                    retrieved_docs.extend(gated_docs)
            except Exception as e:
                print(f"[RAG Retrieval Warning] {e}")

        # 2. Tier 3: Off-topic detection against the latest interviewer question
        if not is_meta_cmd and len(ans_clean) >= 15 and history_lines:
            try:
                # Tìm câu hỏi gần nhất của Interviewer trong lịch sử hội thoại
                last_question = ""
                for msg in reversed(req.history):
                    if msg.sender.lower() in ("persona", "interviewer") and msg.content.strip():
                        last_question = msg.content.strip()
                        break
                if last_question:
                    hypo_q = interview_service.generate_hypothetical_questions(req.candidate_answer)
                    if hypo_q:
                        relevance_eval = embedding_engine.evaluate_answer_relevance(last_question, hypo_q)
                        relevance_score = float(relevance_eval.get("answer_relevance_score", 1.0)) * 100.0
                        if relevance_score < RELEVANCE_STEERING_THRESHOLD:
                            is_off_topic = True
            except Exception as e:
                print(f"[Steering Check Warning] {e}")

        interviewer_reply = interview_service.generate_interview_turn(
            persona_prompt=context.persona_prompt,
            target_role=context.target_role,
            seniority_level=context.seniority,
            history_text=history_text,
            candidate_answer=req.candidate_answer,
            job_description=req.job_description,
            context_docs=retrieved_docs,
            is_off_topic=is_off_topic,
            phase=req.phase or "normal",
            remaining_seconds=req.remaining_seconds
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


async def handle_interview_turn_ws(websocket: WebSocket):
    """
    Core WebSocket handler for streaming interview turn tokens from Groq LLM.
    """
    await websocket.accept()
    try:
        while True:
            try:
                data = await websocket.receive_json()
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.info(f"[WS receive error/disconnect] {e}")
                break

            if not isinstance(data, dict):
                await websocket.send_json({"type": "error", "message": "Payload must be a JSON object"})
                continue

            # Support client sending stop command
            if data.get("action") == "stop":
                await websocket.send_json({"type": "stopped", "message": "Generation stopped by user"})
                continue

            persona_val = data.get("persona", "strict_tech_lead")
            target_role = data.get("target_role", "Backend Software Engineer")
            seniority_level = data.get("seniority_level", "junior")
            candidate_answer = data.get("candidate_answer", "")
            history_data = data.get("history", [])
            job_description = data.get("job_description")
            context_documents = data.get("context_documents", [])
            phase = data.get("phase", "normal")
            remaining_seconds = data.get("remaining_seconds")

            context = resolve_request_context(
                persona=persona_val,
                target_role=target_role,
                seniority_level=seniority_level
            )

            history_lines = []
            for msg in history_data:
                sender_val = msg.get("sender", "") if isinstance(msg, dict) else getattr(msg, "sender", "")
                content_val = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                sender_tag = "Interviewer" if str(sender_val).lower() in ("persona", "interviewer") else "Candidate"
                history_lines.append(f"{sender_tag}: {content_val}")
            history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

            retrieved_docs = list(context_documents) if context_documents else []
            ans_clean = str(candidate_answer).strip().lower()
            is_meta_cmd = any(phrase in ans_clean for phrase in ["đổi câu hỏi", "chuyển câu", "qua câu", "không biết", "hi", "hello"]) or len(ans_clean) < 15

            from app.common.constants import SIMILARITY_THRESHOLD_RAG, RELEVANCE_STEERING_THRESHOLD

            # 1. Tier 1: Vector Search with Adaptive Similarity Gating
            is_off_topic = False
            if not retrieved_docs and not is_meta_cmd:
                try:
                    scoped_query = f"{context.target_role} {candidate_answer}"
                    query_vector = embedding_engine.encode([scoped_query])[0].cpu().tolist()
                    vector_results = vector_store.similarity_search(query_vector, top_k=2)
                    if vector_results:
                        gated_docs = [
                            r["content"] for r in vector_results
                            if float(r.get("similarity", 0.0)) >= SIMILARITY_THRESHOLD_RAG
                        ]
                        retrieved_docs.extend(gated_docs)
                except Exception as e:
                    logger.warning(f"[WS RAG Retrieval Warning] {e}")

            # 2. Tier 3: Off-topic detection against the latest interviewer question
            if not is_meta_cmd and len(ans_clean) >= 15 and history_lines:
                try:
                    last_question = ""
                    for msg in reversed(history_data):
                        sender_val = msg.get("sender", "") if isinstance(msg, dict) else getattr(msg, "sender", "")
                        content_val = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                        if str(sender_val).lower() in ("persona", "interviewer") and str(content_val).strip():
                            last_question = str(content_val).strip()
                            break
                    if last_question:
                        hypo_q = interview_service.generate_hypothetical_questions(candidate_answer)
                        if hypo_q:
                            relevance_eval = embedding_engine.evaluate_answer_relevance(last_question, hypo_q)
                            relevance_score = float(relevance_eval.get("answer_relevance_score", 1.0)) * 100.0
                            if relevance_score < RELEVANCE_STEERING_THRESHOLD:
                                is_off_topic = True
                except Exception as e:
                    logger.warning(f"[WS Steering Check Warning] {e}")

            # 3. Stream tokens
            full_tokens = []
            try:
                async for token in interview_service.generate_interview_turn_stream(
                    persona_prompt=context.persona_prompt,
                    target_role=context.target_role,
                    seniority_level=context.seniority,
                    history_text=history_text,
                    candidate_answer=candidate_answer,
                    job_description=job_description,
                    context_docs=retrieved_docs,
                    is_off_topic=is_off_topic,
                    phase=phase,
                    remaining_seconds=remaining_seconds
                ):
                    full_tokens.append(token)
                    await websocket.send_json({"type": "token", "content": token})

                full_text = "".join(full_tokens).strip()
                await websocket.send_json({
                    "type": "done",
                    "full_text": full_text,
                    "persona_used": context.persona_val,
                    "is_followup": True
                })
            except WebSocketDisconnect:
                logger.info("[WS Client Disconnected during stream]")
                break
            except Exception as e:
                logger.error(f"[WS Stream Error] {e}")
                await websocket.send_json({"type": "error", "message": str(e)})

    except WebSocketDisconnect:
        logger.info("[WebSocket client disconnected cleanly]")
    except Exception as e:
        logger.error(f"[WebSocket unexpected exception] {e}")
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@interview_router.websocket("/ws/turn")
async def websocket_interview_turn_scoped(websocket: WebSocket):
    await handle_interview_turn_ws(websocket)


@interview_router.websocket("/ws/interview/turn")
async def websocket_interview_turn_scoped_full(websocket: WebSocket):
    await handle_interview_turn_ws(websocket)


@ws_router.websocket("/ws/interview/turn")
async def websocket_interview_turn_root(websocket: WebSocket):
    await handle_interview_turn_ws(websocket)


@interview_router.post("/turn-stream")
async def process_interview_turn_sse(req: InterviewTurnRequest):
    """
    SSE (Server-Sent Events) endpoint cho lượt phỏng vấn:
    Hỗ trợ text streaming trực tiếp qua HTTP cho các client không dùng WebSocket.
    """
    try:
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        history_lines = []
        for msg in req.history:
            sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
            history_lines.append(f"{sender_tag}: {msg.content}")
        history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

        retrieved_docs = list(req.context_documents) if req.context_documents else []
        ans_clean = req.candidate_answer.strip().lower()
        is_meta_cmd = any(phrase in ans_clean for phrase in ["đổi câu hỏi", "chuyển câu", "qua câu", "không biết", "hi", "hello"]) or len(ans_clean) < 15

        from app.common.constants import SIMILARITY_THRESHOLD_RAG, RELEVANCE_STEERING_THRESHOLD

        is_off_topic = False
        if not retrieved_docs and not is_meta_cmd:
            try:
                scoped_query = f"{context.target_role} {req.candidate_answer}"
                query_vector = embedding_engine.encode([scoped_query])[0].cpu().tolist()
                vector_results = vector_store.similarity_search(query_vector, top_k=2)
                if vector_results:
                    gated_docs = [
                        r["content"] for r in vector_results
                        if float(r.get("similarity", 0.0)) >= SIMILARITY_THRESHOLD_RAG
                    ]
                    retrieved_docs.extend(gated_docs)
            except Exception as e:
                logger.warning(f"[SSE RAG Retrieval Warning] {e}")

        if not is_meta_cmd and len(ans_clean) >= 15 and history_lines:
            try:
                last_question = ""
                for msg in reversed(req.history):
                    if msg.sender.lower() in ("persona", "interviewer") and msg.content.strip():
                        last_question = msg.content.strip()
                        break
                if last_question:
                    hypo_q = interview_service.generate_hypothetical_questions(req.candidate_answer)
                    if hypo_q:
                        relevance_eval = embedding_engine.evaluate_answer_relevance(last_question, hypo_q)
                        relevance_score = float(relevance_eval.get("answer_relevance_score", 1.0)) * 100.0
                        if relevance_score < RELEVANCE_STEERING_THRESHOLD:
                            is_off_topic = True
            except Exception as e:
                logger.warning(f"[SSE Steering Check Warning] {e}")

        async def sse_event_stream():
            full_tokens = []
            try:
                async for token in interview_service.generate_interview_turn_stream(
                    persona_prompt=context.persona_prompt,
                    target_role=context.target_role,
                    seniority_level=context.seniority,
                    history_text=history_text,
                    candidate_answer=req.candidate_answer,
                    job_description=req.job_description,
                    context_docs=retrieved_docs,
                    is_off_topic=is_off_topic,
                    phase=req.phase or "normal",
                    remaining_seconds=req.remaining_seconds
                ):
                    full_tokens.append(token)
                    chunk = json.dumps({"type": "token", "content": token}, ensure_ascii=False)
                    yield f"data: {chunk}\n\n"

                full_text = "".join(full_tokens).strip()
                done_chunk = json.dumps({
                    "type": "done",
                    "full_text": full_text,
                    "persona_used": context.persona_val,
                    "is_followup": True
                }, ensure_ascii=False)
                yield f"data: {done_chunk}\n\n"
            except Exception as e:
                err_chunk = json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False)
                yield f"data: {err_chunk}\n\n"

        return StreamingResponse(sse_event_stream(), media_type="text/event-stream")
    except Exception as e:
        logger.error(f"[SSE Turn Stream Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi khởi tạo luồng stream: {str(e)}")


@interview_router.post("/finalize-feedback", response_model=InterviewFinalizeResponse)
def finalize_interview_feedback(req: InterviewFinalizeRequest):
    """
    Tổng kết và đánh giá toàn bộ buổi phỏng vấn:
    Phân tích nhật ký các lượt thoại, tính overall score và sinh nhận xét chi tiết.
    """
    try:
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

        summary_res = interview_service.generate_interview_finalize(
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


# Router for /evaluate candidate answers
evaluate_answer_router = APIRouter(prefix="/evaluate", tags=["Candidate Answer Evaluation"])

@evaluate_answer_router.post("/first-scenario", response_model=ScenarioAResponse)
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


@evaluate_answer_router.post("/second-scenario", response_model=ScenarioBResponse)
def evaluate_scenario_b(req: ScenarioBRequest):
    """
    Kịch bản B: Không có đáp án chuẩn (Answer Relevance - AR).
    Dùng Cloud LLM API sinh 3 câu hỏi giả định -> Tính Cosine Similarity với câu hỏi gốc qua MiniLM.
    """
    try:
        hypo_questions = interview_service.generate_hypothetical_questions(req.candidate_answer)
        res = embedding_engine.evaluate_answer_relevance(req.original_question, hypo_questions)
        return {
            "answer_relevance_score": res["answer_relevance_score"],
            "generated_questions": hypo_questions,
            "similarities": res["similarities"],
            "rating": res["rating"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đánh giá Kịch bản B: {str(e)}")


@evaluate_answer_router.post("/comprehensive", response_model=ComprehensiveEvalResponse)
def evaluate_comprehensive(req: ComprehensiveEvalRequest):
    """
    Đánh giá Tổng hợp Toàn diện (Comprehensive Evaluation):
    Kết hợp 60% Cloud LLM Judge, 25% MiniLM Concept F1, 15% Answer Relevance, DeBERTa NLI Multiplier và Phạt luật.
    """
    try:
        res = composite_evaluator.evaluate(req)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi đánh giá Tổng hợp: {str(e)}")


# Router for /rag query
rag_router = APIRouter(prefix="/rag", tags=["RAG (Retrieval-Augmented Generation)"])

@rag_router.post("/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest):
    """
    RAG Endpoint: 
    1. Retrieval qua PostgreSQL pgvector hoặc văn bản truyền trực tiếp.
    2. Persona System Prompt gắn vào prompt Cloud LLM API.
    """
    try:
        from app.common.llm.client import api_llm_client
        retrieved_contexts = []
        citations = []

        from app.common.constants import SIMILARITY_THRESHOLD_RAG
        query_vector = embedding_engine.encode([req.question])[0].cpu().tolist()
        vector_results = vector_store.similarity_search(query_vector, top_k=req.top_k)
        if vector_results:
            for r in vector_results:
                sim = float(r.get("similarity", 0.0))
                if sim >= SIMILARITY_THRESHOLD_RAG:
                    retrieved_contexts.append(r["content"])
                    citations.append({
                        "citation": r.get("citation", ""),
                        "source_file": r.get("metadata", {}).get("source_file", ""),
                        "doc_type": r.get("metadata", {}).get("doc_type", ""),
                        "similarity": sim,
                        "metadata": r.get("metadata", {})
                    })

        if req.context_documents:
            retrieved_contexts.extend(req.context_documents)

        selected_persona = req.persona or PersonaType.STRICT_TECH_LEAD
        persona_prompt = get_persona_prompt(selected_persona)

        full_context_str = "\n---\n".join(retrieved_contexts) if retrieved_contexts else "Không có văn bản tham khảo bổ sung."
        prompt = (
            f"{persona_prompt}\n\n"
            f"Tài liệu tham khảo:\n{full_context_str}\n\n"
            f"Câu hỏi: {req.question}\n\n"
            f"Trả lời:"
        )
        generated_answer = api_llm_client.generate(prompt, temperature=0.2)

        return {
            "retrieved_contexts": retrieved_contexts,
            "citations": citations,
            "generated_answer": generated_answer,
            "persona_used": str(selected_persona.value if hasattr(selected_persona, "value") else selected_persona)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi quy trình RAG: {str(e)}")


# Router for /hallucination check
hallucination_router = APIRouter(prefix="/hallucination", tags=["Hallucination Control (NLI)"])

@hallucination_router.post("/check", response_model=HallucinationResponse)
def check_hallucination(req: HallucinationRequest):
    """
    Kiểm soát đầu ra (Output Evaluation): Dùng Natural Language Inference (NLI) DeBERTa
    để phát hiện thông tin ảo tưởng/bịa đặt (Hallucination) so với tài liệu tham khảo.
    """
    try:
        res = nli_engine.evaluate_hallucination(req.premise_context, req.ai_hypothesis)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi kiểm tra ảo tưởng NLI: {str(e)}")
