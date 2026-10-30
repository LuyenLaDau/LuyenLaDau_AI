import json
import logging
import asyncio
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Response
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
    HallucinationRequest, HallucinationResponse,
    TTSStreamRequest
)
from app.domains.interview.personas import get_persona_prompt, PersonaType
from app.domains.interview.context import resolve_request_context
from app.domains.interview.service import interview_service
from app.domains.interview.evaluator import composite_evaluator
from app.domains.interview.memory import build_hybrid_history, rolling_memory_manager, memory_service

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
async def process_interview_turn(req: InterviewTurnRequest):
    """
    Xử lý một lượt trao đổi phỏng vấn:
    Nhận lịch sử thoại và câu trả lời mới nhất của ứng viên, sinh lời phản hồi/câu hỏi đào sâu tiếp theo.
    Tích hợp Hybrid Edge-Cloud Rolling Memory để giữ prompt siêu nhẹ (~1,500 tokens).
    """
    try:
        context = resolve_request_context(
            persona=req.persona,
            target_role=req.target_role,
            seniority_level=req.seniority_level
        )

        session_id = str(req.session_id or "default_session").strip()
        from app.common.llm.client import api_llm_client
        is_hybrid = getattr(settings, "ENABLE_HYBRID_MEMORY", True) and api_llm_client.is_local

        effective_summary = None
        if is_hybrid:
            current_summary = req.rolling_summary or rolling_memory_manager.get_summary(session_id)
            history_text, effective_summary = build_hybrid_history(
                history=req.history,
                rolling_summary=current_summary,
                recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
            )
        else:
            history_lines = []
            for msg in req.history:
                sender_tag = "Interviewer" if msg.sender.lower() in ("persona", "interviewer") else "Candidate"
                history_lines.append(f"{sender_tag}: {msg.content}")
            history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

        retrieved_docs = list(req.context_documents) if req.context_documents else []
        ans_clean = req.candidate_answer.strip().lower()
        SKIP_KEYWORDS = [
            "đổi câu", "câu khác", "chuyển câu", "qua câu", "bỏ qua", "skip",
            "không biết", "chưa biết", "chưa tìm hiểu", "chưa rõ", "pass",
            "câu tiếp", "tiếp theo", "hỏi câu khác", "khác đi", "hỏi câu khác dùm",
            "sang câu khác", "đổi đi", "câu mới", "next", "chuyển đi"
        ]
        CLARIFY_KEYWORDS = [
            "là sao", "ý là sao", "nghĩa là gì", "nghĩa là sao", "chưa hiểu",
            "không hiểu", "nói rõ", "giải thích", "ý anh là", "ý bạn là", "cụ thể hơn", "ý em là"
        ]
        from app.common.constants import TOXIC_KEYWORDS, SIMILARITY_THRESHOLD_RAG, RELEVANCE_STEERING_THRESHOLD
        is_toxic = any(kw in ans_clean for kw in TOXIC_KEYWORDS) or any(w in ans_clean for w in ["biến", "cút", "mày", "đéo", "đm"])
        is_skip_cmd = not is_toxic and any(phrase in ans_clean for phrase in SKIP_KEYWORDS)
        is_clarify_cmd = not is_toxic and any(phrase in ans_clean for phrase in CLARIFY_KEYWORDS)
        is_meta_cmd = not is_toxic and (is_skip_cmd or is_clarify_cmd or any(phrase in ans_clean for phrase in ["hi", "hello", "xin chào", "alo", "chào"]) or len(ans_clean) < 15)
        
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
        if not is_meta_cmd and len(ans_clean) >= 15 and req.history:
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
            remaining_seconds=req.remaining_seconds,
            rolling_summary=effective_summary
        )

        # Kích hoạt Async Background Task để nén các lượt cũ nếu đạt mốc >= 5
        if is_hybrid and len(req.history) >= getattr(settings, "HYBRID_MEMORY_TRIGGER_THRESHOLD", 5):
            asyncio.create_task(
                rolling_memory_manager.async_update_rolling_summary(
                    session_id=session_id,
                    history=req.history,
                    recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
                )
            )

        latest_summary = rolling_memory_manager.get_summary(session_id) or effective_summary or None
        memory_metrics = rolling_memory_manager.get_session_metrics(session_id, len(req.history))

        return {
            "status": "success",
            "persona_used": context.persona_val,
            "interviewer_reply": interviewer_reply,
            "is_followup": True,
            "rolling_summary": latest_summary,
            "hybrid_memory_status": memory_metrics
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
            session_id = str(data.get("session_id") or data.get("sessionId") or f"ws_{id(websocket)}").strip()
            rolling_summary_in = data.get("rolling_summary")

            context = resolve_request_context(
                persona=persona_val,
                target_role=target_role,
                seniority_level=seniority_level
            )

            from app.common.llm.client import api_llm_client
            is_hybrid = getattr(settings, "ENABLE_HYBRID_MEMORY", True) and api_llm_client.is_local

            effective_summary = None
            if is_hybrid:
                current_summary = rolling_summary_in or rolling_memory_manager.get_summary(session_id)
                history_text, effective_summary = build_hybrid_history(
                    history=history_data,
                    rolling_summary=current_summary,
                    recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
                )
            else:
                history_lines = []
                for msg in history_data:
                    sender_val = msg.get("sender", "") if isinstance(msg, dict) else getattr(msg, "sender", "")
                    content_val = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
                    sender_tag = "Interviewer" if str(sender_val).lower() in ("persona", "interviewer") else "Candidate"
                    history_lines.append(f"{sender_tag}: {content_val}")
                history_text = "\n".join(history_lines) if history_lines else "Chưa có cuộc hội thoại trước đó."

            logger.info(
                f"🧠 [WS Turn Request] Session: '{session_id}' | "
                f"History msgs: {len(history_data)} | "
                f"Hybrid: {is_hybrid} | Has Summary: {bool(effective_summary)}"
            )

            retrieved_docs = list(context_documents) if context_documents else []
            ans_clean = str(candidate_answer).strip().lower()
            SKIP_KEYWORDS = [
                "đổi câu", "câu khác", "chuyển câu", "qua câu", "bỏ qua", "skip",
                "không biết", "chưa biết", "chưa tìm hiểu", "chưa rõ", "pass",
                "câu tiếp", "tiếp theo", "hỏi câu khác", "khác đi", "hỏi câu khác dùm",
                "sang câu khác", "đổi đi", "câu mới", "next", "chuyển đi"
            ]
            CLARIFY_KEYWORDS = [
                "là sao", "ý là sao", "nghĩa là gì", "nghĩa là sao", "chưa hiểu",
                "không hiểu", "nói rõ", "giải thích", "ý anh là", "ý bạn là", "cụ thể hơn", "ý em là"
            ]
            from app.common.constants import TOXIC_KEYWORDS, SIMILARITY_THRESHOLD_RAG, RELEVANCE_STEERING_THRESHOLD
            is_toxic = any(kw in ans_clean for kw in TOXIC_KEYWORDS) or any(w in ans_clean for w in ["biến", "cút", "mày", "đéo", "đm"])
            is_skip_cmd = not is_toxic and any(phrase in ans_clean for phrase in SKIP_KEYWORDS)
            is_clarify_cmd = not is_toxic and any(phrase in ans_clean for phrase in CLARIFY_KEYWORDS)
            is_meta_cmd = not is_toxic and (is_skip_cmd or is_clarify_cmd or any(phrase in ans_clean for phrase in ["hi", "hello", "xin chào", "alo", "chào"]) or len(ans_clean) < 15)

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
            if not is_meta_cmd and len(ans_clean) >= 15 and history_data:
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

            # 3. Stream tokens and synthesize audio chunks sequentially in background
            from app.domains.interview.sentence_splitter import StreamSentenceSplitter
            from app.domains.interview.tts_service import tts_service

            full_tokens = []
            splitter = StreamSentenceSplitter()
            sentence_index = 0
            audio_queue: asyncio.Queue = asyncio.Queue()

            async def _audio_worker():
                while True:
                    item = await audio_queue.get()
                    if item is None:
                        audio_queue.task_done()
                        break
                    sent_text, s_idx = item
                    try:
                        res = await tts_service.synthesize_sentence(sent_text, persona=context.persona_val)
                        if res and websocket.client_state.name == "CONNECTED":
                            await websocket.send_json({
                                "type": "audio",
                                "sentence_id": s_idx,
                                "text": sent_text,
                                "audio_base64": res["audio_base64"],
                                "sample_rate": res["sample_rate"],
                                "duration": res["duration"],
                                "voice": res["voice"],
                                "is_last_chunk": False,
                            })
                    except Exception as tts_err:
                        logger.warning(f"[WS TTS Worker Warning] {tts_err}")
                    finally:
                        audio_queue.task_done()

            audio_worker_task = asyncio.create_task(_audio_worker())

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
                    remaining_seconds=remaining_seconds,
                    rolling_summary=effective_summary
                ):
                    full_tokens.append(token)
                    await websocket.send_json({"type": "token", "content": token})

                    # Check for completed sentence to trigger audio synthesis
                    sentence_chunk = splitter.add_token(token)
                    if sentence_chunk:
                        await audio_queue.put((sentence_chunk, sentence_index))
                        sentence_index += 1

                # Flush any remaining sentence in buffer
                remaining_clause = splitter.flush()
                if remaining_clause:
                    await audio_queue.put((remaining_clause, sentence_index))
                    sentence_index += 1

                # Stop worker and await completion of all audio synthesis and sending
                await audio_queue.put(None)
                await audio_worker_task

                full_text = "".join(full_tokens).strip()
                latest_summary = rolling_memory_manager.get_summary(session_id) or effective_summary or ""
                memory_metrics = rolling_memory_manager.get_session_metrics(session_id, len(history_data))
                await websocket.send_json({
                    "type": "done",
                    "full_text": full_text,
                    "persona_used": context.persona_val,
                    "is_followup": True,
                    "rolling_summary": latest_summary,
                    "hybrid_memory_status": memory_metrics
                })

                # Background Task Trigger: nén các lượt cũ (> 4 lượt) chạy ngầm hoàn toàn
                if is_hybrid and len(history_data) >= getattr(settings, "HYBRID_MEMORY_TRIGGER_THRESHOLD", 5):
                    asyncio.create_task(
                        rolling_memory_manager.async_update_rolling_summary(
                            session_id=session_id,
                            history=history_data,
                            recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
                        )
                    )
            except WebSocketDisconnect:
                logger.info("[WS Client Disconnected during stream]")
                if not audio_worker_task.done():
                    audio_worker_task.cancel()
                break
            except Exception as e:
                logger.error(f"[WS Stream Error] {e}")
                if not audio_worker_task.done():
                    audio_worker_task.cancel()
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

        session_id = str(req.session_id or "default_sse_session").strip()
        from app.common.llm.client import api_llm_client
        is_hybrid = getattr(settings, "ENABLE_HYBRID_MEMORY", True) and api_llm_client.is_local

        effective_summary = None
        if is_hybrid:
            current_summary = req.rolling_summary or rolling_memory_manager.get_summary(session_id)
            history_text, effective_summary = build_hybrid_history(
                history=req.history,
                rolling_summary=current_summary,
                recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
            )
        else:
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

        if not is_meta_cmd and len(ans_clean) >= 15 and req.history:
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
                    remaining_seconds=req.remaining_seconds,
                    rolling_summary=effective_summary
                ):
                    full_tokens.append(token)
                    chunk = json.dumps({"type": "token", "content": token}, ensure_ascii=False)
                    yield f"data: {chunk}\n\n"

                full_text = "".join(full_tokens).strip()
                latest_summary = rolling_memory_manager.get_summary(session_id) or effective_summary or ""
                memory_metrics = rolling_memory_manager.get_session_metrics(session_id, len(req.history))
                done_chunk = json.dumps({
                    "type": "done",
                    "full_text": full_text,
                    "persona_used": context.persona_val,
                    "is_followup": True,
                    "rolling_summary": latest_summary,
                    "hybrid_memory_status": memory_metrics
                }, ensure_ascii=False)
                yield f"data: {done_chunk}\n\n"

                # Trigger background rolling summarization
                if is_hybrid and len(req.history) >= getattr(settings, "HYBRID_MEMORY_TRIGGER_THRESHOLD", 5):
                    asyncio.create_task(
                        rolling_memory_manager.async_update_rolling_summary(
                            session_id=session_id,
                            history=req.history,
                            recent_turns_count=getattr(settings, "HYBRID_MEMORY_RECENT_TURNS", 4)
                        )
                    )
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


@interview_router.get("/persona-voice-preview")
async def get_persona_voice_preview(persona: str = "strict_tech_lead"):
    """
    Cung cấp audio WAV mẫu giọng đọc cho từng Persona để ứng viên nghe thử lúc chọn interviewer.
    """
    from app.domains.interview.tts_service import tts_service
    wav_bytes = await tts_service.get_sample_wav_bytes(persona)
    if not wav_bytes:
        raise HTTPException(status_code=500, detail="Không thể tạo mẫu âm thanh giọng đọc")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=86400",
            "Content-Disposition": f'inline; filename="{persona}_voice_sample.wav"',
        }
    )


@interview_router.post("/tts-stream")
async def tts_stream_endpoint(req: TTSStreamRequest):
    """
    Phát sinh luồng âm thanh TTS từng câu (Server-Sent Events) cho văn bản bất kỳ
    (ví dụ: câu hỏi chào đầu, nghe lại câu hỏi phỏng vấn).
    """
    from app.domains.interview.sentence_splitter import StreamSentenceSplitter
    from app.domains.interview.tts_service import tts_service

    async def _event_generator():
        splitter = StreamSentenceSplitter()
        sentence_index = 0
        words = req.text.split()
        for word in words:
            sentence_chunk = splitter.add_token(word + " ")
            if sentence_chunk:
                res = await tts_service.synthesize_sentence(sentence_chunk, persona=req.persona)
                if res:
                    chunk_payload = {
                        "sentence_id": sentence_index,
                        "text": sentence_chunk,
                        "audio_base64": res["audio_base64"],
                        "sample_rate": res["sample_rate"],
                        "duration": res["duration"],
                        "voice": res["voice"],
                    }
                    yield f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n"
                    sentence_index += 1

        remaining = splitter.flush()
        if remaining:
            res = await tts_service.synthesize_sentence(remaining, persona=req.persona)
            if res:
                chunk_payload = {
                    "sentence_id": sentence_index,
                    "text": remaining,
                    "audio_base64": res["audio_base64"],
                    "sample_rate": res["sample_rate"],
                    "duration": res["duration"],
                    "voice": res["voice"],
                }
                yield f"data: {json.dumps(chunk_payload, ensure_ascii=False)}\n\n"

        yield f"data: [DONE]\n\n"

    return StreamingResponse(_event_generator(), media_type="text/event-stream")


@interview_router.get("/tts-audio")
async def tts_direct_audio(text: str, persona: str = "strict_tech_lead"):
    """
    Trả về tệp nhị phân audio/wav trực tiếp cho một đoạn văn bản.
    """
    import base64
    from app.domains.interview.tts_service import tts_service
    res = await tts_service.synthesize_sentence(text, persona=persona)
    if not res:
        raise HTTPException(status_code=500, detail="Không thể tạo âm thanh giọng đọc")
    wav_bytes = base64.b64decode(res["audio_base64"])
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=3600",
            "Content-Disposition": 'inline; filename="interview_tts.wav"',
        }
    )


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
