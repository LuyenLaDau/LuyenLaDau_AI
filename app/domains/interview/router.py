"""Authenticated interview orchestration; blocking inference runs off the event loop."""
import asyncio
import json
import logging
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Response, Query
from fastapi.responses import StreamingResponse
from app.common.config import settings
from app.common.access import internal_access
from app.common.rating import resolve_rating
from app.common.ml.embeddings import embedding_engine
from app.common.ml.vector_store import vector_store
from app.common.ml.nli import nli_engine
from app.common.llm.client import api_llm_client
from app.domains.interview.schemas import *
from app.domains.interview.context import resolve_request_context
from app.domains.interview.service import interview_service
from app.domains.interview.evaluator import composite_evaluator
from app.domains.interview.memory import build_hybrid_history, rolling_memory_manager, format_turns_text

logger = logging.getLogger(__name__)
interview_router = APIRouter(prefix="/mock-interview", tags=["Mock Interview Flow"])
ws_router = APIRouter(tags=["WebSocket Interview"])
evaluate_answer_router = APIRouter(prefix="/evaluate", tags=["Candidate Answer Evaluation"])
rag_router = APIRouter(prefix="/rag", tags=["RAG"])
hallucination_router = APIRouter(prefix="/hallucination", tags=["Hallucination"])
_tasks = set()


def context_for(req):
    context = resolve_request_context(persona=req.persona, target_role=req.target_role, seniority_level=req.seniority_level)
    language = getattr(req, "language", "vi")
    context.persona_prompt += "\nRespond in English." if language == "en" else "\nTrả lời bằng tiếng Việt."
    return context


def unavailable():
    return HTTPException(503, "AI could not complete this request. No score has been generated; please retry.")


@interview_router.post("/start", response_model=InterviewStartResponse)
def start_interview(req: InterviewStartRequest):
    context = context_for(req)
    try:
        result = interview_service.generate_interview_start(context.persona_prompt, context.target_role,
                    context.seniority, req.job_description, req.cv_summary,
                    previous_questions=req.previous_questions)
        return InterviewStartResponse(status="success", persona_used=context.persona_val,
                    target_role=context.target_role, seniority_level=context.seniority, **result)
    except Exception:
        raise unavailable()


def retrieve(req, context):
    docs = list(req.context_documents or [])
    if not docs and len(req.candidate_answer.strip()) >= 15:
        try:
            from app.common.constants import SIMILARITY_THRESHOLD_RAG
            vector = embedding_engine.encode([f"{context.target_role} {req.candidate_answer}"])[0].cpu().tolist()
            docs = [r["content"] for r in vector_store.similarity_search(vector, top_k=2)
                    if r.get("similarity", 0) >= SIMILARITY_THRESHOLD_RAG]
        except Exception:
            logger.warning("Optional retrieval unavailable; no retrieved evidence was added")
    return docs


async def prepare_turn(req):
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(422, "session_id from the authenticated backend is required")
    context = context_for(req)
    hybrid = settings.ENABLE_HYBRID_MEMORY and api_llm_client.is_local
    if hybrid:
        state = rolling_memory_manager.get_or_create_session(req.session_id)
        history, summary = build_hybrid_history(req.history, state.rolling_summary,
            settings.HYBRID_MEMORY_RECENT_TURNS, summarized_turn_count=state.summarized_turn_count)
    else:
        history, summary = format_turns_text(req.history), ""
    docs = await asyncio.to_thread(retrieve, req, context)
    return context, dict(persona_prompt=context.persona_prompt, target_role=context.target_role,
        seniority_level=context.seniority, history_text=history, candidate_answer=req.candidate_answer,
        job_description=req.job_description, context_docs=docs, phase=req.phase or "normal",
        remaining_seconds=req.remaining_seconds, rolling_summary=summary)


def schedule_memory(req):
    if not settings.ENABLE_HYBRID_MEMORY or not api_llm_client.is_local or len(req.history) < settings.HYBRID_MEMORY_TRIGGER_THRESHOLD:
        return
    if len(_tasks) >= 32:
        return
    async def update():
        try:
            await rolling_memory_manager.async_update_rolling_summary(req.session_id, req.history)
        except Exception:
            logger.warning("Rolling summary unavailable; retaining all uncompressed history")
    task = asyncio.create_task(update())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def memory_data(req):
    return {"rolling_summary": rolling_memory_manager.get_summary(req.session_id) or None,
            "hybrid_memory_status": rolling_memory_manager.get_session_metrics(req.session_id, len(req.history))}


@interview_router.post("/turn", response_model=InterviewTurnResponse)
async def process_interview_turn(req: InterviewTurnRequest):
    context, kwargs = await prepare_turn(req)
    try:
        reply = await asyncio.to_thread(interview_service.generate_interview_turn, **kwargs)
        if not reply.strip():
            raise ValueError("empty reply")
        schedule_memory(req)
        return dict(status="success", persona_used=context.persona_val, interviewer_reply=reply,
                    is_followup=req.phase not in ("wrap_up", "timeout"), **memory_data(req))
    except Exception:
        raise unavailable()


async def turn_events(req):
    context, kwargs = await prepare_turn(req)
    text = []
    async for token in interview_service.generate_interview_turn_stream(**kwargs):
        text.append(token)
        yield {"type": "token", "content": token}
    full_text = "".join(text).strip()
    if not full_text:
        raise ValueError("empty reply")
    schedule_memory(req)
    yield {"type": "done", "full_text": full_text, "persona_used": context.persona_val,
           "phase": req.phase, **memory_data(req)}


@interview_router.post("/turn-stream")
async def process_interview_turn_sse(req: InterviewTurnRequest):
    if not req.session_id:
        raise HTTPException(422, "session_id is required")
    async def events():
        try:
            async for event in turn_events(req):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            raise
        except Exception:
            yield 'data: {"type":"error","message":"AI response unavailable; please retry."}\n\n'
    return StreamingResponse(events(), media_type="text/event-stream")


async def handle_interview_turn_ws(websocket: WebSocket):
    try:
        if not internal_access(websocket.headers):
            await websocket.close(code=4401)
            return
    except HTTPException:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            if payload.get("action") == "stop":
                return
            req = InterviewTurnRequest.model_validate(payload)
            async for event in turn_events(req):
                await websocket.send_json(event)
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.send_json({"type": "error", "message": "AI response unavailable; please retry."})
    finally:
        if websocket.client_state.name == "CONNECTED":
            await websocket.close()


@ws_router.websocket("/ws/interview/turn")
@interview_router.websocket("/ws/turn")
@interview_router.websocket("/ws/interview/turn")
async def websocket_interview_turn_root(websocket: WebSocket):
    await handle_interview_turn_ws(websocket)


@interview_router.delete("/memory/{session_id}")
def clear_memory(session_id: str):
    rolling_memory_manager.clear_session(session_id)
    return {"status": "success"}


@interview_router.post("/finalize-feedback", response_model=InterviewFinalizeResponse)
def finalize_interview_feedback(req: InterviewFinalizeRequest):
    if not any(m.sender.lower() in ("user", "candidate") and len(m.content.strip()) >= 5 for m in req.history):
        raise HTTPException(422, "Insufficient candidate answers for evaluation")
    context = context_for(req)
    try:
        result = interview_service.generate_interview_finalize(context.persona_prompt, context.target_role,
                    context.seniority, format_turns_text(req.history))
        result["overall_rating"] = resolve_rating(result["overall_score"], settings.COMPREHENSIVE_RATING)
        return {"status": "success", "data": InterviewFinalizeData.model_validate(result)}
    except Exception:
        raise unavailable()


@evaluate_answer_router.post("/first-scenario", response_model=ScenarioAResponse)
def evaluate_scenario_a(req: ScenarioARequest):
    try:
        return embedding_engine.evaluate_scenario_a(req.candidate_answer, req.reference_answer)
    except Exception:
        raise unavailable() from None


@evaluate_answer_router.post("/second-scenario", response_model=ScenarioBResponse)
def evaluate_scenario_b(req: ScenarioBRequest):
    try:
        questions = interview_service.generate_hypothetical_questions(req.candidate_answer)
        result = embedding_engine.evaluate_answer_relevance(req.original_question, questions)
        return {**result, "generated_questions": questions}
    except Exception:
        raise unavailable() from None


@evaluate_answer_router.post("/comprehensive", response_model=ComprehensiveEvalResponse)
def evaluate_comprehensive(req: ComprehensiveEvalRequest):
    try:
        return composite_evaluator.evaluate(req)
    except Exception:
        raise unavailable() from None


@rag_router.post("/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest):
    try:
        return _rag_query(req)
    except Exception:
        raise unavailable() from None


def _rag_query(req: RAGQueryRequest):
    from app.domains.interview.personas import get_persona_prompt
    contexts, citations = list(req.context_documents or []), []
    if not contexts:
        vector = embedding_engine.encode([req.question])[0].cpu().tolist()
        for result in vector_store.similarity_search(vector, top_k=req.top_k):
            if result.get("similarity", 0) >= 0.65:
                contexts.append(result["content"])
                citations.append({"citation": result.get("citation", ""), "metadata": result.get("metadata", {}),
                                  "similarity": result.get("similarity", 0)})
    answer = api_llm_client.generate(f"{get_persona_prompt(req.persona)}\n<reference>{' '.join(contexts)}</reference>\nQuestion: {req.question}")
    if not answer or not answer.strip():
        raise ValueError("Empty RAG response")
    persona = req.persona.value if hasattr(req.persona, "value") else str(req.persona)
    return {"retrieved_contexts": contexts, "citations": citations, "generated_answer": answer, "persona_used": persona}


@hallucination_router.post("/check", response_model=HallucinationResponse)
def check_hallucination(req: HallucinationRequest):
    try:
        return nli_engine.evaluate_hallucination(req.premise_context, req.ai_hypothesis)
    except Exception:
        raise unavailable() from None


@interview_router.get("/persona-voice-preview", include_in_schema=False)
@interview_router.get("/voice-preview")
async def get_persona_voice_preview(persona: str = Query("strict_tech_lead", max_length=64)):
    from app.domains.interview.tts_service import tts_service
    audio = await tts_service.get_sample_wav_bytes(persona)
    if not audio:
        raise HTTPException(503, "Speech synthesis is unavailable")
    return Response(audio, media_type="audio/wav")


@interview_router.get("/tts-audio", include_in_schema=False)
@interview_router.get("/tts")
async def tts_direct_audio(text: str = Query(..., min_length=1, max_length=6000),
                           persona: str = Query("strict_tech_lead", max_length=64)):
    import base64
    from app.domains.interview.tts_service import tts_service
    result = await tts_service.synthesize_sentence(text, persona)
    if not result:
        raise HTTPException(503, "Speech synthesis is unavailable")
    return Response(base64.b64decode(result["audio_base64"]), media_type="audio/wav")


@interview_router.post("/tts-stream")
async def tts_stream_endpoint(req: TTSStreamRequest):
    from app.domains.interview.tts_service import tts_service
    from app.domains.interview.sentence_splitter import StreamSentenceSplitter
    async def audio_events():
        splitter = StreamSentenceSplitter()
        sentences = []
        for character in req.text:
            sentence = splitter.add_token(character)
            if sentence:
                sentences.append(sentence)
        remainder = splitter.flush()
        if remainder:
            sentences.append(remainder)
        for index, sentence in enumerate(sentences):
            result = await tts_service.synthesize_sentence(sentence, req.persona)
            if not result:
                yield 'data: {"type":"error","message":"Speech synthesis unavailable"}\n\n'
                return
            yield f"data: {json.dumps({**result, 'text': sentence, 'sentence_id': index})}\n\n"
        yield 'data: [DONE]\n\n'
    return StreamingResponse(audio_events(), media_type="text/event-stream")
