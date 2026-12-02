"""Cross-domain API regressions for the resolved merge; inference doubles are explicit."""
import base64
import asyncio
import importlib
import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.common.config import settings
from app.domains.interview import router as interviews
from app.domains.interview.memory import rolling_memory_manager
from app.domains.interview.tts_service import tts_service
from app.domains.proctor import router as proctor
from app.main import app
from app.routers import knowledge
from tests.test_mock_interview import ticket, turn

cv_routes = importlib.import_module("app.domains.cv.router")


def events(response):
    return [json.loads(line[5:]) for line in response.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"]


@pytest.mark.parametrize("persona", ["strict_tech_lead", "behavioral_hr", "system_design_engineer", "product_manager"])
@pytest.mark.parametrize("language", ["vi", "en"])
def test_start_personas_languages_and_retry_context(client, monkeypatch, persona, language):
    generate = MagicMock(return_value={"greeting": "Hello", "first_question": "Explain transactions?"})
    monkeypatch.setattr(interviews.interview_service, "generate_interview_start", generate)
    response = client.post("/mock-interview/start", json={"persona": persona, "language": language,
        "target_role": "Backend", "seniority_level": "lead", "cv_summary": "Original CV",
        "job_description": "Original JD", "previous_questions": ["Explain indexes?"]})
    assert response.status_code == 200
    assert response.json()["seniority_level"] == "lead"
    assert generate.call_args.args[1:] == ("Backend", "lead", "Original JD", "Original CV")
    assert ("Respond in English." in generate.call_args.args[0]) == (language == "en")
    assert generate.call_args.kwargs["previous_questions"] == ["Explain indexes?"]


@pytest.mark.parametrize("opening", [
    {"greeting": None, "first_question": "Question?"},
    {"greeting": "Hello", "first_question": []},
    {"greeting": "Hello", "first_question": "   "},
    {"greeting": "[Your Name]", "first_question": "Question?"},
])
def test_invalid_model_opening_cannot_become_success(client, monkeypatch, opening):
    service = importlib.import_module("app.domains.interview.service")
    monkeypatch.setattr(service.api_llm_client, "generate", MagicMock(return_value=json.dumps(opening)))
    assert client.post("/mock-interview/start", json={}).status_code == 503


@pytest.mark.parametrize("transport", ["rest", "sse", "ws"])
@pytest.mark.parametrize("phase", ["normal", "last_question", "wrap_up", "timeout"])
def test_turn_transports_preserve_owned_context(client, monkeypatch, transport, phase):
    captured = []
    def reply(**kwargs):
        captured.append(kwargs)
        return "One complete reply."
    async def stream(**kwargs):
        captured.append(kwargs)
        yield "One complete "
        yield "reply."
    monkeypatch.setattr(interviews.interview_service, "generate_interview_turn", reply)
    monkeypatch.setattr(interviews.interview_service, "generate_interview_turn_stream", stream)
    payload = turn(phase=phase, language="en", remaining_seconds=30, job_description="Actual JD",
                   history=[{"sender": "persona", "content": "Original question?"}])
    if transport == "rest":
        response = client.post("/mock-interview/turn", json=payload)
        assert response.status_code == 200
        assert response.json()["interviewer_reply"] == "One complete reply."
        assert response.json()["is_followup"] == (phase not in {"wrap_up", "timeout"})
    elif transport == "sse":
        result = events(client.post("/mock-interview/turn-stream", json=payload))
        assert [event["type"] for event in result] == ["token", "token", "done"]
        assert result[-1]["full_text"] == "One complete reply."
    else:
        with client.websocket_connect("/ws/interview/turn") as socket:
            socket.send_json(payload)
            assert socket.receive_json()["content"] == "One complete "
            assert socket.receive_json()["content"] == "reply."
            assert socket.receive_json()["full_text"] == "One complete reply."
            socket.send_json({"action": "stop"})
    assert len(captured) == 1
    assert captured[0]["phase"] == phase
    assert captured[0]["seniority_level"] == "senior"
    assert captured[0]["context_docs"] == ["Actual CV"]
    assert captured[0]["job_description"] == "Actual JD"
    assert "Original question?" in captured[0]["history_text"]


def test_finalize_uses_real_scores_and_memory_clear_is_scoped(client, monkeypatch):
    result = {key: 80 for key in ["overall_score", "technical_score", "communication_score",
        "problem_solving_score", "system_design_score", "confidence_score", "culture_fit_score"]}
    result.update(summary_comment="Use more concrete examples", strengths=["Clear design"], weaknesses=[], recommendations=[])
    generate = MagicMock(return_value=result)
    monkeypatch.setattr(interviews.interview_service, "generate_interview_finalize", generate)
    response = client.post("/mock-interview/finalize-feedback", json={"history": [
        {"sender": "user", "content": "I use transactions and database indexes."}]})
    assert response.status_code == 200
    assert response.json()["data"]["technical_score"] == 80
    assert "Candidate:" in generate.call_args.args[-1]
    rolling_memory_manager.get_or_create_session("clear-me")
    rolling_memory_manager.get_or_create_session("keep-me")
    assert client.delete("/mock-interview/memory/clear-me").status_code == 200
    assert "clear-me" not in rolling_memory_manager._sessions
    assert "keep-me" in rolling_memory_manager._sessions
    rolling_memory_manager.clear_session("keep-me")


@pytest.mark.parametrize("path", ["/cv/parse", "/mock-interview/parse-cv"])
def test_parse_cv_aliases_and_invalid_file(client, monkeypatch, path):
    parse = MagicMock(return_value="# Candidate\nJava and SQL")
    monkeypatch.setattr(cv_routes.doc_parser, "parse_bytes_to_markdown", parse)
    response = client.post(path, files={"file": ("cv.pdf", b"%PDF-valid-test", "application/pdf")})
    assert response.status_code == 200 and response.json()["markdown_text"] == "# Candidate\nJava and SQL"
    parse.assert_called_once_with(b"%PDF-valid-test", "cv.pdf")
    parse.side_effect = ValueError("Unsupported file")
    assert client.post(path, files={"file": ("cv.exe", b"bad")}).json()["status"] == "error"


@pytest.mark.parametrize("path", ["/cv/rate", "/evaluate/cv"])
def test_grade_cv_preserves_upload_and_role_without_fabricating_score(client, monkeypatch, path):
    data = {"id": "cv-1", "file_name": "cv.pdf", "target_role": "Backend", "total_score": 70,
            "hard_skill_score": 80, "experience_score": 60, "ats_score": 65, "verdict": "Review",
            "verdict_note": "More evidence needed", "cv_structured": {}, "created_at": "2026-11-23T00:00:00Z"}
    grade = MagicMock(return_value={"status": "success", "data": data})
    monkeypatch.setattr(cv_routes.cv_grader, "rate_cv", grade)
    response = client.post(path, files={"file": ("cv.pdf", b"%PDF", "application/pdf")},
                           data={"target_role": "Backend", "job_description": "SQL"})
    assert response.status_code == 200 and response.json()["data"]["total_score"] == 70
    assert grade.call_args.kwargs == {"file_bytes": b"%PDF", "filename": "cv.pdf", "target_role": "Backend", "job_description": "SQL"}
    grade.side_effect = RuntimeError("private provider detail")
    response = client.post(path, files={"file": ("cv.pdf", b"%PDF")})
    assert response.status_code == 503 and "private provider detail" not in response.text


@pytest.mark.parametrize("retrieval", [False, True])
def test_rag_sources_and_empty_inference(client, monkeypatch, retrieval):
    encode = MagicMock()
    encode.return_value[0].cpu.return_value.tolist.return_value = [0.1] * 384
    monkeypatch.setattr(interviews.embedding_engine, "encode", encode)
    monkeypatch.setattr(interviews.vector_store, "similarity_search", MagicMock(return_value=[
        {"content": "Trusted text", "similarity": 0.9, "citation": "[source]", "metadata": {"doc_type": "qa"}},
        {"content": "Irrelevant text", "similarity": 0.1}]))
    generate = MagicMock(return_value="Grounded reply")
    monkeypatch.setattr(interviews.api_llm_client, "generate", generate)
    response = client.post("/rag/query", json={"question": "Explain SQL", "context_documents": [] if retrieval else ["Given text"]})
    assert response.status_code == 200
    assert response.json()["retrieved_contexts"] == (["Trusted text"] if retrieval else ["Given text"])
    assert len(response.json()["citations"]) == int(retrieval)
    assert "Irrelevant text" not in generate.call_args.args[0]
    generate.return_value = ""
    assert client.post("/rag/query", json={"question": "Explain SQL", "context_documents": ["Text"]}).status_code == 503


@pytest.mark.parametrize("path,payload,target,method", [
    ("/evaluate/first-scenario", {"candidate_answer": "SQL", "reference_answer": "SQL"}, "embedding_engine", "evaluate_scenario_a"),
    ("/evaluate/second-scenario", {"original_question": "SQL?", "candidate_answer": "SQL"}, "interview_service", "generate_hypothetical_questions"),
    ("/evaluate/comprehensive", {"original_question": "SQL?", "candidate_answer": "SQL"}, "composite_evaluator", "evaluate"),
    ("/hallucination/check", {"premise_context": "SQL", "ai_hypothesis": "SQL"}, "nli_engine", "evaluate_hallucination"),
])
def test_model_failure_is_retryable_and_never_a_score(client, monkeypatch, path, payload, target, method):
    monkeypatch.setattr(getattr(interviews, target), method, MagicMock(side_effect=RuntimeError("private model path")))
    response = client.post(path, json=payload)
    assert response.status_code == 503
    assert "private model path" not in response.text
    assert "overall_score" not in response.json()


@pytest.mark.parametrize("path", ["/mock-interview/voice-preview", "/mock-interview/persona-voice-preview"])
def test_voice_preview_aliases_are_ticket_scoped(monkeypatch, path):
    preview = AsyncMock(return_value=b"RIFFtest")
    monkeypatch.setattr(tts_service, "get_sample_wav_bytes", preview)
    with TestClient(app, headers={"Authorization": "Bearer " + ticket(purpose="preview")}) as browser:
        response = browser.get(path, params={"persona": "product_manager"})
    assert response.status_code == 200 and response.content == b"RIFFtest"
    preview.assert_awaited_once_with("product_manager")


@pytest.mark.parametrize("path", ["/mock-interview/tts", "/mock-interview/tts-audio"])
def test_direct_tts_success_validation_and_outage(client, monkeypatch, path):
    synth = AsyncMock(return_value={"audio_base64": base64.b64encode(b"RIFFtest").decode()})
    monkeypatch.setattr(tts_service, "synthesize_sentence", synth)
    assert client.get(path, params={"text": "A sentence."}).content == b"RIFFtest"
    assert client.get(path, params={"text": ""}).status_code == 422
    synth.return_value = None
    assert client.get(path, params={"text": "A sentence."}).status_code == 503


def test_stream_tts_error_never_emits_done(client, monkeypatch):
    monkeypatch.setattr(tts_service, "synthesize_sentence", AsyncMock(return_value=None))
    response = client.post("/mock-interview/tts-stream", json={"text": "A sentence."})
    assert events(response)[0]["type"] == "error" and "[DONE]" not in response.text
    monkeypatch.setattr(tts_service, "synthesize_sentence", AsyncMock(return_value={"audio_base64": "YWJj", "duration": 1}))
    response = client.post("/mock-interview/tts-stream", json={"text": "A sentence."})
    assert events(response)[0]["audio_base64"] == "YWJj" and "[DONE]" in response.text


def test_real_tts_async_wrapper_uses_thread_lock_only_in_worker(monkeypatch):
    from app.domains.interview.tts_service import VieNeuTTSService
    service = VieNeuTTSService()
    engine = MagicMock()
    engine.infer.return_value = np.ones(2400, dtype=np.float32) * 0.05
    monkeypatch.setattr(service, "_engine", engine)
    monkeypatch.setattr(service, "_sample_cache", {})
    result = asyncio.run(service.synthesize_sentence("Test sentence.", "strict_tech_lead"))
    assert base64.b64decode(result["audio_base64"]).startswith(b"RIFF")
    assert result["duration"] > 0
    preview = asyncio.run(service.get_sample_wav_bytes("strict_tech_lead"))
    assert preview.startswith(b"RIFF")


def test_camera_real_yunet_frame_subprotocol_report_and_reset_protection(client, monkeypatch):
    monkeypatch.setattr(proctor, "session_trackers", {})
    _, frame = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    with TestClient(app) as browser:
        with browser.websocket_connect("/ai/ws/proctor?session_id=owned-session-42", subprotocols=["ai-ticket", ticket()]) as socket:
            assert socket.accepted_subprotocol == "ai-ticket"
            socket.send_bytes(frame.tobytes())
            result = socket.receive_json()
            assert result.get("type") != "error"
    report = client.get("/proctor/audit-report", params={"session_id": "owned-session-42"})
    assert report.status_code == 200
    assert proctor.session_trackers["owned-session-42"].frames_received == 1
    assert client.post("/proctor/reset?session_id=owned-session-42").status_code == 409
    assert client.get("/proctor/audit-report?session_id=foreign-session").status_code == 404
    assert client.get("/proctor/config").status_code == 200


def test_calibration_cannot_contaminate_interview_evidence(monkeypatch):
    monkeypatch.setattr(proctor, "session_trackers", {})
    _, frame = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    with TestClient(app) as browser, browser.websocket_connect("/ws/proctor?mode=calibration", subprotocols=["ai-ticket", ticket(purpose="preview")]) as socket:
        socket.send_bytes(frame.tobytes())
        assert socket.receive_json().get("type") != "error"
    assert proctor.session_trackers == {}


def test_error_responses_include_cors_for_browser_and_prefix(monkeypatch):
    origin = settings.CORS_ALLOWED_ORIGINS.split(",")[0].strip()
    with TestClient(app) as browser:
        response = browser.post("/ai/mock-interview/start", headers={"Origin": origin})
    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == origin


def test_readiness_fails_closed_and_liveness_stays_public(client, monkeypatch):
    vector = importlib.import_module("app.common.ml.vector_store")
    monkeypatch.setattr(vector.vector_store, "get_connection", lambda: None)
    assert client.get("/health/ready").status_code == 503
    assert client.get("/health/live").json() == {"status": "alive"}
    assert client.get("/stt/status").json()["model"] == settings.STT_MODEL


def test_knowledge_crud_version_conflict_and_validation_with_transaction_double(client, monkeypatch):
    cursor = MagicMock()
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value = cursor
    @contextmanager
    def connect():
        yield connection
    monkeypatch.setattr(knowledge, "connection", connect)
    monkeypatch.setattr(knowledge, "embed", lambda content: [0.1] * 384)
    row = (1, "SQL text", {"source_file": "manual"})
    cursor.fetchone.return_value = row
    created = client.post("/admin/knowledge", json={"content": row[1], "metadata": row[2]})
    assert created.status_code == 200
    document = created.json()
    assert client.put("/admin/knowledge/1", json={**document, "content": "Updated text"}).status_code == 200
    assert client.put("/admin/knowledge/1", json={**document, "version": "0" * 64}).status_code == 409
    assert client.delete("/admin/knowledge/1", params={"version": document["version"]}).json() == {"deleted": True}
    cursor.fetchone.return_value = (1,)
    cursor.fetchall.return_value = [row]
    response = client.get("/admin/knowledge?keyword=SQL")
    assert response.status_code == 200 and response.json()["totalElements"] == 1
    assert client.post("/admin/knowledge", json={"content": " "}).status_code == 422
