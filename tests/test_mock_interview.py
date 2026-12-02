import asyncio
import base64
import hashlib
import hmac
import json
import time
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from app.main import app
from app.common.config import settings
from app.common.llm.client import UnifiedLlmClient
from app.common.llm.json_parser import extract_json_payload
from app.domains.interview.service import interview_service

def turn(**changes):
    return dict(session_id="owned-session-42", persona="strict_tech_lead", target_role="Backend",
                seniority_level="senior", candidate_answer="I use transactions and indexes.", context_documents=["Actual CV"], **changes)

def ticket(**changes):
    claims = dict(owner_id=42, session_id="owned-session-42", purpose="interview",
                  session_started_at=int(time.time()) - 30, exp=int(time.time()) + 60)
    claims.update(changes)
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(hmac.new(settings.INTERNAL_API_KEY.encode(), body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    return body + "." + sig

@pytest.mark.parametrize("raw,expected", [
    ('```json\n{"url":"https://example.test/a[b]","text":"quoted } brace"}\n```', {"url":"https://example.test/a[b]","text":"quoted } brace"}),
    ('Result: ["one", "two"] trailing', ["one", "two"]),
    ('{"greeting":"hi"}', {"greeting":"hi"}),
])
def test_json_preserves_fenced_urls_and_quoted_braces(raw, expected):
    assert extract_json_payload(raw, expected_type=type(expected)) == expected

@pytest.mark.parametrize("path", ["/mock-interview/start", "/mock-interview/turn", "/cv/rate", "/proctor/reset"])
def test_business_endpoints_require_service_auth(path):
    with TestClient(app) as browser:
        assert browser.post(path).status_code == 401

def test_public_health_imports_without_loading_models():
    with TestClient(app) as browser:
        assert browser.get("/").json()["version"] == app.version

def test_media_ticket_cannot_call_interview_or_reset():
    with TestClient(app, headers={"Authorization": "Bearer " + ticket()}) as browser:
        assert browser.post("/mock-interview/turn", json=turn()).status_code == 401
        assert browser.post("/proctor/reset?session_id=owned-session-42").status_code == 401

@pytest.mark.parametrize("token_kind", ["expired", "tampered", "wrong_session"])
def test_websocket_rejects_invalid_or_foreign_session(token_kind):
    token = ticket(exp=time.time() - 1) if token_kind == "expired" else ticket()
    if token_kind == "tampered":
        token = "x" + token[1:]
    session = "another-session" if token_kind == "wrong_session" else "owned-session-42"
    with TestClient(app) as browser:
        with pytest.raises(WebSocketDisconnect) as error:
            with browser.websocket_connect("/ws/proctor?session_id=" + session + "&token=" + token):
                pass
        assert error.value.code == 4401

def test_start_returns_real_service_result(client, monkeypatch):
    mock = MagicMock(return_value={"greeting": "Hello", "first_question": "Explain your database design?"})
    monkeypatch.setattr(interview_service, "generate_interview_start", mock)
    response = client.post("/mock-interview/start", json={"persona":"strict_tech_lead","target_role":"Backend","seniority_level":"senior"})
    assert response.status_code == 200
    assert response.json()["first_question"] == "Explain your database design?"

def test_start_provider_failure_is_503(client, monkeypatch):
    monkeypatch.setattr(interview_service, "generate_interview_start", MagicMock(side_effect=RuntimeError("offline")))
    assert client.post("/mock-interview/start", json={"persona":"strict_tech_lead","target_role":"Backend"}).status_code == 503


def test_retry_start_passes_previous_questions_and_requests_equivalent_variation(client, monkeypatch):
    model = MagicMock()
    model.generate.return_value = '{"greeting":"Hello", "first_question":"Design a cache?"}'
    monkeypatch.setattr("app.domains.interview.service.api_llm_client", model)
    response = client.post("/mock-interview/start", json={"persona": "strict_tech_lead", "target_role": "Backend",
        "seniority_level": "senior", "job_description": "Original JD", "cv_summary": "Original CV",
        "previous_questions": ["Explain database indexes?"]})
    assert response.status_code == 200
    assert response.json()["first_question"] == "Design a cache?"
    prompt = model.generate.call_args.args[0]
    assert "<previous_questions>" in prompt and "Explain database indexes?" in prompt
    assert "Original JD" in prompt and "Original CV" in prompt and "SENIOR" in prompt
    assert "Không sao chép" in prompt and "độ khó tương đương" in prompt


def test_retry_question_context_is_bounded(client):
    assert client.post("/mock-interview/start", json={"previous_questions": ["question"] * 9}).status_code == 422

def test_missing_session_never_uses_shared_default(client):
    payload = turn()
    payload.pop("session_id")
    assert client.post("/mock-interview/turn", json=payload).status_code == 422

def test_rest_preserves_level_phase_cv_and_context(client, monkeypatch):
    mock = MagicMock(return_value="Thank you, this concludes our interview.")
    monkeypatch.setattr(interview_service, "generate_interview_turn", mock)
    response = client.post("/mock-interview/turn", json=turn(phase="wrap_up", remaining_seconds=45, history=[]))
    assert response.status_code == 200
    assert not response.json()["is_followup"]
    args = mock.call_args.kwargs
    assert args["seniority_level"] == "senior"
    assert args["phase"] == "wrap_up"
    assert args["context_docs"] == ["Actual CV"]

def test_sse_error_has_no_success_done(client, monkeypatch):
    async def broken(**kwargs):
        yield "partial reply"
        raise RuntimeError("provider disconnected")
    monkeypatch.setattr(interview_service, "generate_interview_turn_stream", broken)
    body = client.post("/mock-interview/turn-stream", json=turn()).text
    events = [json.loads(line[5:].strip()) for line in body.splitlines() if line.startswith("data:")]
    assert "error" in [event["type"] for event in events]
    assert "done" not in [event["type"] for event in events]

def test_sse_returns_done_after_valid_text(client, monkeypatch):
    async def stream(**kwargs):
        yield "One "
        yield "question?"
    monkeypatch.setattr(interview_service, "generate_interview_turn_stream", stream)
    body = client.post("/mock-interview/turn-stream", json=turn()).text
    assert '"type": "done"' in body
    assert '"full_text": "One question?"' in body

def test_finalize_rejects_empty_transcript(client):
    response = client.post("/mock-interview/finalize-feedback", json={"persona":"strict_tech_lead", "target_role":"Backend", "history":[]})
    assert response.status_code == 422

def test_finalize_does_not_invent_missing_scores(monkeypatch):
    model = MagicMock()
    model.generate.return_value = '{"overall_score": 75}'
    with pytest.raises(RuntimeError):
        interview_service.generate_interview_finalize("persona", "Backend", "senior", "Candidate: answer", llm_client=model)

@pytest.mark.parametrize("bad", [101, -1, float("nan"), None])
def test_finalize_rejects_invalid_numeric_scores(monkeypatch, bad):
    scores = {key: 50 for key in ["overall_score","technical_score","communication_score","problem_solving_score","system_design_score","confidence_score","culture_fit_score"]}
    scores["technical_score"] = bad
    model = MagicMock()
    model.generate.return_value = json.dumps(scores)
    with pytest.raises((ValueError, TypeError)):
        interview_service.generate_interview_finalize("persona", "Backend", "senior", "Candidate: answer", llm_client=model)

def test_local_and_cloud_configuration_selects_provider(monkeypatch):
    local, cloud = MagicMock(), MagicMock()
    local.num_ctx = 8192
    local.generate.return_value = "local response"
    cloud.generate.return_value = "cloud response"
    unified = UnifiedLlmClient(local_client=local, cloud_client=cloud)
    assert unified.generate("short input") == "local response"
    monkeypatch.setattr(settings, "LLM_PROVIDER", "cloud")
    assert unified.generate("short input") == "cloud response"
    assert local.generate.call_count == cloud.generate.call_count == 1

def test_context_overflow_fails_before_provider_call():
    local = MagicMock(num_ctx=512)
    model = UnifiedLlmClient(provider="local", local_client=local)
    with pytest.raises(ValueError, match="context budget"):
        model.generate("too long " * 1000)
    local.generate.assert_not_called()

@pytest.mark.parametrize("streaming", [False, True])
def test_filtering_entire_reply_raises_instead_of_succeeding_empty(streaming):
    model = MagicMock()
    model.generate.return_value = "[Your Name]"
    async def chunks(*args, **kwargs):
        yield "[Your Name]"
    model.stream_generate = chunks
    async def collect():
        return [chunk async for chunk in interview_service.generate_interview_turn_stream("persona", "Backend", llm_client=model)]
    with pytest.raises(RuntimeError):
        if streaming:
            asyncio.run(collect())
        else:
            interview_service.generate_interview_turn("persona", "Backend", llm_client=model)
