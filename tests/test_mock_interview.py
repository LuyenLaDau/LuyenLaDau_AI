import base64
import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.schemas import PersonaEnum
from app.common.llm import extract_json_payload
from app.common import access
from app.domains.interview.router import interview_service
from app.domains.interview.tts_service import tts_service

client = TestClient(app)


@pytest.fixture
def interview_ticket(monkeypatch):
    secret = "interview-test-key-32-characters-long"
    monkeypatch.setattr(access.settings, "INTERNAL_API_KEY", secret)
    monkeypatch.setattr(access, "get_redis", lambda: None)
    monkeypatch.setattr(interview_service, "generate_interview_start", lambda **_: {
        "greeting": "Welcome", "first_question": "Tell me about your experience?"
    })
    monkeypatch.setattr(interview_service, "generate_interview_turn", lambda **_: "Next question?")
    monkeypatch.setattr(interview_service, "generate_hypothetical_questions", lambda *_: [])
    monkeypatch.setattr(interview_service, "generate_interview_finalize", lambda **_: {
        "overall_score": 80, "strengths": ["Clear answer"], "weaknesses": ["More detail needed"],
        "recommendations": ["Give examples"], "summary_comment": "Good interview"
    })

    async def stream_turn(**_):
        yield "Next "
        yield "question?"

    async def no_audio(*_, **__):
        return None

    monkeypatch.setattr(interview_service, "generate_interview_turn_stream", stream_turn)
    monkeypatch.setattr(tts_service, "synthesize_sentence", no_audio)
    now = int(time.time())
    claims = {"owner_id": 12, "session_id": "interview-test-session", "purpose": "interview",
              "session_started_at": now - 30, "exp": now + 300}
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    signature = hmac.new(secret.encode(), body.encode("ascii"), hashlib.sha256).digest()
    return body + "." + base64.urlsafe_b64encode(signature).decode().rstrip("=")

def test_extract_json_payload_clean():
    raw_markdown = """```json
    {
        "greeting": "Xin chào!",
        "first_question": "Hãy giới thiệu bản thân?"
    }
    ```"""
    res = extract_json_payload(raw_markdown, expected_type=dict)
    assert res is not None
    assert res["greeting"] == "Xin chào!"
    assert res["first_question"] == "Hãy giới thiệu bản thân?"

def test_extract_json_payload_array():
    raw_text = 'Dưới đây là kết quả: ["Câu 1?", "Câu 2?"] hihi'
    res = extract_json_payload(raw_text, expected_type=list)
    assert res == ["Câu 1?", "Câu 2?"]

def test_mock_interview_start_endpoint(interview_ticket):
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "seniority_level": "senior",
        "job_description": "Cần 2+ năm kinh nghiệm Java Spring Boot và PostgreSQL.",
        "cv_summary": "Có kinh nghiệm xây dựng RESTful API và làm việc với microservices."
    }
    response = client.post("/mock-interview/start", json=payload,
                           headers={"Authorization": f"Bearer {interview_ticket}"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["persona_used"] == PersonaEnum.STRICT_TECH_LEAD.value
    assert data["target_role"] == "Backend Engineer"
    assert data["seniority_level"] == "senior"
    assert len(data["greeting"]) > 0
    assert len(data["first_question"]) > 0

def test_mock_interview_turn_endpoint(interview_ticket):
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "history": [
            {"sender": "persona", "content": "Chào bạn. Hãy giải thích khái niệm Index trong database SQL?"}
        ],
        "candidate_answer": "Index giúp tăng tốc độ truy vấn SELECT bằng cách tạo cấu trúc B-Tree trên cột được chọn.",
        "context_documents": ["Fixture context"]
    }
    response = client.post("/mock-interview/turn", json=payload,
                           headers={"Authorization": f"Bearer {interview_ticket}"})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["persona_used"] == PersonaEnum.STRICT_TECH_LEAD.value
    assert len(data["interviewer_reply"]) > 0

def test_mock_interview_finalize_endpoint(interview_ticket):
    payload = {
        "persona": PersonaEnum.FRIENDLY_HR.value,
        "target_role": "Backend Engineer",
        "history": [
            {"sender": "persona", "content": "Chào bạn, hãy giới thiệu bản thân?"},
            {"sender": "user", "content": "Tôi có 2 năm kinh nghiệm lập trình Java Spring Boot."},
            {"sender": "persona", "content": "Bạn xử lý xung đột trong team như thế nào?"},
            {"sender": "user", "content": "Tôi lắng nghe ý kiến mọi người và tìm điểm chung dựa trên dữ liệu kỹ thuật."}
        ]
    }
    response = client.post("/mock-interview/finalize-feedback", json=payload,
                           headers={"Authorization": f"Bearer {interview_ticket}"})
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    data = res["data"]
    assert "overall_score" in data
    assert 0.0 <= data["overall_score"] <= 100.0
    assert "overall_rating" in data
    assert isinstance(data["strengths"], list)
    assert isinstance(data["weaknesses"], list)
    assert len(data["summary_comment"]) > 0


def test_mock_interview_websocket_turn(interview_ticket):
    with client.websocket_connect("/ws/interview/turn", subprotocols=["ai-ticket", interview_ticket]) as websocket:
        payload = {
            "persona": PersonaEnum.STRICT_TECH_LEAD.value,
            "target_role": "Backend Engineer",
            "seniority_level": "junior",
            "candidate_answer": "DispatcherServlet là Front Controller tiếp nhận mọi request trong Spring MVC.",
            "history": [],
            "context_documents": ["Fixture context"]
        }
        websocket.send_json(payload)
        tokens = []
        full_text = ""
        while True:
            msg = websocket.receive_json()
            if msg["type"] == "token":
                tokens.append(msg["content"])
            elif msg["type"] == "done":
                full_text = msg["full_text"]
                break
            elif msg["type"] == "error":
                pytest.fail(f"WebSocket streaming returned error: {msg['message']}")
        assert len(tokens) > 0
        assert len(full_text) > 0


def test_mock_interview_sse_turn_stream(interview_ticket):
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "seniority_level": "junior",
        "candidate_answer": "Em dùng Spring Boot với REST API.",
        "history": [],
        "context_documents": ["Fixture context"]
    }
    response = client.post("/mock-interview/turn-stream", json=payload,
                           headers={"Authorization": f"Bearer {interview_ticket}"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "data: " in response.text
    assert '"type": "done"' in response.text


