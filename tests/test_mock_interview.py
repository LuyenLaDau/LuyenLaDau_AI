import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.schemas import PersonaEnum

client = TestClient(app)

def test_mock_interview_start_endpoint():
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "seniority_level": "senior",
        "job_description": "Cần 2+ năm kinh nghiệm Java Spring Boot và PostgreSQL.",
        "cv_summary": "Có kinh nghiệm xây dựng RESTful API và làm việc với microservices."
    }
    response = client.post("/mock-interview/start", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["persona_used"] == PersonaEnum.STRICT_TECH_LEAD.value
    assert data["target_role"] == "Backend Engineer"
    assert data["seniority_level"] == "senior"
    assert len(data["greeting"]) > 0
    assert len(data["first_question"]) > 0

def test_mock_interview_turn_endpoint():
    payload = {
        "persona": PersonaEnum.STRICT_TECH_LEAD.value,
        "target_role": "Backend Engineer",
        "history": [
            {"sender": "persona", "content": "Chào bạn. Hãy giải thích khái niệm Index trong database SQL?"}
        ],
        "candidate_answer": "Index giúp tăng tốc độ truy vấn SELECT bằng cách tạo cấu trúc B-Tree trên cột được chọn."
    }
    response = client.post("/mock-interview/turn", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["persona_used"] == PersonaEnum.STRICT_TECH_LEAD.value
    assert len(data["interviewer_reply"]) > 0

def test_mock_interview_finalize_endpoint():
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
    response = client.post("/mock-interview/finalize-feedback", json=payload)
    assert response.status_code == 200
    res = response.json()
    assert res["status"] == "success"
    data = res["data"]
    assert "overall_score" in data
    assert "overall_rating" in data
    assert isinstance(data["strengths"], list)
    assert isinstance(data["weaknesses"], list)
    assert isinstance(data["recommendations"], list)
    assert len(data["summary_comment"]) > 0
