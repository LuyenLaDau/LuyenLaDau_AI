import pytest
from app.schemas import ComprehensiveEvalRequest, PersonaEnum
from app.core.evaluator import composite_evaluator

def test_comprehensive_evaluator_short_answer_penalty():
    req = ComprehensiveEvalRequest(
        original_question="Process và Thread khác nhau thế nào?",
        candidate_answer="Chưa biết.",
        reference_answer="Process có không gian bộ nhớ riêng, Thread chia sẻ bộ nhớ của Process.",
        persona=PersonaEnum.STRICT_TECH_LEAD
    )
    res = composite_evaluator.evaluate(req)
    assert res["status"] == "success"
    data = res["data"]
    assert "overall_score" in data
    assert "overall_rating" in data
    assert data["gating_factors"]["rule_penalties_deducted"] == 20.0
    assert len(data["gating_factors"]["penalty_reasons"]) >= 1

def test_comprehensive_evaluator_valid_answer():
    req = ComprehensiveEvalRequest(
        original_question="Hãy giải thích khái niệm Dependency Injection trong Java/Spring Framework?",
        candidate_answer="Dependency Injection (DI) là một design pattern giúp giảm sự phụ thuộc giữa các class. Thay vì class tự khởi tạo dependency với từ khóa new, Spring IoC Container sẽ inject các dependency đó vào class thông qua Constructor, Setter hoặc Field injection. Việc này giúp code linh hoạt và dễ viết Unit Test hơn.",
        reference_answer="Dependency Injection là kỹ thuật trong đó một object nhận các dependency của nó từ bên ngoài thay vì tự tạo. Spring IoC container quản lý lifecycle và inject dependency qua Constructor, Setter hoặc Autowired field.",
        persona=PersonaEnum.SENIOR_ENGINEER
    )
    res = composite_evaluator.evaluate(req)
    assert res["status"] == "success"
    data = res["data"]
    assert data["overall_score"] > 50.0
    assert data["sub_scores"]["llm_reasoning_score"] >= 0.0
    assert data["gating_factors"]["rule_penalties_deducted"] == 0.0
