import pytest
from app.core.nli import nli_engine

def test_nli_entailment():
    premise = "Spring Boot là một framework phát triển ứng dụng Java backend."
    hypothesis = "Spring Boot dùng để xây dựng backend với ngôn ngữ Java."
    res = nli_engine.evaluate_hallucination(premise, hypothesis)
    
    # Should have high entailment and low hallucination score
    assert res["entailment"] > res["contradiction"]
    assert res["hallucination_score"] <= 0.30

def test_nli_contradiction():
    premise = "Hệ quản trị CSDL PostgreSQL hỗ trợ lưu trữ véc tơ với pgvector."
    hypothesis = "PostgreSQL hoàn toàn không thể lưu trữ hay truy vấn dữ liệu véc tơ."
    res = nli_engine.evaluate_hallucination(premise, hypothesis)
    
    # Should have high contradiction score
    assert res["contradiction"] > 0.50
    assert res["hallucination_score"] > 0.50
