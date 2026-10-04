import pytest
from app.core.embeddings import embedding_engine

def test_answer_relevance_high_similarity():
    orig = "Khái niệm Dependency Injection trong Spring Boot là gì?"
    generated = [
        "Dependency Injection là gì?",
        "Tác dụng của DI trong framework Spring Boot?",
        "Cách dùng @Autowired để inject dependency?"
    ]
    res = embedding_engine.evaluate_answer_relevance(orig, generated)
    
    # Highly relevant questions should score high (>=0.50 for multilingual model)
    assert res["answer_relevance_score"] >= 0.50
    assert len(res["similarities"]) == 3

def test_answer_relevance_low_similarity():
    orig = "Khái niệm Dependency Injection trong Spring Boot là gì?"
    generated = [
        "Cách làm món phở bò Hà Nội chuẩn vị?",
        "Thời tiết hôm nay thế nào?",
        "Giá vàng thế giới hôm nay tăng hay giảm?"
    ]
    res = embedding_engine.evaluate_answer_relevance(orig, generated)
    
    assert res["answer_relevance_score"] < 0.40
    assert res["rating"] in ["Lệch đề nghiêm trọng", "Ảo tưởng/Viết bậy"]
