import pytest
from app.core.embeddings import embedding_engine

def test_scenario_a_identical_answer():
    answer = "REST API là giao thức giao tiếp HTTP giữa Client và Server."
    res = embedding_engine.evaluate_scenario_a(answer, answer)
    
    # Identical text should yield high F1 score (~1.0) and "Xuất sắc" rating
    assert res["f1_score"] >= 0.90
    assert res["recall_coverage"] >= 0.90
    assert res["precision_focus"] >= 0.90
    assert res["rating"] == "Xuất sắc"

def test_scenario_a_irrelevant_answer():
    ref = "Cấu trúc dữ liệu Stack hoạt động theo nguyên lý LIFO (Last In First Out)."
    cand = "Tôi thích đi du lịch và xem phim vào cuối tuần."
    res = embedding_engine.evaluate_scenario_a(cand, ref)
    
    # Irrelevant text should yield low F1 score (<0.50)
    assert res["f1_score"] < 0.50
    assert res["rating"] == "Rất kém/Lạc đề"
