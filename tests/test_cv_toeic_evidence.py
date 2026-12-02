import json

from app.domains.cv import grader as grader_module


CV_TEXT = """# Candidate
## Education & Certifications
Industrial University of Ho Chi Minh City (IUH) 2022 - 2026 (Expected)
Major: Software Engineering
GPA: 3.65 / 4.0
Achievements: Received the Academic Encouragement Scholarship (100%) 4 times
Toeic: 735 / 990
## Skills
Java, Spring Boot, React, Git, MySQL
"""


def test_toeic_evidence_reaches_rubric_and_contradiction_is_corrected(monkeypatch):
    grader = grader_module.CvGrader()
    structured, bullets = grader._extract_structure(CV_TEXT, "Software Engineer")

    assert structured.education.school == "Industrial University of Ho Chi Minh City (IUH)"
    assert structured.education.degree == "Software Engineering"
    assert structured.education.period == "2022 - 2026 (Expected)"
    assert "3.65 / 4.0" in structured.education.details
    assert any("Toeic: 735 / 990" == item.name for item in structured.certifications)

    def fake_generate(prompt, **kwargs):
        assert "Toeic: 735 / 990" in prompt
        assert "Software Engineering" in prompt
        assert "TOEIC" in prompt.split("Mô tả công việc (JD):", 1)[1].split("\n\n", 1)[0]
        return json.dumps({
            "d1_experience_context_score": 12,
            "d2_education_score": 16,
            "d3_project_depth_score": 12,
            "d4_implicit_indicators_score": 12,
            "d2_feedback": "CV không đề cập đến chứng chỉ tiếng Anh (TOEIC) hay tiếng Nhật (N4).",
        })

    monkeypatch.setattr(grader_module.api_llm_client, "generate", fake_generate)
    result = grader._evaluate_deep_rubrics(
        structured, bullets, "Software Engineer", "Requires TOEIC score of 700 or higher"
    )
    assert "Toeic: 735 / 990" in result.d2_feedback
    assert "không đề cập" not in result.d2_feedback

    monkeypatch.setattr(grader_module.api_llm_client, "generate", lambda *args, **kwargs: json.dumps({
        "d1_experience_context_score": 12, "d2_education_score": 10,
        "d3_project_depth_score": 12, "d4_implicit_indicators_score": 12,
        "d2_feedback": "Điểm TOEIC không đạt mức 800 theo JD."
    }))
    below_requirement = grader._evaluate_deep_rubrics(structured, bullets, "Engineer", "TOEIC 800")
    assert below_requirement.d2_feedback == "Điểm TOEIC không đạt mức 800 theo JD."


def test_education_does_not_invent_school_or_certification(monkeypatch):
    grader = grader_module.CvGrader()
    monkeypatch.setattr(grader_module.api_llm_client, "generate", lambda *args, **kwargs: "[]")
    structured, _ = grader._extract_structure("# Candidate\n## Education\nGPA: 3.2/4.0", "Engineer")
    assert structured.education.school == ""
    assert structured.education.degree == ""
    assert structured.certifications == []
