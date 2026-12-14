from unittest.mock import MagicMock

import pytest

from app.common.doc_parser import CvTextExtractionError
from app.domains.cv import grader as module
from app.domains.cv.schemas import CvStructuredData


@pytest.mark.parametrize("error", [ValueError("File is not a PDF"), ValueError("private document detail")])
def test_invalid_document_is_distinct_from_unavailable_ai(monkeypatch, error):
    monkeypatch.setattr(module.doc_parser, "parse_bytes_to_markdown", MagicMock(side_effect=error))
    inference = MagicMock()
    monkeypatch.setattr(module.api_llm_client, "generate", inference)
    result = module.CvGrader().rate_cv(b"invalid", "cv.pdf", "Backend")
    assert result.status == "error" and result.error_code == "CV_INVALID_DOCUMENT"
    assert result.data is None and "PDF/DOCX" in result.message
    assert "private document detail" not in result.model_dump_json()
    inference.assert_not_called()


@pytest.mark.parametrize("text", ["", "  ", "Short text"])
def test_cv_without_enough_text_is_reported_without_scoring(monkeypatch, text):
    monkeypatch.setattr(module.doc_parser, "parse_bytes_to_markdown", MagicMock(return_value=text))
    result = module.CvGrader().rate_cv(b"%PDF-test", "cv.pdf", "Backend")
    assert result.error_code == "CV_TEXT_UNREADABLE" and result.data is None


def test_image_only_cv_is_distinct_from_unavailable_ai(monkeypatch):
    monkeypatch.setattr(module.doc_parser, "parse_bytes_to_markdown", MagicMock(side_effect=CvTextExtractionError("empty text")))
    result = module.CvGrader().rate_cv(b"%PDF-test", "cv.pdf", "Backend")
    assert result.error_code == "CV_TEXT_UNREADABLE" and result.data is None


def test_grading_logs_failed_stage_without_private_error_details(monkeypatch, caplog):
    grader = module.CvGrader()
    monkeypatch.setattr(module.doc_parser, "parse_bytes_to_markdown", MagicMock(return_value="CV content with sufficient readable text"))
    monkeypatch.setattr(grader, "_extract_structure", MagicMock(return_value=(CvStructuredData(), {})))
    monkeypatch.setattr(grader, "_extract_jd_skills", MagicMock(side_effect=ValueError("private provider detail")))
    result = grader.rate_cv(b"%PDF-test", "cv.pdf", "Backend")
    assert result.error_code == "CV_GRADING_FAILED" and result.data is None
    assert "requirements: ValueError" in caplog.text
    assert "private provider detail" not in caplog.text + result.model_dump_json()


def test_parse_route_explains_image_only_cv(client, monkeypatch):
    monkeypatch.setattr(module.doc_parser, "parse_bytes_to_markdown", MagicMock(side_effect=CvTextExtractionError("empty text")))
    response = client.post("/mock-interview/parse-cv", files={"file": ("cv.pdf", b"%PDF-test", "application/pdf")})
    assert response.status_code == 200
    assert response.json()["status"] == "error" and "không có văn bản đọc được" in response.json()["message"]
