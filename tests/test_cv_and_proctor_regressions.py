import asyncio
from unittest.mock import MagicMock
import pytest
from pydantic import ValidationError
from app.common.config import settings
from app.domains.cv.grader import Stage2RawOutput, cv_grader
from app.common.ml.vector_store import VectorStoreManager
from app.domains.proctor.tracker import TwoStageViolationTracker

def test_cv_missing_scores_cannot_be_replaced_with_14_or_15():
    with pytest.raises(ValidationError):
        Stage2RawOutput.model_validate({})

@pytest.mark.parametrize("score", [-1, 21, float("nan"), float("inf")])
def test_cv_rubric_rejects_invalid_scores(score):
    values = {"d1_experience_context_score": 10, "d2_education_score": 10,
              "d3_project_depth_score": 10, "d4_implicit_indicators_score": score}
    with pytest.raises(ValidationError):
        Stage2RawOutput.model_validate(values)

def test_both_cv_routes_preserve_upload_limit_413(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 4)
    for route in ["/cv/parse", "/cv/rate"]:
        response = client.post(route, files={"file": ("cv.pdf", b"12345", "application/pdf")})
        assert response.status_code == 413

def test_cv_rubric_prompt_contains_education_period_and_contact(monkeypatch):
    from app.domains.cv.schemas import CvStructuredData
    import app.domains.cv.grader as module
    cv = CvStructuredData.model_validate({"candidate": {"name":"Candidate", "email":"cv@example.test"},
        "experience": [], "projects": [], "education":{"degree":"Computer Science", "school":"University Test", "period":"2019-2023"}})
    model = MagicMock()
    model.generate.return_value = '{"d1_experience_context_score":10,"d2_education_score":12,"d3_project_depth_score":13,"d4_implicit_indicators_score":11}'
    monkeypatch.setattr(module, "api_llm_client", model)
    result = cv_grader._evaluate_deep_rubrics(cv, {}, "Backend", "SQL required")
    assert result.d2_education_score == 12
    prompt = model.generate.call_args.args[0]
    assert "University Test" in prompt and "2019-2023" in prompt and "cv@example.test" in prompt

def test_filtered_vector_parameters_match_sql_placeholder_order(monkeypatch):
    store = VectorStoreManager("unused")
    conn, cursor = MagicMock(), MagicMock()
    conn.cursor.return_value.__enter__.return_value = cursor
    cursor.fetchall.return_value = []
    monkeypatch.setattr(store, "get_connection", lambda: conn)
    vector = [0.2, 0.8]
    assert store.similarity_search(vector, top_k=5, doc_type="question", role="Backend", level="senior") == []
    sql, params = cursor.execute.call_args.args
    assert params == (vector, "question", "%Backend%", "%senior%", vector, 5)
    assert sql.count("%s") == len(params)
    conn.close.assert_called_once()

def test_warning_is_counted_per_episode_not_per_camera_frame(monkeypatch):
    monkeypatch.setattr("app.domains.proctor.tracker.time.time", lambda: 1000.0)
    tracker = TwoStageViolationTracker()
    for tick in range(80):
        tracker.update({"head_pose": True}, now=1000 + tick / 10)
    assert tracker.total_warnings_count == 1
    tracker.update({"head_pose": False}, now=1010)
    tracker.update({"head_pose": True}, now=1012)
    tracker.update({"head_pose": True}, now=1018)
    assert tracker.total_warnings_count == 2

def test_no_frames_or_monitoring_gap_cannot_be_complete(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("app.domains.proctor.tracker.time.time", lambda: clock[0])
    tracker = TwoStageViolationTracker()
    assert not tracker.get_audit_report()["monitoring_available"]
    tracker.update({}, now=1000)
    tracker.update({}, now=1010)
    clock[0] = 1010
    assert not tracker.get_audit_report()["monitoring_complete"]

def test_late_first_camera_frame_includes_initial_gap(monkeypatch):
    import app.domains.proctor.router as module
    monkeypatch.setattr(module.time, "time", lambda: 1010)
    monkeypatch.setattr(module, "session_trackers", {})
    tracker = module.get_tracker("late-session", started_at=1000)
    tracker.update({}, now=1010)
    assert tracker.monitoring_gap_seconds == 10
    assert not tracker.get_audit_report()["monitoring_complete"]

def test_audit_without_frames_returns_404(client):
    assert client.get("/proctor/audit-report?session_id=unknown-session").status_code == 404

def test_monitoring_evidence_cannot_be_reset(client):
    import app.domains.proctor.router as module
    tracker = module.get_tracker("cannot-reset")
    tracker.update({})
    assert client.post("/proctor/reset?session_id=cannot-reset").status_code == 409
    assert module.session_trackers["cannot-reset"] is tracker

def test_tts_module_does_not_initialize_or_download_engine(monkeypatch):
    from app.domains.interview.tts_service import VieNeuTTSService
    load = MagicMock()
    monkeypatch.setattr(VieNeuTTSService, "_load_engine", load)
    VieNeuTTSService()
    load.assert_not_called()

def test_real_yunet_cpu_asset_loads_without_network():
    import numpy as np
    from app.domains.proctor.engine import FaceProctorEngine
    result = FaceProctorEngine().process_frame(np.zeros((240, 320, 3), dtype=np.uint8))
    assert result["faces_count"] == 0
