import numpy as np

from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel
from app.domains.proctor.tracker import TwoStageViolationTracker


class FakeDetector:
    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.float32)

    def setInputSize(self, size):
        self.size = size

    def detect(self, frame):
        return None, self.rows


def face(x, y, w=80, h=90, score=0.9):
    return [x, y, w, h,
            x + 24, y + 30, x + 56, y + 30, x + 40, y + 48,
            x + 28, y + 68, x + 52, y + 68, score]


def engine_with_faces(rows):
    engine = FaceProctorEngine.__new__(FaceProctorEngine)
    engine.config = ProctorConfigModel()
    engine.detector = FakeDetector(rows)
    engine.tracker = TwoStageViolationTracker()
    engine.estimate_head_pose = lambda *args: (0.0, 0.0, 0.0)
    engine.check_face_occlusion = lambda *args: (False, "")
    return engine


def test_second_face_near_edge_is_reported_even_when_primary_is_centered():
    engine = engine_with_faces([face(110, 70), face(10, 70, 45, 50)])
    frame = np.full((240, 320, 3), 130, dtype=np.uint8)
    result = engine.process_frame(frame)
    assert result["faces_count"] == 2
    assert result["primary_face"]["bbox"][0] == 110
    assert "multiple_faces" in result["instant_violations"]


def test_missing_five_point_geometry_is_reported_as_occlusion():
    row = face(110, 70)
    row[4:6] = [0, 0]
    engine = engine_with_faces([row])
    result = engine.process_frame(np.full((240, 320, 3), 130, dtype=np.uint8))
    assert "5 điểm" in result["instant_violations"]["occlusion"]


def test_overexposure_is_distinct_from_backlight():
    engine = engine_with_faces([face(110, 70)])
    result = engine.process_frame(np.full((240, 320, 3), 255, dtype=np.uint8))
    assert "overexposure" in result["instant_violations"]
    assert "backlight" not in result["instant_violations"]


def test_one_covered_eye_is_identified_by_local_texture():
    engine = FaceProctorEngine.__new__(FaceProctorEngine)
    rng = np.random.default_rng(17)
    frame = rng.integers(65, 195, size=(240, 320, 3), dtype=np.uint8)
    landmarks = [[136, 100], [184, 100], [160, 123], [144, 150], [176, 150]]
    frame[92:108, 128:144] = 125
    covered, reason = engine.check_face_occlusion(frame, [110, 70, 100, 110], landmarks)
    assert covered
    assert "mắt" in reason


def test_covered_mouth_is_identified_by_local_texture():
    engine = FaceProctorEngine.__new__(FaceProctorEngine)
    rng = np.random.default_rng(19)
    frame = rng.integers(65, 195, size=(240, 320, 3), dtype=np.uint8)
    landmarks = [[136, 100], [184, 100], [160, 123], [144, 150], [176, 150]]
    frame[140:161, 143:177] = 125
    covered, reason = engine.check_face_occlusion(frame, [110, 70, 100, 110], landmarks)
    assert covered
    assert "miệng" in reason or "mặt" in reason


def test_warning_and_actual_deductions_are_logged(monkeypatch):
    monkeypatch.setattr("app.domains.proctor.tracker.time.time", lambda: 1000.0)
    tracker = TwoStageViolationTracker(penalty_rate=60)
    tracker.update({"occlusion": True}, now=1000, details={"occlusion": "Một mắt bị che"})
    tracker.update({"occlusion": True}, now=1003, details={"occlusion": "Một mắt bị che"})
    first = tracker.update({"occlusion": True}, now=1010, details={"occlusion": "Một mắt bị che"})
    second = tracker.update({"occlusion": True}, now=1015, details={"occlusion": "Một mắt bị che"})
    assert first["penalty_deduction"] == 60
    assert second["penalty_deduction"] == 40
    assert tracker.update({"occlusion": True}, now=1020)["penalty_deduction"] == 0
    report = tracker.get_audit_report()
    assert report["total_penalties"] == 2
    assert report["deductions_breakdown"] == {"occlusion": 100.0}
    assert [item["stage"] for item in report["incidents"]] == ["warning", "penalty", "penalty"]
    assert report["incidents"][0]["message"] == "Một mắt bị che"


def test_simultaneous_violations_do_not_double_charge_one_interval(monkeypatch):
    monkeypatch.setattr("app.domains.proctor.tracker.time.time", lambda: 1000.0)
    tracker = TwoStageViolationTracker()
    tracker.update({"no_face": True, "underexposure": True}, now=1000)
    result = tracker.update({"no_face": True, "underexposure": True}, now=1010)
    assert result["penalty_deduction"] == 10
    assert len(result["penalty_events"]) == 1
    assert tracker.get_audit_report()["final_integrity_score"] == 90
