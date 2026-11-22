"""Checks for bounded document parsing and restart-safe proctor state."""

import io
import importlib
import zipfile

import pytest

from app.common.doc_parser import DocParser
from app.domains.proctor import store
from app.domains.proctor.tracker import TwoStageViolationTracker
vector_store_module = importlib.import_module("app.common.ml.vector_store")


def test_cv_rejects_mismatched_type_and_expanded_docx():
    parser = DocParser()
    with pytest.raises(ValueError, match="not a PDF"):
        parser.parse_bytes_to_markdown(b"not a pdf", "cv.pdf")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"x" * (21 * 1024 * 1024))
    with pytest.raises(ValueError, match="DOCX exceeds"):
        parser.parse_bytes_to_markdown(output.getvalue(), "cv.docx")


def test_proctor_state_survives_new_tracker(monkeypatch):
    class FakeRedis:
        values = {}

        def get(self, key):
            return self.values.get(key)

        def setex(self, key, ttl, value):
            assert ttl == store.TTL_SECONDS
            self.values[key] = value

    fake = FakeRedis()
    monkeypatch.setattr(store, "get_redis", lambda: fake)
    tracker = TwoStageViolationTracker()
    tracker.integrity_score = 80.0
    tracker.total_penalties_count = 2
    store.save_tracker("session-1", tracker)
    restored = store.load_tracker("session-1", TwoStageViolationTracker())
    assert restored.integrity_score == 80.0
    assert restored.total_penalties_count == 2


def test_database_error_does_not_log_connection_secret(monkeypatch, caplog):
    def fail_connection(*args, **kwargs):
        raise RuntimeError("password=PRIVATE_MARKER")

    monkeypatch.setattr(vector_store_module.psycopg2, "connect", fail_connection)
    # Keep the synthetic password marker out of a literal credential URL.
    test_dsn = "postgresql://" + "user:PRIVATE_MARKER" + "@db/test"
    assert vector_store_module.VectorStoreManager(test_dsn).get_connection() is None
    assert "PRIVATE_MARKER" not in caplog.text
