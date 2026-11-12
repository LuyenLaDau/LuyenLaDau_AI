from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.stt import common


def test_jsonl_writer_recovers_from_transient_reader_lock(tmp_path, monkeypatch):
    destination = tmp_path / "predictions.jsonl"
    common.write_jsonl(destination, [{"sample_id": "old"}])
    real_replace = common.os.replace
    attempts = []
    def replace(source, target):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("File is temporarily held by a reader")
        return real_replace(source, target)
    monkeypatch.setattr(common.os, "replace", replace)
    monkeypatch.setattr(common.time, "sleep", Mock())
    common.write_jsonl(destination, [{"sample_id": "new"}])
    assert common.read_jsonl(destination) == [{"sample_id": "new"}]
    assert len(attempts) == 3


def test_permanent_write_failure_preserves_previous_results(tmp_path, monkeypatch):
    destination = tmp_path / "summary.json"
    common.write_json(destination, {"success": 55})
    monkeypatch.setattr(common.os, "replace", Mock(side_effect=PermissionError("Denied")))
    monkeypatch.setattr(common.time, "sleep", Mock())
    with pytest.raises(PermissionError):
        common.write_json(destination, {"success": 56})
    assert common.read_json(destination) == {"success": 55}
    assert common.os.replace.call_count == 8
