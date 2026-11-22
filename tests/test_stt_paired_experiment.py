import json
from pathlib import Path

import pytest

from benchmarks.stt.common import read_jsonl, sha256_file, write_json, write_jsonl
from benchmarks.stt.compare_models import CASES, build_comparison
from benchmarks.stt.prepare_interview_dataset import prepare


def test_freezes_human_references_groups_terms_and_audio_hashes(tmp_path):
    source = tmp_path / "recordings"
    group = source / "mixed"
    group.mkdir(parents=True)
    audio = group / "answer.wav"
    audio.write_bytes(b"recorded-audio")
    audio.with_suffix(".txt").write_text("Tôi dùng API và Java.", encoding="utf-8")
    audio.with_suffix(".json").write_text(json.dumps({"terms": ["API", "Java"], "speaker_id": "speaker-1"}), encoding="utf-8")
    manifest = prepare(source, tmp_path / "frozen")
    row = read_jsonl(manifest)[0]
    assert row["reference_text"] == "Tôi dùng API và Java."
    assert row["group"] == "mixed" and row["language"] == "vi"
    assert row["speaker_id"] == "speaker-1" and row["terms"] == ["API", "Java"]
    assert sha256_file(manifest.parent / row["audio_path"]) == row["audio_sha256"] == sha256_file(audio)
    assert audio.read_bytes() == b"recorded-audio"


def test_rejects_missing_manual_reference_without_creating_dataset(tmp_path):
    source = tmp_path / "recordings"
    source.mkdir()
    (source / "answer.wav").write_bytes(b"audio")
    with pytest.raises(FileNotFoundError):
        prepare(source, tmp_path / "frozen")
    assert not (tmp_path / "frozen").exists()


def test_empty_reference_only_allowed_for_silence_group(tmp_path):
    source = tmp_path / "recordings"
    source.mkdir()
    (source / "answer.wav").write_bytes(b"audio")
    (source / "answer.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty reference"):
        prepare(source, tmp_path / "frozen")


def experiment_fixture(root):
    cases = {name: CASES[name] for name in ["whisper_auto", "phowhisper_auto"]}
    write_json(root / "experiment.json", {"cases": cases, "manifest_sha256": "manifest", "selected_ids": ["a"], "smoke": True})
    for index, (name, case) in enumerate(cases.items()):
        directory = root / name
        write_json(directory / "run.json", {"manifest_sha256": "manifest", "selected_ids": ["a"], "smoke": True,
                   "warmup": True, "normalization": "same", "environment": {"torch": "same"}})
        config = {"model": case["model"], "revision": case["revision"], "language": "vi", "decode_language": "auto",
                  "num_beams": 1, "task": "transcribe", "max_new_tokens": 225, "device": "cpu"}
        write_jsonl(directory / "predictions.jsonl", [{"sample_id": "a", "audio_sha256": "same-audio", "status": "ok",
                     "response": {"model": case["model"], "revision": case["revision"], "config": config}}])
        write_jsonl(directory / "scores.jsonl", [{"sample_id": "a", "reference_raw": "a b", "N": 2,
                     "group": "mixed", "language": "vi", "non_speech": False, "word_errors": index}])
        write_json(directory / "summary.json", {"overall": {"success": 1, "total": 1, "wer_percent": index * 50,
                   "cer_percent": index * 25, "term_recall_percent": None, "latency_p50_s": 1, "latency_p95_s": 1}})


def test_reports_paired_errors_with_identical_audio(tmp_path):
    experiment_fixture(tmp_path)
    result = build_comparison(tmp_path)
    paired = result["paired"]["whisper_auto vs phowhisper_auto"]
    assert paired["first_fewer_errors"] == 1
    assert paired["wer_delta_percentage_points_first_minus_second"] == -50
    assert "SMOKE RUN" in (tmp_path / "comparison.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("field,value", [("audio_sha256", "changed"), ("decode_language", "vietnamese"), ("num_beams", 5)])
def test_rejects_confounded_or_different_inputs(tmp_path, field, value):
    experiment_fixture(tmp_path)
    path = tmp_path / "phowhisper_auto/predictions.jsonl"
    rows = read_jsonl(path)
    if field == "audio_sha256":
        rows[0][field] = value
    else:
        rows[0]["response"]["config"][field] = value
    write_jsonl(path, rows)
    with pytest.raises(ValueError):
        build_comparison(tmp_path)
