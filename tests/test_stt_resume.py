import hashlib
from types import SimpleNamespace

import pytest

from app.common.config import settings
from app.domains.stt import service
from benchmarks.stt.common import exclusive_run, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from benchmarks.stt.evaluate_application import run
from benchmarks.stt import compare_models
from benchmarks.stt import evaluate_application
from tests.test_stt_paired_experiment import experiment_fixture


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STT_DEVICE", "cpu")
    monkeypatch.setattr(settings, "STT_AUTO_DETECT_LANGUAGE", True)
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    for name in ("a", "b", "c"):
        path = data / f"{name}.wav"
        path.write_bytes(name.encode())
        rows.append({"sample_id": name, "audio_path": path.name, "audio_sha256": sha256_file(path), "reference_text": name})
    manifest = data / "manifest.jsonl"
    write_jsonl(manifest, rows)
    calls = []
    def transcribe(audio, language):
        calls.append(audio.decode())
        return {"text": audio.decode(), "audio_duration_s": 1, "model": service.CONFIG["model"],
                "revision": settings.STT_MODEL_REVISION,
                "config": {**service.CONFIG, "language": language, "revision": settings.STT_MODEL_REVISION,
                           "decode_language": "auto", "segment_seconds": service.SEGMENT_SECONDS,
                           "silence_rms": service.SILENCE_RMS, "device": "cpu", "dtype": "float32"}}
    monkeypatch.setattr(service, "stt_service", SimpleNamespace(transcribe=transcribe))
    output = tmp_path / "run"
    run(manifest, output, warmup=True)
    calls.clear()
    return manifest, output, calls


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*") if p.is_file()}


def test_resumes_missing_samples_preserving_saved_response_and_timings(experiment):
    manifest, output, calls = experiment
    first = read_jsonl(output / "predictions.jsonl")[:1]
    write_jsonl(output / "predictions.jsonl", first)
    metadata = (output / "run.json").read_bytes()
    result = run(manifest, output, warmup=True, resume=True)
    assert calls == ["b", "b", "c"]  # Warm-up on first missing clip, then two measured clips.
    assert read_jsonl(output / "predictions.jsonl")[0] == first[0]
    assert [p["sample_id"] for p in read_jsonl(output / "predictions.jsonl")] == ["a", "b", "c"]
    assert (output / "run.json").read_bytes() == metadata
    assert result["overall"]["total"] == 3 and result["overall"]["failures"] == 0
    assert read_json(output / "resume_events.json")[0]["remaining"] == 2


def test_complete_case_never_infers_or_rewrites_results(experiment):
    manifest, output, calls = experiment
    before = snapshot(output)
    run(manifest, output, warmup=True, resume=True)
    assert calls == []
    assert snapshot(output) == before


def test_recovers_missing_scores_without_reinferring_predictions(experiment):
    manifest, output, calls = experiment
    (output / "scores.jsonl").unlink()
    run(manifest, output, warmup=True, resume=True)
    assert len(read_jsonl(output / "scores.jsonl")) == 3
    assert calls == []


def test_check_only_is_read_only_even_when_samples_are_missing(experiment):
    manifest, output, calls = experiment
    write_jsonl(output / "predictions.jsonl", read_jsonl(output / "predictions.jsonl")[:1])
    before = snapshot(output)
    result = run(manifest, output, warmup=True, resume=True, check_only=True)
    assert result == {"saved": 1, "remaining": 2, "total": 3}
    assert not calls and snapshot(output) == before


@pytest.mark.parametrize("change", ["audio", "runtime", "mode", "revision", "duplicates"])
def test_rejects_incompatible_resume_before_inference(experiment, monkeypatch, change):
    manifest, output, calls = experiment
    if change == "audio":
        (manifest.parent / "a.wav").write_bytes(b"changed")
    elif change == "runtime":
        metadata = read_json(output / "run.json")
        metadata["environment"]["torch"] = "different"
        write_json(output / "run.json", metadata)
    elif change == "mode":
        monkeypatch.setattr(settings, "STT_AUTO_DETECT_LANGUAGE", False)
    elif change == "revision":
        monkeypatch.setattr(settings, "STT_MODEL_REVISION", "different")
    else:
        predictions = read_jsonl(output / "predictions.jsonl")
        write_jsonl(output / "predictions.jsonl", predictions + predictions[:1])
    before = snapshot(output)
    with pytest.raises(ValueError):
        run(manifest, output, warmup=True, resume=True)
    assert not calls and snapshot(output) == before


def test_exclusive_writer_lock_releases_and_existing_file_does_not_block_resume(tmp_path):
    path = tmp_path / ".evaluation.lock"
    with exclusive_run(path):
        with pytest.raises(RuntimeError, match="Another process"):
            with exclusive_run(path):
                pytest.fail("Second writer acquired the lock")
    assert path.exists()
    with exclusive_run(path):
        pass


def test_parent_resumes_only_auto_cases_and_preserves_original_four_case_metadata(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    experiment_fixture(output)
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{"sample_id": "a"}])
    digest = sha256_file(manifest)
    metadata = {"cases": compare_models.CASES, "manifest_sha256": digest, "selected_ids": ["a"],
                "smoke": True, "device": "cpu", "threads": 4, "warmup": True}
    write_json(output / "experiment.json", metadata)
    original = (output / "experiment.json").read_bytes()
    for name in ("whisper_auto", "phowhisper_auto"):
        run_meta = read_json(output / name / "run.json")
        write_json(output / name / "run.json", {**run_meta, "manifest_sha256": digest})
    commands = []
    def subprocess_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(compare_models.subprocess, "run", subprocess_run)
    result = compare_models.run(manifest, output, limit=1, resume=True)
    assert len(commands) == 2 and all("--resume" in command for command in commands)
    assert all("session" not in " ".join(command) for command in commands)
    assert set(result["results"]) == {"whisper_auto", "phowhisper_auto"}
    assert (output / "experiment.json").read_bytes() == original


def test_check_only_cli_prints_progress_without_requiring_a_summary(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate_application", "--manifest", "manifest.jsonl",
                                    "--output", "existing", "--resume", "--check-only"])
    monkeypatch.setattr(evaluate_application, "run", lambda *args: {"saved": 50, "remaining": 458, "total": 508})
    evaluate_application.main()
    assert '"remaining": 458' in capsys.readouterr().out
