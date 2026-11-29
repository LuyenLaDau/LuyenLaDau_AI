import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.common.config import settings
from app.domains.stt.router import router
from app.domains.stt.service import WhisperSttService, SttBusy, stt_service
from benchmarks.stt.evaluate_application import score_row, summarize


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "test-key-" * 8)
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_api_requires_internal_key_before_inference(client, monkeypatch):
    inference = Mock()
    monkeypatch.setattr(stt_service, "transcribe", inference)
    assert client.post("/stt/transcriptions", files={"file": ("a.webm", b"audio")}).status_code == 401
    inference.assert_not_called()


@pytest.mark.parametrize("error,status", [(ValueError("bad audio"), 422), (SttBusy("busy"), 429), (RuntimeError("model missing"), 503)])
def test_api_reports_input_capacity_and_model_failures(client, monkeypatch, error, status):
    monkeypatch.setattr(stt_service, "transcribe", Mock(side_effect=error))
    response = client.post("/stt/transcriptions", headers={"X-Internal-API-Key": settings.INTERNAL_API_KEY},
                           files={"file": ("a.webm", b"audio")})
    assert response.status_code == status
    if status == 429:
        assert response.headers["retry-after"] == "2"
    if status == 503:
        assert "model missing" not in response.text


def test_upload_limit(client, monkeypatch):
    inference = Mock()
    monkeypatch.setattr(stt_service, "transcribe", inference)
    response = client.post("/stt/transcriptions", headers={"X-Internal-API-Key": settings.INTERNAL_API_KEY},
                           files={"file": ("large.webm", b"x" * (10 * 1024 * 1024 + 1))})
    assert response.status_code == 413
    inference.assert_not_called()


def service_with_decoded_audio(monkeypatch, seconds, silent=False):
    service = WhisperSttService()
    service.runner = Mock()
    service.device = "cpu"
    service.runner.transcribe_waveform.side_effect = lambda waveform, language: {
        "hypothesis_raw": f"segment-{len(waveform)}", "inference_s": 0.1,
    }
    paths = []
    def decode(command, **kwargs):
        paths.append(Path(command[-1]).parent)
        sf.write(command[-1], np.full(int(seconds * 16000), 0.0 if silent else 0.1), 16000)
    monkeypatch.setattr("app.domains.stt.service.subprocess.run", decode)
    return service, paths


def test_long_answer_segments_cover_every_sample_and_cleanup(monkeypatch):
    monkeypatch.setattr(settings, "STT_AUTO_DETECT_LANGUAGE", False)
    service, paths = service_with_decoded_audio(monkeypatch, 61)
    result = service.transcribe(b"audio", "en")
    assert [(s["start_s"], s["end_s"]) for s in result["segments"]] == [(0, 25), (25, 50), (50, 61)]
    assert service.runner.transcribe_waveform.call_count == 3
    assert all(call.args[1] == "english" for call in service.runner.transcribe_waveform.call_args_list)
    assert result["audio_duration_s"] == 61
    assert not paths[0].exists()


@pytest.mark.parametrize("language", ["vi", "en"])
def test_auto_language_does_not_force_the_session_language(monkeypatch, language):
    monkeypatch.setattr(settings, "STT_AUTO_DETECT_LANGUAGE", True)
    service, _ = service_with_decoded_audio(monkeypatch, 1)
    result = service.transcribe(b"audio", language)
    assert service.runner.transcribe_waveform.call_args.args[1] is None
    assert result["config"]["decode_language"] == "auto"
    assert result["config"]["language"] == language
    assert result["config"]["task"] == "transcribe"


def test_cold_load_uses_configured_whisper_checkpoint(monkeypatch):
    service, _ = service_with_decoded_audio(monkeypatch, 1)
    runner = service.runner
    service.runner = None
    factory = Mock(return_value=runner)
    monkeypatch.setattr(settings, "STT_DEVICE", "cpu")
    monkeypatch.setattr("app.domains.stt.service.WhisperRunner", factory)
    result = service.transcribe(b"audio")
    assert factory.call_args.args[0]["model"] == settings.STT_MODEL == "openai/whisper-small"
    assert factory.call_args.args[2] == settings.STT_MODEL_REVISION
    assert result["model"] == "openai/whisper-small"


def test_silence_does_not_generate_hallucinated_words(monkeypatch):
    service, _ = service_with_decoded_audio(monkeypatch, 2, silent=True)
    assert service.transcribe(b"audio")["text"] == ""
    service.runner.transcribe_waveform.assert_not_called()


@pytest.mark.parametrize("signal", [
    np.full(16000, 0.003, dtype=np.float32),
    np.pad(np.full(1600, 0.1, dtype=np.float32), (0, 14400)),
])
def test_low_noise_and_brief_sound_do_not_reach_whisper(monkeypatch, signal):
    service, _ = service_with_decoded_audio(monkeypatch, 1)
    def decode(command, **kwargs):
        sf.write(command[-1], signal, 16000)
    monkeypatch.setattr("app.domains.stt.service.subprocess.run", decode)
    assert service.transcribe(b"audio")["text"] == ""
    service.runner.transcribe_waveform.assert_not_called()


def test_long_room_silence_is_trimmed_around_speech(monkeypatch):
    service, _ = service_with_decoded_audio(monkeypatch, 5)
    signal = np.zeros(5 * 16000, dtype=np.float32)
    signal[2 * 16000:3 * 16000] = 0.1
    def decode(command, **kwargs):
        sf.write(command[-1], signal, 16000)
    monkeypatch.setattr("app.domains.stt.service.subprocess.run", decode)
    result = service.transcribe(b"audio")
    assert result["text"]
    assert len(service.runner.transcribe_waveform.call_args.args[0]) < 2 * 16000


def test_duration_limit_releases_worker_and_removes_audio(monkeypatch):
    service, paths = service_with_decoded_audio(monkeypatch, 121)
    with pytest.raises(ValueError, match="duration"):
        service.transcribe(b"audio")
    assert not service.status()["busy"]
    assert not paths[0].exists()


def test_worker_rejects_concurrent_inference():
    service = WhisperSttService()
    service._gate.acquire()
    try:
        with pytest.raises(SttBusy):
            service.transcribe(b"audio")
    finally:
        service._gate.release()


def test_scoring_counts_failed_speech_and_separates_non_speech():
    speech = {"sample_id": "speech", "reference_text": "xin chào API", "terms": ["API"]}
    silence = {"sample_id": "silence", "reference_text": ""}
    rows = [score_row(speech, "", "error", 1, 0.1), score_row(silence, "noise words", "ok", 1, 0.1)]
    result = summarize(rows)
    assert result["wer_percent"] == 100
    assert result["non_speech_with_text"] == 1
    assert result["failures"] == 1
    assert result["term_recall_percent"] == 0


def test_terminology_is_matched_as_normalized_words():
    reference = {"sample_id": "terms", "reference_text": "API C++", "terms": ["API", "C++"]}
    result = score_row(reference, "rapid C++", "ok", 1, 0.1)
    assert result["terms_recognized"] == 1


@pytest.mark.parametrize("extension,codec", [("webm", "libopus"), ("ogg", "libopus"), ("mp4", "aac")])
def test_real_browser_containers_decode_to_mono_16khz(tmp_path, extension, codec):
    executable = settings.STT_FFMPEG
    if not (Path(executable).is_file() or shutil.which(executable)):
        pytest.skip("Set STT_FFMPEG or install FFmpeg to verify browser containers")
    source, encoded = tmp_path / "source.wav", tmp_path / f"capture.{extension}"
    rate = 48000
    signal = 0.1 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    sf.write(source, np.column_stack([signal, signal]), rate)
    subprocess.run([executable, "-v", "error", "-y", "-i", str(source), "-c:a", codec, str(encoded)], check=True)
    service = WhisperSttService()
    service.runner = Mock()
    service.device = "cpu"
    service.runner.transcribe_waveform.return_value = {"hypothesis_raw": "decoded", "inference_s": 0.1}
    result = service.transcribe(encoded.read_bytes())
    assert result["text"] == "decoded"
    waveform = service.runner.transcribe_waveform.call_args.args[0]
    assert waveform.ndim == 1
    assert abs(len(waveform) - 16000) < 1000
