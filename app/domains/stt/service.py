"""Bounded, lazy-loaded Whisper worker. Audio is deleted after each request."""

import hashlib
import json
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.common.config import settings
from app.common.ml.whisper_asr import WhisperRunner

MODEL = settings.STT_MODEL
MAX_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 120
SEGMENT_SECONDS = 25
SILENCE_RMS = 0.006
MIN_ACTIVE_SECONDS = 0.18
CONFIG = {"model": MODEL, "language": None, "task": "transcribe",
          "num_beams": 1, "max_new_tokens": 225}


class SttBusy(Exception):
    pass


class WhisperSttService:
    def __init__(self):
        self._gate = threading.Lock()
        self.runner = None
        self.device = None
        self.load_s = None
        self.last_error = None

    def status(self):
        return {"ready": self.runner is not None, "busy": self._gate.locked(), "model": MODEL,
                "auto_detect_language": settings.STT_AUTO_DETECT_LANGUAGE,
                "revision": settings.STT_MODEL_REVISION, "device": self.device,
                "model_load_s": self.load_s, "last_error": self.last_error}

    def transcribe(self, audio: bytes, language: str = "vi") -> dict:
        import numpy as np
        import soundfile as sf
        if language not in {"vi", "en"}:
            raise ValueError("Language must be vi or en")
        if not audio or len(audio) > MAX_BYTES:
            raise ValueError("Audio must contain 1 byte to 10 MiB")
        if not self._gate.acquire(blocking=False):
            raise SttBusy("Transcription worker is busy; retry shortly")
        started = perf_counter()
        try:
            decode_start = perf_counter()
            with TemporaryDirectory(prefix="whisper-") as directory:
                source, decoded = Path(directory) / "audio", Path(directory) / "decoded.wav"
                source.write_bytes(audio)
                try:
                    subprocess.run([
                        settings.STT_FFMPEG, "-nostdin", "-v", "error", "-y",
                        "-protocol_whitelist", "file,pipe", "-i", str(source), "-vn",
                        "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(decoded),
                    ], check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=30)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    raise ValueError("Audio cannot be decoded within the supported limits") from exc
                waveform, rate = sf.read(decoded, dtype="float32")
            duration = len(waveform) / rate
            if not 0 < duration <= MAX_SECONDS:
                raise ValueError(f"Audio duration must be greater than 0 and at most {MAX_SECONDS}s")
            decode_s = perf_counter() - decode_start
            if self.runner is None:
                import torch
                device = settings.STT_DEVICE
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
                    raise RuntimeError("STT_DEVICE must be auto, cpu, or an available cuda device")
                load_start = perf_counter()
                self.runner = WhisperRunner(CONFIG, device, settings.STT_MODEL_REVISION)
                self.device = device
                self.load_s = perf_counter() - load_start
            segments = []
            inference_s = 0.0
            decode_language = None if settings.STT_AUTO_DETECT_LANGUAGE else ("english" if language == "en" else "vietnamese")
            for offset in range(0, len(waveform), SEGMENT_SECONDS * 16000):
                chunk = waveform[offset:offset + SEGMENT_SECONDS * 16000]
                # Whisper can produce plausible words from quiet rooms and brief clicks.
                # Require sustained audible energy before running inference.
                frame_size = 320  # 20 ms at 16 kHz
                frames = [chunk[index:index + frame_size] for index in range(0, len(chunk), frame_size)]
                active_frames = [index for index, frame in enumerate(frames)
                                 if float(np.sqrt(np.mean(frame ** 2))) >= SILENCE_RMS]
                active_seconds = sum(len(frames[index]) / 16000 for index in active_frames)
                silent = active_seconds < MIN_ACTIVE_SECONDS
                if not silent:
                    # Keep 200 ms around the first and last activity, but do not
                    # send long leading/trailing room silence into Whisper.
                    inference_start = max(0, active_frames[0] * frame_size - 3200)
                    inference_end = min(len(chunk), (active_frames[-1] + 1) * frame_size + 3200)
                    inference_chunk = chunk[inference_start:inference_end]
                result = ({"hypothesis_raw": "", "inference_s": 0.0} if silent else
                          self.runner.transcribe_waveform(inference_chunk, decode_language))
                inference_s += result["inference_s"]
                segments.append({"start_s": offset / 16000, "end_s": (offset + len(chunk)) / 16000,
                                 "text": result["hypothesis_raw"], "silence_skipped": silent})
            self.last_error = None
            config = {**CONFIG, "language": language, "segment_seconds": SEGMENT_SECONDS,
                      "decode_language": decode_language or "auto",
                      "silence_rms": SILENCE_RMS, "min_active_seconds": MIN_ACTIVE_SECONDS,
                      "revision": settings.STT_MODEL_REVISION,
                      "device": self.device, "dtype": "float16" if self.device == "cuda" else "float32"}
            return {"text": " ".join(part["text"] for part in segments if part["text"]),
                    "audio_duration_s": duration, "decode_resample_s": decode_s,
                    "inference_s": inference_s, "processing_s": perf_counter() - started,
                    "model": MODEL, "revision": settings.STT_MODEL_REVISION,
                    "config_id": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16],
                    "config": config, "segments": segments}
        except Exception as exc:
            self.last_error = type(exc).__name__
            raise
        finally:
            self._gate.release()


stt_service = WhisperSttService()
