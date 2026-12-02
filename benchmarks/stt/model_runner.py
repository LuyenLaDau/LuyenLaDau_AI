"""Compatibility import; benchmarks and application share the same model runner."""
from app.common.ml.whisper_asr import WhisperRunner
__all__ = ["WhisperRunner"]
