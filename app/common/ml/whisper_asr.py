"""Shared inference for offline benchmarks and application STT."""

import math
from pathlib import Path
from time import perf_counter


class WhisperRunner:
    def __init__(self, config: dict, device: str, revision: str, model_source: str | None = None):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.config = config
        source = model_source or config["model"]
        self.processor = AutoProcessor.from_pretrained(source, revision=revision)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            source, revision=revision, torch_dtype=self.dtype
        ).to(device)
        self.model.eval()

    def synchronize(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def transcribe_waveform(self, waveform, language: str | None = None) -> dict:
        duration = len(waveform) / 16000
        if not 0 < duration <= 30:
            raise ValueError(f"Unsupported clip duration {duration:.2f}s; max is 30s")
        self.synchronize()
        started = perf_counter()
        features = self.processor(waveform, sampling_rate=16000, return_tensors="pt").input_features
        features = features.to(device=self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            ids = self.model.generate(
                features, language=language or self.config["language"], task=self.config["task"],
                num_beams=self.config["num_beams"], do_sample=False,
                max_new_tokens=self.config.get("max_new_tokens", 225),
            )
        self.synchronize()
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return {"hypothesis_raw": text, "inference_s": perf_counter() - started,
                "audio_duration_s": duration}

    def transcribe(self, path: Path) -> dict:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        started = perf_counter()
        waveform, rate = sf.read(path, dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1)
        if rate != 16000:
            gcd = math.gcd(rate, 16000)
            waveform = resample_poly(waveform, 16000 // gcd, rate // gcd).astype(np.float32)
        decoded = perf_counter() - started
        return {**self.transcribe_waveform(waveform), "decode_resample_s": decoded}
