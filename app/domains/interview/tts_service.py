import io
import os
import re
import base64
import logging
import asyncio
import threading
import numpy as np
from typing import Optional, Dict, Any

logger = logging.getLogger("VieNeuTTS")

# Mapping of interview personas to VieNeu v3 Nano voices
PERSONA_VOICE_MAP: Dict[str, str] = {
    "strict_tech_lead": "Mạnh Dũng",
    "behavioral_hr": "Mai Anh",
    "friendly_hr": "Mai Anh",
    "system_design_engineer": "Đức Trí",
    "senior_engineer": "Đức Trí",
    "product_manager": "Trúc Ly",
}

PERSONA_SAMPLE_GREETINGS: Dict[str, str] = {
    "strict_tech_lead": "Chào bạn. Tôi là Tech Lead, hãy chuẩn bị cho các câu hỏi kỹ thuật chuyên sâu.",
    "behavioral_hr": "Chào bạn! Tôi là HR, rất vui được đồng hành cùng bạn trong buổi phỏng vấn hôm nay.",
    "friendly_hr": "Chào bạn! Tôi là HR, rất vui được đồng hành cùng bạn trong buổi phỏng vấn hôm nay.",
    "system_design_engineer": "Chào bạn. Tôi là kỹ sư hệ thống, chúng ta sẽ cùng thảo luận về kiến trúc và các bài toán thực tế.",
    "senior_engineer": "Chào bạn. Tôi là kỹ sư hệ thống, chúng ta sẽ cùng thảo luận về kiến trúc và các bài toán thực tế.",
    "product_manager": "Chào bạn! Tôi là Product Manager, chúng ta sẽ trao đổi về sản phẩm và tư duy giải quyết vấn đề.",
}

DEFAULT_VOICE = "Mạnh Dũng"
DEFAULT_SAMPLE_RATE = 24000


class VieNeuTTSService:
    _instance: Optional["VieNeuTTSService"] = None
    _engine = None
    _lock = threading.RLock()
    _sample_cache: Dict[str, bytes] = {}

    def __init__(self):
        self.mode = os.getenv("VIENEU_MODE", "v3nano")
        self.sample_rate = 24000 if self.mode == "v3nano" else 48000

    def _load_engine(self):
        if self._engine is None:
            try:
                from vieneu import Vieneu
                logger.info(f"[VieNeuTTS] Initializing VieNeu engine with mode='{self.mode}'...")
                self._engine = Vieneu(mode=self.mode)
                logger.info("[VieNeuTTS] Engine initialized successfully.")
            except Exception as e:
                logger.error("[VieNeuTTS] Failed to initialize engine: %s", type(e).__name__)
                self._engine = None

    @classmethod
    def get_instance(cls) -> "VieNeuTTSService":
        if cls._instance is None:
            cls._instance = VieNeuTTSService()
        return cls._instance

    def resolve_voice(self, persona: Optional[str]) -> str:
        if not persona:
            return DEFAULT_VOICE
        p_lower = str(persona).strip().lower()
        if p_lower not in PERSONA_SAMPLE_GREETINGS:
            p_lower = "strict_tech_lead"
        return PERSONA_VOICE_MAP.get(p_lower, DEFAULT_VOICE)

    def _synthesize_sync(self, text: str, voice: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._synthesize_locked(text, voice)

    def _synthesize_locked(self, text: str, voice: str) -> Optional[Dict[str, Any]]:
        """
        Synchronous TTS synthesis using soundfile and in-memory BytesIO.
        """
        if self._engine is None:
            self._load_engine()
        if self._engine is None:
            logger.warning("[VieNeuTTS] Engine not available, skipping synthesis.")
            return None

        clean_text = text.strip()
        if not clean_text:
            return None

        # 1. Normalize punctuation spacing for natural Vietnamese prosody
        clean_text = re.sub(r'\.{2,}', '...', clean_text)
        clean_text = re.sub(r'([,;:])([^\s])', r'\1 \2', clean_text)
        clean_text = re.sub(r'([.?!])([A-Za-z0-9À-ỹ])', r'\1 \2', clean_text)

        try:
            import soundfile as sf
            # Use speed=0.94 for measured, natural, confident interview cadence
            audio_array = self._engine.infer(clean_text, voice=voice, speed=0.94)
            if audio_array is None or len(audio_array) == 0:
                return None

            # 2. Append natural trailing silence based on terminal punctuation
            clean_sent = clean_text.rstrip()
            if clean_sent.endswith("?") or clean_sent.endswith("?!"):
                pause_sec = 0.26  # 260ms thoughtful pause after asking an interview question
            elif clean_sent.endswith((".", "!")):
                pause_sec = 0.20  # 200ms natural sentence boundary pause
            elif clean_sent.endswith((",", ";", ":")):
                pause_sec = 0.12  # 120ms clause breath pause
            else:
                pause_sec = 0.16

            silence_samples = int(pause_sec * self.sample_rate)
            if silence_samples > 0:
                silence_array = np.zeros(silence_samples, dtype=audio_array.dtype)
                audio_array = np.concatenate([audio_array, silence_array])

            buf = io.BytesIO()
            sf.write(buf, audio_array, samplerate=self.sample_rate, format="WAV")
            wav_bytes = buf.getvalue()
            b64_str = base64.b64encode(wav_bytes).decode("ascii")

            duration = round(len(audio_array) / self.sample_rate, 3)
            return {
                "audio_base64": b64_str,
                "sample_rate": self.sample_rate,
                "duration": duration,
                "voice": voice,
            }
        except Exception as e:
            logger.error("[VieNeuTTS Synthesis Error] %s", type(e).__name__)
            return None

    async def synthesize_sentence(self, text: str, persona: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Non-blocking async wrapper to synthesize a sentence in a background threadpool.
        """
        voice = self.resolve_voice(persona)
        # The worker owns the threading.RLock. An RLock cannot be entered with
        # async with, and acquiring it here would block the event loop.
        return await asyncio.to_thread(self._synthesize_sync, text, voice)

    async def get_sample_wav_bytes(self, persona: str) -> Optional[bytes]:
        """
        Returns cached or synthesized WAV audio bytes for candidate voice preview.
        """
        p_lower = str(persona).strip().lower()
        if p_lower not in PERSONA_SAMPLE_GREETINGS:
            p_lower = "strict_tech_lead"
        if p_lower in self._sample_cache:
            return self._sample_cache[p_lower]

        def _generate():
            voice = self.resolve_voice(p_lower)
            sample_text = PERSONA_SAMPLE_GREETINGS.get(
                p_lower,
                "Chào bạn, tôi là người phỏng vấn của bạn hôm nay."
            )
            try:
                result = self._synthesize_sync(sample_text, voice)
                if not result:
                    return None
                wav = base64.b64decode(result["audio_base64"])
                self._sample_cache[p_lower] = wav
                return wav
            except Exception as e:
                logger.error("[VieNeuTTS Sample Error] %s", type(e).__name__)
                return None

        return await asyncio.to_thread(_generate)


tts_service = VieNeuTTSService.get_instance()
