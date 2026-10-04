import httpx
from typing import Optional, List
from app.common.config import settings
from app.common.constants import (
    TEMP_DETERMINISTIC,
    TEMP_JUDGE,
    TEMP_FINALIZE,
    TEMP_START,
    TEMP_CHAT,
    REPEAT_PENALTY_DEFAULT,
    REPEAT_PENALTY_CHAT
)
from app.common.llm.json_parser import extract_json_payload

class OllamaClient:
    """
    Client wrapper for interacting with local Ollama instance (Llama 3.2 3B).
    """
    def __init__(self, host: Optional[str] = None, model: Optional[str] = None):
        self._host = host
        self._model = model

    @property
    def host(self) -> str:
        return self._host or getattr(settings, "OLLAMA_HOST", "http://localhost:11434")

    @property
    def model(self) -> str:
        return self._model or getattr(settings, "OLLAMA_MODEL_NAME", "llama3.2:3b")

    @property
    def generate_url(self) -> str:
        return f"{self.host}/api/generate"

    def generate(
        self,
        prompt: str,
        temperature: float = TEMP_DETERMINISTIC,
        max_tokens: int = 512,
        format_json: bool = False,
        repeat_penalty: float = REPEAT_PENALTY_DEFAULT
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "repeat_penalty": repeat_penalty
            }
        }
        if format_json:
            payload["format"] = "json"

        try:
            response = httpx.post(self.generate_url, json=payload, timeout=60.0)
            if response.status_code == 200:
                return response.json().get("response", "").strip()
            else:
                print(f"[OllamaClient Error] HTTP status {response.status_code}: {response.text}")
                return ""
        except Exception as e:
            print(f"[OllamaClient Exception] {e}")
            return ""


# Singleton instance
ollama_client = OllamaClient()
