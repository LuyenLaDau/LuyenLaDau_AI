import os
import json
import logging
import httpx
from typing import Optional, List, Dict, Any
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
from app.common.llm.benchmark_trace import ModelCall

logger = logging.getLogger(__name__)


class ApiLlmClient:
    """
    Lightweight Cloud API LLM Client (Groq / OpenAI-compatible endpoint).
    Fully decoupled from any local models or runtimes.
    """
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        self._api_key = api_key
        self._api_url = api_url
        self._model = model

    @property
    def api_key(self) -> str:
        return self._api_key or getattr(settings, "AI_API_KEY", "")

    @property
    def api_url(self) -> str:
        url = self._api_url or getattr(settings, "AI_API_URL", "https://api.groq.com/openai/v1/chat/completions")
        if url and not url.endswith("/chat/completions") and "/v1" in url:
            url = url.rstrip("/") + "/chat/completions"
        return url

    @property
    def model(self) -> str:
        return self._model or getattr(settings, "AI_MODEL", "qwen/qwen3.8-27b")

    def _post_traced(self, headers, payload):
        observation = ModelCall(payload, self.api_url)
        try:
            response = httpx.post(self.api_url, headers=headers, json=payload, timeout=60.0)
            if response.status_code == 200:
                data = response.json()
                choice = (data.get("choices") or [{}])[0]
                observation.finish(text=choice.get("message", {}).get("content", "") or "",
                                   usage=data.get("usage"), finish_reason=choice.get("finish_reason"),
                                   http_status=response.status_code)
            else:
                observation.finish(error=f"HTTP {response.status_code}", http_status=response.status_code)
            return response
        except BaseException as error:
            observation.finish(error=type(error).__name__)
            raise

    def generate(
        self,
        prompt: str,
        temperature: float = TEMP_DETERMINISTIC,
        max_tokens: int = 512,
        format_json: bool = False,
        repeat_penalty: float = REPEAT_PENALTY_DEFAULT
    ) -> str:
        if not self.api_key or not self.api_key.strip():
            logger.warning("[ApiLlmClient] AI_API_KEY is not configured in .env.")
            return ""

        headers = {
            "Authorization": f"Bearer {self.api_key.strip()}",
            "Content-Type": "application/json"
        }

        clamped_temp = max(0.0, min(2.0, float(temperature)))

        messages = [
            {"role": "user", "content": prompt}
        ]

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": clamped_temp,
            "max_tokens": max_tokens,
            "stream": False
        }

        # If format_json is requested, append explicit JSON requirement to prompt
        # and enforce json_object response_format if compatible
        if format_json:
            # Check if json keyword is present as required by OpenAI/Groq JSON mode
            if "json" not in prompt.lower():
                messages[0]["content"] += "\nReturn output in valid JSON format."
            payload["response_format"] = {"type": "json_object"}

        try:
            response = self._post_traced(headers, payload)
            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices", [])
                if choices and len(choices) > 0:
                    return choices[0].get("message", {}).get("content", "").strip()
                return ""
            elif response.status_code == 400 and format_json:
                # If json_object response_format is rejected (e.g. model returns array instead of object),
                # retry once without response_format constraint and rely on extract_json_payload
                payload.pop("response_format", None)
                retry_resp = self._post_traced(headers, payload)
                if retry_resp.status_code == 200:
                    data = retry_resp.json()
                    choices = data.get("choices", [])
                    if choices and len(choices) > 0:
                        return choices[0].get("message", {}).get("content", "").strip()
                logger.error(f"[ApiLlmClient Error] Retry HTTP {retry_resp.status_code}: {retry_resp.text}")
                return ""
            else:
                logger.error(f"[ApiLlmClient Error] HTTP status {response.status_code}: {response.text}")
                return ""
        except Exception as e:
            logger.error(f"[ApiLlmClient Exception] {e}")
            return ""

    async def stream_generate(
        self,
        prompt: str,
        temperature: float = TEMP_CHAT,
        max_tokens: int = 512,
    ):
        """
        Async generator stream từng token trực tiếp từ Groq API (SSE chunks) về WebSocket/SSE client.
        """
        if not self.api_key or not self.api_key.strip():
            logger.warning("[ApiLlmClient] AI_API_KEY is not configured in .env.")
            return

        headers = {
            "Authorization": f"Bearer {self.api_key.strip()}",
            "Content-Type": "application/json"
        }
        clamped_temp = max(0.0, min(2.0, float(temperature)))
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": clamped_temp,
            "max_tokens": max_tokens,
            "stream": True  # Kích hoạt streaming từ Groq
        }

        observation = ModelCall(payload, self.api_url)
        observed_text = []
        observed_usage = {}
        observed_finish = None
        observed_error = None
        observed_status = None
        observed_done = False
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", self.api_url, headers=headers, json=payload) as response:
                    observed_status = response.status_code
                    if response.status_code != 200:
                        observed_error = f"HTTP {response.status_code}"
                        error_body = await response.aread()
                        logger.error(f"[ApiLlmClient Stream Error] HTTP {response.status_code}: {error_body.decode('utf-8', errors='ignore')}")
                        return

                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                observed_done = True
                                break
                            try:
                                chunk = json.loads(data_str)
                                if chunk.get("usage"):
                                    observed_usage = chunk["usage"]
                                choices = chunk.get("choices", [])
                                if choices:
                                    observed_finish = choices[0].get("finish_reason") or observed_finish
                                    delta = choices[0].get("delta", {})
                                    token = delta.get("content", "")
                                    if token:
                                        observation.token()
                                        observed_text.append(token)
                                        yield token
                            except Exception:
                                continue
        except Exception as e:
            observed_error = type(e).__name__
            logger.error(f"[ApiLlmClient Stream Exception] {e}")
        except BaseException as e:
            observed_error = type(e).__name__
            raise
        finally:
            if not observed_done and not observed_finish and observed_error is None:
                observed_error = "incomplete_stream"
            observation.finish(text="".join(observed_text), usage=observed_usage,
                               finish_reason=observed_finish, error=observed_error,
                               http_status=observed_status)


# Lightweight singleton instance
api_llm_client = ApiLlmClient()


