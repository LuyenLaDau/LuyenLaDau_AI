import os
import json
import logging
import httpx
from typing import Optional, List, Dict, Any, AsyncGenerator
from app.common.config import settings
import app.common.constants as const
from app.common.constants import (
    TEMP_DETERMINISTIC,
    TEMP_JUDGE,
    TEMP_FINALIZE,
    TEMP_START,
    TEMP_CHAT,
    REPEAT_PENALTY_DEFAULT,
    REPEAT_PENALTY_CHAT,
    LLM_PROVIDER_LOCAL,
    LLM_PROVIDER_CLOUD,
    ACTIVE_LLM_PROVIDER
)
from app.common.llm.json_parser import extract_json_payload

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Client wrapper for interacting with local Ollama instance (Llama 3.2 3B / Fine-tuned LoRA model).
    Supports both batch generation and real-time token streaming.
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
    def num_ctx(self) -> int:
        return int(getattr(settings, "OLLAMA_NUM_CTX", 8192))

    @property
    def generate_url(self) -> str:
        return f"{self.host.rstrip('/')}/api/generate"

    def generate(
        self,
        prompt: str,
        temperature: float = TEMP_DETERMINISTIC,
        max_tokens: int = 512,
        format_json: bool = False,
        repeat_penalty: float = REPEAT_PENALTY_DEFAULT
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": max_tokens,
                "repeat_penalty": float(repeat_penalty),
                "num_ctx": self.num_ctx
            }
        }
        if format_json:
            payload["format"] = "json"

        try:
            response = httpx.post(self.generate_url, json=payload, timeout=60.0)
            if response.status_code == 200:
                data = response.json()
                prompt_tok = data.get("prompt_eval_count", 0)
                comp_tok = data.get("eval_count", 0)
                tot_tok = prompt_tok + comp_tok
                if tot_tok > 0:
                    pct = (tot_tok / self.num_ctx) * 100 if self.num_ctx else 0.0
                    logger.info(
                        f"[LLM Usage - Local] Model: {self.model} | "
                        f"Prompt: {prompt_tok} tok | Output: {comp_tok} tok | "
                        f"Total: {tot_tok}/{self.num_ctx} tok ({pct:.1f}% context used)"
                    )
                return data.get("response", "").strip()
            else:
                logger.error(f"[OllamaClient Error] HTTP status {response.status_code}: {response.text}")
                return ""
        except Exception as e:
            logger.error(f"[OllamaClient Exception] {e}")
            return ""

    async def stream_generate(
        self,
        prompt: str,
        temperature: float = TEMP_CHAT,
        max_tokens: int = 512,
    ) -> AsyncGenerator[str, None]:
        """
        Async generator stream từng token trực tiếp từ Ollama API (/api/generate với stream=True).
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": float(temperature),
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx
            }
        }

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", self.generate_url, json=payload) as response:
                    if response.status_code != 200:
                        error_body = await response.aread()
                        logger.error(f"[OllamaClient Stream Error] HTTP {response.status_code}: {error_body.decode('utf-8', errors='ignore')}")
                        return

                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                            token = chunk.get("response", "")
                            if token:
                                yield token
                            if chunk.get("done", False):
                                prompt_tok = chunk.get("prompt_eval_count", 0)
                                comp_tok = chunk.get("eval_count", 0)
                                if prompt_tok or comp_tok:
                                    tot_tok = prompt_tok + comp_tok
                                    pct = (tot_tok / self.num_ctx) * 100 if self.num_ctx else 0.0
                                    logger.info(
                                        f"[LLM Stream Usage - Local] Model: {self.model} | "
                                        f"Prompt: {prompt_tok} tok | Output: {comp_tok} tok | "
                                        f"Total: {tot_tok}/{self.num_ctx} tok ({pct:.1f}% context used)"
                                    )
                                break
                        except Exception:
                            continue
        except Exception as e:
            logger.error(f"[OllamaClient Stream Exception] {e}")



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
            response = httpx.post(self.api_url, headers=headers, json=payload, timeout=60.0)
            if response.status_code == 200:
                data = response.json()
                usage = data.get("usage", {})
                if usage:
                    prompt_tok = usage.get("prompt_tokens", 0)
                    comp_tok = usage.get("completion_tokens", 0)
                    tot_tok = usage.get("total_tokens", 0)
                    logger.info(
                        f"[LLM Usage - Cloud] Model: {self.model} | "
                        f"Prompt: {prompt_tok} tok | Output: {comp_tok} tok | Total: {tot_tok} tok"
                    )
                choices = data.get("choices", [])
                if choices and len(choices) > 0:
                    return choices[0].get("message", {}).get("content", "").strip()
                return ""
            elif response.status_code == 400 and format_json:
                # If json_object response_format is rejected (e.g. model returns array instead of object),
                # retry once without response_format constraint and rely on extract_json_payload
                payload.pop("response_format", None)
                retry_resp = httpx.post(self.api_url, headers=headers, json=payload, timeout=60.0)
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
    ) -> AsyncGenerator[str, None]:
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

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream("POST", self.api_url, headers=headers, json=payload) as response:
                    if response.status_code != 200:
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
                                break
                            try:
                                chunk = json.loads(data_str)
                                choices = chunk.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    token = delta.get("content", "")
                                    if token:
                                        yield token
                            except Exception:
                                continue
        except Exception as e:
            logger.error(f"[ApiLlmClient Stream Exception] {e}")


class UnifiedLlmClient:
    """
    Unified LLM Client acting as a smart router/proxy between Local (Ollama Llama) 
    and Cloud (Groq Qwen API) based on ACTIVE_LLM_PROVIDER constant or settings.LLM_PROVIDER.
    """
    def __init__(
        self,
        provider: Optional[str] = None,
        local_client: Optional[OllamaClient] = None,
        cloud_client: Optional[ApiLlmClient] = None
    ):
        self._provider = provider
        self.local_client = local_client or OllamaClient()
        self.cloud_client = cloud_client or ApiLlmClient()

    @property
    def active_provider(self) -> str:
        """
        Single source of truth:
        1. Explicit self._provider override if set
        2. const.ACTIVE_LLM_PROVIDER (nếu người dùng đổi thành LLM_PROVIDER_CLOUD trong constants.py)
        3. settings.LLM_PROVIDER (nếu đổi trong config.py hoặc .env)
        """
        if self._provider:
            return str(self._provider).strip().lower()

        const_provider = getattr(const, "ACTIVE_LLM_PROVIDER", None)
        if const_provider and str(const_provider).strip().lower() == LLM_PROVIDER_CLOUD:
            return LLM_PROVIDER_CLOUD

        return str(getattr(settings, "LLM_PROVIDER", LLM_PROVIDER_LOCAL)).strip().lower()

    @property
    def is_local(self) -> bool:
        return self.active_provider in (LLM_PROVIDER_LOCAL, "llama", "ollama", "local")


    @property
    def active_client(self) -> Any:
        if self.is_local:
            return self.local_client
        return self.cloud_client

    @property
    def model(self) -> str:
        return self.active_client.model

    def generate(
        self,
        prompt: str,
        temperature: float = TEMP_DETERMINISTIC,
        max_tokens: int = 512,
        format_json: bool = False,
        repeat_penalty: float = REPEAT_PENALTY_DEFAULT
    ) -> str:
        return self.active_client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            format_json=format_json,
            repeat_penalty=repeat_penalty
        )

    async def stream_generate(
        self,
        prompt: str,
        temperature: float = TEMP_CHAT,
        max_tokens: int = 512,
    ) -> AsyncGenerator[str, None]:
        async for token in self.active_client.stream_generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        ):
            yield token

    def get_context_window_info(self) -> Dict[str, Any]:
        """
        Returns info about active provider and applied context window.
        """
        if self.is_local:
            num_ctx = getattr(self.local_client, "num_ctx", 8192)
            return {
                "active_provider": "local",
                "model": self.model,
                "context_window": num_ctx,
                "type": "Ollama (RTX 3050 Local)",
                "description": f"Ollama Local Llama 3.2 3B with {num_ctx:,} tokens context"
            }
        return {
            "active_provider": "cloud",
            "model": self.model,
            "context_window": 131072,  # 128k
            "type": "Groq Cloud API",
            "description": "Groq Cloud API Qwen 3.8 with 128k tokens context"
        }




# Dedicated singletons for explicit evaluation / testing
ollama_client = OllamaClient()
cloud_llm_client = ApiLlmClient()

# System-wide unified router instance
llm_client = UnifiedLlmClient(local_client=ollama_client, cloud_client=cloud_llm_client)

# Backward-compatible alias (routes to unified router)
api_llm_client = llm_client
