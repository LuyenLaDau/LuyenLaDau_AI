"""
Centralized constants module for the application.
"""
from typing import List

# Toxic keywords for content moderation
TOXIC_KEYWORDS: List[str] = [
    "đéo",
    "đm",
    "dcm",
    "bố mày",
    "tự tìm hiểu đi",
    "fuck",
    "bitch",
    "vl",
    "vcl",
    "biến",
    "cút",
    "mày",
    "đéo biết",
    "đíu",
    "đếch",
    "mẹ mày",
    "ngu"
]

# Evaluation weights
WEIGHT_LLM_JUDGE: float = 0.60
WEIGHT_CONCEPT_COVERAGE: float = 0.25
WEIGHT_ANSWER_RELEVANCE: float = 0.15

# Penalty values
PENALTY_TOXIC: float = 50.0
PENALTY_SHORT_ANSWER: float = 20.0
MIN_ANSWER_WORDS: int = 15
MIN_REFERENCE_ANSWER_LENGTH: int = 5

# NLI Thresholds for hallucination gating
NLI_CONTRADICTION_LOW_THRESHOLD: float = 0.20
NLI_CONTRADICTION_HIGH_THRESHOLD: float = 0.50

# RAG & Knowledge Base thresholds
SIMILARITY_THRESHOLD_RAG: float = 0.65     # Minimum cosine similarity to inject doc into prompt
RELEVANCE_STEERING_THRESHOLD: float = 40.0 # Score threshold below which answer is flagged off-topic

# Temperature constants
TEMP_DETERMINISTIC: float = 0.0   # hypothetical questions, JSON extraction-heavy tasks
TEMP_JUDGE: float = 0.1           # single-answer scoring
TEMP_FINALIZE: float = 0.2        # full-session evaluation
TEMP_START: float = 0.4           # interview start generation
TEMP_CHAT: float = 0.45           # conversational turn generation

# Repeat penalty constants
REPEAT_PENALTY_DEFAULT: float = 1.18
REPEAT_PENALTY_CHAT: float = 1.25

# LLM Provider Constants
LLM_PROVIDER_LOCAL: str = "local"      # Local Ollama (Llama 3.2 3B / Fine-tuned LoRA on RTX 3050)
LLM_PROVIDER_CLOUD: str = "cloud"      # Cloud Groq API (Qwen 3.8 27B / 128k context)
# Thay đổi trực tiếp hằng số này: đặt LLM_PROVIDER_CLOUD để chạy Full Cloud AI, hoặc LLM_PROVIDER_LOCAL để chạy Edge AI
ACTIVE_LLM_PROVIDER: str = LLM_PROVIDER_CLOUD



