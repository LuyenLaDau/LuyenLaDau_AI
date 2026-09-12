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
    "vcl"
]

# Evaluation weights (moved from config.py for easier access)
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

# Temperature constants (moved from ollama_client.py for consistency)
TEMP_DETERMINISTIC = 0.0   # hypothetical questions, JSON extraction-heavy tasks
TEMP_JUDGE = 0.1           # single-answer scoring
TEMP_FINALIZE = 0.2        # full-session evaluation
TEMP_START = 0.4           # interview start generation
TEMP_CHAT = 0.45           # conversational turn generation

# Repeat penalty constants
REPEAT_PENALTY_DEFAULT = 1.18
REPEAT_PENALTY_CHAT = 1.25