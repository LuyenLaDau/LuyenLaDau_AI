from pydantic_settings import BaseSettings
from typing import List, Tuple

class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # AI API Configuration (Groq / OpenAI-compatible)
    AI_API_KEY: str = ""
    AI_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
    AI_MODEL: str = "qwen/qwen3.8-27b"
    MODEL_VERSION: str = "qwen-3.8-api"

    # Vector DB / pgvector
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/kltn_vector_db"

    # Evaluation & Retrieval Embedding Model (Multilingual 384-d)
    EMBEDDING_MODEL_NAME: str = "paraphrase-multilingual-MiniLM-L12-v2"
    NLI_MODEL_NAME_EN: str = "cross-encoder/nli-deberta-v3-base"
    HF_TOKEN: str = ""
    INTERNAL_API_KEY: str = ""
    STT_DEVICE: str = "auto"
    STT_MODEL: str = "openai/whisper-small"
    STT_MODEL_REVISION: str = "973afd24965f72e36ca33b3055d56a652f456b4d"
    STT_AUTO_DETECT_LANGUAGE: bool = True
    STT_FFMPEG: str = "ffmpeg"

    # Composite Evaluation Weights
    WEIGHT_LLM_JUDGE: float = 0.60
    WEIGHT_CONCEPT_COVERAGE: float = 0.25
    WEIGHT_ANSWER_RELEVANCE: float = 0.15

    # Overall Composite Score Rating Matrix (0 - 100) - Floor-based format
    COMPREHENSIVE_RATING: List[Tuple[float, str]] = [
        (90.0, "Xuất sắc"),
        (75.0, "Tốt / Khá"),
        (60.0, "Đạt / Tạm ổn"),
        (45.0, "Cần cải thiện"),
        (0.0,  "Không đạt / Lạc đề")
    ]

    # Grading Scales - Scenario A (F1-Score) - Floor-based format
    SCENARIO_A_RATING: List[Tuple[float, str]] = [
        (0.90, "Xuất sắc"),
        (0.80, "Tốt"),
        (0.65, "Tạm ổn"),
        (0.50, "Yếu/Kém"),
        (0.00, "Rất kém/Lạc đề")
    ]

    # Grading Scales - Scenario B (Answer Relevance) - Floor-based format
    SCENARIO_B_RATING: List[Tuple[float, str]] = [
        (0.85, "Xuất sắc/Trúng đích"),
        (0.70, "Tốt/Khá"),
        (0.50, "Tạm ổn"),
        (0.30, "Lệch đề nghiêm trọng"),
        (0.00, "Ảo tưởng/Viết bậy")
    ]

    # Hallucination Thresholds (NLI Risk) - Floor-based format
    HALLUCINATION_LEVEL: List[Tuple[float, str]] = [
        (0.60, "Bị ảo tưởng nặng"),
        (0.10, "Cần lưu ý"),
        (0.00, "Rất đáng tin cậy")
    ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
Config = settings  # Backward compatibility alias
