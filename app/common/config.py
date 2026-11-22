from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Tuple
from app.common.constants import ACTIVE_LLM_PROVIDER, LLM_PROVIDER_LOCAL, LLM_PROVIDER_CLOUD

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # LLM Provider: 'local' (Ollama Llama 3.2 3B) hoặc 'cloud' (Groq Qwen 3.8 27B)
    # Tự động đồng bộ với hằng số ACTIVE_LLM_PROVIDER tại app/common/constants.py
    LLM_PROVIDER: str = ACTIVE_LLM_PROVIDER

    # AI API Configuration (Groq / OpenAI-compatible Cloud)
    AI_API_KEY: str = ""
    AI_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"
    AI_MODEL: str = "qwen/qwen3.8-27b"
    MODEL_VERSION: str = "qwen-3.8-api"

    # Ollama & Local LLM Configuration (Llama 3.2 3B / Fine-tuned LoRA)
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "llama3.2:3b"
    BASE_MODEL_NAME: str = "meta-llama/Llama-3.2-3B-Instruct"
    OLLAMA_NUM_CTX: int = 8192  # Cấp 8,192 tokens cho Ollama thay vì 2,048 mặc định

    # Hybrid Edge-Cloud Rolling Memory Configuration
    ENABLE_HYBRID_MEMORY: bool = True
    HYBRID_MEMORY_RECENT_TURNS: int = 4
    HYBRID_MEMORY_TRIGGER_THRESHOLD: int = 5
    MEMORY_TTL_SECONDS: int = 7200
    MEMORY_MAX_SESSIONS: int = 1000
    INTERNAL_API_KEY: str = ""
    BACKEND_INTERNAL_URL: str = "http://localhost:8080"
    CORS_ALLOWED_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    MAX_UPLOAD_BYTES: int = 10485760
    CLOUD_CONTEXT_TOKENS: int = 32768


    # Fine-Tuning LoRA Hyperparameters & Adapter Path
    SFT_ADAPTER_PATH: str = "d:/KLTN/Code/models/sft_adapter"
    DPO_ADAPTER_PATH: str = "d:/KLTN/Code/models/dpo_adapter"
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    DPO_BETA: float = 0.1


    # Vector DB / pgvector
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/kltn_vector_db"
    VECTOR_SCHEMA_AUTOCREATE: bool = True
    REDIS_HOST: str = ""
    REDIS_PASSWORD: str = ""

    # Evaluation & Retrieval Embedding Model (Multilingual 384-d)
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_MODEL_REVISION: str = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    NLI_MODEL_NAME_EN: str = "cross-encoder/nli-deberta-v3-base"
    NLI_MODEL_REVISION: str = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
    HF_TOKEN: str = ""
    AI_HEAVY_CONCURRENCY: int = 8
    AI_CV_CONCURRENCY: int = 2
    AI_TTS_CONCURRENCY: int = 2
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

settings = Settings()
Config = settings  # Backward compatibility alias
