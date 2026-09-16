from pydantic_settings import BaseSettings
from typing import Dict, Tuple

class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # Ollama & LLM
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "llama3.2:3b"
    BASE_MODEL_NAME: str = "meta-llama/Llama-3.2-3B-Instruct"
    HF_TOKEN: str = ""


    # Vector DB / pgvector
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/kltn_vector_db"

    # Evaluation Model References
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    CV_EMBEDDING_MODEL_NAME: str = "paraphrase-multilingual-MiniLM-L12-v2"
    NLI_MODEL_NAME_EN: str = "cross-encoder/nli-deberta-v3-base"
    NLI_MODEL_NAME_VI: str = "itables/vi-mdeberta-v3-base-xnli"

    # Fine-Tuning LoRA Hyperparameters & Adapter Path
    SFT_ADAPTER_PATH: str = "d:/KLTN/Code/models/sft_adapter"
    DPO_ADAPTER_PATH: str = "d:/KLTN/Code/models/dpo_adapter"
    MODEL_VERSION: str = "llama3.2-3b-sft-dpo-v1"
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    DPO_BETA: float = 0.1

    # Composite Evaluation Weights
    WEIGHT_LLM_JUDGE: float = 0.60
    WEIGHT_CONCEPT_COVERAGE: float = 0.25
    WEIGHT_ANSWER_RELEVANCE: float = 0.15

    # Overall Composite Score Rating Matrix (0 - 100) - Floor-based format
    COMPREHENSIVE_RATING: list[tuple[float, str]] = [
        (90.0, "Xuất sắc"),
        (75.0, "Tốt / Khá"),
        (60.0, "Đạt / Tạm ổn"),
        (45.0, "Cần cải thiện"),
        (0.0,  "Không đạt / Lạc đề")
    ]

    # Grading Scales - Scenario A (F1-Score) - Floor-based format
    SCENARIO_A_RATING: list[tuple[float, str]] = [
        (0.90, "Xuất sắc"),
        (0.80, "Tốt"),
        (0.65, "Tạm ổn"),
        (0.50, "Yếu/Kém"),
        (0.00, "Rất kém/Lạc đề")
    ]

    # Grading Scales - Scenario B (Answer Relevance) - Floor-based format
    SCENARIO_B_RATING: list[tuple[float, str]] = [
        (0.85, "Xuất sắc/Trúng đích"),
        (0.70, "Tốt/Khá"),
        (0.50, "Tạm ổn"),
        (0.30, "Lệch đề nghiêm trọng"),
        (0.00, "Ảo tưởng/Viết bậy")
    ]

    # Hallucination Thresholds (NLI Risk) - Floor-based format
    HALLUCINATION_LEVEL: list[tuple[float, str]] = [
        (0.60, "Bị ảo tưởng nặng"),
        (0.10, "Cần lưu ý"),
        (0.00, "Rất đáng tin cậy")
    ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
Config = settings # Backward compatibility alias
