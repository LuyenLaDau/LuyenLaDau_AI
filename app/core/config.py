import os
from pydantic_settings import BaseSettings
from typing import Dict, Tuple

class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # Ollama & LLM
    OLLAMA_HOST: str = "http://localhost:11434"
    OLLAMA_MODEL_NAME: str = "llama3.2:3b"
    BASE_MODEL_NAME: str = "meta-llama/Llama-3.2-3B-Instruct"

    # Vector DB / pgvector
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/kltn_vector_db"

    # Evaluation Model References
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    NLI_MODEL_NAME_EN: str = "cross-encoder/nli-deberta-v3-base"
    NLI_MODEL_NAME_VI: str = "itables/vi-mdeberta-v3-base-xnli"

    # Fine-Tuning LoRA Hyperparameters
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    DPO_BETA: float = 0.1

    # Grading Scales - Scenario A (F1-Score)
    SCENARIO_A_RATING: Dict[Tuple[float, float], str] = {
        (0.90, 1.00): "Xuất sắc",
        (0.80, 0.8999): "Tốt",
        (0.65, 0.7999): "Tạm ổn",
        (0.50, 0.6499): "Yếu/Kém",
        (0.00, 0.4999): "Rất kém/Lạc đề"
    }

    # Grading Scales - Scenario B (Answer Relevance)
    SCENARIO_B_RATING: Dict[Tuple[float, float], str] = {
        (0.85, 1.00): "Xuất sắc/Trúng đích",
        (0.70, 0.8499): "Tốt/Khá",
        (0.50, 0.6999): "Tạm ổn",
        (0.30, 0.4999): "Lệch đề nghiêm trọng",
        (0.00, 0.2999): "Ảo tưởng/Viết bậy"
    }

    # Hallucination Thresholds (NLI Risk)
    HALLUCINATION_LEVEL: Dict[Tuple[float, float], str] = {
        (0.00, 0.10): "Rất đáng tin cậy",
        (0.10, 0.60): "Cần lưu ý",
        (0.60, 1.00): "Bị ảo tưởng nặng"
    }

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()
Config = settings # Backward compatibility alias
