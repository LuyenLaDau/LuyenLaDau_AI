from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum

class PersonaEnum(str, Enum):
    STRICT_TECH_LEAD = "strict_tech_lead"
    FRIENDLY_HR = "friendly_hr"
    SENIOR_ENGINEER = "senior_engineer"
    PRODUCT_MANAGER = "product_manager"

# --- Evaluate Schemas ---
class ScenarioARequest(BaseModel):
    candidate_answer: str = Field(..., description="Câu trả lời của ứng viên")
    reference_answer: str = Field(..., description="Đáp án chuẩn của chuyên gia")

class ScenarioAResponse(BaseModel):
    recall_coverage: float
    precision_focus: float
    f1_score: float
    rating: str

class ScenarioBRequest(BaseModel):
    original_question: str = Field(..., description="Câu hỏi gốc ban đầu")
    candidate_answer: str = Field(..., description="Câu trả lời của ứng viên")
    persona: Optional[PersonaEnum] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona đánh giá")

class ScenarioBResponse(BaseModel):
    answer_relevance_score: float
    generated_questions: List[str]
    similarities: List[float]
    rating: str

# --- RAG Schemas ---
class RAGQueryRequest(BaseModel):
    question: str = Field(..., description="Câu hỏi của người dùng hoặc ứng viên")
    persona: Optional[PersonaEnum] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI đóng vai")
    context_documents: Optional[List[str]] = Field(default=None, description="Danh sách văn bản/tài liệu truyền vào (tùy chọn)")
    top_k: int = Field(default=3, description="Số lượng tài liệu truy vấn pgvector tối đa")

class RAGQueryResponse(BaseModel):
    retrieved_contexts: List[str]
    generated_answer: str
    persona_used: str

# --- Hallucination / NLI Schemas ---
class HallucinationRequest(BaseModel):
    premise_context: str = Field(..., description="Tài liệu tham khảo/tiền đề (Premise)")
    ai_hypothesis: str = Field(..., description="Câu trả lời của AI/ứng viên (Hypothesis)")

class HallucinationResponse(BaseModel):
    entailment: float
    neutral: float
    contradiction: float
    hallucination_score: float
    risk_level: str
