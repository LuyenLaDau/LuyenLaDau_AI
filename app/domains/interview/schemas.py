from pydantic import BaseModel, Field, StringConstraints
from typing import Optional, List, Union, Annotated, Dict, Any
from enum import Enum

ContextText = Annotated[str, StringConstraints(max_length=10000)]

class PersonaEnum(str, Enum):
    STRICT_TECH_LEAD = "strict_tech_lead"
    FRIENDLY_HR = "friendly_hr"
    BEHAVIORAL_HR = "behavioral_hr"          # canonical; FRIENDLY_HR is an alias
    SENIOR_ENGINEER = "senior_engineer"
    SYSTEM_DESIGN_ENGINEER = "system_design_engineer"  # alias maps to SENIOR_ENGINEER prompt
    PRODUCT_MANAGER = "product_manager"

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            val_lower = value.lower()
            if val_lower in ["behavioral_hr", "friendly_hr", "hr", "behavioral"]:
                return cls.BEHAVIORAL_HR
            if val_lower in ["system_design_engineer", "senior_engineer", "senior"]:
                return cls.SYSTEM_DESIGN_ENGINEER
            if val_lower in ["tech_lead", "technical"]:
                return cls.STRICT_TECH_LEAD
            for member in cls:
                if member.value == val_lower or member.name == value.upper():
                    return member
        return None


class SeniorityLevelEnum(str, Enum):
    FRESHER = "fresher"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            val_lower = value.lower()
            if val_lower in ["intern", "fresher"]:
                return cls.FRESHER
            if val_lower in ["mid", "middle", "mid-level", "mid_level"]:
                return cls.MID
            if val_lower in ["tech_lead", "tech lead", "lead", "architect"]:
                return cls.LEAD
            for member in cls:
                if member.value == val_lower or member.name == value.upper():
                    return member
        return None


# --- Single-turn Message ---
class TurnMessage(BaseModel):
    sender: str = Field(..., max_length=32, description="Người gửi: 'user' hoặc 'persona'")
    content: str = Field(..., max_length=6000, description="Nội dung lời thoại/câu hỏi/câu trả lời")


# --- Mock Interview Session Flow ---
class InterviewStartRequest(BaseModel):
    previous_questions: List[str] = Field(default_factory=list, max_length=8)
    language: str = Field(default="vi", pattern="^(vi|en)$")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", max_length=200, description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    job_description: Optional[str] = Field(default=None, max_length=12000, description="Mô tả công việc (JD) + Ghi chú bổ sung")
    cv_summary: Optional[str] = Field(default=None, max_length=40000, description="Nội dung CV ứng viên (Markdown format)")

class InterviewStartResponse(BaseModel):
    status: str = Field(default="success")
    persona_used: str
    target_role: str
    seniority_level: str
    greeting: str = Field(..., description="Lời chào mừng mở đầu buổi phỏng vấn")
    first_question: str = Field(..., description="Câu hỏi mở đầu phỏng vấn")


class InterviewTurnRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128, pattern=r".*\S.*")
    rolling_summary: Optional[str] = Field(default=None, max_length=40000)
    language: str = Field(default="vi", pattern="^(vi|en)$")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    history: List[TurnMessage] = Field(default_factory=list, max_length=100, description="Lịch sử các lượt trao đổi trước đó")
    candidate_answer: str = Field(..., max_length=6000, description="Câu trả lời mới nhất của ứng viên")
    job_description: Optional[str] = Field(default=None, max_length=12000, description="Mô tả công việc (JD) hoặc ngữ cảnh")
    context_documents: Optional[List[ContextText]] = Field(default=None, max_length=8, description="Tài liệu tham khảo bổ sung (RAG)")
    phase: Optional[str] = Field(default="normal", description="Giai đoạn phỏng vấn: 'normal', 'last_question', 'wrap_up', 'timeout'")
    remaining_seconds: Optional[int] = Field(default=None, ge=0, le=7200, description="Số giây còn lại của buổi phỏng vấn")

class InterviewTurnResponse(BaseModel):
    status: str = Field(default="success")
    persona_used: str
    interviewer_reply: str = Field(..., description="Lời đáp/câu hỏi xoáy tiếp theo từ người phỏng vấn AI")
    is_followup: bool = Field(default=True, description="True nếu AI đặt câu hỏi đào sâu, False nếu chuyển chủ đề")
    rolling_summary: Optional[str] = Field(default=None, description="Bản ghi nhớ tích lũy của phiên phỏng vấn")
    hybrid_memory_status: Optional[dict] = Field(default=None, description="Thông số giám sát và trạng thái của Hybrid Edge-Cloud Memory")


class InterviewFinalizeRequest(BaseModel):
    language: str = Field(default="vi", pattern="^(vi|en)$")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    history: List[TurnMessage] = Field(..., max_length=100, description="Toàn bộ nhật ký cuộc phỏng vấn")


class RubricItemSchema(BaseModel):
    name: str
    score: float
    max_score: float = 20.0
    status: Optional[str] = "good"
    feedback: str


class InterviewFinalizeData(BaseModel):
    overall_score: float = Field(..., description="Điểm đánh giá tổng kết buổi phỏng vấn (0-100)")
    overall_rating: str = Field(..., description="Xếp loại ứng viên")
    technical_score: Optional[float] = Field(default=None, description="Điểm kỹ thuật chuyên sâu (0-100)")
    communication_score: Optional[float] = Field(default=None, description="Điểm khả năng giao tiếp (0-100)")
    problem_solving_score: Optional[float] = Field(default=None, description="Điểm tư duy giải quyết vấn đề (0-100)")
    system_design_score: Optional[float] = Field(default=None, description="Điểm tư duy thiết kế hệ thống (0-100)")
    confidence_score: Optional[float] = Field(default=None, description="Điểm mức độ tự tin (0-100)")
    culture_fit_score: Optional[float] = Field(default=None, description="Điểm độ phù hợp văn hóa (0-100)")
    rubrics: Optional[List[RubricItemSchema]] = Field(default_factory=list, description="Chi tiết các tiêu chí rubric")
    strengths: List[str] = Field(default_factory=list, description="Các điểm mạnh nổi bật của ứng viên")
    weaknesses: List[str] = Field(default_factory=list, description="Các điểm yếu / lỗ hổng kiến thức")
    recommendations: List[str] = Field(default_factory=list, description="Lời khuyên và hướng cải thiện")
    summary_comment: str = Field(..., description="Nhận xét tổng kết toàn buổi phỏng vấn")

class InterviewFinalizeResponse(BaseModel):
    status: str = Field(default="success")
    data: InterviewFinalizeData


# --- Answer Evaluation Schemas ---
class ScenarioARequest(BaseModel):
    candidate_answer: str = Field(..., max_length=6000, description="Câu trả lời của ứng viên")
    reference_answer: str = Field(..., max_length=6000, description="Đáp án chuẩn của chuyên gia")

class ScenarioAResponse(BaseModel):
    recall_coverage: float
    precision_focus: float
    f1_score: float
    rating: str


class ScenarioBRequest(BaseModel):
    original_question: str = Field(..., max_length=4000, description="Câu hỏi gốc ban đầu")
    candidate_answer: str = Field(..., max_length=6000, description="Câu trả lời của ứng viên")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona đánh giá")

class ScenarioBResponse(BaseModel):
    answer_relevance_score: float
    generated_questions: List[str]
    similarities: List[float]
    rating: str


class ComprehensiveEvalRequest(BaseModel):
    original_question: str = Field(..., max_length=4000, description="Câu hỏi phỏng vấn gốc")
    candidate_answer: str = Field(..., max_length=6000, description="Câu trả lời của ứng viên")
    reference_answer: Optional[str] = Field(default=None, max_length=6000, description="Đáp án chuẩn của chuyên gia (tùy chọn)")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona đóng vai phỏng vấn")

class SubScores(BaseModel):
    llm_reasoning_score: float = Field(..., description="Điểm đánh giá định tính của LLM (0-100)")
    concept_coverage_f1: float = Field(..., description="Điểm bao phủ ý chính / F1-score (0-100)")
    answer_relevance_score: float = Field(..., description="Điểm bám sát câu hỏi gốc (0-100)")
    nli_trustability_score: float = Field(..., description="Điểm độ tin cậy thực tế (1 - Contradiction %)")

class GatingFactors(BaseModel):
    nli_contradiction_probability: float = Field(..., description="Xác suất mâu thuẫn/ảo tưởng từ DeBERTa NLI")
    nli_multiplier_applied: float = Field(..., description="Hệ số nhân an toàn được áp dụng (1.0, 0.85, hoặc 0.50)")
    rule_penalties_deducted: float = Field(..., description="Tổng số điểm phạt luật trừ trực tiếp")
    penalty_reasons: List[str] = Field(default_factory=list, description="Lý do phạt luật nếu có")

class QualitativeFeedback(BaseModel):
    persona_used: str
    strengths: List[str] = Field(default_factory=list, description="Danh sách điểm mạnh của ứng viên")
    improvements: List[str] = Field(default_factory=list, description="Danh sách điểm cần cải thiện")
    persona_comment: str = Field(..., description="Nhận xét tổng quan theo đúng phong thái Persona")

class ComprehensiveEvalData(BaseModel):
    overall_score: float = Field(..., description="Điểm tổng kết cuối cùng (0-100)")
    overall_rating: str = Field(..., description="Xếp loại ứng viên")
    model_version: str = Field(..., description="Phiên bản mô hình/adapter sử dụng để đánh giá")
    sub_scores: SubScores
    gating_factors: GatingFactors
    qualitative_feedback: QualitativeFeedback

class ComprehensiveEvalResponse(BaseModel):
    status: str = Field(default="success")
    data: ComprehensiveEvalData


# --- RAG & Hallucination Schemas ---
class RAGQueryRequest(BaseModel):
    question: str = Field(..., max_length=4000, description="Câu hỏi của người dùng hoặc ứng viên")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI đóng vai")
    context_documents: Optional[List[ContextText]] = Field(default=None, max_length=8, description="Danh sách văn bản/tài liệu truyền vào (tùy chọn)")
    top_k: int = Field(default=3, ge=1, le=10, description="Số lượng tài liệu truy vấn pgvector tối đa")

class CitationItem(BaseModel):
    citation: str = Field(..., description="Chuỗi trích dẫn định dạng sẵn")
    source_file: Optional[str] = Field(default="", description="Tên tệp nguồn")
    doc_type: Optional[str] = Field(default="", description="Loại tài liệu")
    similarity: Optional[float] = Field(default=0.0, description="Độ tương đồng cosine")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Metadata chi tiết")

class RAGQueryResponse(BaseModel):
    retrieved_contexts: List[str]
    citations: List[CitationItem] = Field(default_factory=list, description="Danh sách các trích dẫn nguồn chuẩn hóa")
    generated_answer: str
    persona_used: str


class HallucinationRequest(BaseModel):
    premise_context: str = Field(..., max_length=10000, description="Tài liệu tham khảo/tiền đề (Premise)")
    ai_hypothesis: str = Field(..., max_length=6000, description="Câu trả lời của AI/ứng viên (Hypothesis)")

class HallucinationResponse(BaseModel):
    entailment: float
    neutral: float
    contradiction: float
    hallucination_score: float
    risk_level: str


class TTSStreamRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=6000, description="Nội dung văn bản cần phát giọng đọc")
    persona: str = Field(default="strict_tech_lead", description="Mã Persona để chọn giọng đọc")
