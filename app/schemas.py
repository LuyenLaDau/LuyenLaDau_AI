from pydantic import BaseModel, Field
from typing import Optional, List, Union, Dict
from enum import Enum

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
            # Normalize aliases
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
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona đánh giá")

class ScenarioBResponse(BaseModel):
    answer_relevance_score: float
    generated_questions: List[str]
    similarities: List[float]
    rating: str

# --- RAG Schemas ---
class RAGQueryRequest(BaseModel):
    question: str = Field(..., description="Câu hỏi của người dùng hoặc ứng viên")
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI đóng vai")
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

# --- Comprehensive Composite Evaluation Schemas ---
class ComprehensiveEvalRequest(BaseModel):
    original_question: str = Field(..., description="Câu hỏi phỏng vấn gốc")
    candidate_answer: str = Field(..., description="Câu trả lời của ứng viên")
    reference_answer: Optional[str] = Field(default=None, description="Đáp án chuẩn của chuyên gia (tùy chọn)")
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
    overall_rating: str = Field(..., description="Xếp loại ứng viên (Xuất sắc, Khá/Tốt, Đạt, Cần cải thiện, Không đạt)")
    model_version: str = Field(..., description="Phiên bản mô hình/adapter sử dụng để đánh giá")
    sub_scores: SubScores
    gating_factors: GatingFactors
    qualitative_feedback: QualitativeFeedback

class ComprehensiveEvalResponse(BaseModel):
    status: str = Field(default="success")
    data: ComprehensiveEvalData

class SeniorityLevelEnum(str, Enum):
    FRESHER = "fresher"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"

    @classmethod
    def _missing_(cls, value: object):
        """Java BE sends lowercase (e.g. 'fresher') via AiContractMapper. This handles
        any legacy or direct uppercase input (e.g. 'FRESHER') gracefully."""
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

# --- Mock Interview Schemas ---
class TurnMessage(BaseModel):
    sender: str = Field(..., description="Người gửi: 'user' hoặc 'persona'")
    content: str = Field(..., description="Nội dung lời thoại/câu hỏi/câu trả lời")

# --- CV Parsing Schemas ---
class CvParseResponse(BaseModel):
    status: str = Field(default="success", description="'success' hoặc 'error'")
    markdown_text: Optional[str] = Field(default=None, description="Nội dung CV đã chuyển sang Markdown")
    message: Optional[str] = Field(default=None, description="Thông báo lỗi (nếu có)")

class InterviewStartRequest(BaseModel):
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    job_description: Optional[str] = Field(default=None, description="Mô tả công việc (JD) + Ghi chú bổ sung")
    cv_summary: Optional[str] = Field(default=None, description="Nội dung CV ứng viên (Markdown format)")

class InterviewStartResponse(BaseModel):
    status: str = Field(default="success")
    persona_used: str
    target_role: str
    seniority_level: str
    greeting: str = Field(..., description="Lời chào mừng mở đầu buổi phỏng vấn theo đúng phong thái Persona")
    first_question: str = Field(..., description="Câu hỏi mở đầu phỏng vấn")

class InterviewTurnRequest(BaseModel):
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    history: List[TurnMessage] = Field(default_factory=list, description="Lịch sử các lượt trao đổi trước đó")
    candidate_answer: str = Field(..., description="Câu trả lời mới nhất của ứng viên")
    job_description: Optional[str] = Field(default=None, description="Mô tả công việc (JD) hoặc ngữ cảnh")
    context_documents: Optional[List[str]] = Field(default=None, description="Tài liệu tham khảo bổ sung (RAG)")

class InterviewTurnResponse(BaseModel):
    status: str = Field(default="success")
    persona_used: str
    interviewer_reply: str = Field(..., description="Lời đáp/câu hỏi xoáy tiếp theo từ người phỏng vấn AI")
    is_followup: bool = Field(default=True, description="True nếu AI đặt câu hỏi đào sâu, False nếu chuyển chủ đề")

class InterviewFinalizeRequest(BaseModel):
    persona: Optional[Union[PersonaEnum, str]] = Field(default=PersonaEnum.STRICT_TECH_LEAD, description="Persona AI phỏng vấn")
    target_role: Optional[str] = Field(default="Backend Software Engineer", description="Vị trí ứng tuyển")
    seniority_level: Optional[SeniorityLevelEnum] = Field(default=SeniorityLevelEnum.FRESHER, description="Trình độ/Cấp độ kinh nghiệm")
    history: List[TurnMessage] = Field(..., description="Toàn bộ nhật ký cuộc phỏng vấn")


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
    summary_comment: str = Field(..., description="Nhận xét tổng kết toàn buổi phỏng vấn theo đúng phong thái Persona")

class InterviewFinalizeResponse(BaseModel):
    status: str = Field(default="success")
    data: InterviewFinalizeData


# --- CV Rating & Grading Schemas (v2.0 Calibrated) ---

class CvCandidateInfo(BaseModel):
    name: str = Field(default="Ứng viên")
    email: str = Field(default="")
    phone: str = Field(default="")
    location: str = Field(default="")

class CvBulletItem(BaseModel):
    id: str = Field(..., description="Unique deterministic bullet ID, e.g. 'exp-0-b-0'")
    text: str = Field(..., description="Bullet text content")

class CvExperienceItem(BaseModel):
    title: str = Field(default="")
    company: str = Field(default="")
    period: str = Field(default="")
    bullets: List[CvBulletItem] = Field(default_factory=list)

class CvProjectItem(BaseModel):
    title: str = Field(default="")
    description: str = Field(default="")
    stack: str = Field(default="")
    bullets: List[CvBulletItem] = Field(default_factory=list)

class CvEducationItem(BaseModel):
    degree: str = Field(default="")
    school: str = Field(default="")
    period: str = Field(default="")
    details: Optional[str] = Field(default="")

class CvCertificationItem(BaseModel):
    name: str = Field(default="")
    issuer: Optional[str] = Field(default="")
    period: Optional[str] = Field(default="")

class CvStructuredData(BaseModel):
    candidate: CvCandidateInfo = Field(default_factory=CvCandidateInfo)
    summary_text: str = Field(default="")
    skills: List[str] = Field(default_factory=list)
    skills_categories: Optional[Dict[str, List[str]]] = None
    experience: List[CvExperienceItem] = Field(default_factory=list)
    projects: List[CvProjectItem] = Field(default_factory=list)
    education: CvEducationItem = Field(default_factory=CvEducationItem)
    education_list: List[CvEducationItem] = Field(default_factory=list)
    certifications: List[CvCertificationItem] = Field(default_factory=list)
    extracted_skills: List[str] = Field(default_factory=list)

class CvAnnotationItem(BaseModel):
    target_bullet_id: str = Field(..., description="Deterministic bullet ID being annotated")
    target_phrase: str = Field(..., description="Phrase in the bullet to highlight/modify")
    annotation_type: str = Field(..., description="'strikethrough' | 'circle' | 'wavy_underline' | 'checkmark'")
    sentiment: Optional[str] = Field(default="bad", description="'good' (green) | 'bad' (red)")
    replacement_text: Optional[str] = Field(default=None, description="Suggested replacement wording if strikethrough")
    comment: Optional[str] = Field(default=None, description="Handwritten margin note / clarifying question")

class CvRubricScoreItem(BaseModel):
    name: str
    score: float = Field(..., description="Score out of max_score")
    max_score: float = Field(default=20.0)
    status: Optional[str] = "good"
    feedback: str

class CvRateResponseData(BaseModel):
    id: str
    file_name: str
    target_role: str
    total_score: float = Field(..., description="0-100 calibrated score")
    hard_skill_score: float = Field(..., description="0-100 BERT embedding match")
    experience_score: float = Field(..., description="0-100 normalized LLM experience score")
    ats_score: float = Field(..., description="Estimated ATS compatibility score 0-100")
    verdict: str = Field(..., description="'Xuất sắc' | 'Khá tốt' | 'Cần cải thiện' | 'Không đạt'")
    verdict_note: str = Field(..., description="Short summary verdict advice")
    rubrics: List[CvRubricScoreItem] = Field(default_factory=list)
    annotations: List[CvAnnotationItem] = Field(default_factory=list)
    cv_structured: CvStructuredData
    created_at: str

class CvRateResponse(BaseModel):
    status: str = Field(default="success")
    data: Optional[CvRateResponseData] = None
    message: Optional[str] = None



