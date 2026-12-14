from pydantic import BaseModel, Field
from typing import Optional, List, Dict

# --- CV Parsing Schemas ---
class CvParseResponse(BaseModel):
    status: str = Field(default="success", description="'success' hoặc 'error'")
    markdown_text: Optional[str] = Field(default=None, description="Nội dung CV đã chuyển sang Markdown")
    message: Optional[str] = Field(default=None, description="Thông báo lỗi (nếu có)")


# --- CV Rating & Grading Schemas ---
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
    error_code: Optional[str] = None
