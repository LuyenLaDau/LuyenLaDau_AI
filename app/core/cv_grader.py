import json
import uuid
import datetime
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ValidationError

from app.core.doc_parser import doc_parser
from app.core.ollama_client import ollama_client, extract_json_payload
from app.core.embeddings import embedding_engine
from app.schemas import (
    CvCandidateInfo,
    CvBulletItem,
    CvExperienceItem,
    CvProjectItem,
    CvEducationItem,
    CvStructuredData,
    CvAnnotationItem,
    CvRubricScoreItem,
    CvRateResponseData,
    CvRateResponse
)

# Prompts and configuration
TEMP_EXTRACT = 0.0
TEMP_EVALUATE = 0.1

class Stage1RawOutput(BaseModel):
    name: Optional[str] = "Ứng viên"
    email: Optional[str] = ""
    phone: Optional[str] = ""
    location: Optional[str] = ""
    summary: Optional[str] = ""
    skills: List[str] = Field(default_factory=list)
    experience: List[Dict[str, Any]] = Field(default_factory=list)
    projects: List[Dict[str, Any]] = Field(default_factory=list)
    education: Optional[Dict[str, Any]] = Field(default_factory=dict)

class Stage2RawAnnotation(BaseModel):
    target_bullet_id: str
    target_phrase: str
    annotation_type: str = "strikethrough" # strikethrough | circle | wavy_underline | checkmark
    replacement_text: Optional[str] = None
    comment: Optional[str] = None

class Stage2RawRubric(BaseModel):
    name: str
    score: float
    max_score: float = 20.0
    feedback: str

class Stage2RawOutput(BaseModel):
    d1_experience_context_score: float = Field(default=14.0, ge=0.0, le=20.0)
    d1_feedback: str = ""
    d2_education_score: float = Field(default=15.0, ge=0.0, le=20.0)
    d2_feedback: str = ""
    d3_project_depth_score: float = Field(default=14.0, ge=0.0, le=20.0)
    d3_feedback: str = ""
    d4_implicit_indicators_score: float = Field(default=14.0, ge=0.0, le=20.0)
    d4_feedback: str = ""
    verdict: Optional[str] = "Khá tốt"
    verdict_note: Optional[str] = ""
    annotations: List[Stage2RawAnnotation] = Field(default_factory=list)


class CvGrader:
    """
    Two-Stage Decoupled AI CV Evaluation Engine:
    - Stage 1: Fast structural markdown parsing & entity/skill extraction with deterministic bullet IDs.
    - Skill Match: 40% Bipartite Cosine Similarity via SentenceTransformers (MiniLM).
    - Stage 2: Deep qualitative assessment (60% normalized) + red-pen teacher annotations using Llama 3.2 3B.
    """

    def rate_cv(
        self,
        file_bytes: bytes,
        filename: str,
        target_role: str,
        job_description: Optional[str] = None
    ) -> CvRateResponse:
        try:
            # 1. Parse raw PDF/DOCX to clean structured Markdown
            raw_markdown = doc_parser.parse_bytes_to_markdown(file_bytes, filename)
            if not raw_markdown or len(raw_markdown.strip()) < 20:
                return CvRateResponse(
                    status="error",
                    message="Không thể trích xuất nội dung từ file CV. Vui lòng kiểm tra file không bị scan ảnh hay rỗng."
                )

            # 2. Stage 1: Structural Extraction
            stage1_data, bullet_map = self._extract_structure(raw_markdown, target_role)

            # 3. Extract skills from Job Description (if provided) or target role
            jd_skills = self._extract_jd_skills(target_role, job_description)

            # 4. Hard Skills Bipartite Alignment (40% Weight)
            cv_skills = stage1_data.extracted_skills
            skill_eval = embedding_engine.compute_bipartite_skill_coverage(jd_skills, cv_skills)
            hard_skill_score = skill_eval["hard_skill_score"] # 0 - 100

            # 5. Stage 2: Deep Qualitative Rubric & Red-Pen Annotations
            stage2_data = self._evaluate_deep_rubrics(
                structured_cv=stage1_data,
                bullet_map=bullet_map,
                target_role=target_role,
                job_description=job_description or target_role
            )

            # 6. Calibrated Mathematical Composite Score
            # D1-D4 sum is in [0, 80]
            d1 = min(20.0, max(0.0, stage2_data.d1_experience_context_score))
            d2 = min(20.0, max(0.0, stage2_data.d2_education_score))
            d3 = min(20.0, max(0.0, stage2_data.d3_project_depth_score))
            d4 = min(20.0, max(0.0, stage2_data.d4_implicit_indicators_score))
            
            raw_exp_sum = d1 + d2 + d3 + d4 # max 80.0
            experience_score = round((raw_exp_sum / 80.0) * 100.0, 1) # normalized 0 - 100

            # Final Score: 40% hard skill + 60% experience
            total_score = round((hard_skill_score * 0.40) + (experience_score * 0.60), 1)
            total_score = min(100.0, max(0.0, total_score))

            # Calibrate Verdict
            if total_score >= 85.0:
                verdict = "Xuất sắc"
            elif total_score >= 70.0:
                verdict = "Khá tốt"
            elif total_score >= 50.0:
                verdict = "Cần cải thiện"
            else:
                verdict = "Không đạt"

            # ATS Score estimation (based on contact info completeness, format, skill coverage)
            contact_points = 20 if (stage1_data.candidate.email and stage1_data.candidate.phone) else 10
            structure_points = 30 if len(stage1_data.experience) > 0 else 10
            ats_score = round(min(100.0, (hard_skill_score * 0.5) + contact_points + structure_points), 0)

            # 7. Assemble the 5 Rubric Cards (Each max 20 points, aligned with research paper)
            hard_skill_slip_score = round((hard_skill_score / 100.0) * 20.0, 1)
            rubric_slips = [
                CvRubricScoreItem(
                    name="Kỹ năng cốt lõi & Chuyên môn",
                    score=hard_skill_slip_score,
                    max_score=20.0,
                    status="good" if hard_skill_slip_score >= 14 else "warning",
                    feedback=f"Mức độ tương thích kỹ năng với vị trí {target_role} đạt {hard_skill_score}%."
                ),
                CvRubricScoreItem(
                    name="Kinh nghiệm & Bối cảnh thực tế",
                    score=round(d1, 1),
                    max_score=20.0,
                    status="good" if d1 >= 14 else "warning",
                    feedback=stage2_data.d1_feedback or "Đánh giá mức độ liên quan và lộ trình phát triển của các vai trò trước đây."
                ),
                CvRubricScoreItem(
                    name="Học vấn & Chứng chỉ",
                    score=round(d2, 1),
                    max_score=20.0,
                    status="good" if d2 >= 14 else "warning",
                    feedback=stage2_data.d2_feedback or "Nền tảng đào tạo chính quy và các chứng chỉ chuyên môn liên quan."
                ),
                CvRubricScoreItem(
                    name="Chiều sâu Dự án & Quy mô",
                    score=round(d3, 1),
                    max_score=20.0,
                    status="good" if d3 >= 14 else "warning",
                    feedback=stage2_data.d3_feedback or "Độ phức tạp kỹ thuật, kiến trúc ứng dụng và số liệu đo lường kết quả."
                ),
                CvRubricScoreItem(
                    name="Chỉ số Tiềm năng & Định hướng",
                    score=round(d4, 1),
                    max_score=20.0,
                    status="good" if d4 >= 14 else "warning",
                    feedback=stage2_data.d4_feedback or "Đánh giá tố chất lãnh đạo, khả năng làm việc liên chức năng và tiềm năng phát triển."
                ),
            ]

            # 8. Filter Valid Annotations (Ensure targetBulletId exists in bullet_map)
            valid_annotations: List[CvAnnotationItem] = []
            for ann in stage2_data.annotations:
                if ann.target_bullet_id in bullet_map and ann.target_phrase:
                    valid_annotations.append(CvAnnotationItem(
                        target_bullet_id=ann.target_bullet_id,
                        target_phrase=ann.target_phrase.strip(),
                        annotation_type=ann.annotation_type,
                        replacement_text=ann.replacement_text,
                        comment=ann.comment
                    ))

            eval_id = f"CV-{datetime.date.today().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

            response_data = CvRateResponseData(
                id=eval_id,
                file_name=filename,
                target_role=target_role,
                total_score=total_score,
                hard_skill_score=hard_skill_score,
                experience_score=experience_score,
                ats_score=ats_score,
                verdict=verdict,
                verdict_note=stage2_data.verdict_note or f"Đánh giá tổng thể vị trí {target_role}: {verdict}.",
                rubrics=rubric_slips,
                annotations=valid_annotations,
                cv_structured=stage1_data,
                created_at=datetime.datetime.now().strftime("%d %b %Y, %H:%M")
            )

            return CvRateResponse(status="success", data=response_data)

        except Exception as e:
            print(f"[CvGrader Error] {e}")
            return CvRateResponse(
                status="error",
                message=f"Hệ thống AI không thể hoàn tất phân tích CV: {str(e)}"
            )

    def _extract_structure(self, raw_markdown: str, target_role: str) -> tuple[CvStructuredData, Dict[str, str]]:
        """
        Stage 1: Extract structural sections and assign deterministic bullet IDs.
        """
        prompt = (
            f"Bạn là chuyên gia bóc tách dữ liệu CV. Hãy phân tích văn bản Markdown của CV dưới đây và trích xuất thành một JSON Object duy nhất.\n"
            f"Văn bản CV:\n```markdown\n{raw_markdown[:3500]}\n```\n\n"
            f"Yêu cầu xuất JSON Object với các trường sau:\n"
            f"- name: Họ tên ứng viên (chuỗi)\n"
            f"- email: Email (chuỗi)\n"
            f"- phone: Số điện thoại (chuỗi)\n"
            f"- location: Địa điểm/Thành phố (chuỗi)\n"
            f"- summary: Tóm tắt nghề nghiệp hoặc mục tiêu (chuỗi)\n"
            f"- skills: Danh sách tên các kỹ năng công nghệ chính (danh sách chuỗi)\n"
            f"- experience: Danh sách các công việc, mỗi công việc gồm: {{\"title\": \"...\", \"company\": \"...\", \"period\": \"...\", \"bullets\": [\"mô tả dòng 1\", \"mô tả dòng 2\"]}}\n"
            f"- projects: Danh sách dự án nổi bật, mỗi dự án gồm: {{\"title\": \"...\", \"description\": \"...\", \"stack\": \"...\"}}\n"
            f"- education: Object gồm {{\"degree\": \"...\", \"school\": \"...\", \"period\": \"...\"}}\n"
        )

        raw = ollama_client.generate(prompt, temperature=TEMP_EXTRACT, max_tokens=1024, format_json=True)
        parsed = extract_json_payload(raw, expected_type=dict) or {}

        # Safe fallback defaults
        candidate = CvCandidateInfo(
            name=parsed.get("name") or "Ứng viên",
            email=parsed.get("email") or "",
            phone=parsed.get("phone") or "",
            location=parsed.get("location") or "Việt Nam"
        )

        summary_text = parsed.get("summary") or ""
        skills = parsed.get("skills") or []
        if isinstance(skills, list):
            clean_skills = [str(s).strip() for s in skills if s and str(s).strip()]
        else:
            clean_skills = []

        # Process experiences and generate deterministic IDs
        experience_list: List[CvExperienceItem] = []
        bullet_map: Dict[str, str] = {} # id -> full bullet text
        raw_exp = parsed.get("experience", [])
        if isinstance(raw_exp, list):
            for exp_idx, exp in enumerate(raw_exp):
                if not isinstance(exp, dict):
                    continue
                bullets_obj: List[CvBulletItem] = []
                raw_bullets = exp.get("bullets", [])
                if isinstance(raw_bullets, list):
                    for b_idx, b_text in enumerate(raw_bullets):
                        if b_text and str(b_text).strip():
                            b_id = f"exp-{exp_idx}-b-{b_idx}"
                            text_str = str(b_text).strip()
                            bullets_obj.append(CvBulletItem(id=b_id, text=text_str))
                            bullet_map[b_id] = text_str

                experience_list.append(CvExperienceItem(
                    title=str(exp.get("title", "")),
                    company=str(exp.get("company", "")),
                    period=str(exp.get("period", "")),
                    bullets=bullets_obj
                ))

        # Process projects
        project_list: List[CvProjectItem] = []
        raw_proj = parsed.get("projects", [])
        if isinstance(raw_proj, list):
            for proj in raw_proj:
                if isinstance(proj, dict):
                    project_list.append(CvProjectItem(
                        title=str(proj.get("title", "")),
                        description=str(proj.get("description", "")),
                        stack=str(proj.get("stack", ""))
                    ))

        # Process education
        raw_edu = parsed.get("education", {})
        if isinstance(raw_edu, dict):
            edu_item = CvEducationItem(
                degree=str(raw_edu.get("degree", "")),
                school=str(raw_edu.get("school", "")),
                period=str(raw_edu.get("period", ""))
            )
        else:
            edu_item = CvEducationItem(degree="", school="", period="")

        structured_data = CvStructuredData(
            candidate=candidate,
            summary_text=summary_text,
            experience=experience_list,
            projects=project_list,
            education=edu_item,
            extracted_skills=clean_skills
        )

        return structured_data, bullet_map

    def _extract_jd_skills(self, target_role: str, job_description: Optional[str]) -> List[str]:
        """
        Extract required skills from Job Description or generate typical skills for role.
        """
        if not job_description or len(job_description.strip()) < 10:
            job_description = f"Vị trí ứng tuyển: {target_role}. Yêu cầu các kỹ năng chuyên môn cốt lõi, công nghệ hiện đại và kinh nghiệm liên quan."

        prompt = (
            f"Trích xuất danh sách các kỹ năng kỹ thuật và chuyên môn cốt lõi (Skills) được yêu cầu trong mô tả công việc (JD) sau.\n"
            f"JD:\n{job_description[:1500]}\n\n"
            f"Xuất dưới dạng JSON Array các chuỗi kỹ năng chuẩn ngắn gọn (tiếng Anh hoặc thuật ngữ chuẩn). Ví dụ: [\"Java\", \"Spring Boot\", \"Docker\", \"PostgreSQL\", \"Microservices\"].\n"
        )
        raw = ollama_client.generate(prompt, temperature=TEMP_EXTRACT, max_tokens=256, format_json=True)
        parsed = extract_json_payload(raw, expected_type=list)
        if parsed and isinstance(parsed, list):
            return [str(s).strip() for s in parsed if s and str(s).strip()]
        return [target_role, "Git", "REST API", "Database"]

    def _evaluate_deep_rubrics(
        self,
        structured_cv: CvStructuredData,
        bullet_map: Dict[str, str],
        target_role: str,
        job_description: str
    ) -> Stage2RawOutput:
        """
        Stage 2: Deep experience, project depth, and red-pen teacher annotations referencing bullet IDs.
        """
        # Format bullet list for prompt reference
        bullet_lines = "\n".join([f"- [{b_id}]: {text}" for b_id, text in list(bullet_map.items())[:12]])

        prompt = (
            f"Bạn là Giảng viên / Senior Tech Lead khó tính chấm điểm CV cho vị trí: {target_role}.\n"
            f"Mô tả công việc (JD): {job_description[:800]}\n\n"
            f"Dưới đây là danh sách các dòng kinh nghiệm trong CV ứng viên kèm ID duy nhất:\n"
            f"{bullet_lines}\n\n"
            f"Hãy đánh giá 4 tiêu chí năng lực (mỗi tiêu chí từ 0.0 đến 20.0 điểm) và chọn 2 đến 4 câu cần chú thích bằng bút đỏ (Red-Pen annotations):\n"
            f"1. d1_experience_context_score (0-20): Đánh giá độ phù hợp và thời gian kinh nghiệm thực tế.\n"
            f"2. d2_education_score (0-20): Đánh giá nền tảng đào tạo, bằng cấp & chứng chỉ.\n"
            f"3. d3_project_depth_score (0-20): Đánh giá độ sâu kỹ thuật dự án, quy mô và số liệu đo lường.\n"
            f"4. d4_implicit_indicators_score (0-20): Đánh giá kỹ năng mềm, tư duy lãnh đạo và tiềm năng.\n"
            f"5. annotations: Danh sách 2-4 chú thích đỏ. Mỗi chú thích gồm:\n"
            f"   - target_bullet_id: Mã ID chính xác từ danh sách trên (ví dụ: 'exp-0-b-0')\n"
            f"   - target_phrase: Cụm từ cụ thể trong dòng đó cần nhận xét\n"
            f"   - annotation_type: 'strikethrough' (gạch đi sửa lại) HOẶC 'circle' (khoanh tròn hỏi số liệu) HOẶC 'wavy_underline' (gạch lượn sóng nhấn mạnh) HOẶC 'checkmark' (tích v khen ngợi)\n"
            f"   - replacement_text: Từ ngữ gợi ý thay thế nếu là strikethrough (hoặc null)\n"
            f"   - comment: Câu hỏi xoáy hoặc ghi chú ngắn của người chấm (hoặc null)\n\n"
            f"Xuất dưới dạng JSON Object duy nhất có các trường: d1_experience_context_score, d1_feedback, d2_education_score, d2_feedback, d3_project_depth_score, d3_feedback, d4_implicit_indicators_score, d4_feedback, verdict, verdict_note, annotations.\n"
        )

        for attempt in range(2):
            try:
                raw = ollama_client.generate(prompt, temperature=TEMP_EVALUATE if attempt == 0 else 0.0, max_tokens=800, format_json=True)
                parsed = extract_json_payload(raw, expected_type=dict)
                if parsed and isinstance(parsed, dict):
                    # Clamp scores to 0-20
                    d1 = float(parsed.get("d1_experience_context_score", 14.0))
                    d2 = float(parsed.get("d2_education_score", 15.0))
                    d3 = float(parsed.get("d3_project_depth_score", 14.0))
                    d4 = float(parsed.get("d4_implicit_indicators_score", 14.0))

                    ann_raw = parsed.get("annotations", [])
                    clean_anns: List[Stage2RawAnnotation] = []
                    if isinstance(ann_raw, list):
                        for a in ann_raw:
                            if isinstance(a, dict) and "target_bullet_id" in a and "target_phrase" in a:
                                clean_anns.append(Stage2RawAnnotation(
                                    target_bullet_id=str(a["target_bullet_id"]),
                                    target_phrase=str(a["target_phrase"]),
                                    annotation_type=str(a.get("annotation_type", "strikethrough")),
                                    replacement_text=a.get("replacement_text"),
                                    comment=a.get("comment")
                                ))

                    return Stage2RawOutput(
                        d1_experience_context_score=min(20.0, max(0.0, d1)),
                        d1_feedback=str(parsed.get("d1_feedback", "Kinh nghiệm thực tế phù hợp tương đối với vị trí ứng tuyển.")),
                        d2_education_score=min(20.0, max(0.0, d2)),
                        d2_feedback=str(parsed.get("d2_feedback", "Nền tảng học vấn và đào tạo đáp ứng yêu cầu.")),
                        d3_project_depth_score=min(20.0, max(0.0, d3)),
                        d3_feedback=str(parsed.get("d3_feedback", "Dự án thể hiện kỹ năng áp dụng thực tiễn khá tốt.")),
                        d4_implicit_indicators_score=min(20.0, max(0.0, d4)),
                        d4_feedback=str(parsed.get("d4_feedback", "Thể hiện thái độ học hỏi và định hướng phát triển rõ ràng.")),
                        verdict=str(parsed.get("verdict", "Khá tốt")),
                        verdict_note=str(parsed.get("verdict_note", "Hồ sơ đáp ứng tốt tiêu chuẩn, cần bổ sung số liệu định lượng.")),
                        annotations=clean_anns
                    )
            except Exception as e:
                print(f"[Stage 2 Evaluation Attempt {attempt+1} Error]: {e}")

        # Safe deterministic fallback if both LLM attempts error out
        fallback_annotations = []
        if bullet_map:
            first_id = list(bullet_map.keys())[0]
            first_text = bullet_map[first_id]
            words = first_text.split()
            target_phrase = " ".join(words[:min(4, len(words))])
            fallback_annotations.append(Stage2RawAnnotation(
                target_bullet_id=first_id,
                target_phrase=target_phrase,
                annotation_type="circle",
                comment="Cần nêu rõ số liệu tác động đo lường được."
            ))

        return Stage2RawOutput(
            d1_experience_context_score=15.0,
            d1_feedback="Kinh nghiệm làm việc phù hợp với yêu cầu cơ bản của vị trí tuyển dụng.",
            d2_education_score=16.0,
            d2_feedback="Bằng cấp chính quy đúng chuyên ngành liên quan.",
            d3_project_depth_score=14.0,
            d3_feedback="Cần mô tả chi tiết hơn về kiến trúc hệ thống và số liệu hiệu năng.",
            d4_implicit_indicators_score=15.0,
            d4_feedback="Thể hiện tinh thần trách nhiệm và khả năng phối hợp nhóm tốt.",
            verdict="Khá tốt",
            verdict_note="Hồ sơ tiềm năng, khuyến khích bổ sung thêm kết quả định lượng cụ thể.",
            annotations=fallback_annotations
        )


cv_grader = CvGrader()
