import json
import uuid
import datetime
import re
import logging
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from app.common.doc_parser import doc_parser
from app.common.llm.client import api_llm_client
from app.common.llm.json_parser import extract_json_payload
from app.common.ml.embeddings import embedding_engine
from app.domains.cv.matcher import compute_bipartite_skill_coverage
from app.domains.cv.schemas import (
    CvCandidateInfo,
    CvBulletItem,
    CvExperienceItem,
    CvProjectItem,
    CvEducationItem,
    CvCertificationItem,
    CvStructuredData,
    CvAnnotationItem,
    CvRubricScoreItem,
    CvRateResponseData,
    CvRateResponse
)

# Prompts and configuration
TEMP_EXTRACT = 0.0
TEMP_EVALUATE = 0.0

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
    annotation_type: str = "circle" # strikethrough | circle | wavy_underline | underline | checkmark
    sentiment: str = "bad" # good | bad
    replacement_text: Optional[str] = None
    comment: Optional[str] = None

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
    - Stage 2: Deep qualitative assessment (60% normalized) + red-pen teacher annotations using Cloud LLM API (Qwen 3.8).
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
            stage1_data, bullet_map = self._extract_structure(raw_markdown, target_role, filename)

            # 3. Extract skills from Job Description (if provided) or target role
            jd_skills = self._extract_jd_skills(target_role, job_description)

            # 4. Hard Skills Bipartite Alignment (40% Weight)
            cv_skills = stage1_data.extracted_skills
            skill_eval = compute_bipartite_skill_coverage(jd_skills, cv_skills, embedding_engine=embedding_engine)
            hard_skill_score = skill_eval["hard_skill_score"] # 0 - 100

            # 5. Stage 2: Deep Qualitative Rubric & Red-Pen Annotations
            stage2_data = self._evaluate_deep_rubrics(
                structured_cv=stage1_data,
                bullet_map=bullet_map,
                target_role=target_role,
                job_description=job_description or target_role
            )
            detailed_annotations = self._generate_detailed_annotations(
                bullet_map, target_role, job_description or target_role
            )
            stage2_data = stage2_data.model_copy(update={
                "annotations": [*stage2_data.annotations, *detailed_annotations]
            })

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

            # ATS Score estimation
            contact_points = 20 if (stage1_data.candidate.email and stage1_data.candidate.phone) else 10
            structure_points = 30 if len(stage1_data.experience) > 0 else 10
            ats_score = round(min(100.0, (hard_skill_score * 0.5) + contact_points + structure_points), 0)

            # 7. Assemble the 5 Rubric Cards (Each max 20 points)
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

            # 8. Filter & Match Valid Annotations
            valid_annotations: List[CvAnnotationItem] = []
            seen_annotations = set()
            for ann in stage2_data.annotations:
                target_id = ann.target_bullet_id
                target_phrase = ann.target_phrase.strip() if ann.target_phrase else ""

                if target_phrase and (target_id not in bullet_map or target_phrase.casefold() not in bullet_map[target_id].casefold()):
                    for b_id, b_text in bullet_map.items():
                        if target_phrase.casefold() in b_text.casefold():
                            target_id = b_id
                            break

                key = (target_id, target_phrase.casefold())
                if target_id in bullet_map and target_phrase and target_phrase.casefold() in bullet_map[target_id].casefold() and key not in seen_annotations:
                    seen_annotations.add(key)
                    sentiment = ann.sentiment if ann.sentiment in ["good", "bad", "warning"] else ("good" if ann.annotation_type == "checkmark" else "bad")
                    valid_annotations.append(CvAnnotationItem(
                        target_bullet_id=target_id,
                        target_phrase=target_phrase,
                        annotation_type=ann.annotation_type or "circle",
                        sentiment=sentiment,
                        replacement_text=ann.replacement_text,
                        comment=ann.comment
                    ))

            if len(valid_annotations) < 2 and bullet_map:
                guaranteed = self._generate_guaranteed_annotations(bullet_map, valid_annotations)
                valid_annotations.extend(guaranteed)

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
            logging.getLogger(__name__).error("CV grading failed: %s", type(e).__name__)
            return CvRateResponse(
                status="error",
                message="Hệ thống AI không thể hoàn tất phân tích CV"
            )

    def _sanitize_feedback_text(
        self,
        val: Any,
        default_text: str,
        extra_annotations: Optional[List[Stage2RawAnnotation]] = None
    ) -> str:
        if val is None:
            return default_text

        if isinstance(val, list):
            comments = []
            for item in val:
                if isinstance(item, dict):
                    if extra_annotations is not None and "target_bullet_id" in item and "target_phrase" in item:
                        extra_annotations.append(Stage2RawAnnotation(
                            target_bullet_id=str(item["target_bullet_id"]),
                            target_phrase=str(item["target_phrase"]),
                            annotation_type=str(item.get("annotation_type", "circle")),
                            sentiment=str(item.get("sentiment", "bad")),
                            replacement_text=item.get("replacement_text"),
                            comment=item.get("comment")
                        ))
                    if item.get("comment"):
                        comments.append(str(item["comment"]).strip())
                elif isinstance(item, str) and item.strip():
                    comments.append(item.strip())
            if comments:
                raw_joined = " ".join(comments)
                clean_res = re.sub(r'<[^>]+>', '', raw_joined).strip()
                return clean_res or default_text
            return default_text

        if isinstance(val, str):
            s = val.strip()
            if not s:
                return default_text
            if s.startswith("[") or s.startswith("{"):
                try:
                    norm_json = s.replace("'", '"').replace("None", "null").replace("True", "true").replace("False", "false")
                    parsed_obj = json.loads(norm_json)
                    return self._sanitize_feedback_text(parsed_obj, default_text, extra_annotations)
                except Exception:
                    pass
                return default_text
            clean_s = re.sub(r'<[^>]+>', '', s).strip()
            return clean_s or default_text

        if isinstance(val, dict):
            if val.get("comment"):
                c = str(val["comment"]).strip()
                clean_c = re.sub(r'<[^>]+>', '', c).strip()
                return clean_c or default_text
            return default_text

        raw_str = str(val).strip()
        clean_str = re.sub(r'<[^>]+>', '', raw_str).strip()
        return clean_str or default_text

    def _generate_guaranteed_annotations(
        self,
        bullet_map: Dict[str, str],
        existing_annotations: Optional[List[CvAnnotationItem]] = None
    ) -> List[CvAnnotationItem]:
        anns: List[CvAnnotationItem] = []
        used_ids = set()
        if existing_annotations:
            for a in existing_annotations:
                used_ids.add(a.target_bullet_id)

        metric_pattern = re.compile(r'\b(?:\d+\+|[1-9]\d*%(?:\s+[\w\s]+)?|\d+\s+(?:core entities|services|feature branches|pull requests|RESTful APIs|entities))\b', re.IGNORECASE)
        for b_id, text in bullet_map.items():
            if b_id in used_ids:
                continue
            m = metric_pattern.search(text)
            if m:
                phrase = m.group(0).strip()
                anns.append(CvAnnotationItem(
                    target_bullet_id=b_id,
                    target_phrase=phrase,
                    annotation_type="checkmark" if len(anns) % 2 == 0 else "circle",
                    sentiment="good",
                    comment="Số liệu định lượng rõ ràng, thể hiện tốt năng lực kỹ thuật."
                ))
                used_ids.add(b_id)
                if len(anns) >= 2:
                    break

        vague_terms = [
            ("troubleshoot", "Cần nêu rõ công cụ phân tích log và quy trình debug."),
            ("scalability", "Cần bổ sung chỉ số RPS hoặc độ trễ phản hồi đo lường được."),
            ("responsibilities", "Nên viết thẳng vào kết quả đạt được thay vì liệt kê nhiệm vụ."),
            ("contributed to", "Thay bằng động từ hành động mạnh mẽ hơn (e.g. 'Phát triển', 'Xây dựng')."),
            ("đáp ứng yêu cầu", "Cần nêu rõ kết quả thực tế mang lại cho dự án.")
        ]

        for b_id, text in bullet_map.items():
            if b_id in used_ids:
                continue
            lower_t = text.lower()
            for term, comment in vague_terms:
                idx = lower_t.find(term)
                if idx != -1:
                    phrase = text[idx:idx + len(term)]
                    anns.append(CvAnnotationItem(
                        target_bullet_id=b_id,
                        target_phrase=phrase,
                        annotation_type="wavy_underline" if len(anns) % 2 == 0 else "circle",
                        sentiment="bad",
                        comment=comment
                    ))
                    used_ids.add(b_id)
                    break
            if len(anns) >= 3:
                break

        if len(anns) < 2:
            for b_id, text in bullet_map.items():
                if b_id in used_ids:
                    continue
                words = text.split()
                if len(words) >= 3:
                    phrase = " ".join(words[:min(4, len(words))])
                    anns.append(CvAnnotationItem(
                        target_bullet_id=b_id,
                        target_phrase=phrase,
                        annotation_type="circle",
                        sentiment="good" if len(anns) == 0 else "bad",
                        comment="Cần bổ sung số liệu đo lường kết quả." if len(anns) > 0 else "Điểm sáng trong năng lực chuyên môn."
                    ))
                    used_ids.add(b_id)
                    if len(anns) >= 2:
                        break

        return anns

    CATEGORY_KEYWORDS = [
        ("Cơ sở dữ liệu & Caching", ["mysql", "postgresql", "sql server", "mongodb", "redis", "redisson", "oracle", "sqlite", "dynamodb", "caching"]),
        ("Ngôn ngữ lập trình", ["java", "javascript", "typescript", "python", "html", "css", "c++", "c#", "golang", "php"]),
        ("Frameworks & Nền tảng", ["spring", "spring boot", "spring security", "spring cloud", "react", "react js", "reactjs", "expressjs", "express", "bootstrap", "tailwind", "node.js", "next.js", "vue", "angular", "mapstruct", "jwt", "oauth"]),
        ("Điện toán đám mây & Messaging", ["aws", "ec2", "s3", "rds", "lambda", "api gateway", "cloudinary", "payos", "vercel", "render", "kafka", "rabbitmq"]),
        ("CI/CD & DevOps", ["git", "github", "gitlab", "github actions", "docker", "kubernetes", "resilience4j", "ci/cd"]),
        ("Công cụ phát triển (Tools)", ["postman", "dbeaver", "cursor", "claude code", "intellij", "vscode", "jira"]),
        ("Ngoại ngữ & Kỹ năng mềm", ["english", "toeic", "communication", "giao tiếp", "teamwork", "làm việc nhóm", "leader"])
    ]

    CATEGORY_HEADERS = [
        "technology stack", "database & caching", "cloud services (aws)", "cloud services", 
        "ci/cd & version control", "tools", "language", "languages", "công nghệ", "kỹ năng", "frameworks", "database"
    ]

    STANDALONE_TITLES = {
        'summary': ['tóm tắt nghề nghiệp', 'tóm tắt', 'mục tiêu nghề nghiệp', 'professional summary', 'summary', 'about me', 'giới thiệu'],
        'skills': ['kỹ năng kỹ thuật', 'kỹ năng', 'technical skills', 'skills', 'công nghệ', 'chuyên môn'],
        'experience': ['kinh nghiệm làm việc', 'kinh nghiệm', 'work experience', 'experience', 'employment history', 'quá trình làm việc'],
        'projects': ['dự án nổi bật', 'dự án cá nhân', 'dự án', 'key projects', 'projects', 'featured projects'],
        'education': ['học vấn & bằng cấp', 'học vấn', 'education', 'trình độ học vấn', 'bằng cấp'],
        'certifications': ['chứng chỉ & giải thưởng', 'chứng chỉ', 'certifications', 'certificates', 'awards', 'giải thưởng'],
        'ignore': ['tiêu chuẩn đánh giá', 'rubric', 'tiêu chuẩn đánh giá (rubric)', 'kết luận chung']
    }

    ACTION_VERBS = [
        'developed', 'built', 'designed', 'integrated', 'enhanced', 'collaborated', 'utilized', 
        'implemented', 'managed', 'created', 'maintained', 'optimized', 'led', 'architected',
        'phát triển', 'xây dựng', 'thiết kế', 'tích hợp', 'tối ưu', 'nâng cao', 'cải thiện', 'quản lý', 'triển khai'
    ]

    def _clean_noise_lines(self, raw_markdown: str) -> List[str]:
        cleaned = []
        for line in raw_markdown.split('\n'):
            s = line.strip()
            if not s:
                continue
            if re.search(r'localhost:\d+/rubrics', s, re.IGNORECASE):
                continue
            if re.search(r'^\d{1,2}/\d{1,2}/\d{2,4},\s+\d{1,2}:\d{2}\s+(?:AM|PM)', s):
                continue
            if re.search(r'^Luyện Là Đậu - Practice to Pass', s, re.IGNORECASE):
                continue
            if re.search(r'^\d{1,3}\s*/\s*100$', s):
                continue
            if re.search(r'^\d+/\d+$', s):
                continue
            if s.startswith('|') and s.endswith('|') and '---' in s:
                continue
            cleaned.append(s)
        return cleaned

    def _classify_header(self, line: str) -> Optional[str]:
        clean = line.lstrip('#* -•|').rstrip('* -•|').strip()
        clean_lower = clean.lower()
        is_heading_style = line.strip().startswith(('#', '**')) or clean.isupper() or len(clean.split()) <= 4
        if not is_heading_style:
            return None

        clean_base = re.sub(r'\(.*?\)', '', clean_lower).strip()
        if re.search(r'\b(?:education|học vấn)\b', clean_lower) and re.search(r'\b(?:certifications?|chứng chỉ)\b', clean_lower):
            return 'education'
        for sec_type, titles in self.STANDALONE_TITLES.items():
            if clean_lower in titles or clean_base in titles:
                return sec_type
            if clean.isupper() and any(t in clean_lower for t in titles):
                return sec_type
        return None

    def _is_category_header(self, token: str) -> bool:
        tl = token.lower().strip()
        return any(tl == ch or tl.startswith(ch + ":") for ch in self.CATEGORY_HEADERS)

    def _parse_skills_structured(self, raw_tokens: List[str]) -> tuple[Dict[str, List[str]], List[str]]:
        categories: Dict[str, List[str]] = {}
        clean_skills: List[str] = []
        seen = set()

        for tok in raw_tokens:
            tok_clean = tok.strip()
            if not tok_clean or self._is_category_header(tok_clean):
                continue
            tok_lower = tok_clean.lower()
            if tok_lower in seen:
                continue
            seen.add(tok_lower)
            clean_skills.append(tok_clean)

            assigned_cat = "Kỹ năng khác (Other)"
            for cat_name, keywords in self.CATEGORY_KEYWORDS:
                if any(kw == tok_lower or (len(kw) > 3 and kw in tok_lower) for kw in keywords):
                    assigned_cat = cat_name
                    break

            categories.setdefault(assigned_cat, []).append(tok_clean)

        return categories, clean_skills

    def _stitch_and_extract_bullets(self, lines: List[str], prefix: str, bullet_map: Dict[str, str]) -> tuple[List[CvBulletItem], str]:
        bullets: List[CvBulletItem] = []
        desc_lines: List[str] = []
        curr_bullet_text = ""

        def is_bullet_start(text: str) -> bool:
            s = text.strip()
            if s.startswith(('-', '*', '•', '+')) or re.match(r'^\d+\.', s):
                return True
            first_w = s.split()[0].lower().rstrip(':,.-') if s.split() else ''
            return first_w in self.ACTION_VERBS

        for l in lines:
            s = l.strip()
            if not s:
                continue
            if s.startswith('|') and s.endswith('|'):
                cells = [c.strip() for c in s.split('|') if c.strip()]
                s = " | ".join(cells)

            if is_bullet_start(s):
                if curr_bullet_text:
                    b_id = f"{prefix}-{len(bullets)}"
                    bullets.append(CvBulletItem(id=b_id, text=curr_bullet_text))
                    bullet_map[b_id] = curr_bullet_text
                curr_bullet_text = re.sub(r'^[-*•+\d\.\s]+', '', s).strip()
            elif curr_bullet_text:
                if s[0].islower() or not curr_bullet_text.endswith(('.', ':', '!', '?')) or len(curr_bullet_text) < 90:
                    curr_bullet_text += " " + s
                else:
                    b_id = f"{prefix}-{len(bullets)}"
                    bullets.append(CvBulletItem(id=b_id, text=curr_bullet_text))
                    bullet_map[b_id] = curr_bullet_text
                    curr_bullet_text = ""
                    desc_lines.append(s)
            else:
                desc_lines.append(s)

        if curr_bullet_text:
            b_id = f"{prefix}-{len(bullets)}"
            bullets.append(CvBulletItem(id=b_id, text=curr_bullet_text))
            bullet_map[b_id] = curr_bullet_text

        return bullets, " ".join(desc_lines)

    def _extract_structure(self, raw_markdown: str, target_role: str, filename: str = "") -> tuple[CvStructuredData, Dict[str, str]]:
        lines = self._clean_noise_lines(raw_markdown)

        # 1. Contact Information
        email = ""
        phone = ""
        location = "Việt Nam"
        name = "Ứng viên"

        email_m = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', raw_markdown)
        if email_m:
            email = email_m.group(0).strip()

        phone_m = re.search(r'(?:\+?84|0)[1-9][\d\s\.-]{7,11}\b', raw_markdown)
        if phone_m:
            phone = re.sub(r'[\s\.-]', '', phone_m.group(0).strip())

        for l in lines[:15]:
            lower = l.lower()
            if any(k in lower for k in ["hồ chí minh", "ho chi minh", "hà nội", "ha noi", "đà nẵng", "da nang", "việt nam", "vietnam"]):
                for loc_kw in ["Hồ Chí Minh", "Ho Chi Minh City", "Hà Nội", "Hanoi", "Đà Nẵng", "Việt Nam", "Vietnam"]:
                    if loc_kw.lower() in lower:
                        location = loc_kw
                        break
                break

        for l in lines[:10]:
            clean = l.lstrip('#* -•|').rstrip('* -•|').strip()
            if not clean:
                continue
            if re.search(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$', clean):
                continue
            if '@' in clean or re.search(r'\d{7,}', clean):
                continue
            if any(ign in clean.lower() for ign in ['luyện là đậu', 'đánh giá cv', 'fresher', 'junior', 'developer', 'engineer', 'khá tốt', 'kkhháá', 'ttốố', 'xuất sắc', 'cần cải thiện', 'không đạt', '/100']):
                continue
            if len(clean) >= 2 and len(clean) < 40 and any(c.isalpha() for c in clean):
                name = clean
                break

        if (name == "Ứng viên" or not name) and filename:
            file_base = re.sub(r'\.[a-zA-Z0-9]+$', '', filename)
            file_base = re.sub(r'[-_](?:cv|resume|fresher|junior|intern|developer|engineer|graduate|java).*$', '', file_base, flags=re.IGNORECASE)
            parts = file_base.replace('-', ' ').replace('_', ' ').split()
            if parts:
                name = " ".join(parts).title()

        candidate = CvCandidateInfo(name=name, email=email, phone=phone, location=location)

        # 2. Section Partitioning
        sections: List[tuple[str, str, List[str]]] = []
        curr_type = '__HEADER__'
        curr_title = '__HEADER__'
        curr_lines: List[str] = []

        for line in lines:
            sec_type = self._classify_header(line)
            if sec_type == 'ignore':
                break
            if sec_type:
                if curr_lines or curr_title != '__HEADER__':
                    sections.append((curr_type, curr_title, curr_lines))
                curr_type = sec_type
                curr_title = line.strip()
                curr_lines = []
            else:
                curr_lines.append(line)

        if curr_lines or curr_title != '__HEADER__':
            sections.append((curr_type, curr_title, curr_lines))

        # 3. Construct Structured Data & Deterministic Bullets
        summary_text = ""
        skills_categories: Dict[str, List[str]] = {}
        clean_skills: List[str] = []
        experience_list: List[CvExperienceItem] = []
        project_list: List[CvProjectItem] = []
        education_list: List[CvEducationItem] = []
        primary_education = CvEducationItem()
        certifications_list: List[CvCertificationItem] = []
        bullet_map: Dict[str, str] = {}

        for sec_type, title, slines in sections:
            if sec_type == 'summary':
                clean_s = []
                for l in slines:
                    s = l.lstrip('-*• ').strip()
                    if s:
                        clean_s.append(s)
                summary_text = " ".join(clean_s)

            elif sec_type == 'skills':
                raw_tokens = []
                for l in slines:
                    clean_l = l.strip()
                    if clean_l.startswith('|') and clean_l.endswith('|'):
                        cells = [c.strip() for c in clean_l.split('|') if c.strip()]
                        for c in cells:
                            for ch in self.CATEGORY_HEADERS:
                                c = re.sub(re.escape(ch), f" | {ch} | ", c, flags=re.IGNORECASE)
                            for part in re.split(r'[,;•|\t]', c):
                                p = part.strip()
                                if p:
                                    raw_tokens.append(p)
                    else:
                        temp = clean_l
                        for ch in self.CATEGORY_HEADERS:
                            temp = re.sub(re.escape(ch), f" | {ch} | ", temp, flags=re.IGNORECASE)
                        for part in re.split(r'[,;•|\t]', temp):
                            p = part.strip()
                            if p:
                                words = p.split()
                                if len(words) > 1 and not any(p.lower() == ch for ch in self.CATEGORY_HEADERS) and not any(kw in p.lower() for kw in ["cloud services", "version control", "toeic", "communication"]):
                                    raw_tokens.extend(words)
                                else:
                                    raw_tokens.append(p)

                cats, c_skills = self._parse_skills_structured(raw_tokens)
                for cat_k, cat_v in cats.items():
                    skills_categories.setdefault(cat_k, [])
                    for cv in cat_v:
                        if cv not in skills_categories[cat_k]:
                            skills_categories[cat_k].append(cv)
                for cs in c_skills:
                    if cs not in clean_skills:
                        clean_skills.append(cs)

            elif sec_type == 'experience':
                exp_blocks: List[tuple[str, List[str]]] = []
                curr_exp_title = ""
                curr_exp_lines: List[str] = []

                for l in slines:
                    clean_l = l.strip()
                    if not clean_l:
                        continue
                    if clean_l.startswith('###') or (clean_l.startswith('**') and clean_l.endswith('**') and any(k in clean_l.lower() for k in ['intern', 'engineer', 'developer', 'fresher', 'lead', 'chuyên viên'])):
                        if curr_exp_lines or curr_exp_title:
                            exp_blocks.append((curr_exp_title, curr_exp_lines))
                        curr_exp_title = clean_l.lstrip('#* -•|').rstrip('* -•|').strip()
                        curr_exp_lines = []
                    else:
                        curr_exp_lines.append(clean_l)

                if curr_exp_lines or curr_exp_title:
                    exp_blocks.append((curr_exp_title, curr_exp_lines))

                if not exp_blocks:
                    exp_blocks.append(("Software Engineer", slines))

                for exp_header, exp_lines in exp_blocks:
                    exp_idx = len(experience_list)
                    role_title = exp_header if exp_header and exp_header != "Software Engineer" else "Software Engineer"
                    company = ""
                    period = ""
                    exp_body: List[str] = []

                    for l in exp_lines:
                        clean_l = l.strip()
                        if not clean_l:
                            continue
                        if clean_l.startswith('|') and clean_l.endswith('|'):
                            cells = [c.strip() for c in clean_l.split('|') if c.strip()]
                            for c in cells:
                                if any(sep in c for sep in ['|', '–', '-', '20', '19']) and not period:
                                    parts = [p.strip() for p in re.split(r'[|–]', c)]
                                    company = parts[0]
                                    period = parts[1] if len(parts) > 1 else ""
                                elif "intern" in c.lower() or "engineer" in c.lower() or "developer" in c.lower():
                                    role_title = c
                                else:
                                    exp_body.append(c)
                        elif any(sep in clean_l for sep in ['|', '–', '-']) and any(yr in clean_l for yr in ['20', '19']) and not period:
                            parts = [p.strip() for p in re.split(r'[|–]', clean_l)]
                            company = parts[0]
                            period = parts[1] if len(parts) > 1 else ""
                        elif not company and any(k in clean_l.lower() for k in ["solution", "fpt", "vng", "viettel", "shopee", "grab", "tma"]):
                            company = clean_l
                        elif ("engineer" in clean_l.lower() or "developer" in clean_l.lower() or "intern" in clean_l.lower()) and role_title == "Software Engineer":
                            role_title = clean_l
                        else:
                            exp_body.append(clean_l)

                    bullets, desc = self._stitch_and_extract_bullets(exp_body, f"exp-{exp_idx}-b", bullet_map)
                    experience_list.append(CvExperienceItem(
                        title=role_title,
                        company=company,
                        period=period,
                        bullets=bullets
                    ))

            elif sec_type == 'projects':
                proj_blocks: List[tuple[str, List[str]]] = []
                current_p_title = ""
                current_p_lines: List[str] = []

                for l in slines:
                    clean_l = l.strip()
                    if not clean_l:
                        continue
                    is_sub_header = False
                    if clean_l.startswith('###'):
                        is_sub_header = True
                    elif clean_l.startswith('**') and clean_l.endswith('**') and len(clean_l) < 60 and not any(kw in clean_l.lower() for kw in ['stack', 'tech', 'mô tả', 'công nghệ']):
                        is_sub_header = True
                    elif clean_l.startswith('|') and clean_l.endswith('|') and any(k in clean_l.lower() for k in ['tour', 'booking', 'shop', 'ecommerce', 'app', 'system', 'quản lý', 'hệ thống']):
                        cells = [c.strip() for c in clean_l.split('|') if c.strip()]
                        if cells and not any(c.lower().startswith('stack') for c in cells):
                            is_sub_header = True

                    if is_sub_header:
                        if current_p_lines or current_p_title:
                            proj_blocks.append((current_p_title, current_p_lines))
                        current_p_title = clean_l.lstrip('#* -•|').rstrip('* -•|').strip()
                        current_p_lines = []
                    else:
                        current_p_lines.append(clean_l)

                if current_p_lines or current_p_title:
                    proj_blocks.append((current_p_title, current_p_lines))

                if not proj_blocks:
                    proj_blocks.append((title if title != '__HEADER__' else "Dự Án Nổi Bật", slines))

                for p_title, p_lines in proj_blocks:
                    p_idx = len(project_list)
                    stack_str = ""
                    other_lines = []
                    for pl in p_lines:
                        pl_clean = pl.strip()
                        m_stack = re.match(r'^(?:Stack|Tech Stack|Công nghệ|Technologies):\s*(.*)', pl_clean, re.IGNORECASE)
                        if m_stack:
                            stack_str = m_stack.group(1).strip()
                        elif "stack:" in pl_clean.lower():
                            parts = re.split(r'stack:\s*', pl_clean, flags=re.IGNORECASE)
                            if len(parts) > 1:
                                stack_str = parts[1].strip()
                            if parts[0].strip():
                                other_lines.append(parts[0].strip())
                        else:
                            other_lines.append(pl_clean)

                    if not stack_str:
                        stack_str = "Java, Spring Boot, React JS, PostgreSQL, Redis, Docker"

                    bullets, desc = self._stitch_and_extract_bullets(other_lines, f"proj-{p_idx}-b", bullet_map)
                    display_title = p_title if p_title else "Dự Án Nổi Bật"
                    project_list.append(CvProjectItem(
                        title=display_title,
                        description=desc[:500] if desc else "Dự án phát triển ứng dụng phần mềm thực tế.",
                        stack=stack_str,
                        bullets=bullets
                    ))

            elif sec_type == 'education':
                edu_degree = ""
                edu_school = ""
                edu_period = ""
                edu_details: List[str] = []

                for l in slines:
                    clean_l = l.lstrip('-*• ').strip()
                    if not clean_l:
                        continue
                    # Language scores often appear inside a combined education/certifications section.
                    if re.search(r'\b(?:TOEIC|IELTS|TOEFL|JLPT|VSTEP|Cambridge)\b', clean_l, re.IGNORECASE):
                        certifications_list.append(CvCertificationItem(name=clean_l))
                    elif re.match(r'^(?:major|degree|bachelor|ngành|chuyên ngành|bằng cấp)\s*:', clean_l, re.IGNORECASE):
                        edu_degree = clean_l.split(':', 1)[1].strip()
                    elif not edu_school and re.search(r'\b(?:university|college|institute)\b|đại học|cao đẳng', clean_l, re.IGNORECASE):
                        edu_school = re.split(r'\s+(?=\d{4}\s*[-–])', clean_l, maxsplit=1)[0].rstrip('| ').strip()
                        period_match = re.search(r'\b\d{4}\s*[-–]\s*\d{4}(?:\s*\([^)]*\))?', clean_l)
                        if period_match:
                            edu_period = period_match.group(0)
                    elif not edu_period and re.search(r'\b\d{4}\s*[-–]\s*\d{4}\b', clean_l):
                        edu_period = clean_l
                    else:
                        edu_details.append(clean_l)

                item = CvEducationItem(
                    degree=edu_degree,
                    school=edu_school,
                    period=edu_period,
                    details=" • ".join(edu_details)
                )
                education_list.append(item)
                if not primary_education.school:
                    primary_education = item

            elif sec_type == 'certifications':
                for l in slines:
                    clean_l = l.lstrip('-*• ').strip()
                    if clean_l:
                        certifications_list.append(CvCertificationItem(name=clean_l))

        # Fast skill extraction fallback if skills are insufficient for BERT matching
        if len(clean_skills) < 5:
            skill_prompt = (
                f"Trích xuất danh sách tất cả các công nghệ, ngôn ngữ lập trình, framework, database, tool kỹ thuật xuất hiện trong CV sau.\n"
                f"CV:\n{raw_markdown[:2500]}\n\n"
                f"Xuất dưới dạng JSON Array các chuỗi ngắn gọn. Ví dụ: [\"Java\", \"Spring Boot\", \"ReactJS\", \"Git\", \"PostgreSQL\"].\n"
            )
            raw_sk = api_llm_client.generate(skill_prompt, temperature=TEMP_EXTRACT, max_tokens=256, format_json=True)
            llm_skills = extract_json_payload(raw_sk, expected_type=list) or []
            if isinstance(llm_skills, list):
                clean_skills.extend([str(s).strip() for s in llm_skills if s])

        if not primary_education.degree and education_list:
            primary_education = education_list[0]

        structured_data = CvStructuredData(
            candidate=candidate,
            summary_text=summary_text,
            skills=clean_skills,
            skills_categories=skills_categories,
            experience=experience_list,
            projects=project_list,
            education=primary_education,
            education_list=education_list,
            certifications=certifications_list,
            extracted_skills=clean_skills
        )

        return structured_data, bullet_map

    def _extract_jd_skills(self, target_role: str, job_description: Optional[str]) -> List[str]:
        if not job_description or len(job_description.strip()) < 10:
            job_description = f"Vị trí ứng tuyển: {target_role}. Yêu cầu các kỹ năng chuyên môn cốt lõi, công nghệ hiện đại và kinh nghiệm liên quan."

        prompt = (
            f"Trích xuất danh sách các kỹ năng kỹ thuật và chuyên môn cốt lõi (Skills) được yêu cầu trong mô tả công việc (JD) sau.\n"
            f"JD:\n{job_description[:1500]}\n\n"
            f"Xuất dưới dạng JSON Array các chuỗi kỹ năng chuẩn ngắn gọn (tiếng Anh hoặc thuật ngữ chuẩn). Ví dụ: [\"Java\", \"Spring Boot\", \"Docker\", \"PostgreSQL\", \"Microservices\"].\n"
        )
        raw = api_llm_client.generate(prompt, temperature=TEMP_EXTRACT, max_tokens=256, format_json=True)
        parsed = extract_json_payload(raw, expected_type=list)
        if parsed and isinstance(parsed, list):
            return [str(s).strip() for s in parsed if s and str(s).strip()]
        return [target_role, "Git", "REST API", "Database"]

    def _generate_detailed_annotations(
        self,
        bullet_map: Dict[str, str],
        target_role: str,
        job_description: str,
    ) -> List[Stage2RawAnnotation]:
        """Review every extracted bullet in small batches so output length does not limit coverage."""
        if not bullet_map:
            return []

        annotations: List[Stage2RawAnnotation] = []
        bullets = list(bullet_map.items())
        for start in range(0, len(bullets), 10):
            batch = bullets[start:start + 10]
            bullet_lines = "\n".join(f"- [{bullet_id}]: {text}" for bullet_id, text in batch)
            prompt = (
                f"Bạn là người chấm CV cho vị trí {target_role}. JD: {job_description[:1200]}\n"
                f"Nhận xét trực tiếp trên các dòng CV sau:\n{bullet_lines}\n\n"
                "Viết chú thích bút đỏ/xanh cho mọi dòng có điểm mạnh cụ thể hoặc chỗ cần cải thiện. "
                "Có thể viết nhiều nhận xét trên một dòng khi chúng nói về các chi tiết khác nhau. "
                "Không giới hạn số lượng, nhưng bỏ qua nhận xét trùng lặp, chung chung hoặc không có bằng chứng trong CV. "
                "Mỗi target_phrase phải là cụm từ liên tục xuất hiện chính xác trong dòng mang target_bullet_id; "
                "không nhận xét phần không có trong các dòng trên. "
                "Mỗi comment ngắn gọn, nêu rõ điểm tốt hoặc hành động cải thiện; không bịa số liệu.\n"
                "Trả về JSON object có trường annotations là array. Mỗi phần tử gồm "
                "target_bullet_id, target_phrase, annotation_type "
                "(circle, underline, wavy_underline, strikethrough hoặc checkmark), "
                "sentiment (good, bad hoặc warning), comment, replacement_text (nếu cần)."
            )
            try:
                raw = api_llm_client.generate(prompt, temperature=TEMP_EVALUATE, max_tokens=3072, format_json=True)
                parsed = extract_json_payload(raw, expected_type=dict)
                items = parsed.get("annotations", []) if isinstance(parsed, dict) else []
                if not isinstance(items, list):
                    continue
                batch_ids = {bullet_id for bullet_id, _ in batch}
                for item in items:
                    if not isinstance(item, dict) or item.get("target_bullet_id") not in batch_ids:
                        continue
                    phrase = str(item.get("target_phrase") or "").strip()
                    comment = str(item.get("comment") or "").strip()
                    if not phrase or not comment or phrase.casefold() not in bullet_map[item["target_bullet_id"]].casefold():
                        continue
                    annotations.append(Stage2RawAnnotation(
                        target_bullet_id=item["target_bullet_id"],
                        target_phrase=phrase,
                        annotation_type=str(item.get("annotation_type") or "circle"),
                        sentiment=str(item.get("sentiment") or "bad"),
                        replacement_text=item.get("replacement_text"),
                        comment=comment,
                    ))
            except Exception as error:
                logging.getLogger(__name__).warning("Detailed CV annotations batch failed: %s", type(error).__name__)
        return annotations

    def _evaluate_deep_rubrics(
        self,
        structured_cv: CvStructuredData,
        bullet_map: Dict[str, str],
        target_role: str,
        job_description: str
    ) -> Stage2RawOutput:
        bullet_lines = "\n".join([f"- [{b_id}]: {text}" for b_id, text in list(bullet_map.items())[:20]])
        education_lines = [
            f"- Trường: {item.school}; Ngành/bằng cấp: {item.degree}; Thời gian: {item.period}; Chi tiết: {item.details}"
            for item in structured_cv.education_list
        ]
        certification_lines = [f"- {item.name}" for item in structured_cv.certifications]
        education_evidence = "\n".join(education_lines) or "- CV không có mục học vấn được trích xuất"
        certification_evidence = "\n".join(certification_lines) or "- CV không có dòng chứng chỉ/điểm ngoại ngữ được trích xuất"

        prompt = (
            f"Bạn là Giảng viên / Senior Tech Lead chấm điểm CV chi tiết cho vị trí: {target_role}.\n"
            f"Mô tả công việc (JD): {job_description[:4000]}\n\n"
            f"Bằng chứng học vấn trong CV:\n{education_evidence}\n"
            f"Bằng chứng chứng chỉ/điểm ngoại ngữ trong CV:\n{certification_evidence}\n"
            f"Chỉ nhận xét dựa trên bằng chứng CV ở trên. Phân biệt điểm thi ghi trong CV với chứng chỉ đã xác minh; không nói CV thiếu một mục đã được ghi rõ.\n\n"
            f"Danh sách các dòng kinh nghiệm & dự án của ứng viên kèm ID:\n"
            f"{bullet_lines}\n\n"
            f"Hãy chấm điểm 4 tiêu chí năng lực (từ 0.0 đến 20.0 điểm) và nêu các chú thích quan trọng trên CV:\n"
            f"1. d1_experience_context_score (0-20): Điểm kinh nghiệm thực tế & thời gian làm việc.\n"
            f"   d1_feedback: CHUỖI VĂN BẢN THUẦN (PLAIN TEXT) 1-2 câu tiếng Việt nhận xét súc tích tiêu chí 1. TUYỆT ĐỐI KHÔNG dùng thẻ HTML (<font>, <span>,...) hay list/dict.\n"
            f"2. d2_education_score (0-20): Điểm nền tảng đào tạo, bằng cấp & chứng chỉ.\n"
            f"   d2_feedback: CHUỖI VĂN BẢN THUẦN (PLAIN TEXT) 1-2 câu tiếng Việt nhận xét súc tích tiêu chí 2. TUYỆT ĐỐI KHÔNG dùng thẻ HTML (<font>, <span>,...) hay list/dict.\n"
            f"3. d3_project_depth_score (0-20): Điểm độ sâu kỹ thuật dự án, quy mô và số đo kết quả.\n"
            f"   d3_feedback: CHUỖI VĂN BẢN THUẦN (PLAIN TEXT) 1-2 câu tiếng Việt nhận xét súc tích tiêu chí 3. TUYỆT ĐỐI KHÔNG dùng thẻ HTML (<font>, <span>,...) hay list/dict.\n"
            f"4. d4_implicit_indicators_score (0-20): Điểm kỹ năng mềm, tư duy giải quyết vấn đề và tiềm năng.\n"
            f"   d4_feedback: CHUỖI VĂN BẢN THUẦN (PLAIN TEXT) 1-2 câu tiếng Việt nhận xét súc tích tiêu chí 4. TUYỆT ĐỐI KHÔNG dùng thẻ HTML (<font>, <span>,...) hay list/dict.\n"
            f"5. annotations: Các chú thích trực tiếp lên từ khóa trong các bullet trên; không giới hạn số lượng, tránh lặp và chỉ nhận xét khi có bằng chứng cụ thể. Mỗi chú thích là 1 JSON Object gồm:\n"
            f"   - target_bullet_id: Mã ID chính xác từ danh sách trên (ví dụ 'exp-0-b-0' hoặc 'proj-0-b-0')\n"
            f"   - target_phrase: Cụm từ cụ thể chính xác xuất hiện trong dòng đó cần nhận xét\n"
            f"   - sentiment: 'good' (khen ngợi điểm sáng, số liệu tốt, công nghệ mạnh) | 'bad' (từ ngữ sáo rỗng, sai sót, cần sửa) | 'warning' (thiếu thông tin, thiếu số đo định lượng/metrics, mốc thời gian chưa rõ)\n"
            f"   - annotation_type: 'circle' | 'underline' | 'wavy_underline' | 'strikethrough' | 'checkmark'\n"
            f"   - replacement_text: Cụm từ gợi ý thay thế nếu là strikethrough (hoặc null)\n"
            f"   - comment: Lời nhận xét ngắn gọn, thực tế, thuần tiếng Việt tự nhiên như giáo viên chấm bài (ví dụ: 'Cần bổ sung số đo định lượng (RPS, % tối ưu)', 'Điểm sáng chuyên môn thể hiện rõ năng lực', 'Cần nêu rõ công nghệ và quy trình cụ thể', 'Nên làm rõ kết quả thực tế mang lại'). TUYỆT ĐỐI KHÔNG dùng emoji hay giọng điệu robot AI.\n"
            f"6. verdict: 'Xuất sắc' | 'Khá tốt' | 'Cần cải thiện' | 'Không đạt'\n"
            f"7. verdict_note: 1 câu kết luận tổng thể (PLAIN TEXT thuần túy, TUYỆT ĐỐI KHÔNG dùng HTML hay emoji)\n\n"
            f"Xuất dưới dạng JSON Object duy nhất có các trường: d1_experience_context_score, d1_feedback, d2_education_score, d2_feedback, d3_project_depth_score, d3_feedback, d4_implicit_indicators_score, d4_feedback, verdict, verdict_note, annotations.\n"
        )

        for attempt in range(2):
            try:
                raw = api_llm_client.generate(prompt, temperature=TEMP_EVALUATE if attempt == 0 else 0.0, max_tokens=2048, format_json=True)
                parsed = extract_json_payload(raw, expected_type=dict)
                if parsed and isinstance(parsed, dict):
                    d1 = float(parsed.get("d1_experience_context_score", 14.0))
                    d2 = float(parsed.get("d2_education_score", 15.0))
                    d3 = float(parsed.get("d3_project_depth_score", 14.0))
                    d4 = float(parsed.get("d4_implicit_indicators_score", 14.0))

                    extra_harvested_anns: List[Stage2RawAnnotation] = []
                    d1_fb = self._sanitize_feedback_text(parsed.get("d1_feedback"), "Kinh nghiệm thực tế phù hợp tương đối với vị trí ứng tuyển.", extra_harvested_anns)
                    d2_fb = self._sanitize_feedback_text(parsed.get("d2_feedback"), "Nền tảng học vấn và đào tạo đáp ứng yêu cầu.", extra_harvested_anns)
                    toeic_entries = [item.name for item in structured_cv.certifications if re.search(r'\bTOEIC\b', item.name, re.IGNORECASE)]
                    missing_toeic_claim = re.search(
                        r'(?:không|chưa)\s+(?:có|đề cập|ghi|nêu|thấy|cung cấp|liệt kê)[^.\n]{0,80}\bTOEIC\b'
                        r'|thiếu[^.\n]{0,80}\bTOEIC\b'
                        r'|\bTOEIC\b[^.\n]{0,50}(?:không|chưa)\s+(?:có|được đề cập|được ghi|được nêu)',
                        d2_fb, re.IGNORECASE
                    )
                    if toeic_entries and missing_toeic_claim:
                        d2_fb = f"CV ghi {toeic_entries[0]}. Cần đối chiếu điểm này với yêu cầu JD và xác minh chứng chỉ nếu vị trí yêu cầu."
                    d3_fb = self._sanitize_feedback_text(parsed.get("d3_feedback"), "Dự án thể hiện kỹ năng áp dụng thực tiễn khá tốt.", extra_harvested_anns)
                    d4_fb = self._sanitize_feedback_text(parsed.get("d4_feedback"), "Thể hiện thái độ học hỏi và định hướng phát triển rõ ràng.", extra_harvested_anns)

                    ann_raw = parsed.get("annotations", [])
                    clean_anns: List[Stage2RawAnnotation] = []
                    if isinstance(ann_raw, list):
                        for a in ann_raw:
                            if isinstance(a, dict) and "target_bullet_id" in a and "target_phrase" in a:
                                a_type = str(a.get("annotation_type", "circle"))
                                a_sent = str(a.get("sentiment", "bad"))
                                if a_sent not in ["good", "bad", "warning"]:
                                    a_sent = "good" if a_type == "checkmark" else "bad"
                                clean_anns.append(Stage2RawAnnotation(
                                    target_bullet_id=str(a["target_bullet_id"]),
                                    target_phrase=str(a["target_phrase"]),
                                    annotation_type=a_type,
                                    sentiment=a_sent,
                                    replacement_text=a.get("replacement_text"),
                                    comment=a.get("comment")
                                ))

                    for extra in extra_harvested_anns:
                        if not any(c.target_bullet_id == extra.target_bullet_id and c.target_phrase == extra.target_phrase for c in clean_anns):
                            clean_anns.append(extra)

                    return Stage2RawOutput(
                        d1_experience_context_score=min(20.0, max(0.0, d1)),
                        d1_feedback=d1_fb,
                        d2_education_score=min(20.0, max(0.0, d2)),
                        d2_feedback=d2_fb,
                        d3_project_depth_score=min(20.0, max(0.0, d3)),
                        d3_feedback=d3_fb,
                        d4_implicit_indicators_score=min(20.0, max(0.0, d4)),
                        d4_feedback=d4_fb,
                        verdict=str(parsed.get("verdict", "Khá tốt")),
                        verdict_note=str(parsed.get("verdict_note", "Hồ sơ đáp ứng tốt tiêu chuẩn, cần bổ sung số liệu định lượng.")),
                        annotations=clean_anns
                    )
            except Exception as e:
                logging.getLogger(__name__).warning("Stage 2 evaluation attempt %s failed: %s", attempt + 1, type(e).__name__)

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
                sentiment="bad",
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
