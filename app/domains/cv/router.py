from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional
from app.common.doc_parser import doc_parser
from app.domains.cv.schemas import CvRateResponse, CvParseResponse
from app.domains.cv.grader import cv_grader
from app.common.config import settings

# Router for CV evaluation and parsing
cv_router = APIRouter(tags=["CV Analysis & Rating"])

@cv_router.post("/evaluate/cv", response_model=CvRateResponse)
@cv_router.post("/cv/rate", response_model=CvRateResponse, include_in_schema=False)
def evaluate_cv(
    file: UploadFile = File(...),
    target_role: str = Form(default="Software Engineer"),
    job_description: Optional[str] = Form(default=None)
):
    """
    Đánh giá CV tự động (End-to-End Rate CV):
    - Microsoft MarkItDown chuyển PDF/DOCX thành Markdown.
    - MiniLM BERT đối sánh danh sách Skills với JD (40% điểm Hard Skill).
    - Cloud LLM API đánh giá chiều sâu kinh nghiệm/dự án (60% điểm) và sinh chú thích bút đỏ Rough.js.
    """
    try:
        filename = file.filename or "cv_upload.pdf"
        file_bytes = file.file.read(settings.MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > settings.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "CV exceeds the 10 MB upload limit")
        res = cv_grader.rate_cv(
            file_bytes=file_bytes,
            filename=filename,
            target_role=target_role,
            job_description=job_description
        )
        return res
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi trong quá trình chấm điểm CV: {str(e)}")


@cv_router.post("/mock-interview/parse-cv", response_model=CvParseResponse)
@cv_router.post("/cv/parse", response_model=CvParseResponse, include_in_schema=False)
def parse_cv_to_markdown(file: UploadFile = File(...)):
    """
    Nhận file CV (PDF hoặc DOCX) và chuyển đổi sang định dạng Markdown
    bằng Microsoft MarkItDown — giúp LLM hiểu cấu trúc CV tốt hơn.
    """
    try:
        filename = file.filename or "upload"
        file_bytes = file.file.read(settings.MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > settings.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "CV exceeds the 10 MB upload limit")
        markdown_text = doc_parser.parse_bytes_to_markdown(file_bytes, filename)
        return CvParseResponse(status="success", markdown_text=markdown_text)
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as e:
        return CvParseResponse(status="error", markdown_text=None, message=str(e))
    except Exception as e:
        print(f"[Parse CV Error] {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi không xác định khi phân tích CV: {str(e)}")
