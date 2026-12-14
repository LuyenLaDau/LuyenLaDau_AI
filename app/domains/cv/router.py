from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional
from starlette.concurrency import run_in_threadpool
import logging
from app.common.doc_parser import CvTextExtractionError, doc_parser
from app.domains.cv.schemas import CvRateResponse, CvParseResponse
from app.domains.cv.grader import cv_grader
from app.common.config import settings

# Router for CV evaluation and parsing
cv_router = APIRouter(tags=["CV Analysis & Rating"])
logger = logging.getLogger(__name__)


async def read_cv(file: UploadFile) -> bytes:
    limit = min(settings.MAX_UPLOAD_BYTES, doc_parser.MAX_FILE_BYTES)
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail="CV exceeds the 10 MiB limit")
    return content

@cv_router.post("/evaluate/cv", response_model=CvRateResponse)
@cv_router.post("/cv/rate", response_model=CvRateResponse, include_in_schema=False)
async def evaluate_cv(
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
        file_bytes = await read_cv(file)
        res = await run_in_threadpool(cv_grader.rate_cv,
            file_bytes=file_bytes,
            filename=filename,
            target_role=target_role,
            job_description=job_description
        )
        return res
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.error("CV evaluation failed: %s", type(e).__name__)
        raise HTTPException(status_code=503, detail="CV evaluation is unavailable") from e
    finally:
        await file.close()


@cv_router.post("/mock-interview/parse-cv", response_model=CvParseResponse)
@cv_router.post("/cv/parse", response_model=CvParseResponse, include_in_schema=False)
async def parse_cv_to_markdown(file: UploadFile = File(...)):
    """
    Nhận file CV (PDF hoặc DOCX) và chuyển đổi sang định dạng Markdown
    bằng Microsoft MarkItDown — giúp LLM hiểu cấu trúc CV tốt hơn.
    """
    try:
        filename = file.filename or "upload"
        file_bytes = await read_cv(file)
        markdown_text = await run_in_threadpool(doc_parser.parse_bytes_to_markdown, file_bytes, filename)
        return CvParseResponse(status="success", markdown_text=markdown_text)
    except ValueError as e:
        return CvParseResponse(status="error", markdown_text=None, message=str(e))
    except CvTextExtractionError:
        return CvParseResponse(status="error", markdown_text=None,
            message="CV không có văn bản đọc được. Vui lòng dùng PDF có thể chọn/sao chép chữ hoặc file DOCX.")
    except RuntimeError as e:
        logger.warning("CV parser rejected a document: %s", type(e).__name__)
        return CvParseResponse(status="error", markdown_text=None, message="CV cannot be parsed")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("CV parsing failed: %s", type(e).__name__)
        raise HTTPException(status_code=503, detail="CV parsing is unavailable") from e
    finally:
        await file.close()
