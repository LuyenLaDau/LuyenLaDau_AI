"""
Backward-compatibility proxy for interview router.
"""
from fastapi import APIRouter
from app.domains.interview.router import interview_router
from app.domains.cv.router import cv_router

router = APIRouter()
router.include_router(interview_router)
router.include_router(cv_router)

__all__ = ["router"]
