"""
Backward-compatibility proxy for evaluate router.
"""
from fastapi import APIRouter
from app.domains.interview.router import evaluate_answer_router
from app.domains.cv.router import cv_router

router = APIRouter()
router.include_router(evaluate_answer_router)
router.include_router(cv_router)

__all__ = ["router"]
