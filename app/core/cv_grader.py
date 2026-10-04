"""
Backward-compatibility proxy for app.domains.cv.grader.
"""
from app.domains.cv.grader import (
    CvGrader,
    cv_grader,
    Stage1RawOutput,
    Stage2RawAnnotation,
    Stage2RawOutput
)

__all__ = [
    "CvGrader",
    "cv_grader",
    "Stage1RawOutput",
    "Stage2RawAnnotation",
    "Stage2RawOutput"
]
