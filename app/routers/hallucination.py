"""
Backward-compatibility proxy for hallucination router.
"""
from app.domains.interview.router import hallucination_router as router

__all__ = ["router"]
