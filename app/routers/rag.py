"""
Backward-compatibility proxy for rag router.
"""
from app.domains.interview.router import rag_router as router

__all__ = ["router"]
