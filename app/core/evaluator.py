"""
Backward-compatibility proxy for app.domains.interview.evaluator.
"""
from app.domains.interview.evaluator import CompositeEvaluator, composite_evaluator

__all__ = ["CompositeEvaluator", "composite_evaluator"]
