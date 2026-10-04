"""
Backward-compatibility proxy for app.common.rating.
"""
from app.common.rating import resolve_rating, resolve_rating_floor_based

__all__ = ["resolve_rating", "resolve_rating_floor_based"]