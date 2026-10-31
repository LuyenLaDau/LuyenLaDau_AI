"""Reject missing, non-finite and out-of-range model scores instead of inventing values."""
import math

def checked_score(value, maximum=100.0):
    if isinstance(value, bool):
        raise ValueError("A score must be numeric")
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= maximum:
        raise ValueError("AI score is outside its allowed range")
    return score
