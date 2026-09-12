"""
Shared rating resolution functions.
"""
from typing import Dict, Tuple, Union

def resolve_rating(
    score: float,
    table: Union[Dict[Tuple[float, float], str], list]
) -> str:
    """
    Resolve a score to a rating label using either the old tuple format or new floor-based format.

    Args:
        score: The score to resolve (0-100 for comprehensive, 0-1 for scenarios)
        table: Either the old dict with (low, high) tuples or new list of (floor, label) tuples

    Returns:
        str: The rating label
    """
    score_val = max(0.0, min(100.0, float(score)))

    # Handle new floor-based format (list of tuples)
    if isinstance(table, list):
        # Sort by floor descending (highest first)
        sorted_table = sorted(table, key=lambda x: x[0], reverse=True)
        for floor, label in sorted_table:
            if score_val >= floor:
                return label
        # Should never reach here if 0.0 floor exists
        return table[-1][1] if table else "Unknown"

    # Handle old format (dict with (low, high) tuples)
    for (low, high), label in table.items():
        if low <= score_val <= high:
            return label
    return "Unknown"


def resolve_rating_floor_based(score: float, floor_table: list) -> str:
    """
    Resolve a score to a rating label using floor-based table (preferred format).

    Args:
        score: The score to resolve
        floor_table: List of (floor, label) tuples, sorted will be applied internally

    Returns:
        str: The rating label
    """
    return resolve_rating(score, floor_table)