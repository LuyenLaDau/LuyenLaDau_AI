"""Extract JSON without treating URL strings or quoted brackets as syntax."""
import json
import re
from typing import Any


def extract_json_payload(raw_text: str, expected_type: type = dict) -> Any:
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    candidates = [text]
    if fence:
        candidates.insert(0, fence.group(1).strip())
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, expected_type):
                return value
        except (ValueError, TypeError):
            pass
        opening = "{" if expected_type is dict else "["
        for position, char in enumerate(candidate):
            if char != opening:
                continue
            try:
                value, _ = decoder.raw_decode(candidate, position)
                if isinstance(value, expected_type):
                    return value
            except ValueError:
                continue
    return None
