import json
import re
from typing import Optional, Any

def _find_balanced(text: str, start_char: str, end_char: str) -> Optional[str]:
    """Find the first balanced pair of start_char/end_char in text."""
    start = text.find(start_char)
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == start_char:
            depth += 1
        elif text[i] == end_char:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json_payload(raw_text: str, expected_type: type = dict) -> Any:
    """
    Sanitizes LLM outputs by removing Markdown code fences (```json ... ```)
    and parsing valid JSON objects or arrays. Handles inline comments gracefully.
    """
    if not raw_text or not raw_text.strip():
        return None

    clean_text = raw_text.strip()

    try:
        parsed = json.loads(clean_text)
        if isinstance(parsed, expected_type):
            return parsed
    except Exception:
        pass

    if "```" in clean_text:
        pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
        match = re.search(pattern, clean_text, re.IGNORECASE)
        if match:
            clean_text = match.group(1).strip()

    # Strip inline Javascript-style comments (// ...)
    clean_no_comments = re.sub(r'//.*', '', clean_text)
    try:
        parsed = json.loads(clean_no_comments)
        if isinstance(parsed, expected_type):
            return parsed
    except Exception:
        pass

    start_char = "{" if expected_type is dict else "["
    end_char = "}" if expected_type is dict else "]"

    json_str = _find_balanced(clean_no_comments, start_char, end_char)
    if json_str:
        try:
            return json.loads(json_str)
        except Exception as e:
            print(f"[JSON Extraction Warning] Failed to parse extracted substring: {e}")

    return None
