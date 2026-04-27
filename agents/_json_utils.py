"""
Defensive JSON parsing used by every agent that returns structured output.

All agents must wrap json.loads() in try/except per the project spec. This module
provides one implementation used by all of them so behavior stays consistent.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _strip_fences(text: str) -> str:
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _extract_first_json_object(text: str) -> str:
    """Return the substring from the first '{' to its matching '}'.
    Handles cases where the model prepends or appends prose despite instructions.
    """
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def safe_parse_json(text: str, default: Dict[str, Any]) -> Dict[str, Any]:
    """Parse JSON from a model response. On any failure, return a copy of default."""
    if not text:
        return dict(default)
    candidate = _strip_fences(text)
    candidate = _extract_first_json_object(candidate)
    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            return dict(default)
        return parsed
    except (json.JSONDecodeError, ValueError, TypeError):
        return dict(default)
