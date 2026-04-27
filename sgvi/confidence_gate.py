"""
Confidence gate (Gap 3).

Maps a continuous confidence score to one of three routing decisions:
  - "fast_pass": very confident -> skip deep verification entirely.
  - "deep":      low confidence -> re-run verification with expanded context.
  - "standard":  middle band    -> accept the verifier's original verdict.

Thresholds come exclusively from config.
"""

from __future__ import annotations

import config


def route(confidence: float) -> str:
    """Return 'fast_pass', 'standard', or 'deep' based on a confidence score."""
    try:
        c = float(confidence)
    except (TypeError, ValueError):
        c = 0.0
    c = max(0.0, min(1.0, c))

    if c >= config.CONFIDENCE_PASS_THRESHOLD:
        return "fast_pass"
    if c < config.CONFIDENCE_FLAG_THRESHOLD:
        return "deep"
    return "standard"
