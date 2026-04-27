"""
GroupChecker: group-level coherence verifier (Gap 4).

Runs over a WINDOW of recent steps (size K = config.GROUP_CHECK_INTERVAL).
Its job is to detect errors that are invisible to any single-step check --
for example, each step spending a valid amount but the window's cumulative
spend exceeding the stated budget.

Violation types the prompt teaches the model to detect:
  - "budget_accumulation":   cumulative cost across window exceeds the goal's limit
  - "temporal_conflict":     two steps imply incompatible times/dates
  - "double_booking":        same time slot booked for two procedures
  - "missing_dependency":    a step relies on something the prior steps did not establish
  - "precondition_drift":    later step assumes a condition contradicted by an earlier step
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

import config
from agents._llm_client import get_client, call_model
from agents._json_utils import safe_parse_json


GROUP_CHECKER_SYSTEM_PROMPT = """You are a group-coherence checker for medical appointment plans.

You receive:
  - the original task goal (with all of its constraints),
  - a WINDOW of recent plan steps (typically 3 consecutive steps),
  - the 1-indexed position where the window starts inside the overall plan.

Your job: look at the WINDOW AS A WHOLE, not one step at a time. Detect errors that no single-step inspection can see. Specifically check for:
  1. budget_accumulation    - individually valid costs that together exceed the goal's budget.
  2. temporal_conflict      - steps that together imply incompatible dates/times.
  3. double_booking         - the same time slot used for two different procedures.
  4. missing_dependency     - a step requires an output (e.g. lab result, referral, pre-auth) that earlier window steps did not produce in time.
  5. precondition_drift     - a later step assumes a condition that an earlier step already changed or invalidated.

Respond in JSON ONLY. No prose. The JSON MUST have exactly these four keys:
  - "coherent":                  bool, true if no violation is found.
  - "violation_type":            one of "budget_accumulation", "temporal_conflict", "double_booking", "missing_dependency", "precondition_drift", or null when coherent is true.
  - "earliest_implicated_step":  1-indexed integer pointing at the step where the fix should start, or null when coherent is true. Prefer pointing at the earliest step that must be redone.
  - "explanation":               exactly one sentence.

Output example (violation found):
{"coherent": false, "violation_type": "budget_accumulation", "earliest_implicated_step": 3, "explanation": "Steps 3-5 spend a combined Rs. 21,500 which exceeds the Rs. 20,000 cap stated in the goal."}

Output example (coherent):
{"coherent": true, "violation_type": null, "earliest_implicated_step": null, "explanation": "All three steps fit within budget, time window, and dependency order."}
"""


class GroupChecker:
    def __init__(self):
        self.client = get_client()

    # ------------------------------------------------------------------
    def _window_block(self, step_window: List[str], window_start_index: int) -> str:
        lines = []
        for offset, s in enumerate(step_window):
            lines.append(f"Step {window_start_index + offset}: {s}")
        return "\n".join(lines) if lines else "(empty window)"

    # ------------------------------------------------------------------
    def check(
        self,
        task_goal: str,
        step_window: List[str],
        window_start_index: int,
    ) -> Dict[str, Any]:
        user_prompt = (
            f"TASK GOAL:\n{task_goal}\n\n"
            f"WINDOW START INDEX (1-indexed): {window_start_index}\n\n"
            f"STEP WINDOW:\n{self._window_block(step_window, window_start_index)}\n\n"
            f"Analyze the window as a whole. Respond in JSON only."
        )

        raw = call_model(
            self.client,
            system_prompt=GROUP_CHECKER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=config.GROUP_CHECKER_TEMPERATURE,
            max_tokens=config.GROUP_CHECKER_MAX_TOKENS,
        )

        default = {
            "coherent": True,
            "violation_type": None,
            "earliest_implicated_step": None,
            "explanation": "Group checker response could not be parsed; defaulting to coherent=True.",
        }
        parsed = safe_parse_json(raw, default=default)

        # Normalize each field.
        coherent = parsed.get("coherent", True)
        if not isinstance(coherent, bool):
            coherent = str(coherent).strip().lower() in ("true", "yes", "1")

        valid_types = {
            "budget_accumulation",
            "temporal_conflict",
            "double_booking",
            "missing_dependency",
            "precondition_drift",
        }
        violation_type: Optional[str] = parsed.get("violation_type")
        if violation_type is not None:
            violation_type = str(violation_type).strip().lower()
            if violation_type not in valid_types:
                violation_type = None
        if coherent:
            violation_type = None

        earliest = parsed.get("earliest_implicated_step")
        if earliest is not None:
            try:
                earliest = int(earliest)
                if earliest < 1:
                    earliest = None
            except (TypeError, ValueError):
                earliest = None
        if coherent:
            earliest = None

        explanation = parsed.get("explanation") or "No explanation provided."
        if not isinstance(explanation, str):
            explanation = str(explanation)

        return {
            "coherent": coherent,
            "violation_type": violation_type,
            "earliest_implicated_step": earliest,
            "explanation": explanation,
        }
