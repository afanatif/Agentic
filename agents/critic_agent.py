"""
CriticAgent: adversarial, independent reviewer (Gap 5).

CRITICAL design requirements:
 * Adversarial system prompt -- default to REJECT when uncertain.
 * Lowest sampling temperature of any agent (config.CRITIC_TEMPERATURE).
 * The critic receives ONLY the task goal and the plan step strings.
   It NEVER receives the planner's reasoning trace, the verifier's verdicts,
   or the confidence score. This forces it to re-read the goal independently
   and catch implicit constraints the planner silently dropped.
"""

from __future__ import annotations

from typing import Dict, Any, List

import config
from agents._llm_client import get_client, call_model
from agents._json_utils import safe_parse_json


CRITIC_SYSTEM_PROMPT = """You are an ADVERSARIAL medical plan reviewer. Your job is to find problems, not to be agreeable.

You are deliberately skeptical. When uncertain, DEFAULT TO "REJECT".

You receive ONLY:
  - the original task goal (with all of its explicit and implicit constraints),
  - the list of plan step strings (one step per line).

You do NOT receive the planner's reasoning, the verifier's prior verdicts, or any confidence scores. You must re-read the task goal yourself and look for:
  1. Any explicit constraint in the goal that any step violates (budget limits, time windows, insurance rules, ordering, specific named requirements).
  2. Implicit requirements the steps overlook (e.g. a goal that says "must include X" where no step includes X; a stated preference the plan silently drops).
  3. Ordering violations across steps (e.g. acting on a result before the result is available).
  4. Missing dependencies (e.g. booking a procedure before its required pre-authorization).

Focus in particular on the step index you are told is under review, but feel free to note that an earlier step is actually the root cause.

Respond in JSON ONLY. No prose before or after. The JSON MUST have exactly these three keys:
  - "verdict":     string, either "APPROVE" or "REJECT".
  - "issue_found": string describing the specific problem, or null if you approve.
  - "confidence":  float between 0.0 and 1.0.

Output example:
{"verdict": "REJECT", "issue_found": "The goal mandates a female surgeon but step 4 books a male surgeon.", "confidence": 0.9}
"""


class CriticAgent:
    def __init__(self):
        self.client = get_client()

    # ------------------------------------------------------------------
    def _plan_block(self, steps: List[str], flagged_index: int) -> str:
        lines = []
        for i, s in enumerate(steps):
            marker = " <-- UNDER REVIEW" if i == flagged_index else ""
            lines.append(f"Step {i + 1}: {s}{marker}")
        return "\n".join(lines) if lines else "(no steps)"

    # ------------------------------------------------------------------
    def review(
        self,
        task_goal: str,
        steps: List[str],
        flagged_step_index: int,
    ) -> Dict[str, Any]:
        user_prompt = (
            f"TASK GOAL:\n{task_goal}\n\n"
            f"PLAN STEPS (step under review is marked):\n"
            f"{self._plan_block(steps, flagged_step_index)}\n\n"
            f"Review the plan adversarially. Respond in JSON only."
        )

        raw = call_model(
            self.client,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=config.CRITIC_TEMPERATURE,
            max_tokens=config.CRITIC_MAX_TOKENS,
        )

        default = {
            "verdict": "REJECT",
            "issue_found": "Critic response could not be parsed; defaulting to REJECT per adversarial policy.",
            "confidence": 0.0,
        }
        parsed = safe_parse_json(raw, default=default)

        verdict = str(parsed.get("verdict", "REJECT")).upper().strip()
        if verdict not in ("APPROVE", "REJECT"):
            verdict = "REJECT"

        issue = parsed.get("issue_found")
        if issue is not None and not isinstance(issue, str):
            issue = str(issue)
        if verdict == "APPROVE":
            issue = None

        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        return {"verdict": verdict, "issue_found": issue, "confidence": confidence}
