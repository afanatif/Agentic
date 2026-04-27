"""
VerifierAgent: step-level gate.

Implements Gap 1 (verification timing -- runs immediately AFTER each step,
BEFORE the orchestrator accepts it) and Gap 2 (by returning a step-local
verdict the orchestrator uses to regenerate only the failing step).

Also emits a continuous confidence score consumed by the confidence gate (Gap 3).
"""

from __future__ import annotations

from typing import Dict, Any, List

import config
from agents._llm_client import get_client, call_model
from agents._json_utils import safe_parse_json


VERIFIER_SYSTEM_PROMPT = """You are a medical plan step verifier.

Given the task goal, the verified step history, and a single candidate next step, evaluate whether the candidate step is:
  1. Logically consistent with the stated task goal and all of its constraints (budget, time window, insurance, ordering, etc.).
  2. Compatible with and non-redundant to the verified steps that precede it.
  3. Feasible and concrete (uses a real-sounding hospital/clinic/department, has a plausible cost and time estimate).

Respond in JSON ONLY. No prose before or after. The JSON MUST have exactly these three keys:
  - "verdict":    string, either "PASS" or "FAIL".
  - "confidence": float between 0.0 and 1.0 indicating how certain you are of your verdict.
  - "reason":     exactly one sentence stating the decisive reason.

Output example:
{"verdict": "PASS", "confidence": 0.87, "reason": "The step respects the ordering constraint and fits remaining budget."}
"""

VERIFIER_STRICT_SUFFIX = """

STRICT MODE: You indicated uncertainty on a prior pass. Re-read the task goal carefully, especially any explicit numerical limits (budget, days, counts) or named constraints. Apply a HIGHER bar: when in doubt, return FAIL. The goal is to intercept subtle inconsistencies that an ordinary review would miss."""


class VerifierAgent:
    def __init__(self):
        self.client = get_client()

    # ------------------------------------------------------------------
    def _history_block(self, verified_history: List[str]) -> str:
        if not verified_history:
            return "(no steps verified yet)"
        return "\n".join(f"Step {i}: {s}" for i, s in enumerate(verified_history, start=1))

    # ------------------------------------------------------------------
    def verify(
        self,
        task_goal: str,
        verified_history: List[str],
        candidate_step: str,
        expanded_context: bool = False,
    ) -> Dict[str, Any]:
        system_prompt = VERIFIER_SYSTEM_PROMPT
        if expanded_context:
            system_prompt = system_prompt + VERIFIER_STRICT_SUFFIX

        user_prompt = (
            f"TASK GOAL:\n{task_goal}\n\n"
            f"VERIFIED STEPS SO FAR:\n{self._history_block(verified_history)}\n\n"
            f"CANDIDATE NEXT STEP:\n{candidate_step}\n\n"
            f"Evaluate the candidate step. Respond in JSON only."
        )

        raw = call_model(
            self.client,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=config.VERIFIER_TEMPERATURE,
            max_tokens=config.VERIFIER_MAX_TOKENS,
        )

        default = {"verdict": "FAIL", "confidence": 0.0, "reason": "Verifier response could not be parsed."}
        parsed = safe_parse_json(raw, default=default)

        # Normalize types so downstream code never has to guess.
        verdict = str(parsed.get("verdict", "FAIL")).upper().strip()
        if verdict not in ("PASS", "FAIL"):
            verdict = "FAIL"

        try:
            confidence = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        reason = parsed.get("reason") or "No reason provided."
        if not isinstance(reason, str):
            reason = str(reason)

        return {"verdict": verdict, "confidence": confidence, "reason": reason}
