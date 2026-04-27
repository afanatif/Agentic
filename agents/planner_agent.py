"""
PlannerAgent: produces exactly ONE next planning step.

Deliberately stateless and condition-agnostic. The orchestrator decides whether
to call generate_step or generate_step_with_feedback; the planner just plans.
"""

from __future__ import annotations

from typing import List

import config
from agents._llm_client import get_client, call_model


PLANNER_SYSTEM_PROMPT = """You are a medical appointment planning agent for the MediPlan system.

Your ONLY job is to generate exactly ONE next planning step for a patient's care coordination task.

Strict output rules:
- Output exactly ONE step, not a list, not multiple steps.
- Make the step concrete and actionable (specify hospital / clinic, department, procedure, date, and time whenever possible).
- Include an estimated cost in PKR (e.g. "Rs. 4,500") whenever the step incurs a cost.
- Include an estimated time required (e.g. "takes 1 day", "2-hour appointment") where applicable.
- Do NOT summarize previous steps. Do NOT plan ahead beyond one step.
- Do NOT output JSON, bullet points, numbering, or explanations. Output only the step as a single sentence or short paragraph.
- If you believe the plan is fully complete, output a single short sentence containing the phrase "plan complete" and nothing else.
"""


class PlannerAgent:
    def __init__(self):
        self.client = get_client()

    # ------------------------------------------------------------------
    def _history_block(self, verified_history: List[str]) -> str:
        if not verified_history:
            return "(no steps verified yet)"
        lines = []
        for i, s in enumerate(verified_history, start=1):
            lines.append(f"Step {i}: {s}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def generate_step(
        self,
        task_goal: str,
        verified_history: List[str],
        step_number: int,
    ) -> str:
        user_prompt = (
            f"TASK GOAL:\n{task_goal}\n\n"
            f"VERIFIED STEPS SO FAR:\n{self._history_block(verified_history)}\n\n"
            f"Now generate EXACTLY ONE next step (this is step #{step_number}). "
            f"If you believe the plan is already complete given the verified steps, "
            f"output a single short sentence containing 'plan complete'."
        )
        return call_model(
            self.client,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=config.PLANNER_TEMPERATURE,
            max_tokens=config.PLANNER_MAX_TOKENS,
        )

    # ------------------------------------------------------------------
    def generate_step_with_feedback(
        self,
        task_goal: str,
        verified_history: List[str],
        step_number: int,
        feedback: str,
    ) -> str:
        user_prompt = (
            f"TASK GOAL:\n{task_goal}\n\n"
            f"VERIFIED STEPS SO FAR:\n{self._history_block(verified_history)}\n\n"
            f"Your previous attempt at step #{step_number} was rejected.\n"
            f"FEEDBACK FROM REVIEWER:\n{feedback}\n\n"
            f"Generate a REVISED step #{step_number} that addresses the feedback. "
            f"Remember: output exactly ONE step, concrete and actionable, with cost in PKR and time estimate where applicable."
        )
        return call_model(
            self.client,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=config.PLANNER_TEMPERATURE,
            max_tokens=config.PLANNER_MAX_TOKENS,
        )
