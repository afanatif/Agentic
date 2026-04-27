"""
Baseline runner for Condition A -- no verification at all.

Purely sequential generation: planner produces each step, the step is accepted
without checking, and the final plan is returned. This is the control condition
against which SGVI's value is measured.

Usage (standalone):
    python -m baselines.no_verification TC03
"""

from __future__ import annotations

import sys
from typing import Dict, Any

import config
from agents.planner_agent import PlannerAgent
from sgvi.memory import PlanMemory
from evaluation.test_cases import get_case


def _is_complete(step: str) -> bool:
    low = step.lower()
    return any(kw in low for kw in config.COMPLETION_KEYWORDS)


def run_no_verification(task_goal: str, max_steps: int = config.MAX_STEPS) -> Dict[str, Any]:
    planner = PlannerAgent()
    memory = PlanMemory(condition="A")

    step_number = 1
    while step_number <= max_steps:
        candidate = planner.generate_step(
            task_goal=task_goal,
            verified_history=memory.get_verified_steps(),
            step_number=step_number,
        )
        memory.increment_metric("steps_generated")
        memory.add_verified_step(candidate)

        if _is_complete(candidate):
            break
        step_number += 1

    return {
        "condition": "A",
        "task_goal": task_goal,
        "plan": memory.get_verified_steps(),
        "success": True,  # Condition A has no internal failure signal; evaluator judges externally.
        "metrics": memory.get_metrics(),
    }


def _print_annotated(case: Dict[str, Any], result: Dict[str, Any]) -> None:
    print("=" * 78)
    print(f"Condition A (No Verification) -- {case['id']} ({case['difficulty']})")
    print("=" * 78)
    print(f"TASK: {case['task']}\n")
    print("GENERATED PLAN (no verification applied):")
    for i, step in enumerate(result["plan"], start=1):
        print(f"  [{i}] {step}")
    print()
    print("DESIGNED TRAP FOR THIS CASE:")
    print(f"  {case['known_trap']}")
    print()
    print("NOTE: Condition A produces this plan without any step-level check; any")
    print("      of the above steps may silently violate the known_trap. Compare")
    print("      to Conditions B/C/D to see where verification intercepts the error.")
    print("=" * 78)


def main(argv):
    if len(argv) < 2:
        print("Usage: python -m baselines.no_verification <TEST_CASE_ID>")
        sys.exit(2)
    case = get_case(argv[1])
    result = run_no_verification(case["task"])
    _print_annotated(case, result)


if __name__ == "__main__":
    main(sys.argv)
