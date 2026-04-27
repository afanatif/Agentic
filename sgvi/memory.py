"""
PlanMemory: the shared state container for a single orchestrator run.

Holds the list of verified steps (with rollback snapshots) and the real-time
metrics dict that every component updates as events happen. The evaluator
reads from get_metrics() at the end of a run; no post-hoc computation.
"""

from __future__ import annotations

from typing import List, Dict, Any


class PlanMemory:
    def __init__(self, condition: str = "A"):
        self.condition: str = condition
        self._verified_steps: List[str] = []
        # Rollback snapshots: parallel list of deep copies after each add.
        self._snapshots: List[List[str]] = []

        self.metrics: Dict[str, int] = {
            "steps_generated": 0,
            "steps_failed": 0,
            "retries_total": 0,
            "fast_passes": 0,
            "deep_verifications": 0,
            "standard_verifications": 0,
            "group_checks_run": 0,
            "group_violations_found": 0,
            "critic_calls": 0,
            "critic_rejections": 0,
            "rollbacks": 0,
        }

    # -- Step management ---------------------------------------------------
    def add_verified_step(self, step_string: str) -> None:
        self._verified_steps.append(step_string)
        # Snapshot AFTER adding so rollback_to(n) restores the state that
        # existed when exactly n steps were verified.
        self._snapshots.append(list(self._verified_steps))

    def get_verified_steps(self) -> List[str]:
        return list(self._verified_steps)

    def get_step_count(self) -> int:
        return len(self._verified_steps)

    def rollback_to(self, step_count: int) -> None:
        """Remove all steps after index step_count, keeping the first step_count steps."""
        if step_count < 0:
            step_count = 0
        if step_count >= len(self._verified_steps):
            return
        self._verified_steps = self._verified_steps[:step_count]
        self._snapshots = self._snapshots[:step_count]

    # -- Metrics -----------------------------------------------------------
    def increment_metric(self, key: str, amount: int = 1) -> None:
        if key not in self.metrics:
            # Defensive: if a component uses an unexpected key, register it.
            self.metrics[key] = 0
        self.metrics[key] += amount

    def get_metrics(self) -> Dict[str, Any]:
        return dict(self.metrics)
