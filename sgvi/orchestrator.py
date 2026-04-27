"""
SGVIOrchestrator -- the single entry point that executes a planning task
under one of the four ablation conditions (A/B/C/D).

Condition semantics:
    A: plain planner, no verification at all                (baseline)
    B: + step-level verifier gate after every step          (Gap 1, 2)
    C: + confidence-weighted routing (fast-pass / deep)     (Gap 3)
    D: + group coherence checker and adversarial critic     (Gap 4, 5)

Important: individual agents are condition-agnostic. All branching on
condition lives here. Every decision increments a metric on PlanMemory in
real time so the evaluator can read memory.get_metrics() at the end.

Note on the C-vs-D group-checker toggle: the project brief contains two
statements that disagree on whether the group checker fires for Condition C.
The ablation table, the Gap mapping, and "Result 4" all place the group
checker exclusively under Condition D, so we implement it as D-only.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

import config
from sgvi.memory import PlanMemory
from sgvi import confidence_gate
from agents.planner_agent import PlannerAgent
from agents.verifier_agent import VerifierAgent
from agents.critic_agent import CriticAgent
from agents.group_checker import GroupChecker


def _is_complete(step: str) -> bool:
    low = step.lower()
    return any(kw in low for kw in config.COMPLETION_KEYWORDS)


class SGVIOrchestrator:
    def __init__(
        self,
        task_goal: str,
        condition: str,
        max_steps: int = config.MAX_STEPS,
        verbose: bool = False,
    ):
        condition = condition.upper().strip()
        if condition not in ("A", "B", "C", "D"):
            raise ValueError(f"condition must be one of A, B, C, D (got {condition!r})")
        self.task_goal = task_goal
        self.condition = condition
        self.max_steps = max_steps
        self.verbose = verbose

        self.memory = PlanMemory(condition=condition)
        self.planner = PlannerAgent()
        # Components are always instantiated so the object shape is uniform, but
        # the run loop only invokes them when the condition allows.
        self.verifier = VerifierAgent()
        self.critic = CriticAgent()
        self.group_checker = GroupChecker()
        self.route = confidence_gate.route

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _log_section(self, title: str) -> None:
        if self.verbose:
            print("\n" + "-" * 72)
            print(title)
            print("-" * 72)

    # ------------------------------------------------------------------
    # Inner helpers used by run()
    # ------------------------------------------------------------------
    def _count_route_metric(self, route: str) -> None:
        if route == "fast_pass":
            self.memory.increment_metric("fast_passes")
        elif route == "deep":
            self.memory.increment_metric("deep_verifications")
        else:  # "standard"
            self.memory.increment_metric("standard_verifications")

    def _verify_with_routing(
        self,
        candidate: str,
    ) -> Dict[str, Any]:
        """For condition B/C/D: run a pre-screen verifier call, then possibly
        re-verify with expanded context for 'deep' routing.

        Returns a dict:
          {"verdict": "PASS"|"FAIL",
           "confidence": float,
           "reason": str,
           "route": "fast_pass"|"standard"|"deep"}
        """
        pre = self.verifier.verify(
            task_goal=self.task_goal,
            verified_history=self.memory.get_verified_steps(),
            candidate_step=candidate,
            expanded_context=False,
        )
        pre_confidence = pre["confidence"]

        if self.condition in ("C", "D"):
            route = self.route(pre_confidence)
        else:
            # Condition B: no gate -- every step uses the standard verifier verdict.
            route = "standard"

        self._log(
            f"   verifier pre-screen -> verdict={pre['verdict']} "
            f"confidence={pre_confidence:.2f} route={route}"
        )
        self._log(f"   reason: {pre['reason']}")

        if route == "fast_pass":
            # Fast-pass: accept the candidate without a deep check.
            return {
                "verdict": "PASS",
                "confidence": pre_confidence,
                "reason": pre["reason"],
                "route": "fast_pass",
            }

        if route == "deep":
            deep = self.verifier.verify(
                task_goal=self.task_goal,
                verified_history=self.memory.get_verified_steps(),
                candidate_step=candidate,
                expanded_context=True,
            )
            self._log(
                f"   deep re-verify -> verdict={deep['verdict']} "
                f"confidence={deep['confidence']:.2f}"
            )
            self._log(f"   deep reason: {deep['reason']}")
            return {
                "verdict": deep["verdict"],
                "confidence": deep["confidence"],
                "reason": deep["reason"],
                "route": "deep",
            }

        # standard
        return {
            "verdict": pre["verdict"],
            "confidence": pre_confidence,
            "reason": pre["reason"],
            "route": "standard",
        }

    def _attempt_step(self, step_number: int) -> Optional[Dict[str, Any]]:
        """Generate and validate one step slot (step_number). Retries inside
        up to MAX_RETRY_ATTEMPTS times on verifier FAIL or critic REJECT.

        Returns the accepted candidate dict on success, or None if the step
        could not be validated within the retry budget.

        Success dict: {"candidate": str, "route": str, "confidence": float}
        """
        candidate = self.planner.generate_step(
            task_goal=self.task_goal,
            verified_history=self.memory.get_verified_steps(),
            step_number=step_number,
        )
        self.memory.increment_metric("steps_generated")
        self._log(f"\n>> Step {step_number} candidate:")
        self._log(f"   {candidate}")

        # Condition A: accept unconditionally.
        if self.condition == "A":
            return {"candidate": candidate, "route": "none", "confidence": 1.0}

        attempts_left = config.MAX_RETRY_ATTEMPTS
        while True:
            result = self._verify_with_routing(candidate)
            self._count_route_metric(result["route"])

            if result["verdict"] == "FAIL":
                self.memory.increment_metric("steps_failed")
                self.memory.increment_metric("retries_total")
                attempts_left -= 1
                self._log(f"   FAIL (retries left: {attempts_left})")
                if attempts_left <= 0:
                    self._log("   retry budget exhausted for this step.")
                    return None
                candidate = self.planner.generate_step_with_feedback(
                    task_goal=self.task_goal,
                    verified_history=self.memory.get_verified_steps(),
                    step_number=step_number,
                    feedback=result["reason"],
                )
                self.memory.increment_metric("steps_generated")
                self._log(f"   regenerated candidate:\n   {candidate}")
                continue

            # PASS path
            # Condition D: escalate low-confidence PASS to the adversarial critic.
            if (
                self.condition == "D"
                and result["route"] != "fast_pass"
                and result["confidence"] < config.CRITIC_ESCALATION_THRESHOLD
            ):
                self.memory.increment_metric("critic_calls")
                steps_for_critic = self.memory.get_verified_steps() + [candidate]
                critic_result = self.critic.review(
                    task_goal=self.task_goal,
                    steps=steps_for_critic,
                    flagged_step_index=len(steps_for_critic) - 1,
                )
                self._log(
                    f"   CRITIC -> verdict={critic_result['verdict']} "
                    f"confidence={critic_result.get('confidence', 0.0):.2f}"
                )
                if critic_result.get("issue_found"):
                    self._log(f"   critic issue: {critic_result['issue_found']}")

                if critic_result["verdict"] == "REJECT":
                    self.memory.increment_metric("critic_rejections")
                    self.memory.increment_metric("retries_total")
                    attempts_left -= 1
                    if attempts_left <= 0:
                        self._log("   retry budget exhausted after critic rejection.")
                        return None
                    feedback = critic_result.get("issue_found") or \
                        "Adversarial reviewer rejected this step; revise to address hidden constraints."
                    candidate = self.planner.generate_step_with_feedback(
                        task_goal=self.task_goal,
                        verified_history=self.memory.get_verified_steps(),
                        step_number=step_number,
                        feedback=feedback,
                    )
                    self.memory.increment_metric("steps_generated")
                    self._log(f"   regenerated after critic rejection:\n   {candidate}")
                    continue

            # Accepted.
            return {
                "candidate": candidate,
                "route": result["route"],
                "confidence": result["confidence"],
            }

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        self._log_section(
            f"SGVIOrchestrator.run() | condition={self.condition} "
            f"| max_steps={self.max_steps}"
        )
        self._log(f"TASK: {self.task_goal}")

        step_number = 1
        success = True

        while step_number <= self.max_steps:
            accepted = self._attempt_step(step_number)
            if accepted is None:
                self._log(f"\n[!] Step {step_number} could not be validated. Marking task FAILED.")
                success = False
                break

            self.memory.add_verified_step(accepted["candidate"])

            # Group coherence check (Gap 4) -- Condition D only, every K steps.
            if (
                self.condition == "D"
                and self.memory.get_step_count() % config.GROUP_CHECK_INTERVAL == 0
            ):
                window_size = config.GROUP_CHECK_INTERVAL
                all_steps = self.memory.get_verified_steps()
                window_start_index = len(all_steps) - window_size + 1  # 1-indexed
                window = all_steps[-window_size:]
                self._log_section(
                    f"GROUP COHERENCE CHECK over steps "
                    f"{window_start_index}..{window_start_index + window_size - 1}"
                )
                group_result = self.group_checker.check(
                    task_goal=self.task_goal,
                    step_window=window,
                    window_start_index=window_start_index,
                )
                self.memory.increment_metric("group_checks_run")
                self._log(
                    f"   coherent={group_result['coherent']} "
                    f"violation_type={group_result['violation_type']} "
                    f"earliest_implicated_step={group_result['earliest_implicated_step']}"
                )
                self._log(f"   explanation: {group_result['explanation']}")

                if not group_result["coherent"]:
                    self.memory.increment_metric("group_violations_found")
                    self.memory.increment_metric("rollbacks")
                    earliest = group_result["earliest_implicated_step"]
                    if not isinstance(earliest, int) or earliest < 1:
                        earliest = window_start_index
                    earliest = max(1, min(earliest, len(all_steps)))
                    rollback_count = earliest - 1
                    self._log(
                        f"   -> rolling back to step_count={rollback_count}; "
                        f"resuming at step_number={earliest}"
                    )
                    self.memory.rollback_to(rollback_count)
                    step_number = earliest
                    continue

            # Completion check.
            if _is_complete(accepted["candidate"]):
                self._log(f"\n[OK] Planner signaled completion at step {step_number}.")
                break

            step_number += 1

        if step_number > self.max_steps and success:
            self._log(f"\n[!] Reached max_steps={self.max_steps} without explicit completion.")

        self._log_section("FINAL PLAN")
        for i, s in enumerate(self.memory.get_verified_steps(), start=1):
            self._log(f"  [{i}] {s}")
        self._log_section("METRICS")
        if self.verbose:
            for k, v in self.memory.get_metrics().items():
                print(f"  {k}: {v}")

        return {
            "plan": self.memory.get_verified_steps(),
            "success": success,
            "metrics": self.memory.get_metrics(),
            "condition": self.condition,
            "task_goal": self.task_goal,
        }
