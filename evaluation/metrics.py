"""
Aggregate metrics over a list of run results.

A "result" is the dict returned by SGVIOrchestrator.run() (or the baseline).
It must contain at least:
    result["success"]     : bool
    result["metrics"]     : dict (as produced by PlanMemory.get_metrics())
    result["condition"]   : "A" | "B" | "C" | "D"
    result["task_goal"]   : str
    result["case_id"]     : str   (added by the evaluator when storing)

All functions tolerate zero-length or zero-denominator inputs by returning 0.0.
"""

from __future__ import annotations

from typing import List, Dict, Any


def _safe_div(n: float, d: float) -> float:
    return (n / d) if d else 0.0


def task_success_rate(results: List[Dict[str, Any]]) -> float:
    if not results:
        return 0.0
    n_success = sum(1 for r in results if r.get("success"))
    return _safe_div(n_success, len(results))


def average_fast_pass_rate(results: List[Dict[str, Any]]) -> float:
    if not results:
        return 0.0
    ratios = []
    for r in results:
        m = r.get("metrics", {})
        ratios.append(_safe_div(m.get("fast_passes", 0), m.get("steps_generated", 0)))
    return _safe_div(sum(ratios), len(ratios))


def average_verifier_call_rate(results: List[Dict[str, Any]]) -> float:
    """Average of (standard + deep) verifier calls per generated step across runs.
    Fast-passes are not counted as "verifier calls" at inference time.
    """
    if not results:
        return 0.0
    ratios = []
    for r in results:
        m = r.get("metrics", {})
        calls = m.get("standard_verifications", 0) + m.get("deep_verifications", 0)
        ratios.append(_safe_div(calls, m.get("steps_generated", 0)))
    return _safe_div(sum(ratios), len(ratios))


def average_retry_rate(results: List[Dict[str, Any]]) -> float:
    if not results:
        return 0.0
    ratios = []
    for r in results:
        m = r.get("metrics", {})
        ratios.append(_safe_div(m.get("retries_total", 0), m.get("steps_generated", 0)))
    return _safe_div(sum(ratios), len(ratios))


def _filter_by_gap(
    results: List[Dict[str, Any]],
    test_cases: List[Dict[str, Any]],
    gap: int,
) -> List[Dict[str, Any]]:
    gap_case_ids = {c["id"] for c in test_cases if gap in c.get("requires_gap", [])}
    return [r for r in results if r.get("case_id") in gap_case_ids]


def group_violation_detection_rate(
    results: List[Dict[str, Any]],
    test_cases: List[Dict[str, Any]],
) -> float:
    targeted = _filter_by_gap(results, test_cases, gap=4)
    if not targeted:
        return 0.0
    caught = sum(1 for r in targeted if r.get("metrics", {}).get("group_violations_found", 0) > 0)
    return _safe_div(caught, len(targeted))


def critic_catch_rate(
    results: List[Dict[str, Any]],
    test_cases: List[Dict[str, Any]],
) -> float:
    targeted = _filter_by_gap(results, test_cases, gap=5)
    if not targeted:
        return 0.0
    caught = sum(1 for r in targeted if r.get("metrics", {}).get("critic_rejections", 0) > 0)
    return _safe_div(caught, len(targeted))


def success_rate_by_difficulty(
    results: List[Dict[str, Any]],
    test_cases: List[Dict[str, Any]],
) -> Dict[str, float]:
    case_difficulty = {c["id"]: c["difficulty"] for c in test_cases}
    buckets: Dict[str, List[bool]] = {"easy": [], "medium": [], "hard": []}
    for r in results:
        d = case_difficulty.get(r.get("case_id"))
        if d in buckets:
            buckets[d].append(bool(r.get("success")))
    return {
        d: _safe_div(sum(1 for x in lst if x), len(lst))
        for d, lst in buckets.items()
    }
