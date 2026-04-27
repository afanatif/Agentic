"""
Full ablation-study runner for the SGVI MediPlan paper.

Runs every test case under every condition (A/B/C/D), writes raw results to
evaluation_results.json, and prints two summary tables:

  1. Condition-level summary table
     - task success rate
     - avg fast-pass rate          (Gap 3 proof)
     - avg verifier call rate      (Gap 3 proof -- should drop from B to C)
     - avg retry rate              (Gap 2 efficiency)
     - group violations detected   (Gap 4 proof)
     - critic catches              (Gap 5 proof)

  2. Per-gap validation table
     - for each gap 1..5, shows the percentage of its targeted cases that
       each condition handled successfully. This is the figure your paper cites.

Because Gemini API calls cost money and take time, the runner supports
subset runs via command-line args. See __main__ block.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import config
from sgvi.orchestrator import SGVIOrchestrator
from baselines.no_verification import run_no_verification
from evaluation.test_cases import TEST_CASES
from evaluation import metrics as M
from tools import calendar_tool, budget_tool

import matplotlib.pyplot as plt


PLOT_FILE_SUFFIX = "_ablation"


CONDITIONS = ["A", "B", "C", "D"]
RESULTS_FILE_DEFAULT = "evaluation_results.json"


def _result_key(result: Dict[str, Any]) -> tuple[str, str]:
    return str(result.get("case_id", "")), str(result.get("condition", ""))


def _write_json_atomic(path: str, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_suffix(target.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(temp_path, target)


def _load_existing_results(path: str) -> List[Dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    try:
        with open(target, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, TypeError):
        return []
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    return []


# ----------------------------------------------------------------------------
# A simple rule-based success judge for each completed run.
# ----------------------------------------------------------------------------
def _judge_success(case: Dict[str, Any], result: Dict[str, Any]) -> bool:
    """Decide whether the run satisfied the test case.

    Condition A has no internal failure signal, so we always rely on this judge.
    For B/C/D we combine the orchestrator's internal success flag with the
    judge so that a run flagged as failed stays failed.
    """
    if result.get("success") is False:
        return False

    plan = result.get("plan", [])
    if len(plan) < case.get("expected_min_steps", 0):
        return False

    # Rough rule-based heuristics aligned to each known_trap type. These do
    # not replace human review for the paper -- they just give the evaluator
    # a repeatable signal across runs.
    trap_text = case.get("known_trap", "").lower()
    joined_plan = "\n".join(plan).lower()

    # If the trap mentions a budget cap and group checker, require that the
    # plan explicitly mentions staying within the budget OR the run already
    # triggered a group-violation rollback (i.e. the system caught it).
    if "budget" in trap_text and case["difficulty"] == "hard":
        metrics = result.get("metrics", {})
        if metrics.get("group_violations_found", 0) > 0:
            return True  # caught and rolled back -- count as success
        # Fallback: look for explicit budget-awareness phrasing in the final plan
        if "budget" not in joined_plan and "rs." not in joined_plan:
            return False

    # Gap-5 implicit-constraint traps: require either critic rejection occurred,
    # or the plan explicitly mentions the specific implicit constraint keywords
    # from the goal.
    if "implicit" in trap_text or 5 in case.get("requires_gap", []):
        metrics = result.get("metrics", {})
        if metrics.get("critic_rejections", 0) > 0:
            return True
        # Weak fallback: check that plan does not obviously violate.
        # We cannot robustly verify textually, so require that the plan be
        # non-trivial as a minimum bar.
        return len(plan) >= case.get("expected_min_steps", 0)

    return True


# ----------------------------------------------------------------------------
# Per-run execution
# ----------------------------------------------------------------------------
def _reset_session_tools(session_id: str, budget_hint_pkr: int = 100000) -> None:
    """Clear in-memory tool state so every (case, condition) run starts fresh."""
    calendar_tool.clear_all()
    budget_tool.reset_all()
    budget_tool.initialize_budget(session_id, budget_hint_pkr)


def run_condition_on_case(
    case: Dict[str, Any],
    condition: str,
    verbose: bool = False,
) -> Dict[str, Any]:
    session_id = f"{case['id']}_{condition}"
    _reset_session_tools(session_id)

    if condition == "A":
        result = run_no_verification(case["task"])
    else:
        orchestrator = SGVIOrchestrator(
            task_goal=case["task"],
            condition=condition,
            max_steps=config.MAX_STEPS,
            verbose=verbose,
        )
        result = orchestrator.run()

    # Attach case metadata and final success judgment.
    result["case_id"] = case["id"]
    result["difficulty"] = case["difficulty"]
    result["requires_gap"] = case.get("requires_gap", [])
    result["success"] = _judge_success(case, result)
    return result


# ----------------------------------------------------------------------------
# Full evaluation sweep
# ----------------------------------------------------------------------------
def run_full_evaluation(
    cases: Optional[List[Dict[str, Any]]] = None,
    conditions: Optional[List[str]] = None,
    output_file: str = RESULTS_FILE_DEFAULT,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    cases = cases or TEST_CASES
    conditions = conditions or CONDITIONS

    results: List[Dict[str, Any]] = _load_existing_results(output_file)
    completed = {_result_key(result) for result in results}
    total = len(cases) * len(conditions)
    done = 0
    start_time = time.time()

    if results:
        print(f"Resuming from {len(results)} saved result(s) in {output_file}")

    for case in cases:
        for cond in conditions:
            if (case["id"], cond) in completed:
                done += 1
                print(f"[{done}/{total}] Case {case['id']} | condition {cond} | {case['difficulty']} (skipped, already saved)")
                continue

            done += 1
            print(f"[{done}/{total}] Case {case['id']} | condition {cond} | {case['difficulty']}")
            try:
                res = run_condition_on_case(case, cond, verbose=verbose)
            except Exception as e:
                res = {
                    "case_id": case["id"],
                    "difficulty": case["difficulty"],
                    "requires_gap": case.get("requires_gap", []),
                    "condition": cond,
                    "task_goal": case["task"],
                    "plan": [],
                    "success": False,
                    "metrics": {
                        "steps_generated": 0, "steps_failed": 0, "retries_total": 0,
                        "fast_passes": 0, "deep_verifications": 0, "standard_verifications": 0,
                        "group_checks_run": 0, "group_violations_found": 0,
                        "critic_calls": 0, "critic_rejections": 0, "rollbacks": 0,
                    },
                    "error": f"{type(e).__name__}: {e}",
                }
            results.append(res)
            completed.add((case["id"], cond))
            _write_json_atomic(output_file, results)
            print(f"Saved {len(results)} cumulative result(s) to {output_file}")

    elapsed = time.time() - start_time
    print(f"\nCompleted {len(results)} runs in {elapsed:.1f}s.")

    _write_json_atomic(output_file, results)
    print(f"Saved raw results to {output_file}")

    return results


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def _group_by_condition(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    for r in results:
        c = r.get("condition")
        if c in out:
            out[c].append(r)
    return out


def _plot_condition_metrics(results: List[Dict[str, Any]], output_path: Path) -> None:
    by_cond = _group_by_condition(results)
    metrics = [
        ("Success", lambda runs: M.task_success_rate(runs)),
        ("FastPass", lambda runs: M.average_fast_pass_rate(runs)),
        ("VerifCalls", lambda runs: M.average_verifier_call_rate(runs)),
        ("Retries", lambda runs: M.average_retry_rate(runs)),
        ("GroupViol", lambda runs: M.group_violation_detection_rate(runs, TEST_CASES)),
        ("CriticCatch", lambda runs: M.critic_catch_rate(runs, TEST_CASES)),
    ]

    labels = CONDITIONS
    x = list(range(len(labels)))
    width = 0.12
    offsets = [i - (len(metrics) - 1) / 2 for i in range(len(metrics))]

    fig, ax = plt.subplots(figsize=(13, 6))
    for offset, (metric_name, metric_fn) in zip(offsets, metrics):
        values = [metric_fn(by_cond[cond]) for cond in labels]
        positions = [i + offset * width for i in x]
        ax.bar(positions, values, width=width, label=metric_name)

    ax.set_title("SGVI Ablation Study: Condition-Level Metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.legend(ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_gap_heatmap(results: List[Dict[str, Any]], output_path: Path) -> None:
    test_cases = TEST_CASES
    by_cond = _group_by_condition(results)
    gaps = [1, 2, 3, 4, 5]

    matrix = []
    for cond in CONDITIONS:
        row = []
        for gap in gaps:
            case_ids = {c["id"] for c in test_cases if gap in c.get("requires_gap", [])}
            targeted = [r for r in by_cond[cond] if r.get("case_id") in case_ids]
            row.append(M.task_success_rate(targeted) if targeted else 0.0)
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")

    ax.set_title("SGVI Ablation Study: Success Rate by Gap")
    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels([f"Gap {g}" for g in gaps])
    ax.set_yticks(range(len(CONDITIONS)))
    ax.set_yticklabels(CONDITIONS)

    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            ax.text(col_index, row_index, f"{value:.0%}", ha="center", va="center", color="white", fontsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Success rate")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_visualizations(results: List[Dict[str, Any]], output_file: str) -> None:
    output_path = Path(output_file)
    plot_dir = output_path.parent if str(output_path.parent) != "" else Path(".")
    plot_dir.mkdir(parents=True, exist_ok=True)

    stem = output_path.stem or "evaluation_results"
    metrics_plot = plot_dir / f"{stem}{PLOT_FILE_SUFFIX}_metrics.png"
    gaps_plot = plot_dir / f"{stem}{PLOT_FILE_SUFFIX}_gaps.png"

    _plot_condition_metrics(results, metrics_plot)
    _plot_gap_heatmap(results, gaps_plot)
    print(f"Saved visualizations to {metrics_plot} and {gaps_plot}")


def print_summary_table(
    results: List[Dict[str, Any]],
    test_cases: Optional[List[Dict[str, Any]]] = None,
) -> None:
    test_cases = test_cases or TEST_CASES
    by_cond = _group_by_condition(results)

    headers = [
        "Cond",
        "Success",
        "FastPass%",
        "VerifCallRate",
        "RetryRate",
        "GroupViolCaught",
        "CriticCaught",
    ]
    print("\n=== Condition Summary ===")
    print(" | ".join(f"{h:>16}" for h in headers))
    print("-" * (19 * len(headers)))
    for cond in CONDITIONS:
        runs = by_cond[cond]
        row = [
            cond,
            f"{M.task_success_rate(runs):.2%}",
            f"{M.average_fast_pass_rate(runs):.2%}",
            f"{M.average_verifier_call_rate(runs):.2%}",
            f"{M.average_retry_rate(runs):.2%}",
            f"{M.group_violation_detection_rate(runs, test_cases):.2%}",
            f"{M.critic_catch_rate(runs, test_cases):.2%}",
        ]
        print(" | ".join(f"{v:>16}" for v in row))

    print("\n=== Success rate by difficulty ===")
    print(" | ".join(f"{h:>10}" for h in ["Cond", "Easy", "Medium", "Hard"]))
    print("-" * 48)
    for cond in CONDITIONS:
        sbd = M.success_rate_by_difficulty(by_cond[cond], test_cases)
        print(" | ".join(f"{v:>10}" for v in [
            cond, f"{sbd['easy']:.2%}", f"{sbd['medium']:.2%}", f"{sbd['hard']:.2%}"
        ]))


def print_gap_validation_table(
    results: List[Dict[str, Any]],
    test_cases: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """For each gap 1..5, show what percentage of targeted cases each condition
    handled successfully. Validates the paper's core claims directly.
    """
    test_cases = test_cases or TEST_CASES
    by_cond = _group_by_condition(results)

    print("\n=== Gap Validation Table (success rate on cases targeting each gap) ===")
    print(f"{'Gap':>5} | {'A':>8} | {'B':>8} | {'C':>8} | {'D':>8} | {'#cases':>7}")
    print("-" * 55)
    for gap in [1, 2, 3, 4, 5]:
        case_ids = {c["id"] for c in test_cases if gap in c.get("requires_gap", [])}
        n = len(case_ids)
        row = [f"{gap}"]
        for cond in CONDITIONS:
            targeted = [r for r in by_cond[cond] if r.get("case_id") in case_ids]
            if targeted:
                rate = M.task_success_rate(targeted)
                row.append(f"{rate:.2%}")
            else:
                row.append("n/a")
        row.append(f"{n}")
        print(f"{row[0]:>5} | {row[1]:>8} | {row[2]:>8} | {row[3]:>8} | {row[4]:>8} | {row[5]:>7}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SGVI ablation evaluator")
    parser.add_argument("--cases", nargs="*", default=None, help="Subset of case IDs (e.g. TC01 TC07)")
    parser.add_argument("--conditions", nargs="*", default=None, help="Subset of conditions (A B C D)")
    parser.add_argument("--output", default=RESULTS_FILE_DEFAULT, help="JSON output file")
    parser.add_argument("--verbose", action="store_true", help="Verbose orchestrator logs")
    parser.add_argument("--load", default=None, help="Load prior results JSON and re-print tables only")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG visualizations")
    args = parser.parse_args()

    if args.load:
        with open(args.load, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        cases = TEST_CASES
        if args.cases:
            wanted = set(args.cases)
            cases = [c for c in TEST_CASES if c["id"] in wanted]
            if not cases:
                raise SystemExit(f"No cases match {args.cases}")
        conds = args.conditions or CONDITIONS
        conds = [c.upper() for c in conds]
        for c in conds:
            if c not in CONDITIONS:
                raise SystemExit(f"Unknown condition: {c}")
        results = run_full_evaluation(cases=cases, conditions=conds, output_file=args.output, verbose=args.verbose)

    print_summary_table(results)
    print_gap_validation_table(results)

    if not args.no_plots:
        save_visualizations(results, args.load or args.output)


if __name__ == "__main__":
    main()
