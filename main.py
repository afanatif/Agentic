"""
Single CLI entry point for the SGVI MediPlan system.

Modes:
  Demo mode   (verbose single run):
      python main.py --demo TC03 D

  Evaluation mode (full ablation sweep, then tables):
      python main.py --eval

  Evaluation with a subset:
      python main.py --eval --cases TC01 TC07 TC15 --conditions B C D

  Re-print tables from saved results without re-running:
      python main.py --eval --load evaluation_results.json
"""

from __future__ import annotations

import argparse
import sys
from typing import List

import config
from evaluation.test_cases import TEST_CASES, get_case
from evaluation.evaluator import (
    run_full_evaluation,
    run_condition_on_case,
    print_summary_table,
    print_gap_validation_table,
    CONDITIONS,
)
from tools import calendar_tool, budget_tool


def _print_header(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def demo_mode(case_id: str, condition: str) -> int:
    condition = condition.upper().strip()
    if condition not in CONDITIONS:
        print(f"Unknown condition: {condition!r}. Must be one of {CONDITIONS}.")
        return 2
    try:
        case = get_case(case_id)
    except KeyError as e:
        print(str(e))
        return 2

    _print_header(f"DEMO | case {case['id']} ({case['difficulty']}) | condition {condition}")
    print(f"TASK: {case['task']}")
    print(f"KNOWN TRAP: {case['known_trap']}")
    print(f"REQUIRES GAPS: {case['requires_gap']}")
    print(f"EXPECTED MIN STEPS: {case['expected_min_steps']}")
    print()

    # Reset tool state for a clean demo.
    calendar_tool.clear_all()
    budget_tool.reset_all()

    result = run_condition_on_case(case, condition, verbose=True)

    _print_header("DEMO RESULT")
    print(f"Condition: {result['condition']}")
    print(f"Success (rule-based judge): {result['success']}")
    print(f"Plan length: {len(result['plan'])}")
    print("\nFinal plan:")
    for i, s in enumerate(result["plan"], start=1):
        print(f"  [{i}] {s}")

    print("\nMetrics:")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
    return 0 if result.get("success") else 1


def eval_mode(
    cases_arg: List[str] | None,
    conditions_arg: List[str] | None,
    output_file: str,
    verbose: bool,
    load_file: str | None,
    no_plots: bool,
) -> int:
    if load_file:
        import json
        with open(load_file, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        if cases_arg:
            wanted = set(cases_arg)
            cases = [c for c in TEST_CASES if c["id"] in wanted]
            if not cases:
                print(f"No cases match {cases_arg}")
                return 2
        else:
            cases = TEST_CASES

        conds = conditions_arg or CONDITIONS
        conds = [c.upper() for c in conds]
        for c in conds:
            if c not in CONDITIONS:
                print(f"Unknown condition: {c}")
                return 2

        _print_header(
            f"EVAL | {len(cases)} cases x {len(conds)} conditions "
            f"= {len(cases) * len(conds)} runs"
        )
        results = run_full_evaluation(
            cases=cases, conditions=conds, output_file=output_file, verbose=verbose
        )

    print_summary_table(results)
    print_gap_validation_table(results)

    if not no_plots:
        from evaluation.evaluator import save_visualizations

        save_visualizations(results, load_file or output_file)
    return 0


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="SGVI MediPlan entry point")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--demo",
        nargs=2,
        metavar=("CASE_ID", "CONDITION"),
        help="Run a single test case in a single condition with verbose output "
             "(e.g. --demo TC03 D).",
    )
    group.add_argument(
        "--eval",
        action="store_true",
        help="Run the full ablation sweep and print summary tables.",
    )
    parser.add_argument("--cases", nargs="*", default=None, help="Subset of case IDs (eval mode)")
    parser.add_argument("--conditions", nargs="*", default=None, help="Subset of conditions (eval mode)")
    parser.add_argument("--output", default="evaluation_results.json", help="Eval output JSON path")
    parser.add_argument("--verbose", action="store_true", help="Verbose orchestrator logs in eval mode")
    parser.add_argument("--load", default=None, help="Load prior results JSON instead of re-running")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG visualizations")

    args = parser.parse_args(argv)

    if not config.GEMINI_API_KEY:
        print(
            "ERROR: GEMINI_API_KEY is not set. Export the environment variable "
            "or add it to a .env file before running.",
            file=sys.stderr,
        )
        return 3

    if args.demo is not None:
        return demo_mode(args.demo[0], args.demo[1])
    if args.eval:
        return eval_mode(
            cases_arg=args.cases,
            conditions_arg=args.conditions,
            output_file=args.output,
            verbose=args.verbose,
            load_file=args.load,
            no_plots=args.no_plots,
        )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
