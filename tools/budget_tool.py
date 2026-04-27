"""
Session-scoped budget tracker.

The budget tool is CRITICAL for Gap 4: cumulative deductions across several
individually-valid steps can exceed the budget. Each session (one planning
run) has its own budget ledger keyed by session_id.
"""

from __future__ import annotations

from typing import Dict, Any, List


_BUDGETS: Dict[str, int] = {}
_TRANSACTIONS: Dict[str, List[Dict[str, Any]]] = {}


def initialize_budget(session_id: str, total_pkr: int) -> Dict[str, Any]:
    _BUDGETS[session_id] = int(total_pkr)
    _TRANSACTIONS[session_id] = []
    return {"session_id": session_id, "total_pkr": int(total_pkr), "remaining_pkr": int(total_pkr)}


def get_remaining(session_id: str) -> int:
    return int(_BUDGETS.get(session_id, 0))


def deduct(session_id: str, amount: int, description: str) -> Dict[str, Any]:
    if session_id not in _BUDGETS:
        return {"ok": False, "error": f"Budget not initialized for session {session_id!r}.", "remaining_pkr": 0}
    remaining = _BUDGETS[session_id]
    amount = int(amount)
    if amount < 0:
        return {"ok": False, "error": "Amount must be non-negative.", "remaining_pkr": remaining}
    if amount > remaining:
        return {
            "ok": False,
            "error": (
                f"Insufficient funds: attempted to deduct Rs. {amount} for "
                f"'{description}' but only Rs. {remaining} remaining."
            ),
            "remaining_pkr": remaining,
        }
    _BUDGETS[session_id] = remaining - amount
    _TRANSACTIONS[session_id].append({"amount_pkr": amount, "description": description})
    return {"ok": True, "remaining_pkr": _BUDGETS[session_id], "deducted_pkr": amount}


def get_transaction_history(session_id: str) -> List[Dict[str, Any]]:
    return list(_TRANSACTIONS.get(session_id, []))


def reset(session_id: str) -> None:
    _BUDGETS.pop(session_id, None)
    _TRANSACTIONS.pop(session_id, None)


def reset_all() -> None:
    _BUDGETS.clear()
    _TRANSACTIONS.clear()
