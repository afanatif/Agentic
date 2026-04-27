"""
Insurance coverage lookup tool.

Hardcoded per (procedure, provider) pair. Covers the three providers that
appear in the test cases (State Life, Jubilee, EFU) and a representative mix
of procedures including some that require pre-authorization (critical for
Gap 4 / ordering constraints in hard cases).
"""

from __future__ import annotations

from typing import Dict, Any


_COVERAGE: Dict[tuple, Dict[str, Any]] = {
    # --- State Life ---
    ("gp consultation",       "state life"): {"covered": True,  "coverage_percent": 70, "requires_preauth": False, "preauth_days": 0},
    ("chest x-ray",           "state life"): {"covered": True,  "coverage_percent": 80, "requires_preauth": False, "preauth_days": 0},
    ("brain mri",             "state life"): {"covered": True,  "coverage_percent": 60, "requires_preauth": True,  "preauth_days": 3},
    ("stress test",           "state life"): {"covered": True,  "coverage_percent": 75, "requires_preauth": True,  "preauth_days": 3},
    ("echocardiogram",        "state life"): {"covered": True,  "coverage_percent": 70, "requires_preauth": False, "preauth_days": 0},
    ("holter monitor",        "state life"): {"covered": False, "coverage_percent": 0,  "requires_preauth": False, "preauth_days": 0},
    ("biopsy",                "state life"): {"covered": True,  "coverage_percent": 60, "requires_preauth": True,  "preauth_days": 3},
    ("mammogram",             "state life"): {"covered": True,  "coverage_percent": 75, "requires_preauth": False, "preauth_days": 0},
    ("renal panel",           "state life"): {"covered": True,  "coverage_percent": 80, "requires_preauth": False, "preauth_days": 0},
    ("renal ultrasound",      "state life"): {"covered": True,  "coverage_percent": 70, "requires_preauth": False, "preauth_days": 0},
    ("ecg",                   "state life"): {"covered": True,  "coverage_percent": 85, "requires_preauth": False, "preauth_days": 0},
    ("hepatitis b screening", "state life"): {"covered": True,  "coverage_percent": 75, "requires_preauth": False, "preauth_days": 0},

    # --- Jubilee ---
    ("gp consultation",     "jubilee"): {"covered": True,  "coverage_percent": 75, "requires_preauth": False, "preauth_days": 0},
    ("blood panel",         "jubilee"): {"covered": True,  "coverage_percent": 80, "requires_preauth": False, "preauth_days": 0},
    ("ultrasound",          "jubilee"): {"covered": True,  "coverage_percent": 70, "requires_preauth": False, "preauth_days": 0},
    ("holter monitor",      "jubilee"): {"covered": True,  "coverage_percent": 60, "requires_preauth": True,  "preauth_days": 2},
    ("gallbladder surgery", "jubilee"): {"covered": True,  "coverage_percent": 70, "requires_preauth": True,  "preauth_days": 3},
    ("hernia repair",       "jubilee"): {"covered": True,  "coverage_percent": 70, "requires_preauth": True,  "preauth_days": 3},
    ("anesthesia clearance","jubilee"): {"covered": True,  "coverage_percent": 80, "requires_preauth": False, "preauth_days": 0},
    ("obstetrics consult",  "jubilee"): {"covered": True,  "coverage_percent": 75, "requires_preauth": False, "preauth_days": 0},

    # --- EFU (fallback provider if planner picks it) ---
    ("gp consultation",     "efu"):     {"covered": True,  "coverage_percent": 65, "requires_preauth": False, "preauth_days": 0},
    ("dental cleaning",     "efu"):     {"covered": True,  "coverage_percent": 50, "requires_preauth": False, "preauth_days": 0},
    ("cosmetic procedure",  "efu"):     {"covered": False, "coverage_percent": 0,  "requires_preauth": False, "preauth_days": 0},
}


def check_coverage(procedure_name: str, provider_name: str) -> Dict[str, Any]:
    """Look up coverage for (procedure, provider).

    Shape:
        {"covered": bool, "coverage_percent": int,
         "requires_preauth": bool, "preauth_days": int}
    Unknown pairs return covered=False, 0% coverage, no pre-auth required.
    """
    key = (procedure_name.strip().lower(), provider_name.strip().lower())
    if key in _COVERAGE:
        return dict(_COVERAGE[key])
    # Try procedure-only fallback across providers for rough estimate
    for (proc, _prov), record in _COVERAGE.items():
        if proc == key[0]:
            return {
                "covered": record["covered"],
                "coverage_percent": max(0, record["coverage_percent"] - 15),
                "requires_preauth": record["requires_preauth"],
                "preauth_days": record["preauth_days"],
                "note": "Unknown provider; coverage estimated conservatively.",
            }
    return {
        "covered": False,
        "coverage_percent": 0,
        "requires_preauth": False,
        "preauth_days": 0,
        "note": f"No record for procedure '{procedure_name}' with provider '{provider_name}'.",
    }
