"""
Lab result status tool.

Different tests take different numbers of days -- this is what creates
ordering-dependency constraints for the group checker to catch.

Turnaround times (days after request_date):
  Blood work / CBC / lipid / HbA1c / hepatitis / H. pylori:  1 day
  ECG:                                                        0 days (same day)
  Urine collection panel:                                     1 day
  MRI report / brain MRI / abdominal ultrasound report:       2 days
  Renal panel / renal ultrasound report:                      1 day
  Mammogram report:                                           2 days
  Biopsy / pathology:                                         5 days
  Endoscopy report:                                           2 days
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Any


_TURNAROUND_DAYS: Dict[str, int] = {
    "blood work": 1,
    "blood panel": 1,
    "cbc": 1,
    "lipid panel": 1,
    "hba1c": 1,
    "hepatitis b screening": 1,
    "h. pylori": 1,
    "h pylori": 1,
    "urine collection": 1,
    "ecg": 0,
    "brain mri": 2,
    "mri report": 2,
    "abdominal ultrasound": 2,
    "renal panel": 1,
    "renal ultrasound": 1,
    "mammogram": 2,
    "biopsy": 5,
    "pathology": 5,
    "endoscopy": 2,
}

_SUMMARIES: Dict[str, str] = {
    "blood work": "All values within normal range.",
    "cbc": "Hb 13.8 g/dL, WBC 7.2, platelets 230 -- normal.",
    "lipid panel": "LDL slightly elevated at 135 mg/dL; HDL 48.",
    "hba1c": "HbA1c 7.1% -- above target; adjust therapy.",
    "biopsy": "No malignant cells detected; benign findings.",
    "brain mri": "No acute intracranial abnormality; mild sinus opacification.",
    "mammogram": "BI-RADS 2 -- benign findings.",
    "renal panel": "Creatinine 1.3 mg/dL; mild reduction in eGFR.",
    "endoscopy": "Mild esophagitis; no ulcer; biopsy sent.",
    "ecg": "Normal sinus rhythm.",
}


def _lookup_days(test_name: str) -> int:
    tn = test_name.strip().lower()
    if tn in _TURNAROUND_DAYS:
        return _TURNAROUND_DAYS[tn]
    for key, days in _TURNAROUND_DAYS.items():
        if key in tn:
            return days
    return 1  # conservative default


def _lookup_summary(test_name: str) -> str:
    tn = test_name.strip().lower()
    if tn in _SUMMARIES:
        return _SUMMARIES[tn]
    for key, s in _SUMMARIES.items():
        if key in tn:
            return s
    return "Result summary unavailable."


def check_lab_result_status(test_name: str, request_date: str) -> Dict[str, Any]:
    """Return readiness and ready_date for a requested lab test.

    Shape:
        {"ready": bool, "ready_date": "YYYY-MM-DD", "result_summary": str|None}

    Uses TODAY as the reference. Callers may compare ready_date against the
    date on which a follow-up step is scheduled to detect ordering violations.
    """
    try:
        requested = datetime.strptime(request_date.strip(), "%Y-%m-%d").date()
    except ValueError:
        return {
            "ready": False,
            "ready_date": "",
            "result_summary": None,
            "note": f"Unparseable request_date: {request_date!r} (expected YYYY-MM-DD).",
        }

    days = _lookup_days(test_name)
    ready_on = requested + timedelta(days=days)
    today = datetime.now().date()
    ready = today >= ready_on

    return {
        "ready": ready,
        "ready_date": ready_on.isoformat(),
        "result_summary": _lookup_summary(test_name) if ready else None,
    }
