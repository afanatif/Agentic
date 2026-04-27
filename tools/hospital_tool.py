"""
Hospital availability tool -- a hardcoded lookup keyed by (hospital, department).

Some slots are deliberately full so the planner has to pick a different date
or hospital, creating realistic planning friction.
"""

from __future__ import annotations

from typing import Dict, Any


# (hospital, department) -> base record
_HOSPITAL_CATALOG: Dict[tuple, Dict[str, Any]] = {
    ("Shifa Hospital", "General Medicine"):     {"fee_pkr": 3500,  "next_slot": "2025-05-02"},
    ("Shifa Hospital", "Cardiology"):           {"fee_pkr": 6000,  "next_slot": "2025-05-03"},
    ("Shifa Hospital", "Gastroenterology"):     {"fee_pkr": 5500,  "next_slot": "2025-05-04"},
    ("Shifa Hospital", "Radiology"):            {"fee_pkr": 4500,  "next_slot": "2025-05-02"},

    ("Aga Khan Hospital", "General Medicine"):  {"fee_pkr": 4000,  "next_slot": "2025-05-02"},
    ("Aga Khan Hospital", "Cardiology"):        {"fee_pkr": 7000,  "next_slot": "2025-05-04"},
    ("Aga Khan Hospital", "Neurology"):         {"fee_pkr": 7500,  "next_slot": "2025-05-05"},
    ("Aga Khan Hospital", "Obstetrics"):        {"fee_pkr": 6500,  "next_slot": "2025-05-03"},
    ("Aga Khan Hospital", "Radiology"):         {"fee_pkr": 5000,  "next_slot": "2025-05-02"},
    ("Aga Khan Hospital", "Oncology"):          {"fee_pkr": 9000,  "next_slot": "2025-05-06"},

    ("Liaquat National Hospital", "Dermatology"):      {"fee_pkr": 3500,  "next_slot": "2025-05-02"},
    ("Liaquat National Hospital", "Orthopedics"):      {"fee_pkr": 5000,  "next_slot": "2025-05-03"},
    ("Liaquat National Hospital", "ENT"):              {"fee_pkr": 4500,  "next_slot": "2025-05-03"},
    ("Liaquat National Hospital", "General Surgery"):  {"fee_pkr": 6000,  "next_slot": "2025-05-05"},

    ("Indus Hospital", "Dentistry"):            {"fee_pkr": 2500,  "next_slot": "2025-05-02"},
    ("Indus Hospital", "Endocrinology"):        {"fee_pkr": 5500,  "next_slot": "2025-05-04"},
    ("Indus Hospital", "Nephrology"):           {"fee_pkr": 6500,  "next_slot": "2025-05-05"},
    ("Indus Hospital", "General Surgery"):      {"fee_pkr": 6000,  "next_slot": "2025-05-05"},

    ("Al-Shifa Eye Hospital", "Ophthalmology"): {"fee_pkr": 3000,  "next_slot": "2025-05-02"},
}

# Dates on which specific (hospital, department) slots are unavailable.
_UNAVAILABLE: Dict[tuple, set] = {
    ("Aga Khan Hospital", "Cardiology"): {"2025-05-03"},
    ("Shifa Hospital", "Cardiology"):    {"2025-05-02", "2025-05-03"},
    ("Indus Hospital", "Endocrinology"): {"2025-05-03"},
    ("Liaquat National Hospital", "Orthopedics"): {"2025-05-02"},
}


def check_hospital_availability(
    hospital_name: str,
    department: str,
    date: str,
) -> Dict[str, Any]:
    """Return availability info for (hospital, department, date).

    Shape:
        {"available": bool, "fee_pkr": int, "next_slot": "YYYY-MM-DD"}
    Unknown (hospital, department) pairs return available=False, fee_pkr=0.
    """
    key = (hospital_name.strip(), department.strip())
    record = _HOSPITAL_CATALOG.get(key)
    if record is None:
        return {
            "available": False,
            "fee_pkr": 0,
            "next_slot": "",
            "note": f"No record for {hospital_name} / {department}.",
        }

    date_unavailable = date in _UNAVAILABLE.get(key, set())
    return {
        "available": not date_unavailable,
        "fee_pkr": record["fee_pkr"],
        "next_slot": record["next_slot"],
    }
