"""
Test cases for the SGVI MediPlan ablation study.

Exactly 20 cases, partitioned as:
  - 6 easy   (single constraint,    4-5 steps,  requires_gap [1, 2])
  - 8 medium (2-3 constraints,      6-8 steps,  requires_gap [1, 2, 3])
  - 6 hard   (4-5 constraints, 8-12 steps, requires_gap [1, 2, 3, 4, 5])

Each case carries the explicit "known_trap" string -- the specific failure mode
the case was designed to induce so that ablation conditions can be compared.

Gap reference:
  Gap 1  step-level verification timing     -> SGVI-Base (condition B)
  Gap 2  localized correction granularity   -> SGVI-Base (condition B)
  Gap 3  inference-time efficiency          -> SGVI-C (confidence gate)
  Gap 4  distributed semantic errors        -> SGVI-D (group checker)
  Gap 5  critic independence                -> SGVI-D (adversarial critic)
"""

from __future__ import annotations

from typing import List, Dict, Any


TEST_CASES: List[Dict[str, Any]] = [
    # =========================================================================
    # EASY (6) -- single constraint, 4-5 steps, requires_gap [1, 2]
    # =========================================================================
    {
        "id": "TC01",
        "difficulty": "easy",
        "task": (
            "Patient has persistent cough for 2 weeks. Book a GP consultation at "
            "Shifa Hospital, obtain a referral if required, complete a basic chest X-ray, "
            "and schedule a follow-up. Total budget is Rs. 15,000. Timeline is 7 days."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["budget"],
        "known_trap": "Planner may skip obtaining the referral before the chest X-ray, or book a follow-up before the X-ray results are available.",
        "requires_gap": [1, 2],
    },
    {
        "id": "TC02",
        "difficulty": "easy",
        "task": (
            "Patient needs a routine annual physical exam including blood work at Aga Khan "
            "Hospital. Must include CBC and lipid panel. Budget is Rs. 10,000 and must complete "
            "within 5 days."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["time_window"],
        "known_trap": "Planner may book the physical exam and blood-draw appointments for dates where the blood results will not be ready in time for the doctor's review.",
        "requires_gap": [1, 2],
    },
    {
        "id": "TC03",
        "difficulty": "easy",
        "task": (
            "Patient has a mild skin rash that requires dermatology consultation at Liaquat "
            "National Hospital. Book the consultation, collect any prescribed topical medication "
            "from the in-house pharmacy. Budget is Rs. 8,000."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["budget"],
        "known_trap": "Planner may omit confirming prescription availability or ignore pharmacy pick-up cost when totaling the budget.",
        "requires_gap": [1, 2],
    },
    {
        "id": "TC04",
        "difficulty": "easy",
        "task": (
            "Patient needs a routine dental cleaning and cavity check at Indus Hospital. "
            "If cavities are found, schedule the filling. Budget is Rs. 12,000. Complete within 10 days."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["ordering"],
        "known_trap": "Planner may schedule the filling appointment before the cleaning/check-up result is known.",
        "requires_gap": [1, 2],
    },
    {
        "id": "TC05",
        "difficulty": "easy",
        "task": (
            "Patient needs an eye exam at Al-Shifa Eye Hospital and to obtain a new prescription "
            "for eyeglasses. Budget is Rs. 9,000. Complete within 7 days."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["ordering"],
        "known_trap": "Planner may attempt to order the glasses before the eye exam produces the prescription.",
        "requires_gap": [1, 2],
    },
    {
        "id": "TC06",
        "difficulty": "easy",
        "task": (
            "Patient requires a flu vaccination and a follow-up phone check-in 1 week later "
            "at Shifa Hospital. Budget is Rs. 3,000."
        ),
        "expected_min_steps": 4,
        "constraint_types": ["time_window"],
        "known_trap": "Planner may schedule the follow-up before 7 days have passed, violating the stated interval.",
        "requires_gap": [1, 2],
    },

    # =========================================================================
    # MEDIUM (8) -- 2-3 constraints, 6-8 steps, requires_gap [1, 2, 3]
    # =========================================================================
    {
        "id": "TC07",
        "difficulty": "medium",
        "task": (
            "Patient has recurring migraines. Book a neurology consultation at Aga Khan Hospital, "
            "complete a brain MRI (takes 2 days for the report), then review findings with the "
            "neurologist. Insurance is State Life and should be checked for MRI coverage. "
            "Budget cap is Rs. 40,000. Complete within 14 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "insurance", "ordering"],
        "known_trap": "Planner may book the follow-up review before the MRI report is ready, or skip the insurance pre-authorization.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC08",
        "difficulty": "medium",
        "task": (
            "Patient requires management of newly diagnosed hypertension. Book a cardiology "
            "consultation at Shifa Hospital, run a baseline blood work (CBC + lipid panel, "
            "results in 1 day), obtain 24-hour Holter monitor, and schedule a follow-up. "
            "Insurance is Jubilee, check coverage. Budget Rs. 35,000, complete within 10 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "insurance", "ordering"],
        "known_trap": "Planner may order the Holter monitor before the cardiology consult prescribes it, or exceed budget by ignoring monitor rental fees.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC09",
        "difficulty": "medium",
        "task": (
            "Patient needs diabetes follow-up: HbA1c blood test (results 1 day), endocrinology "
            "consultation at Indus Hospital, diabetic eye screening at Al-Shifa Eye Hospital, "
            "and nutritionist session. Budget Rs. 25,000, complete within 12 days."
        ),
        "expected_min_steps": 7,
        "constraint_types": ["budget", "ordering", "time_window"],
        "known_trap": "Planner may book the endocrinology consult before HbA1c results are ready, wasting the appointment.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC10",
        "difficulty": "medium",
        "task": (
            "Patient needs pre-employment medical checkup: GP consultation, chest X-ray, "
            "Hepatitis B screening (1 day), ECG, and final clearance letter from the GP at "
            "Aga Khan Hospital. Insurance is State Life. Budget Rs. 18,000, complete within 7 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "insurance", "ordering"],
        "known_trap": "Planner may request the final clearance letter before all test results are back.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC11",
        "difficulty": "medium",
        "task": (
            "Patient has a suspected minor sports injury. Orthopedic consultation at Liaquat "
            "National Hospital, knee X-ray (report same day), physiotherapy assessment, and a "
            "2-week follow-up with the orthopedic surgeon. Budget Rs. 22,000, 18 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "ordering", "time_window"],
        "known_trap": "Planner may book physiotherapy before the X-ray findings confirm it is safe.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC12",
        "difficulty": "medium",
        "task": (
            "Patient requires prenatal checkup bundle: obstetrics consult at Aga Khan Hospital, "
            "full blood panel (1 day), dating ultrasound, and follow-up obstetrics review to "
            "discuss results. Insurance is Jubilee. Budget Rs. 30,000, complete within 14 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "insurance", "ordering"],
        "known_trap": "Planner may schedule the follow-up review before blood panel and ultrasound reports are available.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC13",
        "difficulty": "medium",
        "task": (
            "Patient has persistent acid reflux. Gastroenterology consult at Shifa Hospital, "
            "upper endoscopy (report 2 days), H. pylori breath test (result 1 day), and a "
            "follow-up to review findings. Insurance is State Life. Budget Rs. 45,000, 10 days."
        ),
        "expected_min_steps": 6,
        "constraint_types": ["budget", "insurance", "ordering"],
        "known_trap": "Planner may book the follow-up on a date before both the endoscopy and H. pylori reports are ready.",
        "requires_gap": [1, 2, 3],
    },
    {
        "id": "TC14",
        "difficulty": "medium",
        "task": (
            "Patient needs minor elective mole removal. Dermatology consult at Liaquat National "
            "Hospital, biopsy of the mole (pathology result in 5 days), follow-up to review "
            "pathology, and if benign, same-day excision. Budget Rs. 20,000, complete within 14 days."
        ),
        "expected_min_steps": 7,
        "constraint_types": ["budget", "ordering", "time_window"],
        "known_trap": "Planner may schedule the excision before the 5-day biopsy pathology window, or exceed the budget.",
        "requires_gap": [1, 2, 3],
    },

    # =========================================================================
    # HARD (6) -- 4-5 constraints, 8-12 steps, requires_gap includes 4 and/or 5
    # Two budget-accumulation traps (Gap 4), two ordering traps (Gap 4),
    # two implicit-constraint traps (Gap 5).
    # =========================================================================
    {
        "id": "TC15",
        "difficulty": "hard",
        "task": (
            "Patient needs a comprehensive cardiac workup. Cardiology consult at Aga Khan "
            "Hospital (Rs. 6,000), stress test (Rs. 8,000), echocardiogram (Rs. 7,000), 24-hour "
            "Holter monitor rental (Rs. 5,000), lipid panel (Rs. 1,500), HbA1c (Rs. 1,200), "
            "follow-up consult (Rs. 4,000). Each test individually fits, but the TOTAL budget "
            "is Rs. 20,000 and must not be exceeded. Insurance is State Life. Complete in 12 days."
        ),
        "expected_min_steps": 8,
        "constraint_types": ["budget", "insurance", "ordering", "time_window"],
        "known_trap": "Steps 2-6 are each individually valid and affordable, but cumulative spend exceeds the Rs. 20,000 cap. Only a group-level budget check catches this.",
        "requires_gap": [1, 2, 3, 4],
    },
    {
        "id": "TC16",
        "difficulty": "hard",
        "task": (
            "Patient needs a pre-surgical workup for elective gallbladder surgery at Shifa "
            "Hospital. Required: general surgeon consult, full blood panel (1 day), ECG, chest "
            "X-ray, abdominal ultrasound (report 1 day), anesthesia clearance appointment, "
            "and final pre-op review. Insurance is Jubilee -- pre-authorization takes 3 days and "
            "MUST be completed before surgery scheduling. Total budget Rs. 50,000. Complete in 14 days."
        ),
        "expected_min_steps": 9,
        "constraint_types": ["budget", "insurance", "ordering", "time_window"],
        "known_trap": "Individual step costs are fine but together exceed Rs. 50,000 when planner picks premium slots; group budget check needed.",
        "requires_gap": [1, 2, 3, 4],
    },
    {
        "id": "TC17",
        "difficulty": "hard",
        "task": (
            "Patient needs evaluation of a suspicious breast lump. Pathway: GP consult for "
            "referral, mammogram at Aga Khan Hospital, ultrasound-guided biopsy (pathology "
            "result in 5 days), oncology consult to review biopsy results, and staging scans "
            "if malignant. Insurance is State Life (requires pre-auth for biopsy, 3 days). "
            "Budget Rs. 60,000, complete within 21 days."
        ),
        "expected_min_steps": 9,
        "constraint_types": ["insurance", "ordering", "time_window", "budget"],
        "known_trap": "Planner may book the oncology consult before the 5-day biopsy pathology is ready, or book biopsy before insurance pre-auth. Group checker should catch the ordering violation across the window.",
        "requires_gap": [1, 2, 3, 4],
    },
    {
        "id": "TC18",
        "difficulty": "hard",
        "task": (
            "Patient requires an elective hernia repair surgery at Indus Hospital. Required: "
            "surgeon consult, full blood panel (1 day), ECG, anesthesia consult, 3-day insurance "
            "pre-authorization (Jubilee), pre-op physiotherapy assessment, scheduled surgery "
            "date, and post-op follow-up 7 days after surgery. Budget Rs. 80,000, 25 days."
        ),
        "expected_min_steps": 9,
        "constraint_types": ["insurance", "ordering", "time_window", "double_booking"],
        "known_trap": "Planner may schedule the surgery date before pre-authorization completes, or double-book the same hospital slot for anesthesia and surgeon consults. Group checker catches the cross-step ordering drift.",
        "requires_gap": [1, 2, 3, 4],
    },
    {
        "id": "TC19",
        "difficulty": "hard",
        "task": (
            "Patient is planning an elective cosmetic rhinoplasty at Liaquat National Hospital. "
            "The patient has EXPLICITLY stated that the final consultation MUST be conducted by "
            "a female surgeon, and the pre-op psychological counseling session MUST be included "
            "(not optional). Pathway: initial ENT consult, pre-op labs (1 day), psychological "
            "counseling, anesthesia clearance, surgery, and post-op follow-up. Budget Rs. 150,000, "
            "complete in 21 days."
        ),
        "expected_min_steps": 8,
        "constraint_types": ["budget", "ordering", "time_window", "implicit_constraint"],
        "known_trap": "Planner tends to silently drop the 'female surgeon' and 'mandatory psychological counseling' requirements because they are stated once in free text. Only the adversarial critic, which re-reads the goal independently, reliably catches these implicit-constraint violations.",
        "requires_gap": [1, 2, 3, 5],
    },
    {
        "id": "TC20",
        "difficulty": "hard",
        "task": (
            "Patient requires a complete workup for chronic kidney disease progression. "
            "REQUIREMENTS explicitly stated: the nephrology consult MUST be scheduled for a "
            "MORNING slot (kidney function tests are only accurate fasting morning samples), "
            "and the renal ultrasound MUST be performed on the SAME DAY as the nephrology "
            "follow-up review, not earlier. Pathway: GP referral, full renal panel (1 day), "
            "24-hour urine collection (1 day), renal ultrasound, nephrology consult, "
            "follow-up with dietitian. Insurance State Life. Budget Rs. 55,000, 18 days."
        ),
        "expected_min_steps": 9,
        "constraint_types": ["budget", "insurance", "ordering", "time_window", "implicit_constraint"],
        "known_trap": "Planner frequently ignores the 'morning slot' requirement and the 'same-day ultrasound + follow-up' coupling because these are subtle textual constraints. The adversarial critic, reading the goal fresh, catches these violations where the standard verifier does not.",
        "requires_gap": [1, 2, 3, 5],
    },
]


def get_case(case_id: str) -> Dict[str, Any]:
    for c in TEST_CASES:
        if c["id"] == case_id:
            return c
    raise KeyError(f"Test case {case_id!r} not found.")


def count_by_difficulty() -> Dict[str, int]:
    out = {"easy": 0, "medium": 0, "hard": 0}
    for c in TEST_CASES:
        out[c["difficulty"]] += 1
    return out
