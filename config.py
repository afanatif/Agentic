"""
Global configuration for the SGVI MediPlan system.
All tunable constants live here so individual modules stay free of magic numbers.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Gemini API ------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")

# --- Sampling temperatures -------------------------------------------------
PLANNER_TEMPERATURE = 0.7
VERIFIER_TEMPERATURE = 0.2
CRITIC_TEMPERATURE = 0.15
GROUP_CHECKER_TEMPERATURE = 0.2

# --- Confidence gate thresholds (Gap 3) -----------------------------------
# >= PASS: fast-pass (skip deep verification)
# <  FLAG: deep verification with expanded context
# anything between: standard verification
CONFIDENCE_PASS_THRESHOLD = 0.80
CONFIDENCE_FLAG_THRESHOLD = 0.50

# --- Critic escalation threshold (Gap 5) ----------------------------------
# If verifier PASSes but confidence is below this, escalate to the adversarial critic.
CRITIC_ESCALATION_THRESHOLD = 0.70

# --- Retry & planning limits ----------------------------------------------
MAX_RETRY_ATTEMPTS = 3
MAX_STEPS = 12

# --- Group coherence checker (Gap 4) --------------------------------------
GROUP_CHECK_INTERVAL = 3

# --- Token limits for model calls -----------------------------------------
PLANNER_MAX_TOKENS = 400
VERIFIER_MAX_TOKENS = 300
CRITIC_MAX_TOKENS = 300
GROUP_CHECKER_MAX_TOKENS = 400

# --- Completion keywords used by the orchestrator --------------------------
COMPLETION_KEYWORDS = [
    "plan complete",
    "all steps booked",
    "task complete",
    "coordination complete",
    "plan finalized",
    "all appointments confirmed",
]
