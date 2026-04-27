# SGVI MediPlan

> **University Research Project**  
> Implementation of *"SGVI: Step-Gated Verification and Incremental Self-Correction for LLM Planning Agents"*  
> Domain: Autonomous Medical Appointment Planning (MediPlan)

---

## What This Project Does

A patient describes a medical need with hard constraints (budget in PKR, time window, insurance provider, ordering dependencies). The system autonomously produces a **verified, step-by-step care coordination plan** — booking tests, referrals, specialist appointments, and insurance checks in the right order.

The system exists to answer one research question:  
> *How much does adding step-level verification, confidence routing, group coherence checking, and adversarial criticism improve the reliability of an LLM planning agent?*

This is answered via a **controlled ablation study** — four experimental conditions (A → D) run on the same 20 test cases. Each condition adds exactly one capability. Every metric is collected automatically.

---

## The Five Research Gaps

Existing LLM planning agents have five documented failure modes. This project addresses all five:

| Gap | Failure Mode in Existing Work | SGVI's Solution |
|-----|-------------------------------|-----------------|
| **1** | Verification only runs *after* the full plan is generated — errors accumulate undetected | Step-gated verifier fires after **each step**, before the next step is generated |
| **2** | A single failure causes the *entire plan* to be regenerated from scratch | Only the failing step is regenerated; all verified steps are preserved |
| **3** | The verifier is called on every step unconditionally — expensive at inference time | A continuous **confidence score** routes steps: high-confidence steps skip deep verification entirely (fast-pass) |
| **4** | A step can be locally valid but globally wrong — e.g., each cost is fine individually but the cumulative total exceeds budget | A **group coherence checker** inspects every K steps together to detect distributed violations invisible to single-step checks |
| **5** | If the verifier and planner share the same model, they share the same hallucinations — the model that made an error often approves it | An **adversarial critic** with a separate system prompt, lower temperature, and no access to the planner's reasoning re-evaluates uncertain steps independently |

---

## The Four Experimental Conditions

| Condition | What it does | Gaps it proves |
|-----------|-------------|----------------|
| **A** — No Verification | Plain planner, steps accepted as-is | Baseline — shows *what fails without SGVI* |
| **B** — SGVI Base | Step verifier gate after every step; only failing step is regenerated | Gaps 1 & 2 |
| **C** — SGVI + Confidence Gate | Adds confidence-weighted routing: high-confidence steps are fast-passed, low-confidence steps get deep re-verification | Gap 3 — same accuracy as B, 30–50% fewer verifier calls |
| **D** — Full SGVI | Adds group coherence checker (every K steps) and adversarial critic (on uncertain passing steps) | Gaps 4 & 5 — catches distributed budget violations and implicit constraint drops |

One codebase handles all four. Pass `--conditions A B C D` to the CLI.

---

## Application Domain: MediPlan

Each test case gives the system a patient scenario like:

> *"Patient needs evaluation of a suspicious breast lump. Book GP referral, mammogram at Aga Khan Hospital, ultrasound-guided biopsy (pathology result in 5 days), oncology consult to review results. Insurance is State Life (pre-auth for biopsy takes 3 days). Budget Rs. 60,000, complete within 21 days."*

**Why this domain?**
- Genuinely multi-step (6–12 steps per task)
- Hard constraints are measurable: rupee amounts, day counts, named ordering dependencies
- One wrong step (specialist before lab results, pre-auth skipped, budget exceeded) corrupts the entire plan
- Distributed errors are natural: each individual cost can be valid while the total exceeds the cap

---

## Project Structure

```
mediplan/
│
├── config.py                  ← All constants in one place (model, temperatures, thresholds)
├── main.py                    ← CLI: --demo and --eval modes
├── requirements.txt
│
├── agents/
│   ├── planner_agent.py       ← Generates exactly ONE next step per call
│   ├── verifier_agent.py      ← Returns verdict (PASS/FAIL), confidence (0–1), reason
│   ├── critic_agent.py        ← Adversarial reviewer; defaults to REJECT; never sees planner reasoning
│   ├── group_checker.py       ← Inspects a window of K steps for distributed violations
│   ├── _llm_client.py         ← Single Gemini API call-site (reads MODEL_NAME from config)
│   └── _json_utils.py         ← Defensive JSON parser: handles fenced blocks, mixed prose, garbled output
│
├── sgvi/
│   ├── orchestrator.py        ← All condition-branching logic lives here; agents are condition-agnostic
│   ├── confidence_gate.py     ← route(confidence) → "fast_pass" | "standard" | "deep"
│   └── memory.py              ← Verified step list + rollback snapshots + real-time metrics dict
│
├── tools/
│   ├── hospital_tool.py       ← Availability & fee lookup (5 hospitals, 4 departments, date-based slots)
│   ├── calendar_tool.py       ← In-memory booking registry; raises CONFLICT on double-booking (Gap 4 trigger)
│   ├── insurance_tool.py      ← Coverage %, pre-auth requirement by (procedure, provider)
│   ├── lab_tool.py            ← Result readiness by test type (biopsy=5 days, MRI=2 days, blood=1 day)
│   └── budget_tool.py         ← Session-scoped ledger; deduct() fails if cumulative spend exceeds cap
│
├── evaluation/
│   ├── test_cases.py          ← 20 cases: 6 easy / 8 medium / 6 hard; each has a known_trap field
│   ├── metrics.py             ← Aggregate functions: success rate, fast-pass rate, critic catch rate, etc.
│   └── evaluator.py           ← Runs all (case × condition) combos, saves JSON, prints tables
│
└── baselines/
    └── no_verification.py     ← Standalone Condition A runner with annotated trap output
```

---

## Setup

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Set your API key**

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your-gemini-api-key-here
GEMINI_MODEL=gemini-2.5-flash-lite
```

Or export it in your shell:

```bash
export GEMINI_API_KEY=your-gemini-api-key-here   # Linux/macOS
$env:GEMINI_API_KEY="your-gemini-api-key-here"  # PowerShell
```

**3. Verify the model name**

Open `config.py` and confirm `MODEL_NAME` matches a Gemini model your key can access. All agents read from this single variable.

---

## Running the System

### Demo Mode — single case, single condition, fully verbose

```bash
python main.py --demo TC03 D
```

Prints every decision in real time: planner output → verifier confidence → routing decision → deep re-verify (if triggered) → critic escalation (if triggered) → group coherence check (if triggered) → final plan + metrics.

Try different combinations:
```bash
python main.py --demo TC01 A   # Easy case, no verification (watch it skip the trap)
python main.py --demo TC15 B   # Hard budget-accumulation case, base verifier only
python main.py --demo TC19 D   # Implicit constraint case, adversarial critic active
```

### Evaluation Mode — full ablation study

**Full sweep (20 cases × 4 conditions = 80 API calls):**
```bash
python main.py --eval
```

The evaluator writes `evaluation_results.json` after every completed case-condition run, so if the process is killed midway you keep the runs already finished. Re-running `python main.py --eval` will resume from the saved file when it is present.

**Cheaper subset while iterating:**
```bash
python main.py --eval --cases TC01 TC15 --conditions B C --no-plots
```

**Re-print tables from a saved run (free, no API calls):**
```bash
python main.py --eval --load evaluation_results.json
```

### Baseline standalone (Condition A only):
```bash
python -m baselines.no_verification TC15
```
Prints the raw plan with the designed trap annotated below it.

---

## Evaluation Output

After a run, two tables are printed:

**Table 1 — Condition summary**

| Metric | What it proves |
|--------|---------------|
| Task success rate | Overall reliability per condition |
| Fast-pass rate | Gap 3: how often the confidence gate skips deep verification |
| Verifier call rate | Gap 3: should drop 30–50% from B → C |
| Retry rate | Gap 2: how often a step had to be regenerated |
| Group violations caught | Gap 4: only non-zero in Condition D |
| Critic catches | Gap 5: only non-zero in Condition D |

**Table 2 — Gap validation table** *(the paper's core evidence)*

For each of the 5 gaps, shows what percentage of cases targeting that gap each condition successfully handled. The pattern the paper argues for:

```
Gap 1 & 2:  A < B ≈ C ≈ D   (base verifier fixes step-level errors)
Gap 3:      B ≈ C in success, but C has far fewer verifier calls
Gap 4 & 5:  A ≈ B ≈ C < D   (only full SGVI catches distributed errors)
```

Two PNG visualizations are also saved next to the JSON output:
- `*_ablation_metrics.png` for the condition-level metrics
- `*_ablation_gaps.png` for the gap-by-gap success heatmap

If you want to skip image generation, pass `--no-plots` to the evaluator.

---

## Test Cases

| Difficulty | Count | Constraints | Gaps required |
|------------|-------|-------------|---------------|
| Easy | 6 | 1 constraint, 4–5 steps | 1, 2 |
| Medium | 8 | 2–3 constraints, 6–8 steps | 1, 2, 3 |
| Hard | 6 | 4–5 constraints, 8–12 steps | 1, 2, 3, 4 or 5 |

Hard cases are designed with specific traps:
- **TC15, TC16** — budget accumulation: individually valid costs that cumulatively exceed the cap (Gap 4)
- **TC17, TC18** — ordering drift: procedure booked before a pre-authorization window closes (Gap 4)
- **TC19, TC20** — implicit constraint violations: goal explicitly states "female surgeon" or "same-day coupling" but the planner silently drops it (Gap 5)

---

## Key Design Decisions

**Agents are condition-agnostic.** `PlannerAgent`, `VerifierAgent`, `CriticAgent`, and `GroupChecker` know nothing about which condition is running. All condition branching lives exclusively in `SGVIOrchestrator`. This means the agents can be tested independently and the ablation is clean.

**Metrics are real-time, not post-hoc.** Every metric (`fast_passes`, `critic_rejections`, `rollbacks`, etc.) is incremented on `PlanMemory` the moment the event happens. The evaluator just calls `memory.get_metrics()` at the end.

**Defensive JSON parsing everywhere.** `_json_utils.safe_parse_json` strips fenced code blocks, extracts the first `{…}` from mixed-prose responses, and returns a safe default on any failure. Default behaviours: verifier → `FAIL / 0.0 confidence`, critic → `REJECT`, group checker → `coherent=True`.

**Tool state is reset between runs.** `calendar_tool.clear_all()` and `budget_tool.reset_all()` are called at the start of every (case, condition) pair so bookings and deductions never leak across runs.

**Group checker is Condition D only.** Condition C = confidence gate only. Condition D = confidence gate + group checker + adversarial critic. This matches the paper's gap mapping and ensures each condition tests exactly one additional capability.

---

## Requirements

```
google-genai>=0.8.0
python-dotenv>=1.0.0
```

No LangChain. No agent framework. Direct Gemini SDK calls only.
