"""v26 — Minimal seed GEPA with 4 distinct instruction seeds.

v26 design:
- NO few-shot examples (GEPA must discover MIMIC patterns from scratch)
- Minimal clinical_guidance seed (one line, no hand-written rules)
- 4 distinct instruction seeds (not 6 — removed redundant A/C/D)
- v22 system prompt kept (minimal MIMIC orientation)
- Patient profile kept
- 50 GEPA iterations (more exploration with minimal seed)
- System Aware Merge (crossover)
- F1 reward
- ICD-10 only (no ICD-9 language)
- Z-code bias removed

The 4 seeds are chosen to be genuinely different starting points:
  B: disease progression (temporal dynamics)
  E: recurring codes (repetition signal)
  F: drug-signal (medication-disease links)
  EMPTY: no framing at all (pure control — strongest GEPA evidence)
"""

from data.prompt_v22 import SYSTEM_PROMPT_V22 as SYSTEM_PROMPT_V26

# No few-shot
FEW_SHOT_EXAMPLES_V26 = ""

# Minimal clinical guidance seed — one sentence, no rules
GEPA_SEED_GUIDANCE_V26 = (
    "Predict the 3 most likely next ICD-10 diagnoses based on "
    "this patient's history and clinical profile."
)

# 4 distinct instruction seeds
V26_SEED_INSTRUCTIONS = [
    # B: Disease progression — temporal dynamics
    (
        "disease_progression",
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses "
        "by reasoning about disease progression. The profile shows the patient's dominant conditions. "
        "Focus on what FOLLOWS these conditions: acute conditions lead to monitoring "
        "and follow-up diagnoses; chronic conditions progress to complications over time."
    ),
    # E: Recurring codes — repetition signal
    (
        "recurring_codes",
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows recurring codes — these are very likely to appear again. "
        "Use the CLINICAL GUIDANCE below for additional reasoning about disease progression "
        "beyond simple recurrence."
    ),
    # F: Drug-signal — medication-disease links
    (
        "drug_signal",
        "You are a clinical trajectory predictor. "
        "Given one patient's medical history and clinical profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile shows the patient's dominant conditions. Use the CLINICAL GUIDANCE below "
        "for reasoning about drug-disease associations and complication cascades."
    ),
    # EMPTY: minimal control — no framing at all
    (
        "minimal_control",
        "Predict the next {n_predict} ICD-10 diagnoses for this patient."
    ),
]


__all__ = [
    "SYSTEM_PROMPT_V26",
    "FEW_SHOT_EXAMPLES_V26",
    "GEPA_SEED_GUIDANCE_V26",
    "V26_SEED_INSTRUCTIONS",
]
