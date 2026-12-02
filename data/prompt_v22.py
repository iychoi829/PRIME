"""v22 — TinyLoRA + GEPA + GRPO with multi-granularity Hit Rate reward.

Builds on v24's empirical winning recipe (minimal system prompt + few-shot).
Used at GEPA training time, GRPO adapter training time, and eval time.
"""

SYSTEM_PROMPT_V22 = """You predict the next 3 ICD-10 diagnosis codes a clinician will record for a MIMIC-IV inpatient. Use only valid 3-character ICD-10 codes (letter prefix + 2 digits/letters, e.g., I10, E11, Z79, Z3A).

Common code conventions in MIMIC-IV:
- Status codes (Z79 long-term meds, Z87 history, Z51 encounter) appear frequently for chronic patients
- External cause codes (Y92 place of injury) appear in trauma/admission notes
- Predict codes consistent with the patient's dominant body system

Use the patient profile (when provided) to ground predictions in this specific patient's body systems and recurring codes."""


FEW_SHOT_EXAMPLES_V22 = ""  # few-shot examples removed from the public release (not used by PRIME)


# v22 GEPA seed clinical_guidance — chapter-consistency principles
# This is the seed prompt that GEPA evolves on top of. Unlike v20 which had
# anti-clinical advice ("don't predict same chapter"), v22 explicitly encourages
# chapter-consistency and uses the patient profile.
GEPA_SEED_GUIDANCE_V22 = """This patient is in cohort {cohort_id}. Predict their next diagnoses by:

1. CHAPTER CONSISTENCY: Patients with chronic conditions in chapter X typically continue receiving codes in chapter X. Use the patient profile's dominant chapter as your primary signal.

2. RECURRENCE: Codes in the patient's recent history are likely to recur in their next encounter. Recurring codes shown in the profile are particularly strong signals.

3. STATUS CODES: Status codes (Z79, Z87, Z51) may appear at follow-up visits for chronic patients, but only predict them if the patient's recent trajectory specifically suggests administrative follow-up rather than acute clinical events. Do not force a Z-code — prioritize disease codes from the patient's dominant chapters.

4. AVOID UNJUSTIFIED CODES: Do not predict codes from body systems unrelated to the patient's dominant chapters or recent history."""
