"""If-then seeds for GEPA (`--gepa-variant ifthen`, proposal 2).

Design
------
The v26 seeds ask for free-form "clinical guidance" and 5 of 8 cohorts never
accepted a mutation — the search had no structure to hill-climb on.  Here the
evolved object is a *rule set* under a fixed grammar

    IF <condition> THEN predict <1-3 ICD-10 codes>

validated by ``gepa_trajectory.parse_ifthen_rules``.  Malformed output is
rejected rather than accepted as prose, so a generation either adds a
well-formed rule or leaves the parent unchanged.

The guidance seed is deliberately EMPTY: the rule set is built from scratch by
reflection, which makes "did evolution do anything?" answerable by counting
rules instead of eyeballing paragraphs.

The instruction seeds assume the status-tagged profile from proposal 1
(``--tag-code-status``), which marks each history code RECURRING or RESOLVED.
Seed ``new_code_bias`` exists because the measured failure is calibration:
PRIME puts ~0 % of its prediction slots on codes the patient has never had
while ~55 % of target slots are exactly those (results/code_status_decomposition.json).
"""

from data.prompt_v22 import SYSTEM_PROMPT_V22 as SYSTEM_PROMPT_IFTHEN

FEW_SHOT_EXAMPLES_IFTHEN = ""

# Empty rule set — GEPA accumulates validated rules from generation 0.
GEPA_SEED_GUIDANCE_IFTHEN = ""

IFTHEN_SEED_INSTRUCTIONS = [
    # A: rule-application framing
    (
        "ifthen_rules",
        "You are a clinical trajectory predictor. Given one patient's medical history and "
        "status-tagged profile, predict their next {n_predict} ICD-10 diagnoses. "
        "The profile tags each code the patient already has as RECURRING (seen recently) or "
        "RESOLVED (dormant over a year). Apply the IF-THEN rules in the CLINICAL GUIDANCE "
        "below: when a rule's IF clause matches this patient, predict its THEN codes."
    ),
    # B: transition framing — what changes, not what persists
    (
        "ifthen_transition",
        "You are a clinical trajectory predictor. Given one patient's medical history and "
        "status-tagged profile, predict their next {n_predict} ICD-10 diagnoses. "
        "Codes tagged RECURRING will often simply repeat; your value is in predicting the "
        "TRANSITIONS — new complications and progressions. Apply the IF-THEN rules below."
    ),
    # C: explicit new-code calibration
    (
        "ifthen_new_code_bias",
        "You are a clinical trajectory predictor. Given one patient's medical history and "
        "status-tagged profile, predict their next {n_predict} ICD-10 diagnoses. "
        "Most codes recorded at a patient's next encounter are codes they have NOT had before. "
        "Do not fill every slot with RECURRING codes: reserve slots for likely new diagnoses. "
        "Apply the IF-THEN rules below."
    ),
    # D: minimal control — rules only, no framing (matches v26's EMPTY seed)
    (
        "ifthen_minimal_control",
        "Predict the next {n_predict} ICD-10 diagnoses for this patient. "
        "Apply the IF-THEN rules below where their conditions match."
    ),
]

__all__ = [
    "SYSTEM_PROMPT_IFTHEN",
    "FEW_SHOT_EXAMPLES_IFTHEN",
    "GEPA_SEED_GUIDANCE_IFTHEN",
    "IFTHEN_SEED_INSTRUCTIONS",
]
