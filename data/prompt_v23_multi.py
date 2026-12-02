"""v23 — Multi-seed GEPA: minimal base instruction + competing principle seeds.

Diagnosis from v22: all 6 GEPA instruction seeds shared the same strong
clinical_guidance (the 4-rule chapter-consistency block from prompt_v22.py),
which left no headroom for Claude's mutations. Result: 3/5 cohorts had every
mutation rejected.

v23 fix: spread the v22 principles across MULTIPLE competing clinical_guidance
seeds, each isolating ONE principle. The base instruction is reduced to a single
line so the seed differences actually drive behaviour. GEPA's seed-evaluation
phase then picks the cohort-best principle, and reflection refines from there.

Reuses (does NOT replace):
- v22 system prompt (SYSTEM_PROMPT_V22)
- v22 few-shot examples (FEW_SHOT_EXAMPLES_V22)
- Hit Rate reward
- TinyLoRA r=2 architecture

The only thing v23 changes vs v22 is the GEPA initial population.
"""

# Minimal base instruction. Replaces the 6 verbose v22 instructions.
# Used by every GEPA candidate so that population diversity comes ENTIRELY
# from the clinical_guidance slot.
MINIMAL_INSTRUCTION_V23 = (
    "You are predicting one MIMIC-IV inpatient's next {n_predict} ICD-10 "
    "diagnoses. Use the patient profile and history below."
)


# Six competing guidance seeds, each isolating ONE principle from v22's
# strong block. These populate the GEPA initial population. GEPA will
# evaluate each on the val set and select the cohort-best as the parent.
GEPA_SEEDS_V23 = [
    # ──────────────────────────────────────────────────────────────────
    # G1 — Chapter-consistency (the v22 default principle, isolated)
    # ──────────────────────────────────────────────────────────────────
    (
        "chapter_consistency",
        "Predict codes from the patient profile's dominant ICD-10 chapter. "
        "Patients with chronic conditions in chapter X almost always continue "
        "receiving codes in chapter X. Avoid predicting codes from body systems "
        "unrelated to the patient's dominant chapters."
    ),

    # ──────────────────────────────────────────────────────────────────
    # G2 — Recurrence (recent codes are very likely to repeat)
    # ──────────────────────────────────────────────────────────────────
    (
        "recurrence",
        "Codes appearing in the patient's recent history are very likely to "
        "recur in the next encounter. Repeat the most recent recurring codes "
        "shown in the patient profile, especially chronic conditions like I10, "
        "E11, I50, N18, F32. Recurrence beats novelty in MIMIC follow-up visits."
    ),

    # ──────────────────────────────────────────────────────────────────
    # G3 — Status codes (Z-codes for chronic patients)
    # ──────────────────────────────────────────────────────────────────
    (
        "status_codes",
        "MIMIC routinely records status codes at follow-up encounters: Z79 "
        "(long-term medication), Z87 (history of disease), Z51 (encounter for "
        "treatment), Z85 (cancer history), Z3A (gestational age). When the "
        "patient profile shows long-term medications or chronic conditions, "
        "predict at least one Z-code among the next 3 diagnoses."
    ),

    # ──────────────────────────────────────────────────────────────────
    # G4 — Complication cascades (next codes follow disease progression)
    # ──────────────────────────────────────────────────────────────────
    (
        "complication_cascade",
        "Predict downstream complications of the patient's chronic conditions, "
        "not just the conditions themselves. Diabetes (E11) often progresses to "
        "renal complications (N18); heart failure (I50) commonly co-occurs with "
        "atrial fibrillation (I48); cancer (C-codes) appears with chemotherapy "
        "encounters (Z51). Use the profile's dominant chronic conditions as "
        "anchors and predict their characteristic next-step complications."
    ),

    # ──────────────────────────────────────────────────────────────────
    # G5 — Drug-signal (medications reveal active conditions)
    # ──────────────────────────────────────────────────────────────────
    (
        "drug_signal",
        "Use the patient's medication history to anchor predictions. "
        "Insulin/metformin → predict E11 and its complications. Anticoagulants "
        "(warfarin, apixaban) → predict I48 or I50. Statins/antihypertensives → "
        "predict I10, E78, I25. Chemotherapy drugs → predict the underlying "
        "C-code plus Z51. The most recent drug class is the strongest signal "
        "for the next diagnosis."
    ),

    # ──────────────────────────────────────────────────────────────────
    # G6 — Empty/control (lets the few-shot examples carry the load)
    # ──────────────────────────────────────────────────────────────────
    (
        "control_empty",
        ""
    ),
]


# Convenience accessors
def get_minimal_instruction(n_predict: int = 3) -> str:
    return MINIMAL_INSTRUCTION_V23.format(n_predict=n_predict)


def get_seed_guidances() -> list[tuple[str, str]]:
    """Return the list of (label, guidance_text) pairs for GEPA initialization."""
    return list(GEPA_SEEDS_V23)
