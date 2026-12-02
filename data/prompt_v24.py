"""v24 — minimal system prompt + fixed few-shot examples + anti-default warning.

Hypothesis: v23 failed because of verbose CoT scaffolding. v24 strips that
back to the bare minimum and adds in-context examples (NOT retrieval — fixed
hardcoded examples for every patient) to teach Qwen MIMIC's coding patterns.

Components:
- SYSTEM_PROMPT_V24: short orientation + anti-default warning
- FEW_SHOT_EXAMPLES: 4 hardcoded MIMIC example patients
- USER_INSTRUCTION_V24: standard prompt with few-shot examples prepended
"""
import re

SYSTEM_PROMPT_V24 = """You predict the next 3 ICD-10 diagnosis codes a clinician will record for a MIMIC-IV inpatient. Use only valid 3-character ICD-10 codes (letter prefix + 2 digits/letters, e.g., I10, E11, Z79, Z3A).

IMPORTANT: MIMIC-IV records routine codes that may seem clinically unremarkable. The most common next-diagnoses include:
- Status codes: Z79 (long-term medication), Z87 (history of disease), Z51 (encounter), Z85 (history of cancer), Z20 (exposure)
- External cause codes: Y92 (place of injury), Y83 (surgery as cause)
- Common chronic conditions: I10 (hypertension), E11 (type 2 diabetes), E78 (lipid disorder), I25 (CAD), N18 (CKD)
- Mental health: F32 (depression), F41 (anxiety), F17 (nicotine), F10 (alcohol)

Do NOT default to predicting "interesting" diagnoses (e.g., I25 for any cardiac patient, N17 for any kidney patient). Predict the codes a real MIMIC clinician would document — usually routine chronic conditions and status codes consistent with the patient's history."""


FEW_SHOT_EXAMPLES = ""  # few-shot examples removed from the public release (not used by PRIME)


USER_INSTRUCTION_V24 = """Predict the next 3 ICD-10 diagnoses for the patient below. Output ONLY 3 valid ICD-10 codes in the required format. Do not add commentary or descriptions.

REQUIRED FORMAT (each prediction on its own line):
- Age Xy Zd: Diagnosis ICD-10 <code>
- Age Xy Zd: Diagnosis ICD-10 <code>
- Age Xy Zd: Diagnosis ICD-10 <code>

Use the patient's most recent age in the history."""


def parse_v24_output(text: str) -> list[dict]:
    """Parse v24 output. v24 uses the same format as v1 (Diagnosis ICD-10 <code>)
    so we can be more lenient and reuse pattern logic.

    Returns list of {"event_code", "icd_version", "age_days", "raw_label"}.
    """
    events = []
    line_pattern = re.compile(
        r"-?\s*Age\s+(\d+)y\s+(\d+)d\s*:\s*Diagnosis\s+ICD-10\s+([A-Za-z]\d{2}[A-Za-z0-9]?)",
        re.IGNORECASE,
    )
    for m in line_pattern.finditer(text):
        years, days, code = m.group(1), m.group(2), m.group(3).upper()
        events.append({
            "age_days": int(years) * 365 + int(days),
            "event_type": "diagnosis",
            "event_code": code,
            "icd_version": "10",
            "raw_label": f"- Age {years}y {days}d: Diagnosis ICD-10 {code}",
        })
        if len(events) >= 3:
            break

    # Fallback: extract bare codes from text if format failed
    if len(events) < 3:
        existing = {e["event_code"] for e in events}
        bare_pattern = re.compile(r"\b([A-Z]\d{2}[A-Z0-9]?)\b")
        for m in bare_pattern.finditer(text):
            code = m.group(1)
            if code not in existing:
                events.append({
                    "age_days": 0,
                    "event_type": "diagnosis",
                    "event_code": code,
                    "icd_version": "10",
                    "raw_label": f"- Age 0y 0d: Diagnosis ICD-10 {code}",
                })
                existing.add(code)
                if len(events) >= 3:
                    break

    return events[:3]


def build_v24_user_prompt(patient_history_text: str, n_predict: int = 3) -> str:
    """Build the v24 user prompt: few-shot examples + instruction + patient history."""
    return (
        FEW_SHOT_EXAMPLES
        + "\n---\n\n"
        + "Now predict for the following patient:\n\n"
        + "Patient history:\n"
        + patient_history_text
        + "\n\n"
        + USER_INSTRUCTION_V24
        + "\n\nPredictions:\n"
    )
