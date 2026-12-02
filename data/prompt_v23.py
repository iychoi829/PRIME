"""v23 — improved prompting for next-3-dx prediction.

Hypothesis: Qwen-7B is better at medical terms than ICD codes. By providing
explicit ICD-10 conventions, asking Qwen to reason in medical terms first,
and using greedy decoding, we can substantially improve the base model's
performance without retraining.

Components:
1. SYSTEM_PROMPT_V23: orients Qwen to MIMIC-IV and ICD-10 conventions
2. USER_INSTRUCTION_V23: chain-of-thought template (medical → ICD)
3. parse_v23_output(): robust parser for CoT-formatted outputs
"""

import re

SYSTEM_PROMPT_V23 = """You are a clinical AI assistant that predicts the next 3 ICD-10 diagnosis codes a clinician will record for a MIMIC-IV inpatient.

ICD-10 CODING — chapter letters indicate body system:
- I = Circulatory (I10 essential hypertension, I25 chronic ischemic heart disease, I50 heart failure, I48 atrial fibrillation)
- E = Endocrine/Metabolic (E11 type 2 diabetes, E78 lipid disorder, E87 fluid/electrolyte disorder, E03 hypothyroidism)
- N = Renal/Genitourinary (N18 chronic kidney disease, N17 acute kidney injury, N39 urinary disorder)
- F = Mental/Behavioral (F32 depression, F41 anxiety, F17 nicotine dependence, F10 alcohol use)
- K = Digestive (K21 GERD, K57 diverticular disease, K70 alcoholic liver disease)
- C = Neoplasm/Cancer (C78 secondary malignancy of respiratory, C79 metastases, C18 colon cancer, C50 breast cancer)
- D = Blood/Anemia (D50 iron deficiency anemia, D64 other anemia)
- J = Respiratory (J44 COPD, J45 asthma, J96 respiratory failure)
- M = Musculoskeletal (M79 soft tissue, M54 back pain, M17 osteoarthritis)
- O = Pregnancy/Obstetric (O99 pregnancy complications, O80 normal delivery, O41 amniotic disorder)
- R = Symptoms/Signs (R10 abdominal pain, R56 convulsions, R63 nutrition issues)
- T = Injury/Poisoning (T82 cardiovascular device complication, T80 transfusion complication)
- S = Injury (S06 head injury, S32 lumbar fracture, S72 femur fracture)
- G = Nervous System (G93 brain disorder, G47 sleep disorder)

STATUS / EXTERNAL CAUSE CODES (very common in MIMIC, frequently appear as next-diagnoses):
- Z79 = long-term medication use (chronic patients on meds)
- Z87 = personal history of disease (anyone with chronic conditions)
- Z51 = encounter for procedure or aftercare
- Z85 = personal history of malignant neoplasm
- Z20 = exposure to or contact with infectious diseases
- Z3A = weeks of gestation (pregnant patients)
- Z37 = outcome of delivery
- Z68 = body mass index
- Y92 = place of injury occurrence
- Y83 = surgical/medical procedure as cause of complication

REASONING APPROACH:
For each prediction, first think about what condition the patient likely has in plain medical terms (e.g., "hypertensive heart failure"), then translate to the corresponding ICD-10 code (e.g., "I50"). The patient's history and clinical profile are your primary signals — predict diagnoses that are clinically consistent with the patient's existing conditions and recent encounters."""


USER_INSTRUCTION_V23 = """Based on the patient's history below, predict the 3 most likely ICD-10 diagnoses that will appear at their next encounter.

REASONING (think before answering):
1. Briefly summarize the patient's clinical state (1-2 sentences).
2. Identify the 3 most likely next conditions in plain medical terms.
3. Output the corresponding ICD-10 codes in the required format.

REQUIRED OUTPUT FORMAT (the parser only reads lines matching this exactly):
Patient summary: [your 1-2 sentence summary]
Likely conditions: [plain English list of 3 conditions]
Predictions:
- Age Xy Zd: Diagnosis ICD-10 <code>
- Age Xy Zd: Diagnosis ICD-10 <code>
- Age Xy Zd: Diagnosis ICD-10 <code>

Use the patient's most recent age for the predictions. Each <code> must be a valid 3-character ICD-10 code (letter prefix + 2 digits, e.g., I10, E11, Z79)."""


def parse_v23_output(text: str) -> list[dict]:
    """Parse v23 chain-of-thought output to extract dx codes.

    Looks for the "Predictions:" section and extracts ICD-10 codes from
    "- Age Xy Zd: Diagnosis ICD-10 <code>" lines. Falls back to extracting
    any valid ICD-10 codes from the text if the format is broken.

    Returns list of {"event_code": str, "icd_version": "10", "raw_label": str}
    """
    events = []

    # Primary parser: look for the formatted "Predictions:" section
    pred_section_match = re.search(r"Predictions?\s*:?\s*\n(.*?)(?=\n\n|\Z)", text, re.DOTALL | re.IGNORECASE)
    pred_section = pred_section_match.group(1) if pred_section_match else text

    # Match the standard format with optional trailing description
    line_pattern = re.compile(
        r"-?\s*Age\s+(\d+)y\s+(\d+)d\s*:\s*Diagnosis\s+ICD-10\s+([A-Za-z]\d{2}[A-Za-z0-9]?)",
        re.IGNORECASE,
    )

    for m in line_pattern.finditer(pred_section):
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

    # Fallback 1: look for parenthetical codes like "hypertension (I10)"
    if len(events) < 3:
        paren_codes = re.findall(r"\(([A-Z]\d{2}[A-Z0-9]?)\)", text)
        existing = {e["event_code"] for e in events}
        for code in paren_codes:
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

    # Fallback 2: extract any standalone valid ICD-10 codes from the text
    if len(events) < 3:
        bare_pattern = re.compile(r"\b([A-Z]\d{2}[A-Z0-9]?)\b")
        existing = {e["event_code"] for e in events}
        for m in bare_pattern.finditer(text):
            code = m.group(1)
            # Skip codes that look like ages or dates
            if code[0] in {"Y", "X"} and code[1:].isdigit():
                if int(code[1:]) > 90:  # likely an age, not a Y92-style code
                    continue
            if code not in existing and len(code) >= 3:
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


# Mapping of common medical terms to ICD-10 codes (post-processing fallback)
MEDICAL_TERM_TO_ICD = {
    "hypertension": "I10",
    "essential hypertension": "I10",
    "high blood pressure": "I10",
    "type 2 diabetes": "E11",
    "type ii diabetes": "E11",
    "diabetes mellitus": "E11",
    "diabetes": "E11",
    "hyperlipidemia": "E78",
    "high cholesterol": "E78",
    "lipid disorder": "E78",
    "hypothyroidism": "E03",
    "hyperthyroidism": "E05",
    "chronic kidney disease": "N18",
    "ckd": "N18",
    "acute kidney injury": "N17",
    "aki": "N17",
    "depression": "F32",
    "anxiety": "F41",
    "nicotine dependence": "F17",
    "smoking": "F17",
    "alcohol use": "F10",
    "alcoholism": "F10",
    "atrial fibrillation": "I48",
    "afib": "I48",
    "heart failure": "I50",
    "chf": "I50",
    "coronary artery disease": "I25",
    "cad": "I25",
    "ischemic heart disease": "I25",
    "copd": "J44",
    "asthma": "J45",
    "respiratory failure": "J96",
    "pneumonia": "J18",
    "sepsis": "A41",
    "anemia": "D64",
    "iron deficiency anemia": "D50",
    "obesity": "E66",
    "gerd": "K21",
    "diverticulosis": "K57",
    "diverticular disease": "K57",
    "long-term medication": "Z79",
    "long-term drug therapy": "Z79",
    "history of disease": "Z87",
    "personal history": "Z87",
    "encounter for procedure": "Z51",
    "aftercare": "Z51",
}
