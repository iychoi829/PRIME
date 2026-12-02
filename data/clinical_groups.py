"""ICD-10 code → clinical action group mapping.

Maps 3-character ICD-10 prefixes to clinically actionable subspecialty groups,
following the same pattern as drug_classes.py. ~13 groups covering the major
clinical subspecialties encountered in MIMIC-IV.
"""

# ICD-10 range → clinical group
# Each entry: (start_prefix, end_prefix, group_name)
# Ranges are inclusive on both ends, compared lexicographically on 3-char prefix.
_CLINICAL_GROUP_RANGES = [
    # Acute Cardiac: I20–I52 (MI, heart failure, arrhythmia)
    ("I20", "I52", "Acute Cardiac"),
    # Cerebrovascular: I60–I69 (stroke, TIA)
    ("I60", "I69", "Cerebrovascular"),
    # Hypertension/Vascular: I10–I15, I70–I99
    ("I10", "I15", "Hypertension/Vascular"),
    ("I70", "I99", "Hypertension/Vascular"),
    # Diabetes/Metabolic: E08–E13, E70–E88
    ("E08", "E13", "Diabetes/Metabolic"),
    ("E70", "E88", "Diabetes/Metabolic"),
    # Malignancy: C00–D49
    ("C00", "D49", "Malignancy"),
    # Acute Infection: A00–B99, J09–J18
    ("A00", "B99", "Acute Infection"),
    ("J09", "J18", "Acute Infection"),
    # Chronic Respiratory: J40–J99
    ("J40", "J99", "Chronic Respiratory"),
    # Renal Disease: N17–N19
    ("N17", "N19", "Renal Disease"),
    # Mental/Substance: F01–F99
    ("F01", "F99", "Mental/Substance"),
    # GI Disease: K00–K95
    ("K00", "K95", "GI Disease"),
    # Injury/Poisoning: S00–T88
    ("S00", "T88", "Injury/Poisoning"),
    # Administrative: Z00–Z99
    ("Z00", "Z99", "Administrative"),
]

# Pre-build a lookup dict keyed by 3-char prefix for O(1) access.
# Populated lazily on first call.
_PREFIX_CACHE: dict[str, str] | None = None


def _build_prefix_cache() -> dict[str, str]:
    """Expand range table into a dict mapping every 3-char prefix to its group."""
    cache: dict[str, str] = {}
    for start, end, group in _CLINICAL_GROUP_RANGES:
        # start and end share the same letter prefix (or span letters for Malignancy C-D)
        start_letter, start_num = start[0], int(start[1:])
        end_letter, end_num = end[0], int(end[1:])

        if start_letter == end_letter:
            for num in range(start_num, end_num + 1):
                prefix = f"{start_letter}{num:02d}"
                cache[prefix] = group
        else:
            # Span multiple letters (e.g. C00–D49)
            for letter_ord in range(ord(start_letter), ord(end_letter) + 1):
                letter = chr(letter_ord)
                lo = start_num if letter == start_letter else 0
                hi = end_num if letter == end_letter else 99
                for num in range(lo, hi + 1):
                    prefix = f"{letter}{num:02d}"
                    cache[prefix] = group
    return cache


def get_clinical_group(icd10_code: str) -> str:
    """Get the clinical action group for an ICD-10 code.

    Args:
        icd10_code: ICD-10 code (e.g. "I25", "I251", "E11.9").

    Returns:
        Clinical group name (e.g. "Acute Cardiac") or "Other".
    """
    global _PREFIX_CACHE
    if _PREFIX_CACHE is None:
        _PREFIX_CACHE = _build_prefix_cache()

    if not icd10_code or not icd10_code[0].isalpha():
        return "Other"

    prefix = icd10_code[:3].upper()
    # Ensure 3 chars (pad with 0 if code is shorter, e.g. "I2" → "I20")
    if len(prefix) < 3:
        prefix = prefix.ljust(3, "0")

    return _PREFIX_CACHE.get(prefix, "Other")


# Group display names for per-group tables (analogous to ICD10_CHAPTER_NAMES)
CLINICAL_GROUP_NAMES = {
    "Acute Cardiac": "MI, heart failure, arrhythmia",
    "Cerebrovascular": "Stroke, TIA",
    "Hypertension/Vascular": "HTN, PAD, aortic disease",
    "Diabetes/Metabolic": "DM, metabolic syndrome",
    "Malignancy": "All cancers + benign neoplasms",
    "Acute Infection": "Sepsis, pneumonia, viral/bacterial",
    "Chronic Respiratory": "COPD, asthma",
    "Renal Disease": "AKI, CKD",
    "Mental/Substance": "Depression, substance use, psychosis",
    "GI Disease": "GI bleed, liver disease, GERD",
    "Injury/Poisoning": "Trauma, drug toxicity",
    "Administrative": "Health service encounters",
    "Other": "Nervous, MSK, skin, eye/ear, etc.",
}
