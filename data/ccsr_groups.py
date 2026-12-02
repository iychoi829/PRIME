"""ICD-10 code → AHRQ CCSR body system mapping.

Uses the Clinical Classifications Software Refined (CCSR) v2026.1 from AHRQ HCUP
to map 3-character ICD-10-CM prefixes to one of 21 body systems.

For prefixes where sub-codes span multiple body systems, the majority-vote
body system (most sub-codes) is used. The full prefix→body-system mapping
is pre-computed in data/ccsr/prefix_to_body_system.json.

Reference:
    Healthcare Cost and Utilization Project (HCUP). CCSR for ICD-10-CM Diagnoses,
    v2026.1. Agency for Healthcare Research and Quality (AHRQ).
    https://hcup-us.ahrq.gov/toolssoftware/ccsr/dxccsr.jsp
"""

import json
from pathlib import Path

_CCSR_DIR = Path(__file__).parent / "ccsr"
_PREFIX_CACHE: dict[str, str] | None = None
_ICD9_CACHE: dict[str, str] | None = None


def _load_prefix_map() -> dict[str, str]:
    """Load pre-computed 3-char ICD-10 prefix → CCSR body system mapping."""
    with open(_CCSR_DIR / "prefix_to_body_system.json") as f:
        return json.load(f)


def _load_icd9_map() -> dict[str, str]:
    """Load pre-computed 3-char ICD-9 prefix → CCSR body system mapping.

    Built by routing ICD-9 prefix → padded full ICD-9 → ICD-10 (via CMS GEM
    in `icdmappings` package) → CCSR body system.
    """
    with open(_CCSR_DIR / "icd9_prefix_to_icd10_and_ccsr.json") as f:
        raw = json.load(f)
    return {k: v["ccsr"] for k, v in raw.items()}


def get_ccsr_body_system(code: str, icd_version: str = "10") -> str:
    """Get the CCSR body system for an ICD-9 or ICD-10 code.

    Args:
        code: ICD-9 or ICD-10 code (e.g. "I25", "250", "E11.9", "401").
        icd_version: "9" or "10". Default "10". Auto-detected if code starts
            with a digit (treated as ICD-9 numeric prefix).

    Returns:
        3-letter CCSR body system code (e.g. "CIR", "END") or "".
    """
    global _PREFIX_CACHE, _ICD9_CACHE
    if not code:
        return ""

    # Auto-detect ICD-9 from numeric prefix (overrides version arg).
    is_icd9 = (icd_version == "9") or code[0].isdigit()

    if is_icd9:
        if _ICD9_CACHE is None:
            _ICD9_CACHE = _load_icd9_map()
        prefix = code[:3].upper()
        return _ICD9_CACHE.get(prefix, "")

    if _PREFIX_CACHE is None:
        _PREFIX_CACHE = _load_prefix_map()

    if not code[0].isalpha():
        return ""

    prefix = code[:3].upper()
    if len(prefix) < 3:
        prefix = prefix.ljust(3, "0")

    return _PREFIX_CACHE.get(prefix, "")


# 21 CCSR body systems with display names
CCSR_BODY_SYSTEM_NAMES = {
    "BLD": "Blood/Immune",
    "CIR": "Circulatory",
    "DIG": "Digestive",
    "EAR": "Ear/Mastoid",
    "END": "Endocrine/Metabolic",
    "EYE": "Eye/Adnexa",
    "FAC": "Health Services",
    "GEN": "Genitourinary",
    "INF": "Infectious/Parasitic",
    "INJ": "Injury/Poisoning",
    "MAL": "Congenital/Chromosomal",
    "MBD": "Mental/Behavioral",
    "MUS": "Musculoskeletal",
    "NEO": "Neoplasms",
    "NVS": "Nervous System",
    "PNL": "Perinatal",
    "PRG": "Pregnancy/Childbirth",
    "RSP": "Respiratory",
    "SKN": "Skin/Subcutaneous",
    "SYM": "Symptoms/Signs",
    "XXX": "External Causes",
}
