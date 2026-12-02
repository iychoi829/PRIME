"""ICD-9 → ICD-10 conversion.

Default table ("prefix"): the AHRQ-derived prefix mapping `data/ccsr/icd9_prefix_to_icd10_and_ccsr.json`
(851 ICD-9 prefixes covering ~97.8% of training-set codes), used for every reported result.
Alternative ("gem"): the CMS General Equivalence Mappings
`data/ccsr/icd9_to_icd10_gem.json` (built from the public CMS GEM files), full code first,
then 4- and 3-character prefix, 3-character ICD-10 category by plurality.
Select with the environment variable ICD9_MAP_TABLE=prefix|gem|gem_unspec (read once at import);
`gem_unspec` resolves a 3-character ICD-9 category through its unspecified code (xxx.9) before plurality.
`icd9_to_icd10(code)` returns the 3-character ICD-10 category or None (caller drops the event).
"""
import json
import os
from pathlib import Path
from typing import Optional

_MAP_PATH = Path(__file__).parent / "ccsr" / "icd9_prefix_to_icd10_and_ccsr.json"
_GEM_PATH = Path(__file__).parent / "ccsr" / "icd9_to_icd10_gem.json"
MAP_TABLE = os.environ.get("ICD9_MAP_TABLE", "prefix").lower()
if MAP_TABLE not in ("prefix", "gem", "gem_unspec"):
    raise ValueError(f"ICD9_MAP_TABLE must be 'prefix', 'gem' or 'gem_unspec', got {MAP_TABLE!r}")
_cache: Optional[dict] = None
_gem_cache: Optional[dict] = None


def _load_map() -> dict:
    global _cache
    if _cache is None:
        with open(_MAP_PATH) as f:
            _cache = json.load(f)
    return _cache


def _load_gem() -> dict:
    global _gem_cache
    if _gem_cache is None:
        with open(_GEM_PATH) as f:
            _gem_cache = json.load(f)
    return _gem_cache


def icd9_to_icd10_prefix(code: str) -> Optional[str]:
    """AHRQ-derived prefix table: 4-char prefix first, then 3-char. Example: "451" -> "I80"."""
    if not code:
        return None
    m = _load_map()
    if len(code) >= 4 and code[:4] in m:
        icd10 = m[code[:4]].get("icd10", "")
        return icd10[:3] if icd10 else None
    if code[:3] in m:
        icd10 = m[code[:3]].get("icd10", "")
        return icd10[:3] if icd10 else None
    return None


def icd9_to_icd10_gem(code: str) -> Optional[str]:
    """CMS GEM crosswalk: full code, then 4-char, then 3-char prefix (plurality 3-char ICD-10 category)."""
    if not code:
        return None
    g = _load_gem()
    c = code.replace(".", "").upper()
    p3 = g["p3_unspec"] if MAP_TABLE == "gem_unspec" else g["p3"]
    for key, tab in ((c, g["full"]), (c[:4], g["p4"]), (c[:3], p3)):
        if key in tab:
            return tab[key][:3]
    return None


def icd9_to_icd10(code: str) -> Optional[str]:
    """Convert an ICD-9 code to a 3-char ICD-10 category with the table selected by ICD9_MAP_TABLE."""
    if MAP_TABLE in ("gem", "gem_unspec"):
        return icd9_to_icd10_gem(code)
    return icd9_to_icd10_prefix(code)


if MAP_TABLE != "prefix":
    print(f"  [icd_conversion] ICD9_MAP_TABLE={MAP_TABLE}: all ICD-9 diagnosis codes mapped with the CMS GEM crosswalk", flush=True)
