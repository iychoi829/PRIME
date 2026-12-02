"""Clinical specialty assignment for v27 routing architecture.

Replaces K-means cluster assignment with clinically-defined specialty groups
based on the dominant CCSR body system in the patient's diagnosis history.

8 specialties + generalist:
    0: cardiac        (CIR)
    1: metabolic      (END)
    2: renal_gu       (GEN)
    3: digestive      (DIG)
    4: neuro_mental   (NVS + MBD)
    5: onco_heme      (NEO + BLD)
    6: msk_trauma     (MUS + INJ)
    7: generalist     (low-dominance + RSP/INF/SKN/etc. catchall + no-history)

Patients are hard-assigned to the specialty whose CCSR body systems dominate
their pre-cutoff history (≥30% of dx events). FAC (admin/Z-codes) and SYM
(symptoms/signs) are excluded from the dominance computation since they
aren't clinical specialties.
"""

from collections import Counter
from typing import Optional

from data.ccsr_groups import get_ccsr_body_system

# Stable ordering — specialty index used in the .npz labels array.
SPECIALTIES = [
    "cardiac",
    "metabolic",
    "renal_gu",
    "digestive",
    "neuro_mental",
    "onco_heme",
    "msk_trauma",
    "generalist",
]
SPECIALTY_TO_INDEX = {name: i for i, name in enumerate(SPECIALTIES)}
INDEX_TO_SPECIALTY = {i: name for i, name in enumerate(SPECIALTIES)}

# 8 specialty buckets covering the 21 CCSR body systems.
# Body systems not listed → fold into "generalist".
CCSR_TO_SPECIALTY: dict[str, str] = {
    "CIR": "cardiac",
    "END": "metabolic",
    "GEN": "renal_gu",
    "DIG": "digestive",
    "NVS": "neuro_mental",
    "MBD": "neuro_mental",
    "NEO": "onco_heme",
    "BLD": "onco_heme",
    "MUS": "msk_trauma",
    "INJ": "msk_trauma",
}

# CCSR systems excluded from dominance computation (not clinical specialties).
EXCLUDED_CCSR = {"", "XXX", "FAC", "SYM"}


def patient_specialty_counts(patient_data, labels) -> Counter:
    """Count CCSR body systems across all diagnoses in a patient's history.

    Args:
        patient_data: np.ndarray with shape (n_events, 3) — (?, age_days, token_id).
        labels: list of label strings (the dataset vocabulary).

    Returns:
        Counter of {ccsr_body_system: count}, excluding FAC/SYM/XXX.
    """
    from data.prepare_trajectory import parse_event_label

    counts: Counter = Counter()
    for row in patient_data:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed.get("type") != "diagnosis":
            continue
        code = parsed.get("code", "")
        version = parsed.get("version", "10")
        if not code:
            continue
        ccsr = get_ccsr_body_system(code, icd_version=version)
        if ccsr in EXCLUDED_CCSR:
            continue
        counts[ccsr] += 1
    return counts


def specialty_distribution(ccsr_counts: Counter) -> dict[str, float]:
    """Aggregate CCSR counts into the 8-specialty distribution.

    Args:
        ccsr_counts: Counter from patient_specialty_counts().

    Returns:
        Dict {specialty_name: fraction}, summing to 1.0. Specialties not
        present have fraction 0. Empty input → all zeros.
    """
    if not ccsr_counts:
        return {sp: 0.0 for sp in SPECIALTIES}
    total = sum(ccsr_counts.values())
    bucket_counts: Counter = Counter()
    for ccsr, n in ccsr_counts.items():
        bucket = CCSR_TO_SPECIALTY.get(ccsr, "generalist")  # catch-all
        bucket_counts[bucket] += n
    return {sp: bucket_counts.get(sp, 0) / total for sp in SPECIALTIES}


def assign_specialty(
    distribution: dict[str, float],
    min_dominance: float = 0.30,
) -> str:
    """Hard-assign a patient to a single specialty.

    Args:
        distribution: from specialty_distribution(). Empty / all-zero → 'generalist'.
        min_dominance: Top specialty must reach this fraction of the patient's
            history; otherwise the patient is multimorbid and goes to 'generalist'.

    Returns:
        Specialty name from SPECIALTIES.
    """
    if not distribution or all(v == 0.0 for v in distribution.values()):
        return "generalist"
    # Exclude generalist from dominance race — it's a fallback, not a target
    candidates = {k: v for k, v in distribution.items() if k != "generalist"}
    if not candidates:
        return "generalist"
    top_sp, top_frac = max(candidates.items(), key=lambda kv: kv[1])
    if top_frac < min_dominance:
        return "generalist"
    return top_sp


def assign_specialty_index(distribution: dict[str, float], min_dominance: float = 0.30) -> int:
    """Same as assign_specialty but returns the integer index 0-7."""
    return SPECIALTY_TO_INDEX[assign_specialty(distribution, min_dominance)]
