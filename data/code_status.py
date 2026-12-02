"""Per-patient ICD code status: NEW / RECURRING / RESOLVED at a cutoff.

Motivation
----------
Carried-forward chronic codes and genuinely new diagnoses are different
prediction problems, and the aggregate Code F1 mixes them.  On MIMIC 72 % of
ground-truth slots are codes the patient has never had, while PRIME spends
only 23 % of its prediction slots on such codes (results/paper_final/
novel_vs_recurrent.json).  Tagging makes that split explicit, both for
analysis and for the prompt.

Definitions (all relative to one patient and one cutoff index)
--------------------------------------------------------------
Let H = the multiset of 3-char ICD-10 diagnosis codes in ``patient_data[:cutoff]``
and let ``cutoff_age`` be the age_days of the last pre-cutoff event.  For a code c:

    NEW        c not in H.
    RECURRING  c in H and last_seen(c) >= cutoff_age - active_window_days,
               i.e. still live at the cutoff and liable to be carried forward.
    RESOLVED   c in H and last_seen(c) <  cutoff_age - active_window_days,
               i.e. present historically but dormant for at least one window.

The partition is by RECENCY, not by repeat count: a code seen once last week is
RECURRING (it will plausibly carry forward), a code seen five times three years
ago is RESOLVED.  ``count`` and ``last_seen_days_before_cutoff`` are returned
alongside so a caller can apply a different rule without re-scanning.

``active_window_days`` default is 365.  It is a free parameter; use
``status_sensitivity()`` to report how the partition moves with it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

NEW = "new"
RECURRING = "recurring"
RESOLVED = "resolved"
STATUSES = (NEW, RECURRING, RESOLVED)

DEFAULT_ACTIVE_WINDOW_DAYS = 365


@dataclass
class CodeHistory:
    """Per-code summary of a patient's pre-cutoff diagnosis history."""
    code: str
    count: int
    first_seen_age_days: int
    last_seen_age_days: int
    days_before_cutoff: int          # cutoff_age - last_seen_age_days
    status: str                      # RECURRING or RESOLVED (NEW never appears here)


@dataclass
class PatientCodeStatus:
    """History-derived code status for one (patient, cutoff)."""
    cutoff_age_days: int
    active_window_days: int
    by_code: dict[str, CodeHistory] = field(default_factory=dict)

    @property
    def recurring(self) -> list[CodeHistory]:
        return sorted((h for h in self.by_code.values() if h.status == RECURRING),
                      key=lambda h: (h.days_before_cutoff, -h.count))

    @property
    def resolved(self) -> list[CodeHistory]:
        return sorted((h for h in self.by_code.values() if h.status == RESOLVED),
                      key=lambda h: (h.days_before_cutoff, -h.count))

    def status_of(self, code: str) -> str:
        """Status of an arbitrary code (e.g. a prediction or a target)."""
        c = (code or "").strip().upper()[:3]
        h = self.by_code.get(c)
        return h.status if h is not None else NEW

    def counts(self) -> dict[str, int]:
        c = Counter(h.status for h in self.by_code.values())
        return {RECURRING: c.get(RECURRING, 0), RESOLVED: c.get(RESOLVED, 0)}


def _iter_history_dx(patient_data: np.ndarray, labels: list[str], cutoff_idx: int):
    """Yield (age_days, 3-char ICD-10 code) for pre-cutoff diagnosis events.

    ICD-9 diagnoses are mapped to ICD-10 with the same AHRQ 3-char crosswalk the
    ground truth uses, so history and targets live in one code space; unmappable
    ICD-9 codes are skipped (as they are in the GT builder).
    """
    from data.prepare_trajectory import parse_event_label
    from data.icd_conversion import icd9_to_icd10

    for row in patient_data[:cutoff_idx]:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed.get("type") != "diagnosis":
            continue
        code = (parsed.get("code") or "").strip().upper()
        if not code:
            continue
        if parsed.get("version") == "9":
            mapped = icd9_to_icd10(code)
            if mapped is None:
                continue
            code = mapped
        code = code[:3]
        if not code or not code[0].isalpha():
            continue
        yield int(row[1]), code


def compute_code_status(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    active_window_days: int = DEFAULT_ACTIVE_WINDOW_DAYS,
) -> PatientCodeStatus:
    """Build the NEW/RECURRING/RESOLVED view of a patient's history at a cutoff."""
    events = list(_iter_history_dx(patient_data, labels, cutoff_idx))
    if not events:
        return PatientCodeStatus(cutoff_age_days=0, active_window_days=active_window_days)

    cutoff_age = max(age for age, _ in events)
    agg: dict[str, list[int]] = {}
    for age, code in events:
        a = agg.setdefault(code, [0, age, age])   # count, first, last
        a[0] += 1
        a[1] = min(a[1], age)
        a[2] = max(a[2], age)

    out = PatientCodeStatus(cutoff_age_days=cutoff_age, active_window_days=active_window_days)
    for code, (count, first, last) in agg.items():
        dbc = cutoff_age - last
        out.by_code[code] = CodeHistory(
            code=code, count=count, first_seen_age_days=first, last_seen_age_days=last,
            days_before_cutoff=dbc,
            status=RECURRING if dbc <= active_window_days else RESOLVED,
        )
    return out


def tag_codes(codes, status: PatientCodeStatus) -> dict[str, str]:
    """Map each code in ``codes`` to its status. Codes absent from history -> NEW."""
    return {c: status.status_of(c) for c in codes}


def format_status_block(
    status: PatientCodeStatus,
    max_recurring: int = 8,
    max_resolved: int = 6,
) -> str:
    """Render the status view for prompt injection.

    Example
    -------
    - Active/recurring (carried forward): I10 (x6, last 12d), E11 (x4, last 40d)
    - Resolved (dormant >365d): S72 (x1, last 820d)
    """
    lines = []
    rec = status.recurring[:max_recurring]
    if rec:
        parts = [f"{h.code} (x{h.count}, last {h.days_before_cutoff}d)" for h in rec]
        lines.append("- Active/recurring (likely carried forward): " + ", ".join(parts))
    res = status.resolved[:max_resolved]
    if res:
        parts = [f"{h.code} (x{h.count}, last {h.days_before_cutoff}d)" for h in res]
        lines.append(f"- Resolved (dormant >{status.active_window_days}d): " + ", ".join(parts))
    return "\n".join(lines)


def status_sensitivity(
    patient_data: np.ndarray,
    labels: list[str],
    cutoff_idx: int,
    windows=(90, 180, 365, 730),
) -> dict[int, dict[str, int]]:
    """How the recurring/resolved split moves with the window. For reporting."""
    return {w: compute_code_status(patient_data, labels, cutoff_idx, w).counts() for w in windows}


__all__ = [
    "NEW", "RECURRING", "RESOLVED", "STATUSES", "DEFAULT_ACTIVE_WINDOW_DAYS",
    "CodeHistory", "PatientCodeStatus",
    "compute_code_status", "tag_codes", "format_status_block", "status_sensitivity",
]
