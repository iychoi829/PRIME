"""Distributional metric computations for trajectory evaluation.

Depends only on distrib_schema, numpy, scipy. Five metric families:
A. Event type distribution (JSD, calibration)
B. Code frequency per event type (Jaccard, Spearman, coverage, JSD)
C. Timing distributions (KS tests, summary stats)
D. Drug class distribution (JSD)
E. ICD chapter distribution (JSD)
"""

import numpy as np
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, spearmanr

from distrib_schema import StandardEvent, PatientPrediction, EvalRun


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _jsd(p_counts: Counter, q_counts: Counter) -> float:
    """Jensen-Shannon divergence between two count distributions.

    Returns JSD in [0, 1] (not the sqrt distance).
    """
    all_keys = set(p_counts.keys()) | set(q_counts.keys())
    if not all_keys:
        return 0.0
    p_total = sum(p_counts.values())
    q_total = sum(q_counts.values())
    if p_total == 0 or q_total == 0:
        return 1.0
    keys = sorted(all_keys)
    p = np.array([p_counts.get(k, 0) / p_total for k in keys])
    q = np.array([q_counts.get(k, 0) / q_total for k in keys])
    # scipy jensenshannon returns sqrt(JSD); square to get JSD
    return float(jensenshannon(p, q) ** 2)


def _flatten_events(run: EvalRun, which: str, cohort: Optional[str] = None) -> list:
    """Flatten all events from an EvalRun (predicted or ground_truth).

    Args:
        run: EvalRun with patient predictions
        which: "predicted" or "ground_truth"
        cohort: if set, only include patients from this cohort
    """
    events = []
    for pp in run.patients:
        if cohort and pp.cohort != cohort:
            continue
        events.extend(getattr(pp, which))
    return events


# ---------------------------------------------------------------------------
# A. Event type distribution
# ---------------------------------------------------------------------------

def event_type_distribution(events: list) -> dict:
    """P(event_type) over a collection of StandardEvents."""
    counts = Counter(e.event_type for e in events)
    total = sum(counts.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def event_type_jsd(pred_events: list, actual_events: list) -> float:
    """JSD between event type distributions."""
    p = Counter(e.event_type for e in pred_events)
    q = Counter(e.event_type for e in actual_events)
    return _jsd(p, q)


def event_type_calibration(pred_events: list, actual_events: list) -> dict:
    """Per-type predicted fraction vs actual fraction."""
    p_dist = event_type_distribution(pred_events)
    a_dist = event_type_distribution(actual_events)
    all_types = set(p_dist.keys()) | set(a_dist.keys())
    cal = {}
    for t in sorted(all_types):
        cal[t] = {
            "pred_frac": p_dist.get(t, 0.0),
            "actual_frac": a_dist.get(t, 0.0),
        }
    return cal


# ---------------------------------------------------------------------------
# B. Code frequency per event type
# ---------------------------------------------------------------------------

def code_frequency(events: list, event_type: str, truncate_icd: int = 3) -> Counter:
    """Code counts for a given event type.

    Args:
        truncate_icd: for diagnosis/procedure, truncate code to this many chars.
    """
    counts = Counter()
    for e in events:
        if e.event_type != event_type:
            continue
        code = e.event_code
        if truncate_icd and event_type in ("diagnosis", "procedure") and len(code) > truncate_icd:
            code = code[:truncate_icd]
        counts[code] += 1
    return counts


def topk_overlap_jaccard(
    pred_events: list,
    actual_events: list,
    event_type: str,
    k: int = 20,
    truncate_icd: int = 3,
) -> float:
    """Jaccard similarity of top-K code sets between predicted and actual."""
    p_freq = code_frequency(pred_events, event_type, truncate_icd)
    a_freq = code_frequency(actual_events, event_type, truncate_icd)
    p_topk = set(c for c, _ in p_freq.most_common(k))
    a_topk = set(c for c, _ in a_freq.most_common(k))
    if not p_topk and not a_topk:
        return 1.0
    if not p_topk or not a_topk:
        return 0.0
    return len(p_topk & a_topk) / len(p_topk | a_topk)


def code_rank_correlation(
    pred_events: list,
    actual_events: list,
    event_type: str,
    truncate_icd: int = 3,
) -> Optional[float]:
    """Spearman rho of code frequencies over shared codes."""
    p_freq = code_frequency(pred_events, event_type, truncate_icd)
    a_freq = code_frequency(actual_events, event_type, truncate_icd)
    shared = sorted(set(p_freq.keys()) & set(a_freq.keys()))
    if len(shared) < 3:
        return None
    p_vals = np.array([p_freq[c] for c in shared], dtype=float)
    a_vals = np.array([a_freq[c] for c in shared], dtype=float)
    rho, _ = spearmanr(p_vals, a_vals)
    return float(rho)


def code_coverage(
    pred_events: list,
    actual_events: list,
    event_type: str,
    truncate_icd: int = 3,
) -> float:
    """Fraction of actual unique codes appearing in predictions."""
    p_freq = code_frequency(pred_events, event_type, truncate_icd)
    a_freq = code_frequency(actual_events, event_type, truncate_icd)
    if not a_freq:
        return 1.0
    return len(set(p_freq.keys()) & set(a_freq.keys())) / len(a_freq)


def code_frequency_jsd(
    pred_events: list,
    actual_events: list,
    event_type: str,
    truncate_icd: int = 3,
) -> float:
    """JSD over code frequency distributions for a given event type."""
    p_freq = code_frequency(pred_events, event_type, truncate_icd)
    a_freq = code_frequency(actual_events, event_type, truncate_icd)
    return _jsd(p_freq, a_freq)


# ---------------------------------------------------------------------------
# C. Timing distributions
# ---------------------------------------------------------------------------

def timing_distributions(
    pred_events: list,
    actual_events: list,
    patient_predictions: list,
) -> dict:
    """KS tests on timing distributions + summary stats.

    Tests:
    - First predicted event age vs first actual future event age
    - All predicted event ages vs all actual future event ages
    """
    # Collect per-patient first-event ages
    pred_first = []
    actual_first = []
    for pp in patient_predictions:
        if pp.predicted:
            pred_first.append(pp.predicted[0].age_days)
        if pp.ground_truth:
            actual_first.append(pp.ground_truth[0].age_days)

    pred_all_ages = np.array([e.age_days for e in pred_events], dtype=float)
    actual_all_ages = np.array([e.age_days for e in actual_events], dtype=float)

    result = {}

    # First-event KS test
    if len(pred_first) >= 2 and len(actual_first) >= 2:
        ks_stat, ks_p = ks_2samp(pred_first, actual_first)
        result["ks_first_event_stat"] = float(ks_stat)
        result["ks_first_event_pvalue"] = float(ks_p)
    else:
        result["ks_first_event_stat"] = None
        result["ks_first_event_pvalue"] = None

    # All-event KS test
    if len(pred_all_ages) >= 2 and len(actual_all_ages) >= 2:
        ks_stat, ks_p = ks_2samp(pred_all_ages, actual_all_ages)
        result["ks_all_events_stat"] = float(ks_stat)
        result["ks_all_events_pvalue"] = float(ks_p)
    else:
        result["ks_all_events_stat"] = None
        result["ks_all_events_pvalue"] = None

    # Summary stats
    if len(pred_all_ages) > 0:
        result["pred_mean_age_days"] = float(np.mean(pred_all_ages))
        result["pred_median_age_days"] = float(np.median(pred_all_ages))
        result["pred_std_age_days"] = float(np.std(pred_all_ages))
    else:
        result["pred_mean_age_days"] = None
        result["pred_median_age_days"] = None
        result["pred_std_age_days"] = None

    if len(actual_all_ages) > 0:
        result["actual_mean_age_days"] = float(np.mean(actual_all_ages))
        result["actual_median_age_days"] = float(np.median(actual_all_ages))
        result["actual_std_age_days"] = float(np.std(actual_all_ages))
    else:
        result["actual_mean_age_days"] = None
        result["actual_median_age_days"] = None
        result["actual_std_age_days"] = None

    return result


# ---------------------------------------------------------------------------
# D. Drug class distribution
# ---------------------------------------------------------------------------

def drug_class_jsd(pred_events: list, actual_events: list) -> float:
    """JSD between therapeutic class distributions (drug events only)."""
    p = Counter(e.drug_class for e in pred_events if e.event_type == "drug" and e.drug_class)
    q = Counter(e.drug_class for e in actual_events if e.event_type == "drug" and e.drug_class)
    if not p and not q:
        return 0.0
    return _jsd(p, q)


# ---------------------------------------------------------------------------
# E. ICD chapter distribution
# ---------------------------------------------------------------------------

def icd_chapter_jsd(pred_events: list, actual_events: list) -> float:
    """JSD between ICD-10 chapter distributions (diagnosis events only)."""
    p = Counter(e.icd_chapter for e in pred_events
                if e.event_type == "diagnosis" and e.icd_chapter)
    q = Counter(e.icd_chapter for e in actual_events
                if e.event_type == "diagnosis" and e.icd_chapter)
    if not p and not q:
        return 0.0
    return _jsd(p, q)


# ---------------------------------------------------------------------------
# Master function
# ---------------------------------------------------------------------------

@dataclass
class DistribMetrics:
    """All distributional metrics for one model evaluation."""
    # Event type
    event_type_jsd: float = 0.0
    event_type_pred_dist: dict = field(default_factory=dict)
    event_type_actual_dist: dict = field(default_factory=dict)
    event_type_calibration: dict = field(default_factory=dict)

    # Code frequency per type: {event_type: {jaccard_topk, rank_correlation, coverage, jsd}}
    code_metrics: dict = field(default_factory=dict)

    # Timing
    timing: dict = field(default_factory=dict)

    # Drug class
    drug_class_jsd: float = 0.0

    # ICD chapter
    icd_chapter_jsd: float = 0.0

    # Summary
    n_pred_events: int = 0
    n_actual_events: int = 0
    n_patients: int = 0


def compute_all_distrib_metrics(
    run: EvalRun,
    topk_k: int = 20,
    truncate_icd: int = 3,
    cohort: Optional[str] = None,
) -> DistribMetrics:
    """Compute all distributional metrics for an EvalRun."""
    pred = _flatten_events(run, "predicted", cohort)
    actual = _flatten_events(run, "ground_truth", cohort)

    patients = [pp for pp in run.patients
                if (not cohort or pp.cohort == cohort)]

    m = DistribMetrics()
    m.n_pred_events = len(pred)
    m.n_actual_events = len(actual)
    m.n_patients = len(patients)

    if not pred or not actual:
        return m

    # A. Event type
    m.event_type_jsd = event_type_jsd(pred, actual)
    m.event_type_pred_dist = event_type_distribution(pred)
    m.event_type_actual_dist = event_type_distribution(actual)
    m.event_type_calibration = event_type_calibration(pred, actual)

    # B. Code frequency per type
    all_types = set(e.event_type for e in actual) | set(e.event_type for e in pred)
    for etype in sorted(all_types):
        if etype in ("special",):
            continue
        m.code_metrics[etype] = {
            "jaccard_topk": topk_overlap_jaccard(pred, actual, etype, topk_k, truncate_icd),
            "rank_correlation": code_rank_correlation(pred, actual, etype, truncate_icd),
            "coverage": code_coverage(pred, actual, etype, truncate_icd),
            "jsd": code_frequency_jsd(pred, actual, etype, truncate_icd),
            "n_pred_unique": len(code_frequency(pred, etype, truncate_icd)),
            "n_actual_unique": len(code_frequency(actual, etype, truncate_icd)),
        }

    # C. Timing
    m.timing = timing_distributions(pred, actual, patients)

    # D. Drug class
    m.drug_class_jsd = drug_class_jsd(pred, actual)

    # E. ICD chapter
    m.icd_chapter_jsd = icd_chapter_jsd(pred, actual)

    return m


def print_distrib_summary(metrics: DistribMetrics, label: str = ""):
    """Print formatted distributional metrics summary."""
    header = f"Distributional Metrics: {label}" if label else "Distributional Metrics"
    print(f"\n{'=' * 70}")
    print(header)
    print(f"{'=' * 70}")
    print(f"  Patients evaluated:    {metrics.n_patients}")
    print(f"  Predicted events:      {metrics.n_pred_events}")
    print(f"  Ground truth events:   {metrics.n_actual_events}")

    print(f"\n  --- Event Type Distribution ---")
    print(f"  Event type JSD:        {metrics.event_type_jsd:.4f}")
    if metrics.event_type_calibration:
        print(f"  {'Type':<15s} {'Pred':>8s} {'Actual':>8s} {'Delta':>8s}")
        for t, cal in sorted(metrics.event_type_calibration.items()):
            p, a = cal["pred_frac"], cal["actual_frac"]
            print(f"  {t:<15s} {p:8.3f} {a:8.3f} {p - a:+8.3f}")

    print(f"\n  --- Code Frequency per Type ---")
    for etype, cm in sorted(metrics.code_metrics.items()):
        rc = cm["rank_correlation"]
        rc_str = f"{rc:.3f}" if rc is not None else "n/a"
        print(f"  [{etype}]")
        print(f"    Jaccard(top-{20}):    {cm['jaccard_topk']:.3f}")
        print(f"    Rank correlation:    {rc_str}")
        print(f"    Coverage:            {cm['coverage']:.3f}")
        print(f"    Code JSD:            {cm['jsd']:.4f}")
        print(f"    Unique codes:        {cm['n_pred_unique']} pred / {cm['n_actual_unique']} actual")

    print(f"\n  --- Timing ---")
    t = metrics.timing
    if t.get("ks_all_events_stat") is not None:
        print(f"  KS(all events):        {t['ks_all_events_stat']:.4f} (p={t['ks_all_events_pvalue']:.4f})")
    if t.get("ks_first_event_stat") is not None:
        print(f"  KS(first event):       {t['ks_first_event_stat']:.4f} (p={t['ks_first_event_pvalue']:.4f})")
    if t.get("pred_mean_age_days") is not None:
        print(f"  Mean age (days):       {t['pred_mean_age_days']:.0f} pred / {t['actual_mean_age_days']:.0f} actual")
        print(f"  Std age (days):        {t['pred_std_age_days']:.0f} pred / {t['actual_std_age_days']:.0f} actual")

    print(f"\n  --- Aggregate JSD ---")
    print(f"  Drug class JSD:        {metrics.drug_class_jsd:.4f}")
    print(f"  ICD chapter JSD:       {metrics.icd_chapter_jsd:.4f}")
    print(f"{'=' * 70}")
