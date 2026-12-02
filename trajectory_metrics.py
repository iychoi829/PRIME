"""Set-based trajectory quality metrics for Delphi vs TinyLoRA+GEPA.

Evaluates generated trajectories as event sets — no probability extraction
needed. Both models generate N events; we compare those event sets against
ground truth using precision/recall/F1/Jaccard at multiple granularity levels,
graded bipartite matching, diversity, and timing accuracy.

Usage:
    from trajectory_metrics import compute_trajectory_set_metrics, print_trajectory_set_summary
    metrics = compute_trajectory_set_metrics(eval_run, cohort="emb_0")
    print_trajectory_set_summary(metrics, "Delphi")
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

_LOCAL_DIR = str(Path(__file__).resolve().parent)
if _LOCAL_DIR not in sys.path:
    sys.path.insert(0, _LOCAL_DIR)

from distrib_schema import EvalRun, PatientPrediction, StandardEvent


# ---------------------------------------------------------------------------
# Set extraction at 4 granularity levels
# ---------------------------------------------------------------------------

def _type_set(events: list) -> set:
    """Extract set of event types, e.g. {'drug', 'diagnosis'}."""
    return {e.event_type for e in events if e.event_type}


def _drug_class_set(events: list) -> set:
    """Extract set of drug classes, e.g. {'Opioids', 'ACE inhibitors'}."""
    return {e.drug_class for e in events if e.drug_class}


def _icd_chapter_set(events: list) -> set:
    """Extract set of ICD chapters, e.g. {'I', 'K'}."""
    return {e.icd_chapter for e in events if e.icd_chapter}


def _clinical_group_set(events: list) -> set:
    """Extract set of clinical action groups, e.g. {'Acute Cardiac', 'Renal Disease'}."""
    return {e.clinical_group for e in events if e.clinical_group}


def _ccsr_body_system_set(events: list) -> set:
    """Extract set of CCSR body systems, e.g. {'CIR', 'END'}."""
    return {e.ccsr_body_system for e in events if getattr(e, 'ccsr_body_system', '')}


def _code_set(events: list) -> set:
    """Extract set of (event_type, event_code) tuples."""
    return {(e.event_type, e.event_code) for e in events if e.event_code}


# ---------------------------------------------------------------------------
# Set metrics (precision, recall, F1, Jaccard)
# ---------------------------------------------------------------------------

def _set_metrics(pred_set: set, gt_set: set) -> dict:
    """Compute precision, recall, F1, and Jaccard for two sets."""
    if not pred_set and not gt_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "jaccard": 1.0}
    if not pred_set or not gt_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}

    overlap = pred_set & gt_set
    precision = len(overlap) / len(pred_set)
    recall = len(overlap) / len(gt_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    jaccard = len(overlap) / len(pred_set | gt_set)

    return {"precision": precision, "recall": recall, "f1": f1, "jaccard": jaccard}


# ---------------------------------------------------------------------------
# Graded bipartite match
# ---------------------------------------------------------------------------

def _event_match_score(pred: StandardEvent, gt: StandardEvent, truncate_icd: int = 3,
                       steep: bool = False) -> float:
    """Graded match score between two StandardEvents.

    When steep=True (diagnosis only):
        1.0: exact code match, 0.5: same 2-char prefix, 0.2: same chapter, 0.0: otherwise
    Default:
        1.0: exact code match, 0.5: same chapter/drug class, 0.1: same type, 0.0: diff type
    """
    if pred.event_type != gt.event_type:
        return 0.0

    pred_code = pred.event_code
    gt_code = gt.event_code

    # Truncate ICD codes for comparison
    if pred.event_type in ("diagnosis", "procedure"):
        pred_code_trunc = pred_code[:truncate_icd]
        gt_code_trunc = gt_code[:truncate_icd]
    else:
        pred_code_trunc = pred_code
        gt_code_trunc = gt_code

    # Exact match (after truncation)
    if pred_code_trunc.lower() == gt_code_trunc.lower():
        return 1.0

    # Steep scoring for diagnoses
    if steep and pred.event_type == "diagnosis":
        if (len(pred_code) >= 2 and len(gt_code) >= 2
                and pred_code[:2].lower() == gt_code[:2].lower()):
            return 0.5
        if pred.icd_chapter and gt.icd_chapter and pred.icd_chapter == gt.icd_chapter:
            return 0.2
        return 0.0

    # Default scoring
    # Same ICD chapter for diagnoses
    if pred.event_type == "diagnosis" and pred.icd_chapter and gt.icd_chapter:
        if pred.icd_chapter == gt.icd_chapter:
            return 0.5

    # Same drug class
    if pred.event_type == "drug" and pred.drug_class and gt.drug_class:
        if pred.drug_class == gt.drug_class:
            return 0.5

    # Same type, different code
    return 0.1


def greedy_bipartite_match(
    predicted: list,
    ground_truth: list,
    truncate_icd: int = 3,
    steep: bool = False,
) -> float:
    """Greedy bipartite matching with graded scores.

    Computes all (gt, pred) pair scores, sorts descending, assigns greedily
    (each event used at most once). Returns average score over ground truth
    events (0.0 if no ground truth).
    """
    if not ground_truth:
        return 1.0 if not predicted else 0.0
    if not predicted:
        return 0.0

    # Compute all pair scores
    pairs = []
    for gi, gt_ev in enumerate(ground_truth):
        for pi, pr_ev in enumerate(predicted):
            score = _event_match_score(pr_ev, gt_ev, truncate_icd, steep=steep)
            if score > 0:
                pairs.append((score, gi, pi))

    # Sort by score descending (greedy assignment)
    pairs.sort(key=lambda x: -x[0])

    used_gt = set()
    used_pred = set()
    total_score = 0.0

    for score, gi, pi in pairs:
        if gi in used_gt or pi in used_pred:
            continue
        total_score += score
        used_gt.add(gi)
        used_pred.add(pi)

    return total_score / len(ground_truth)


# ---------------------------------------------------------------------------
# Diversity metrics
# ---------------------------------------------------------------------------

def _diversity(events: list) -> dict:
    """Compute diversity of a set of events."""
    if not events:
        return {"unique_types": 0, "unique_codes": 0, "unique_classes": 0,
                "unique_chapters": 0, "n_events": 0, "code_diversity": 0.0}

    n = len(events)
    unique_types = len(_type_set(events))
    unique_codes = len(_code_set(events))
    unique_classes = len(_drug_class_set(events))
    unique_chapters = len(_icd_chapter_set(events))

    return {
        "unique_types": unique_types,
        "unique_codes": unique_codes,
        "unique_classes": unique_classes,
        "unique_chapters": unique_chapters,
        "n_events": n,
        "code_diversity": unique_codes / n if n > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Timing metrics
# ---------------------------------------------------------------------------

def _timing_metrics(predicted: list, ground_truth: list, tau: float = 30.0) -> dict:
    """Compute timing accuracy between predicted and ground truth events.

    Uses position-matched comparison (pred[i] vs gt[i]) for paired metrics,
    plus overall distribution comparison.

    Args:
        tau: Normalization constant for exponential decay score (days).

    Returns dict with:
        mae_days: mean absolute error in days (position-matched)
        median_ae_days: median absolute error in days
        timing_score: mean exp(-|diff|/tau), same as rewards.py timing_match_score
        mean_pred_age: mean predicted age_days
        mean_gt_age: mean ground truth age_days
        n_paired: number of position-matched pairs
    """
    if not predicted or not ground_truth:
        return {"mae_days": None, "median_ae_days": None, "timing_score": 0.0,
                "mean_pred_age": None, "mean_gt_age": None, "n_paired": 0}

    n_paired = min(len(predicted), len(ground_truth))
    diffs = []
    scores = []
    for i in range(n_paired):
        diff = abs(predicted[i].age_days - ground_truth[i].age_days)
        diffs.append(diff)
        scores.append(math.exp(-diff / tau))

    pred_ages = [e.age_days for e in predicted]
    gt_ages = [e.age_days for e in ground_truth]

    return {
        "mae_days": float(np.mean(diffs)),
        "median_ae_days": float(np.median(diffs)),
        "timing_score": float(np.mean(scores)),
        "mean_pred_age": float(np.mean(pred_ages)),
        "mean_gt_age": float(np.mean(gt_ages)),
        "n_paired": n_paired,
    }


# ---------------------------------------------------------------------------
# Per-patient metrics
# ---------------------------------------------------------------------------

def compute_patient_set_metrics(patient: PatientPrediction, truncate_icd: int = 3,
                                steep: bool = False) -> dict:
    """Compute all set-based metrics for a single patient prediction."""
    pred = patient.predicted
    gt = patient.ground_truth

    # Set metrics at 6 levels
    type_m = _set_metrics(_type_set(pred), _type_set(gt))
    class_m = _set_metrics(_drug_class_set(pred), _drug_class_set(gt))
    chapter_m = _set_metrics(_icd_chapter_set(pred), _icd_chapter_set(gt))
    clin_grp_m = _set_metrics(_clinical_group_set(pred), _clinical_group_set(gt))
    ccsr_m = _set_metrics(_ccsr_body_system_set(pred), _ccsr_body_system_set(gt))
    code_m = _set_metrics(_code_set(pred), _code_set(gt))

    # Graded bipartite match
    graded = greedy_bipartite_match(pred, gt, truncate_icd, steep=steep)

    # Diversity
    pred_div = _diversity(pred)
    gt_div = _diversity(gt)

    # Timing
    timing = _timing_metrics(pred, gt)

    return {
        "type": type_m,
        "drug_class": class_m,
        "icd_chapter": chapter_m,
        "clinical_group": clin_grp_m,
        "ccsr_body_system": ccsr_m,
        "code": code_m,
        "graded_match": graded,
        "pred_diversity": pred_div,
        "gt_diversity": gt_div,
        "timing": timing,
        "n_predicted": len(pred),
        "n_ground_truth": len(gt),
    }


# ---------------------------------------------------------------------------
# Novel vs recurring diagnosis metrics
# ---------------------------------------------------------------------------

def compute_novel_recurring_metrics(patient: PatientPrediction, truncate_icd: int = 3) -> dict | None:
    """Compute F1 separately for novel and recurring diagnoses.

    Novel = diagnosis code NOT in patient's history_dx_codes.
    Recurring = diagnosis code IS in patient's history_dx_codes.

    Returns None if history_dx_codes is empty (old JSON backward compat).
    """
    if not patient.history_dx_codes:
        return None

    history = set(c.upper() for c in patient.history_dx_codes)

    def _dx_codes(events):
        codes = set()
        for e in events:
            if e.event_type == "diagnosis" and e.event_code:
                codes.add(e.event_code[:truncate_icd].upper())
        return codes

    pred_codes = _dx_codes(patient.predicted)
    gt_codes = _dx_codes(patient.ground_truth)

    if not gt_codes:
        return None

    # Split into novel and recurring
    pred_novel = pred_codes - history
    pred_recur = pred_codes & history
    gt_novel = gt_codes - history
    gt_recur = gt_codes & history

    novel_m = _set_metrics(pred_novel, gt_novel) if gt_novel or pred_novel else {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
    recur_m = _set_metrics(pred_recur, gt_recur) if gt_recur or pred_recur else {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}

    novel_frac = len(gt_novel) / len(gt_codes) if gt_codes else 0.0

    return {
        "novel": novel_m,
        "recurring": recur_m,
        "novel_fraction": novel_frac,
    }


# ---------------------------------------------------------------------------
# Top-N hit rate
# ---------------------------------------------------------------------------

def compute_hit_rate(patient: PatientPrediction, truncate_icd: int = 3) -> dict:
    """Compute whether at least one prediction matches at each granularity level.

    Returns dict with chapter_hit, code_hit, clinical_group_hit (bool→float 0/1).
    """
    pred = patient.predicted
    gt = patient.ground_truth

    pred_chapters = _icd_chapter_set(pred)
    gt_chapters = _icd_chapter_set(gt)
    chapter_hit = 1.0 if (pred_chapters & gt_chapters) else 0.0

    pred_groups = _clinical_group_set(pred)
    gt_groups = _clinical_group_set(gt)
    group_hit = 1.0 if (pred_groups & gt_groups) else 0.0

    pred_ccsr = _ccsr_body_system_set(pred)
    gt_ccsr = _ccsr_body_system_set(gt)
    ccsr_hit = 1.0 if (pred_ccsr & gt_ccsr) else 0.0

    # Code hit with truncation
    def _trunc_codes(events):
        codes = set()
        for e in events:
            if e.event_type in ("diagnosis", "procedure") and e.event_code:
                codes.add(e.event_code[:truncate_icd].upper())
            elif e.event_code:
                codes.add(e.event_code.upper())
        return codes

    pred_codes = _trunc_codes(pred)
    gt_codes = _trunc_codes(gt)
    code_hit = 1.0 if (pred_codes & gt_codes) else 0.0

    return {
        "chapter_hit": chapter_hit,
        "code_hit": code_hit,
        "clinical_group_hit": group_hit,
        "ccsr_hit": ccsr_hit,
    }


# ---------------------------------------------------------------------------
# Aggregate dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrajectorySetMetrics:
    """Aggregated set-based trajectory metrics across patients."""
    n_patients: int = 0
    n_pred_events: int = 0
    n_gt_events: int = 0

    # Set metrics at each level: mean and std
    type_precision: float = 0.0
    type_recall: float = 0.0
    type_f1: float = 0.0
    type_jaccard: float = 0.0

    drug_class_precision: float = 0.0
    drug_class_recall: float = 0.0
    drug_class_f1: float = 0.0
    drug_class_jaccard: float = 0.0

    icd_chapter_precision: float = 0.0
    icd_chapter_recall: float = 0.0
    icd_chapter_f1: float = 0.0
    icd_chapter_jaccard: float = 0.0

    clinical_group_precision: float = 0.0
    clinical_group_recall: float = 0.0
    clinical_group_f1: float = 0.0
    clinical_group_jaccard: float = 0.0

    ccsr_body_system_precision: float = 0.0
    ccsr_body_system_recall: float = 0.0
    ccsr_body_system_f1: float = 0.0
    ccsr_body_system_jaccard: float = 0.0

    code_precision: float = 0.0
    code_recall: float = 0.0
    code_f1: float = 0.0
    code_jaccard: float = 0.0

    # Graded match
    graded_match_mean: float = 0.0
    graded_match_std: float = 0.0

    # Diversity (predicted)
    pred_code_diversity_mean: float = 0.0
    pred_unique_codes_mean: float = 0.0
    pred_unique_types_mean: float = 0.0

    # Timing
    timing_mae_days: float = 0.0
    timing_median_ae_days: float = 0.0
    timing_score_mean: float = 0.0
    timing_score_std: float = 0.0

    # Std devs for key metrics
    type_f1_std: float = 0.0
    code_f1_std: float = 0.0
    icd_chapter_f1_std: float = 0.0
    drug_class_f1_std: float = 0.0
    clinical_group_f1_std: float = 0.0
    ccsr_body_system_f1_std: float = 0.0

    # Novel vs recurring diagnosis metrics
    novel_f1: float = 0.0
    novel_f1_std: float = 0.0
    novel_precision: float = 0.0
    novel_recall: float = 0.0
    recurring_f1: float = 0.0
    recurring_f1_std: float = 0.0
    recurring_precision: float = 0.0
    recurring_recall: float = 0.0
    novel_fraction: float = 0.0

    # Hit rate
    hit_rate_chapter: float = 0.0
    hit_rate_code: float = 0.0
    hit_rate_clinical_group: float = 0.0
    hit_rate_ccsr: float = 0.0


def compute_trajectory_set_metrics(
    run: EvalRun,
    cohort: Optional[str] = None,
    truncate_icd: int = 3,
) -> TrajectorySetMetrics:
    """Compute macro-averaged set-based metrics from an EvalRun."""
    patients = run.patients
    if cohort:
        patients = [p for p in patients if p.cohort == cohort]

    if not patients:
        return TrajectorySetMetrics()

    # Collect per-patient metrics
    all_metrics = [compute_patient_set_metrics(p, truncate_icd) for p in patients]

    n = len(all_metrics)
    n_pred = sum(m["n_predicted"] for m in all_metrics)
    n_gt = sum(m["n_ground_truth"] for m in all_metrics)

    def _mean(values):
        return float(np.mean(values)) if values else 0.0

    def _std(values):
        return float(np.std(values)) if values else 0.0

    # Extract per-level arrays
    def _level_stats(level_key):
        prec = [m[level_key]["precision"] for m in all_metrics]
        rec = [m[level_key]["recall"] for m in all_metrics]
        f1 = [m[level_key]["f1"] for m in all_metrics]
        jacc = [m[level_key]["jaccard"] for m in all_metrics]
        return _mean(prec), _mean(rec), _mean(f1), _mean(jacc), _std(f1)

    tp, tr, tf, tj, tf_s = _level_stats("type")
    cp, cr, cf, cj, cf_s = _level_stats("drug_class")
    ip, ir, if_, ij, if_s = _level_stats("icd_chapter")
    gp, gr, gf, gj, gf_s = _level_stats("clinical_group")
    bp, br, bf, bj, bf_s = _level_stats("ccsr_body_system")
    kp, kr, kf, kj, kf_s = _level_stats("code")

    graded = [m["graded_match"] for m in all_metrics]

    pred_div = [m["pred_diversity"]["code_diversity"] for m in all_metrics]
    pred_codes = [m["pred_diversity"]["unique_codes"] for m in all_metrics]
    pred_types = [m["pred_diversity"]["unique_types"] for m in all_metrics]

    # Timing (only from patients with paired events)
    timing_maes = [m["timing"]["mae_days"] for m in all_metrics if m["timing"]["mae_days"] is not None]
    timing_medians = [m["timing"]["median_ae_days"] for m in all_metrics if m["timing"]["median_ae_days"] is not None]
    timing_scores = [m["timing"]["timing_score"] for m in all_metrics if m["timing"]["n_paired"] > 0]

    # Novel/recurring metrics
    novel_metrics = [compute_novel_recurring_metrics(p, truncate_icd) for p in patients]
    novel_metrics = [nm for nm in novel_metrics if nm is not None]

    novel_f1s = [nm["novel"]["f1"] for nm in novel_metrics]
    novel_precs = [nm["novel"]["precision"] for nm in novel_metrics]
    novel_recs = [nm["novel"]["recall"] for nm in novel_metrics]
    recur_f1s = [nm["recurring"]["f1"] for nm in novel_metrics]
    recur_precs = [nm["recurring"]["precision"] for nm in novel_metrics]
    recur_recs = [nm["recurring"]["recall"] for nm in novel_metrics]
    novel_fracs = [nm["novel_fraction"] for nm in novel_metrics]

    # Hit rate
    hit_rates = [compute_hit_rate(p, truncate_icd) for p in patients]
    chapter_hits = [hr["chapter_hit"] for hr in hit_rates]
    code_hits = [hr["code_hit"] for hr in hit_rates]
    group_hits = [hr["clinical_group_hit"] for hr in hit_rates]
    ccsr_hits = [hr["ccsr_hit"] for hr in hit_rates]

    return TrajectorySetMetrics(
        n_patients=n,
        n_pred_events=n_pred,
        n_gt_events=n_gt,
        type_precision=tp, type_recall=tr, type_f1=tf, type_jaccard=tj,
        drug_class_precision=cp, drug_class_recall=cr, drug_class_f1=cf, drug_class_jaccard=cj,
        icd_chapter_precision=ip, icd_chapter_recall=ir, icd_chapter_f1=if_, icd_chapter_jaccard=ij,
        clinical_group_precision=gp, clinical_group_recall=gr, clinical_group_f1=gf, clinical_group_jaccard=gj,
        ccsr_body_system_precision=bp, ccsr_body_system_recall=br, ccsr_body_system_f1=bf, ccsr_body_system_jaccard=bj,
        code_precision=kp, code_recall=kr, code_f1=kf, code_jaccard=kj,
        graded_match_mean=_mean(graded),
        graded_match_std=_std(graded),
        pred_code_diversity_mean=_mean(pred_div),
        pred_unique_codes_mean=_mean(pred_codes),
        pred_unique_types_mean=_mean(pred_types),
        timing_mae_days=_mean(timing_maes),
        timing_median_ae_days=_mean(timing_medians),
        timing_score_mean=_mean(timing_scores),
        timing_score_std=_std(timing_scores),
        type_f1_std=tf_s,
        code_f1_std=kf_s,
        icd_chapter_f1_std=if_s,
        drug_class_f1_std=cf_s,
        clinical_group_f1_std=gf_s,
        ccsr_body_system_f1_std=bf_s,
        novel_f1=_mean(novel_f1s),
        novel_f1_std=_std(novel_f1s),
        novel_precision=_mean(novel_precs),
        novel_recall=_mean(novel_recs),
        recurring_f1=_mean(recur_f1s),
        recurring_f1_std=_std(recur_f1s),
        recurring_precision=_mean(recur_precs),
        recurring_recall=_mean(recur_recs),
        novel_fraction=_mean(novel_fracs),
        hit_rate_chapter=_mean(chapter_hits),
        hit_rate_code=_mean(code_hits),
        hit_rate_clinical_group=_mean(group_hits),
        hit_rate_ccsr=_mean(ccsr_hits),
    )


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

ICD10_CHAPTER_NAMES = {
    "A": "Infectious diseases",
    "B": "Infectious diseases",
    "C": "Neoplasms",
    "D": "Blood/immune disorders",
    "E": "Endocrine/metabolic",
    "F": "Mental/behavioral",
    "G": "Nervous system",
    "H": "Eye/ear",
    "I": "Circulatory",
    "J": "Respiratory",
    "K": "Digestive",
    "L": "Skin",
    "M": "Musculoskeletal",
    "N": "Genitourinary",
    "O": "Pregnancy",
    "P": "Perinatal",
    "Q": "Congenital",
    "R": "Symptoms/signs",
    "S": "Injury",
    "T": "Injury/poisoning",
    "U": "Special codes",
    "V": "External causes",
    "W": "External causes",
    "X": "External causes",
    "Y": "External causes",
    "Z": "Health services",
}


def compute_per_group_metrics(
    run: EvalRun,
    level: str = "icd_chapter",
    cohort: Optional[str] = None,
    min_count: int = 5,
) -> dict[str, dict]:
    """Compute per-disease-group precision/recall/F1 across all patients.

    For each group (e.g. ICD chapter "I", drug class "Opioids"):
      - TP = predicted AND in ground truth
      - FP = predicted but NOT in ground truth
      - FN = in ground truth but NOT predicted
    Aggregated across all patients, then precision/recall/F1/support computed.

    Args:
        run: EvalRun with patient predictions.
        level: Granularity — "icd_chapter", "code", "drug_class", "type".
        cohort: Optional cohort filter.
        min_count: Minimum total occurrences (TP+FP+FN) to include a group.

    Returns:
        Dict mapping group name → {precision, recall, f1, tp, fp, fn, support}.
    """
    extractors = {
        "type": _type_set,
        "drug_class": _drug_class_set,
        "icd_chapter": _icd_chapter_set,
        "clinical_group": _clinical_group_set,
        "ccsr_body_system": _ccsr_body_system_set,
        "code": _code_set,
    }
    extract = extractors[level]

    patients = run.patients
    if cohort:
        patients = [p for p in patients if p.cohort == cohort]

    # Accumulate TP/FP/FN per group
    from collections import defaultdict
    tp_counts: dict = defaultdict(int)
    fp_counts: dict = defaultdict(int)
    fn_counts: dict = defaultdict(int)

    for patient in patients:
        pred_set = extract(patient.predicted)
        gt_set = extract(patient.ground_truth)

        for g in pred_set & gt_set:
            tp_counts[g] += 1
        for g in pred_set - gt_set:
            fp_counts[g] += 1
        for g in gt_set - pred_set:
            fn_counts[g] += 1

    # Compute metrics per group
    all_groups = set(tp_counts) | set(fp_counts) | set(fn_counts)
    results = {}
    for g in sorted(all_groups, key=str):
        tp = tp_counts[g]
        fp = fp_counts[g]
        fn = fn_counts[g]
        total = tp + fp + fn
        if total < min_count:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        results[str(g)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,  # number of ground truth occurrences
        }

    return results


def print_per_group_summary(
    group_metrics: dict[str, dict],
    level: str = "icd_chapter",
    label: str = "",
):
    """Print a formatted per-disease-group summary table."""
    if not group_metrics:
        print(f"\n  No per-group metrics to display.\n")
        return

    hdr = f"PER-DISEASE ACCURACY — {level}"
    if label:
        hdr += f" — {label}"

    print(f"\n{'=' * 75}")
    print(hdr)
    print(f"{'=' * 75}")
    print(f"  {'Group':<32s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s}  {'TP':>4s} {'FP':>4s} {'FN':>4s} {'Sup':>4s}")
    print(f"  {'-' * 70}")

    macro_p, macro_r, macro_f1 = 0.0, 0.0, 0.0
    total_tp, total_fp, total_fn = 0, 0, 0

    for g in sorted(group_metrics.keys(), key=lambda k: -group_metrics[k]["f1"]):
        m = group_metrics[g]
        # Build display name
        display = str(g)
        if level == "icd_chapter" and isinstance(g, str) and len(g) == 1:
            chapter_name = ICD10_CHAPTER_NAMES.get(g, "")
            if chapter_name:
                display = f"{g} ({chapter_name})"
        elif level == "clinical_group":
            from data.clinical_groups import CLINICAL_GROUP_NAMES
            desc = CLINICAL_GROUP_NAMES.get(g, "")
            if desc:
                display = f"{g} ({desc})"
        elif level == "ccsr_body_system":
            from data.ccsr_groups import CCSR_BODY_SYSTEM_NAMES
            desc = CCSR_BODY_SYSTEM_NAMES.get(g, "")
            if desc:
                display = f"{g} ({desc})"

        print(f"  {display:<32s} {m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f}"
              f"  {m['tp']:>4d} {m['fp']:>4d} {m['fn']:>4d} {m['support']:>4d}")

        macro_p += m["precision"]
        macro_r += m["recall"]
        macro_f1 += m["f1"]
        total_tp += m["tp"]
        total_fp += m["fp"]
        total_fn += m["fn"]

    n = len(group_metrics)
    print(f"  {'-' * 70}")

    # Macro average
    print(f"  {'Macro avg':<32s} {macro_p/n:>7.3f} {macro_r/n:>7.3f} {macro_f1/n:>7.3f}")

    # Micro average
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    print(f"  {'Micro avg':<32s} {micro_p:>7.3f} {micro_r:>7.3f} {micro_f1:>7.3f}")

    print(f"  ({n} groups, {total_tp} TP, {total_fp} FP, {total_fn} FN)")
    print(f"{'=' * 75}\n")


def print_trajectory_set_summary(metrics: TrajectorySetMetrics, label: str = ""):
    """Print a formatted summary of trajectory set metrics."""
    hdr = f"SET-BASED TRAJECTORY METRICS"
    if label:
        hdr += f" — {label}"

    print(f"\n{'=' * 60}")
    print(hdr)
    print(f"{'=' * 60}")
    print(f"  Patients:          {metrics.n_patients}")
    print(f"  Predicted events:  {metrics.n_pred_events}")
    print(f"  Ground truth evts: {metrics.n_gt_events}")
    print()

    print("  Level              Precision   Recall      F1          Jaccard")
    print("  " + "-" * 62)
    for level, prefix in [
        ("Type", "type"),
        ("Drug class", "drug_class"),
        ("ICD chapter", "icd_chapter"),
        ("Clinical group", "clinical_group"),
        ("CCSR body system", "ccsr_body_system"),
        ("Code", "code"),
    ]:
        p = getattr(metrics, f"{prefix}_precision")
        r = getattr(metrics, f"{prefix}_recall")
        f = getattr(metrics, f"{prefix}_f1")
        j = getattr(metrics, f"{prefix}_jaccard")
        s = getattr(metrics, f"{prefix}_f1_std")
        print(f"  {level:<18} {p:>8.4f}    {r:>8.4f}    {f:>8.4f}    {j:>8.4f}  (F1 std: {s:.4f})")

    print()
    print(f"  Graded match:      {metrics.graded_match_mean:.4f}  (std: {metrics.graded_match_std:.4f})")
    print(f"  Pred diversity:    {metrics.pred_code_diversity_mean:.4f}  "
          f"(avg {metrics.pred_unique_codes_mean:.1f} unique codes, "
          f"{metrics.pred_unique_types_mean:.1f} unique types)")
    print()
    print(f"  Timing MAE:        {metrics.timing_mae_days:.1f} days")
    print(f"  Timing median AE:  {metrics.timing_median_ae_days:.1f} days")
    print(f"  Timing score:      {metrics.timing_score_mean:.4f}  "
          f"(std: {metrics.timing_score_std:.4f})  [exp(-|diff|/30)]")
    print()
    print(f"  Hit rate (chapter):       {metrics.hit_rate_chapter:.4f}")
    print(f"  Hit rate (code):          {metrics.hit_rate_code:.4f}")
    print(f"  Hit rate (clinical grp):  {metrics.hit_rate_clinical_group:.4f}")
    if metrics.novel_fraction > 0:
        print()
        print(f"  Novel dx F1:       {metrics.novel_f1:.4f}  (std: {metrics.novel_f1_std:.4f})")
        print(f"  Novel precision:   {metrics.novel_precision:.4f}")
        print(f"  Novel recall:      {metrics.novel_recall:.4f}")
        print(f"  Recurring dx F1:   {metrics.recurring_f1:.4f}  (std: {metrics.recurring_f1_std:.4f})")
        print(f"  Recurring prec:    {metrics.recurring_precision:.4f}")
        print(f"  Recurring recall:  {metrics.recurring_recall:.4f}")
        print(f"  Novel fraction:    {metrics.novel_fraction:.4f}")
    print(f"{'=' * 60}\n")
