"""Trajectory reward computation for GRPO training.

Multi-component reward comparing predicted future events against actual continuation:
- Event match (type + code similarity)
- Timing match (exponential decay based on day difference)
- Value match (for labs/vitals with numeric values)
- Parse compliance (whether output lines parse correctly)
"""

import math
import os
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from data.prepare_trajectory import (
    ParsedEvent,
    parse_trajectory_output,
    parse_ranked_output,
    ICD10_CHAPTERS,
)


DEFAULT_REWARD_WEIGHTS = {
    "event": 0.5,
    "timing": 0.3,
    "value": 0.1,
    "parse": 0.1,
}


def _icd9_to_chapter(code: str) -> str:
    """Map ICD-9 diagnosis code to approximate ICD-10 chapter letter.

    Based on standard ICD-9-CM to ICD-10-CM chapter correspondence.
    """
    if not code:
        return ""
    # V-codes → Z (Factors influencing health status)
    if code[0] == 'V':
        return "Z"
    # E-codes → varies, but mostly external causes
    if code[0] == 'E':
        # E800-E999 → V,W,X,Y (external causes) — use Y as catch-all
        return "Y"
    # Numeric ICD-9 ranges
    try:
        num = int(code[:3])
    except ValueError:
        return ""
    if 1 <= num <= 139:      return "A"  # Infectious diseases → A/B
    if 140 <= num <= 239:    return "C"  # Neoplasms → C/D
    if 240 <= num <= 279:    return "E"  # Endocrine/metabolic → E
    if 280 <= num <= 289:    return "D"  # Blood diseases → D
    if 290 <= num <= 319:    return "F"  # Mental disorders → F
    if 320 <= num <= 389:    return "G"  # Nervous system → G/H
    if 390 <= num <= 459:    return "I"  # Circulatory → I
    if 460 <= num <= 519:    return "J"  # Respiratory → J
    if 520 <= num <= 579:    return "K"  # Digestive → K
    if 580 <= num <= 629:    return "N"  # Genitourinary → N
    if 630 <= num <= 679:    return "O"  # Pregnancy → O
    if 680 <= num <= 709:    return "L"  # Skin → L
    if 710 <= num <= 739:    return "M"  # Musculoskeletal → M
    if 740 <= num <= 759:    return "Q"  # Congenital → Q
    if 760 <= num <= 779:    return "P"  # Perinatal → P
    if 780 <= num <= 799:    return "R"  # Symptoms/signs → R
    if 800 <= num <= 999:    return "S"  # Injury → S/T
    return ""


def _get_diagnosis_chapter(code: str, icd_version: str) -> str:
    """Get ICD-10 chapter letter from a diagnosis code (handles both ICD-9 and ICD-10).

    When icd_version="10" but the code is numeric (e.g. "250"), the model
    likely output an ICD-9 code despite the ICD-10 format instruction.
    Fall back to ICD-9 chapter mapping in that case.
    """
    if not code:
        return ""
    if icd_version == "10":
        if code[0].isalpha():
            return code[0].upper()
        # Numeric code mislabeled as ICD-10 → try ICD-9 mapping
        return _icd9_to_chapter(code)
    elif icd_version == "9":
        return _icd9_to_chapter(code)
    # Unknown version — try both
    if code[0].isalpha():
        return code[0].upper()
    return _icd9_to_chapter(code)


# Graded-reward partial-credit weights, parameterized for the reward-shaping
# ablation. Defaults reproduce the submitted scheme exactly
# (exact 1.0 / same-chapter 0.5 / same-type 0.1). Set via env so a training job
# selects a scheme without any code change:
#   exact-only:  REWARD_CHAPTER_CREDIT=0.0  REWARD_TYPE_CREDIT=0.0
#   weak:        REWARD_CHAPTER_CREDIT=0.25 REWARD_TYPE_CREDIT=0.0
#   submitted:   REWARD_CHAPTER_CREDIT=0.5  REWARD_TYPE_CREDIT=0.1   (default)
#   strong:      REWARD_CHAPTER_CREDIT=0.75 REWARD_TYPE_CREDIT=0.5
_CHAPTER_CREDIT = float(os.environ.get("REWARD_CHAPTER_CREDIT", "0.5"))
_TYPE_CREDIT = float(os.environ.get("REWARD_TYPE_CREDIT", "0.1"))


def event_match_score(
    pred: ParsedEvent,
    actual: dict,
    truncate_icd: int = 3,
    steep: bool = False,
) -> float:
    """Score how well a predicted event matches the actual event.

    Args:
        pred: Parsed predicted event.
        actual: Ground truth dict with keys: event_type, event_code, icd_version.
        truncate_icd: Truncate ICD codes to this many characters for comparison.
        steep: If True, use steeper scoring for diagnoses:
            1.0 exact 3-char, 0.5 same 2-char prefix, 0.2 same chapter, 0.0 otherwise.

    Returns:
        Score in [0, 1].
    """
    pred_type = pred.event_type
    actual_type = actual["event_type"]

    # Different event type
    if pred_type != actual_type:
        return 0.0

    pred_code = pred.event_code
    actual_code = actual["event_code"]

    # Truncate ICD codes for comparison
    if pred_type in ("diagnosis", "procedure"):
        pred_code_trunc = pred_code[:truncate_icd]
        actual_code_trunc = actual_code[:truncate_icd]
    else:
        pred_code_trunc = pred_code
        actual_code_trunc = actual_code

    # Exact match (after truncation)
    if pred_code_trunc.lower() == actual_code_trunc.lower():
        return 1.0

    # Steep scoring for diagnoses: finer gradient within chapters
    if steep and pred_type == "diagnosis":
        # 2-char prefix match (e.g. I25 vs I21 share "I2")
        if (len(pred_code) >= 2 and len(actual_code) >= 2
                and pred_code[:2].lower() == actual_code[:2].lower()):
            return 0.5
        # Same ICD chapter
        pred_chapter = _get_diagnosis_chapter(pred.event_code, pred.icd_version)
        actual_chapter = _get_diagnosis_chapter(actual_code, actual.get("icd_version", ""))
        if pred_chapter and actual_chapter and pred_chapter == actual_chapter:
            return 0.2
        # Wrong chapter
        return 0.0

    # Default scoring
    # Same ICD chapter for diagnoses (cross-version: ICD-9 mapped to ICD-10 chapters)
    if pred_type == "diagnosis":
        pred_chapter = _get_diagnosis_chapter(pred.event_code, pred.icd_version)
        actual_chapter = _get_diagnosis_chapter(actual_code, actual.get("icd_version", ""))
        if pred_chapter and actual_chapter and pred_chapter == actual_chapter:
            return _CHAPTER_CREDIT

    # Same drug therapeutic class → 0.5
    if pred_type == "drug":
        from data.drug_classes import same_drug_class
        if same_drug_class(pred_code, actual_code):
            return 0.5

    # Same type, different code
    return _TYPE_CREDIT


def timing_match_score(
    pred_age_days: int,
    actual_age_days: int,
    tau: float = 30.0,
) -> float:
    """Score timing prediction quality using exponential decay.

    Args:
        pred_age_days: Predicted event age in days.
        actual_age_days: Actual event age in days.
        tau: Normalization constant (days). Default 30 = 1 month.

    Returns:
        Score in (0, 1]: exp(-|pred - actual| / tau)
    """
    diff = abs(pred_age_days - actual_age_days)
    return math.exp(-diff / tau)


def value_match_score(
    pred_value: Optional[float],
    actual_value: Optional[float],
) -> float:
    """Score value prediction for labs/vitals.

    Args:
        pred_value: Predicted numeric value (None if not applicable).
        actual_value: Actual numeric value (None if not applicable).

    Returns:
        Score in [0, 1]:
        - If both have values: max(0, 1 - |pred - actual|)
        - If neither has value: 0.5 (neutral)
        - If only one has value: 0.25 (partial credit)
    """
    if pred_value is None and actual_value is None:
        return 0.5  # neutral for non-valued events

    if pred_value is None or actual_value is None:
        return 0.25  # one has value, other doesn't

    return max(0.0, 1.0 - abs(pred_value - actual_value))


def _compute_set_chapter_f1(
    predicted: list[ParsedEvent],
    ground_truth_events: list[dict],
) -> float:
    """Compute set-based chapter-level F1 between predicted and ground truth events.

    Maps each diagnosis to its ICD chapter, then computes F1 over the sets.
    Non-diagnosis events are compared by (event_type, code[:3]) tuples.

    Returns F1 in [0, 1].
    """
    pred_set = set()
    for p in predicted:
        if p.event_type == "diagnosis":
            ch = _get_diagnosis_chapter(p.event_code, p.icd_version)
            if ch:
                pred_set.add(f"dx_ch:{ch}")
            else:
                pred_set.add(f"dx:{p.event_code[:3]}")
        else:
            pred_set.add(f"{p.event_type}:{p.event_code[:3]}")

    gt_set = set()
    for g in ground_truth_events:
        if g["event_type"] == "diagnosis":
            ch = _get_diagnosis_chapter(g["event_code"], g.get("icd_version", ""))
            if ch:
                gt_set.add(f"dx_ch:{ch}")
            else:
                gt_set.add(f"dx:{g['event_code'][:3]}")
        else:
            gt_set.add(f"{g['event_type']}:{g['event_code'][:3]}")

    if not pred_set and not gt_set:
        return 1.0
    if not pred_set or not gt_set:
        return 0.0

    intersection = pred_set & gt_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gt_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _compute_graded_set_reward(
    predicted: list[ParsedEvent],
    ground_truth_events: list[dict],
    steep: bool = False,
) -> float:
    """Graded bipartite matching between predicted and ground truth event sets.

    Uses event_match_score() for pairwise scores, then Hungarian algorithm
    for optimal assignment. Returns mean matched score normalized by
    max(n_pred, n_gt) to penalize both over- and under-prediction.
    """
    n_pred = len(predicted)
    n_gt = len(ground_truth_events)
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    # Build score matrix (maximize → negate for min-cost assignment)
    scores = np.zeros((n_pred, n_gt))
    for i, pred in enumerate(predicted):
        for j, gt in enumerate(ground_truth_events):
            scores[i, j] = event_match_score(pred, gt, steep=steep)

    row_idx, col_idx = linear_sum_assignment(-scores)  # maximize
    matched_score = sum(scores[r, c] for r, c in zip(row_idx, col_idx))

    # Normalize by max to penalize wrong count
    return matched_score / max(n_pred, n_gt)


def _get_cohort_top_chapters(
    cohort_chapter_probs: dict[str, float],
    k: int = 3,
) -> set[str]:
    """Return the top-k most prevalent ICD chapter letters for a cohort.

    Args:
        cohort_chapter_probs: Dict mapping ICD chapter letter -> probability.
        k: Number of top chapters to return.

    Returns:
        Set of chapter letters (e.g. {"I", "E", "Z"}).
    """
    if not cohort_chapter_probs:
        return set()
    sorted_chapters = sorted(cohort_chapter_probs.items(), key=lambda x: -x[1])
    return {ch for ch, _ in sorted_chapters[:k]}


def patient_specificity_score(
    predicted_events: list[ParsedEvent],
    patient_history_chapters: set[str],
    cohort_top_chapters: set[str],
) -> float:
    """Score how patient-specific the predictions are (vs cohort-dominant chapters).

    Rewards predicting chapters from THIS patient's history that are NOT in the
    cohort's top-k dominant chapters. This incentivizes the adapter to learn
    patient-level signal rather than cohort-level priors (which GEPA already handles).

    Args:
        predicted_events: Parsed predicted events from model output.
        patient_history_chapters: Set of ICD chapter letters from patient's history.
        cohort_top_chapters: Set of top-k chapter letters for the cohort.

    Returns:
        Score in [0, 1]. Fraction of predicted chapters that are patient-specific
        (in patient history but not in cohort top-k).
    """
    if not predicted_events:
        return 0.0

    # Get chapters of predicted diagnoses
    pred_chapters = set()
    for p in predicted_events:
        if p.event_type == "diagnosis":
            ch = _get_diagnosis_chapter(p.event_code, p.icd_version)
            if ch:
                pred_chapters.add(ch)

    if not pred_chapters:
        return 0.0

    # Patient-specific = in patient history but NOT in cohort top-k
    patient_specific = patient_history_chapters - cohort_top_chapters

    # Fraction of predictions that target patient-specific chapters
    n_specific = len(pred_chapters & patient_specific)
    return n_specific / len(pred_chapters)


def extract_patient_history_chapter_set(
    patient_data,
    labels: list[str],
    cutoff_idx: int,
) -> set[str]:
    """Extract the set of ICD chapter letters from a patient's history (before cutoff).

    Similar to extract_patient_chapters() but returns a set instead of formatted string.

    Args:
        patient_data: Patient data array (rows with token IDs).
        labels: Event label list.
        cutoff_idx: Index to cut history at.

    Returns:
        Set of ICD-10 chapter letters (e.g. {"I", "E", "N"}).
    """
    from data.prepare_trajectory import parse_event_label

    chapters = set()
    history = patient_data[:cutoff_idx]
    for row in history:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        label = labels[tid]
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        if parsed["type"] != "diagnosis":
            continue
        code = parsed.get("code", "")
        version = parsed.get("version", "")
        ch = _get_diagnosis_chapter(code, version)
        if ch:
            chapters.add(ch)
    return chapters


def compute_cohort_distribution_reward(
    generated_text: str,
    cohort_chapter_probs: dict[str, float],
    event_types: Optional[set] = None,
) -> float:
    """Score predictions by how well they match the cohort's ICD chapter distribution.

    Each predicted event's ICD chapter is looked up in the cohort's empirical
    chapter probability distribution. High-prevalence chapters score high,
    rare/unknown chapters score 0. Normalized to [0, 1].

    This provides a dense reward signal for GRPO: different predictions have
    different chapter distributions, creating within-group variance that the
    graded event-match reward alone cannot provide.

    Args:
        generated_text: Raw text output from the model.
        cohort_chapter_probs: Dict mapping ICD chapter letter -> probability.
            E.g. {"I": 0.30, "E": 0.15, "Z": 0.12, ...}
        event_types: If set, filter predictions to these types.

    Returns:
        Scalar reward in [0, 1].
    """
    predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not predicted:
        return 0.0

    max_prob = max(cohort_chapter_probs.values()) if cohort_chapter_probs else 1.0
    if max_prob == 0:
        return 0.0

    scores = []
    for p in predicted:
        ch = _get_diagnosis_chapter(p.event_code, p.icd_version)
        scores.append(cohort_chapter_probs.get(ch, 0.0))

    return (sum(scores) / len(scores)) / max_prob


def compute_cohort_enrichment_bonus(
    generated_text: str,
    cohort_enrichment: dict[str, float],
    event_types: Optional[set] = None,
) -> float:
    """Score predictions by how cohort-specific they are.

    Each predicted diagnosis code is scored by its log-enrichment ratio:
    enrichment = log2(P_cohort(code) / P_global(code)). Positive means this
    code is more prevalent in this cohort than globally — a cohort-specific
    prediction. Zero or negative means it's equally or less common.

    The bonus is mean enrichment across predictions, clipped to [0, 1].
    This incentivizes each cohort's adapter to learn what's UNIQUE about
    its patient subpopulation, rather than what's generically common.

    Args:
        generated_text: Raw text output from the model.
        cohort_enrichment: Dict mapping 3-char ICD-10 code -> enrichment score.
            Pre-computed as log2(P_cohort / P_global), clipped to [-5, 5].
        event_types: If set, filter predictions to these types.

    Returns:
        Scalar bonus in [0, 1].
    """
    predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not predicted or not cohort_enrichment:
        return 0.0

    scores = []
    for p in predicted:
        if p.event_type == "diagnosis":
            code = p.event_code[:3].upper()
            # Enrichment score: positive = cohort-enriched, negative = depleted
            enrich = cohort_enrichment.get(code, 0.0)
            # Map to [0, 1]: enrichment of +2 or more → 1.0, 0 → 0.5, -2 or less → 0.0
            scores.append(max(0.0, min(1.0, 0.5 + enrich / 4.0)))

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_code_enrichment(
    patient_indices: list[int],
    all_patient_indices: list[int],
    dataset,
    labels: list[str],
    event_types: set[str] | None = None,
    max_patients: int = 2000,
    min_global_count: int = 10,
) -> dict[str, float]:
    """Pre-compute code enrichment scores for a cohort.

    enrichment[code] = log2(P_cohort(code) / P_global(code))
    Clipped to [-5, 5] to avoid extreme values from rare codes.

    Args:
        patient_indices: Patient indices in this cohort.
        all_patient_indices: All patient indices across all cohorts.
        dataset: MIMICTextDataset.
        labels: Event label list.
        event_types: Filter to these event types.
        max_patients: Cap on patients to scan per group.
        min_global_count: Minimum global patient count for a code to be included.

    Returns:
        Dict mapping 3-char ICD-10 code -> enrichment score.
    """
    from collections import Counter
    from data.prepare_trajectory import parse_event_label

    def _count_codes(pids, max_n):
        counts = Counter()
        for pidx in pids[:max_n]:
            pdata = dataset.get_patient_data(int(pidx))
            seen = set()
            for row in pdata:
                tid = int(row[2])
                if 0 <= tid < len(labels):
                    label = labels[tid]
                    if label in ("Padding", "No event"):
                        continue
                    parsed = parse_event_label(label)
                    if event_types and parsed["type"] not in event_types:
                        continue
                    if parsed["type"] == "diagnosis" and parsed.get("version") == "10":
                        code = parsed.get("code", "")[:3].upper()
                        if code and code not in seen:
                            counts[code] += 1
                            seen.add(code)
        return counts

    # Count codes in cohort and globally
    cohort_counts = _count_codes(patient_indices, max_patients)
    global_counts = _count_codes(all_patient_indices, max_patients)

    n_cohort = min(len(patient_indices), max_patients)
    n_global = min(len(all_patient_indices), max_patients)

    if n_cohort == 0 or n_global == 0:
        return {}

    enrichment = {}
    for code in set(cohort_counts.keys()) | set(global_counts.keys()):
        if global_counts.get(code, 0) < min_global_count:
            continue
        p_cohort = cohort_counts.get(code, 0) / n_cohort
        p_global = global_counts.get(code, 0) / n_global
        if p_global > 0 and p_cohort > 0:
            import math
            enrich = math.log2(p_cohort / p_global)
            enrichment[code] = max(-5.0, min(5.0, enrich))  # clip
        elif p_cohort > 0:
            enrichment[code] = 5.0  # cohort-only code
        # codes only in global but not cohort: omit (enrichment would be -inf)

    return enrichment


def compute_hit_rate_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    granularity_weights: Optional[dict] = None,
) -> float:
    """v22: multi-granularity Hit Rate reward for GRPO training.

    Computes binary hit-rate at 4 granularities and returns the weighted mean.
    By default uses equal weights (0.25 each).

    Granularities:
        - chapter:    1-char ICD-10 prefix (broadest official level)
        - prefix_2:   2-char ICD prefix (sub-chapter, NOT used by default —
                      it's a "memorization" level we don't want to optimize for)
        - code:       3-char ICD code (strictest)
        - ccsr_body:  CCSR body system (anatomical, ~22 categories)
        - clin_group: Clinical group (12 disease types, "Other" excluded)

    Default weights: chapter=0.25, ccsr_body=0.25, clin_group=0.25, code=0.25
    (equal weights).

    Args:
        generated_text: Raw text output from the model.
        ground_truth_events: List of GT event dicts.
        event_types: Filter predictions to these types (e.g., {"diagnosis"}).
        granularity_weights: Override default weights.

    Returns:
        Scalar reward in [0, 1].
    """
    from data.clinical_groups import get_clinical_group
    from data.ccsr_groups import get_ccsr_body_system

    if granularity_weights is None:
        granularity_weights = {
            "chapter":   0.25,
            "ccsr_body": 0.25,
            "clin_group": 0.25,
            "code":      0.25,
        }

    predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0

    def extract_sets(events_or_parsed, is_parsed=False):
        chap, ccsr, cg, code = set(), set(), set(), set()
        for e in events_or_parsed:
            if is_parsed:
                c = (getattr(e, 'event_code', '') or '')[:3].upper()
            else:
                c = (e.get('event_code', '') if isinstance(e, dict) else '')[:3].upper()
            if not c or not c[0].isalpha():
                continue
            chap.add(c[0])
            code.add(c)
            try:
                ccsr_v = get_ccsr_body_system(c) or ''
                if ccsr_v and ccsr_v != 'XXX':
                    ccsr.add(ccsr_v)
            except Exception:
                pass
            try:
                cg_v = get_clinical_group(c) or ''
                if cg_v and cg_v != 'Other':
                    cg.add(cg_v)
            except Exception:
                pass
        return chap, ccsr, cg, code

    p_chap, p_ccsr, p_cg, p_code = extract_sets(predicted, is_parsed=True)
    g_chap, g_ccsr, g_cg, g_code = extract_sets(ground_truth_events, is_parsed=False)

    if not g_code:
        return 0.0

    h_chap = 1.0 if (p_chap & g_chap) else 0.0
    h_code = 1.0 if (p_code & g_code) else 0.0
    h_ccsr = 1.0 if (g_ccsr and (p_ccsr & g_ccsr)) else (h_code if not g_ccsr else 0.0)
    h_cg   = 1.0 if (g_cg   and (p_cg   & g_cg))   else (h_code if not g_cg   else 0.0)

    return (
        granularity_weights.get("chapter", 0.25)   * h_chap +
        granularity_weights.get("ccsr_body", 0.25) * h_ccsr +
        granularity_weights.get("clin_group", 0.25) * h_cg +
        granularity_weights.get("code", 0.25)      * h_code
    )


def compute_multigran_f1_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    granularity_weights: Optional[dict] = None,
    ranked: bool = False,
    ranked_top_k: int = 3,
) -> float:
    """v24: continuous multi-granularity set-F1 reward for GRPO training.

    Replaces v22's binary any-hit reward (5 discrete values) with continuous
    set-based F1 at each granularity, then averages with equal weights.

    Why this is better than the binary v22 reward:
        1. CONTINUOUS — every (prompt, completion) gets a distinct reward;
           GRPO gradient signal is much finer than the 5-value v22 reward.
        2. PRECISION-AWARE — penalizes hallucinated chapters/codes via the
           precision term. v22 had no penalty for predicting body systems
           that aren't in the GT.
        3. ALIGNED with the chapter-F1 metric reported in the paper, so the
           training target matches what we evaluate on.

    Granularities (same as v22):
        - chapter:    1-char ICD-10 prefix
        - code:       3-char ICD code
        - ccsr_body:  CCSR body system (~22 anatomical categories)
        - clin_group: Clinical group (12 disease types, "Other" excluded)

    Default weights: chapter=0.25, ccsr=0.25, clin_group=0.25, code=0.25

    Returns:
        Scalar reward in [0, 1].
    """
    from data.clinical_groups import get_clinical_group
    from data.ccsr_groups import get_ccsr_body_system

    if granularity_weights is None:
        granularity_weights = {
            "chapter":   0.25,
            "ccsr_body": 0.25,
            "clin_group": 0.25,
            "code":      0.25,
        }

    if ranked:
        predicted = parse_ranked_output(generated_text)[:ranked_top_k]
    else:
        predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0

    def extract_sets(events_or_parsed, is_parsed=False):
        chap, ccsr, cg, code = set(), set(), set(), set()
        for e in events_or_parsed:
            if is_parsed:
                c = (getattr(e, 'event_code', '') or '')[:3].upper()
            else:
                c = (e.get('event_code', '') if isinstance(e, dict) else '')[:3].upper()
            if not c or not c[0].isalpha():
                continue
            chap.add(c[0])
            code.add(c)
            try:
                ccsr_v = get_ccsr_body_system(c) or ''
                if ccsr_v and ccsr_v != 'XXX':
                    ccsr.add(ccsr_v)
            except Exception:
                pass
            try:
                cg_v = get_clinical_group(c) or ''
                if cg_v and cg_v != 'Other':
                    cg.add(cg_v)
            except Exception:
                pass
        return chap, ccsr, cg, code

    p_chap, p_ccsr, p_cg, p_code = extract_sets(predicted, is_parsed=True)
    g_chap, g_ccsr, g_cg, g_code = extract_sets(ground_truth_events, is_parsed=False)

    if not g_code:
        return 0.0

    def set_f1(pred_set: set, gt_set: set) -> float:
        if not gt_set:
            return 0.0  # no GT at this granularity → contribute 0
        if not pred_set:
            return 0.0
        inter = len(pred_set & gt_set)
        if inter == 0:
            return 0.0
        prec = inter / len(pred_set)
        rec = inter / len(gt_set)
        return 2 * prec * rec / (prec + rec)

    f1_chap = set_f1(p_chap, g_chap)
    f1_code = set_f1(p_code, g_code)
    f1_ccsr = set_f1(p_ccsr, g_ccsr) if g_ccsr else f1_code  # fall back to code if no CCSR GT
    f1_cg   = set_f1(p_cg,   g_cg)   if g_cg   else f1_code

    return (
        granularity_weights.get("chapter",    0.25) * f1_chap +
        granularity_weights.get("ccsr_body",  0.25) * f1_ccsr +
        granularity_weights.get("clin_group", 0.25) * f1_cg +
        granularity_weights.get("code",       0.25) * f1_code
    )


def compute_ccsr_f1_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    ranked: bool = False,
    ranked_top_k: int = 3,
) -> float:
    """v26: CCSR body system set-F1 reward.

    Single clean metric: set-based F1 over CCSR body system categories
    (~22 anatomical systems from AHRQ's CCSR classification).

    Why CCSR F1:
        - Standard clinical classification (AHRQ)
        - Right granularity for prompt-level optimization (~22 categories)
        - We're competitive on CCSR HR (+0.046 over CLMBR-full)
        - No noise from code-3 F1 (which GEPA can't influence)
        - Clinically actionable ("circulatory system diagnosis" → clinical action)

    Returns:
        Scalar reward in [0, 1].
    """
    from data.ccsr_groups import get_ccsr_body_system

    if ranked:
        predicted = parse_ranked_output(generated_text)[:ranked_top_k]
    else:
        predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0

    def extract_ccsr(events_or_parsed, is_parsed=False):
        ccsr = set()
        for e in events_or_parsed:
            if is_parsed:
                c = (getattr(e, 'event_code', '') or '')[:3].upper()
            else:
                c = (e.get('event_code', '') if isinstance(e, dict) else '')[:3].upper()
            if not c or not c[0].isalpha():
                continue
            try:
                s = get_ccsr_body_system(c) or ''
                if s and s not in ('', 'XXX'):
                    ccsr.add(s)
            except Exception:
                pass
        return ccsr

    p_ccsr = extract_ccsr(predicted, is_parsed=True)
    g_ccsr = extract_ccsr(ground_truth_events, is_parsed=False)

    if not g_ccsr:
        return 0.0
    if not p_ccsr:
        return 0.0

    inter = len(p_ccsr & g_ccsr)
    if inter == 0:
        return 0.0
    prec = inter / len(p_ccsr)
    rec = inter / len(g_ccsr)
    return 2 * prec * rec / (prec + rec)


def compute_prefix2_f1_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
) -> float:
    """2-character ICD prefix set-F1 reward.

    Harder than CCSR (~22 groups) but denser than exact Code F1 (~1000 codes).
    ~200 possible prefixes (e.g., I2, E1, N1). Targets code-level precision
    where the base model is weakest (0.124 prefix2 F1 vs CLMBR's 0.168).

    Returns:
        Scalar reward in [0, 1].
    """
    predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0

    def extract_prefix2(events_or_parsed, is_parsed=False):
        prefixes = set()
        for e in events_or_parsed:
            if is_parsed:
                c = (getattr(e, 'event_code', '') or '')[:3].upper()
            else:
                c = (e.get('event_code', '') if isinstance(e, dict) else '')[:3].upper()
            if len(c) >= 2 and c[0].isalpha():
                prefixes.add(c[:2])
        return prefixes

    p_p2 = extract_prefix2(predicted, is_parsed=True)
    g_p2 = extract_prefix2(ground_truth_events, is_parsed=False)

    if not g_p2 or not p_p2:
        return 0.0

    inter = len(p_p2 & g_p2)
    if inter == 0:
        return 0.0
    prec = inter / len(p_p2)
    rec = inter / len(g_p2)
    return 2 * prec * rec / (prec + rec)


def compute_trajectory_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    tau: float = 30.0,
    weights: Optional[dict] = None,
    event_types: Optional[set] = None,
    steep: bool = False,
    ranked: bool = False,
    ranked_top_k: int = 3,
) -> float:
    """Compute set-based trajectory reward using event + parse components only.

    Intentionally uses only w_event and w_parse (not w_timing or w_value).
    This is the reward function used by GRPO training. The clinical_k10 preset
    sets timing=0.0 and value=0.0, so those components are excluded by design.
    For a full 4-component breakdown, see compute_trajectory_reward_detailed()
    (deprecated, not used in training).

    Args:
        generated_text: Raw text output from the model.
        ground_truth_events: List of ground truth event dicts from build_trajectory_prompt.
        tau: Timing normalization constant in days (unused, kept for API compat).
        weights: Reward component weights. Only 'event' and 'parse' keys are used.
        event_types: If set, filter predictions to these types before scoring.

    Returns:
        Scalar reward in [0, 1]. Returns 0.0 if entire output is unparseable.
    """
    if weights is None:
        weights = DEFAULT_REWARD_WEIGHTS

    w_event = weights.get("event", 0.5)
    w_parse = weights.get("parse", 0.1)

    if ranked:
        # Ranked output: "1. I25\n2. E11\n..." — take top-K as the prediction set
        predicted = parse_ranked_output(generated_text)[:ranked_top_k]
    else:
        predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not predicted and not ground_truth_events:
        return 0.5  # nothing to predict, nothing generated

    if not ground_truth_events:
        return 0.0  # no ground truth to compare against

    # Parse compliance: fraction of expected events that were parsed
    n_expected = len(ground_truth_events)
    n_parsed = sum(1 for p in predicted if p.event_type != "unknown")
    parse_score = min(n_parsed / max(n_expected, 1), 1.0)

    if n_parsed == 0:
        return w_parse * 0.0  # total failure

    # Graded bipartite matching (order-independent)
    graded_score = _compute_graded_set_reward(predicted, ground_truth_events, steep=steep)

    # Combine: event weight * graded_score + parse weight * parse_score
    # Normalize so total is in [0, 1]
    total_weight = w_event + w_parse
    if total_weight == 0:
        return graded_score
    reward = (w_event * graded_score + w_parse * parse_score) / total_weight

    # Temporal coherence: penalize only if order is wrong (don't add constant
    # bonus that compresses the reward range and drowns out the event signal).
    if len(predicted) >= 2:
        ordered = sum(
            1 for i in range(len(predicted) - 1)
            if predicted[i].age_days <= predicted[i + 1].age_days
        )
        temporal_frac = ordered / (len(predicted) - 1)
        if temporal_frac < 1.0:
            reward *= (0.5 + 0.5 * temporal_frac)  # 50-100% of reward kept

    return reward


def compute_exact_code_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    truncate_icd: int = 3,
) -> float:
    """Binary code-match reward: 1.0 for exact 3-char match, 0.0 otherwise.

    Uses set-based F1 between predicted and ground truth code sets.
    Sharper than graded_match — no partial credit for same-chapter.
    """
    predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not predicted and not ground_truth_events:
        return 0.5
    if not ground_truth_events:
        return 0.0
    if not predicted:
        return 0.0

    pred_codes = set()
    for p in predicted:
        if p.event_type != "unknown":
            pred_codes.add(p.event_code[:truncate_icd].upper())

    gt_codes = set()
    for g in ground_truth_events:
        gt_codes.add(g["event_code"][:truncate_icd].upper())

    if not pred_codes and not gt_codes:
        return 0.5
    if not pred_codes or not gt_codes:
        return 0.0

    tp = len(pred_codes & gt_codes)
    prec = tp / len(pred_codes)
    rec = tp / len(gt_codes)
    if prec + rec == 0:
        return 0.0
    f1 = 2 * prec * rec / (prec + rec)
    return f1


def compute_residual_match_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    gepa_reference_codes: list[str],
    novel_weight: float = 1.5,
    overlap_weight: float = 0.3,
    event_types: Optional[set] = None,
    truncate_icd: int = 3,
    use_ranked_parser: bool = False,
) -> float:
    """Residual-match reward: encourages predicting GT codes that GEPA-only misses.

    For each predicted code:
      - In GT and in GEPA reference: small reward (overlap_weight)
      - In GT and NOT in GEPA reference: large reward (novel_weight)
      - Not in GT: 0

    Returned score is mean per predicted code (so adapter is penalized for predicting
    irrelevant codes by lowering the average).

    Args:
        generated_text: Model's raw output.
        ground_truth_events: List of GT event dicts with 'event_code', 'event_type'.
        gepa_reference_codes: List of 3-char ICD codes from GEPA-only baseline (top-K).
        novel_weight: Reward for codes in GT but not in GEPA reference.
        overlap_weight: Reward for codes in GT and in GEPA reference.
        event_types: Filter predictions to these event types (e.g., {"diagnosis"}).
        truncate_icd: ICD code character truncation (3 by default).
        use_ranked_parser: If True, parse with parse_ranked_output (for ranked framing).
    """
    if use_ranked_parser:
        predicted = parse_ranked_output(generated_text)
    else:
        predicted = parse_trajectory_output(generated_text)
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not predicted:
        return 0.0

    pred_codes = []
    seen = set()
    for p in predicted:
        if p.event_type == "unknown":
            continue
        c = (p.event_code or "")[:truncate_icd].upper()
        if not c or c in seen:
            continue
        seen.add(c)
        pred_codes.append(c)

    if not pred_codes:
        return 0.0

    gt_codes = set()
    for g in ground_truth_events:
        gt_codes.add(g["event_code"][:truncate_icd].upper())

    gepa_set = set(c[:truncate_icd].upper() for c in gepa_reference_codes if c)

    score = 0.0
    for code in pred_codes:
        if code in gt_codes:
            if code in gepa_set:
                score += overlap_weight
            else:
                score += novel_weight
    return score / len(pred_codes)


def compute_rank_weighted_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    truncate_icd: int = 3,
    weights: tuple = (1.0, 0.3, 0.1),
) -> float:
    """Rank-weighted reward: position-dependent hit scoring on ranked output.

    reward = sum over top-K: w_i if pred[i] in GT_set else 0
    Default weights: (1.0, 0.3, 0.1) — rank-1 hit = 10× rank-3 hit.
    Creates large reward variance across rollouts that differ in position of GT codes.

    Requires ranked output format "1. CODE\\n2. CODE\\n...".
    """
    predicted = parse_ranked_output(generated_text)[:len(weights)]
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0
    if not predicted:
        return 0.0

    gt_codes = set()
    for g in ground_truth_events:
        gt_codes.add(g["event_code"][:truncate_icd].upper())
    if not gt_codes:
        return 0.0

    reward = 0.0
    for i, p in enumerate(predicted):
        if i >= len(weights):
            break
        code = p.event_code[:truncate_icd].upper()
        if code in gt_codes:
            reward += weights[i]
    return reward


def compute_dcg_rank_reward(
    generated_text: str,
    ground_truth_events: list[dict],
    event_types: Optional[set] = None,
    truncate_icd: int = 3,
    max_rank: int = 5,
) -> float:
    """DCG@5 reward on ranked output: rewards GT codes at earlier ranks.

    DCG = sum_{i=1..K} (1 if pred_i in GT else 0) / log2(i+1)
    Normalized by ideal DCG (all |GT| codes at positions 1..|GT|).

    Dense reward with K distinct levels per GT code (vs 2 for set-F1).
    Smoother gradient for reshuffling positions.

    Requires ranked output format "1. CODE\\n2. CODE\\n...".
    """
    import math
    predicted = parse_ranked_output(generated_text)[:max_rank]
    if event_types:
        predicted = [p for p in predicted if p.event_type in event_types]

    if not ground_truth_events:
        return 0.0
    if not predicted:
        return 0.0

    gt_codes = set()
    for g in ground_truth_events:
        gt_codes.add(g["event_code"][:truncate_icd].upper())
    if not gt_codes:
        return 0.0

    # DCG of predictions
    dcg = 0.0
    for i, p in enumerate(predicted):
        code = p.event_code[:truncate_icd].upper()
        rel = 1.0 if code in gt_codes else 0.0
        dcg += rel / math.log2(i + 2)  # positions 1..K → log2(2)..log2(K+1)

    # Ideal DCG: all GT codes packed at positions 1..min(|GT|, max_rank)
    ideal_dcg = 0.0
    for i in range(min(len(gt_codes), max_rank)):
        ideal_dcg += 1.0 / math.log2(i + 2)

    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def compute_trajectory_reward_detailed(
    generated_text: str,
    ground_truth_events: list[dict],
    tau: float = 30.0,
    weights: Optional[dict] = None,
) -> dict:
    """DEPRECATED: Position-matched 4-component reward breakdown.

    Not used in training (compute_trajectory_reward is used instead).
    Has a known bug: value_score is always computed against None (line 337).
    Kept for reference only — do not use for new code.

    Returns:
        Dict with keys: reward, event_scores, timing_scores, value_scores,
        parse_scores, n_predicted, n_actual, per_position.
    """
    if weights is None:
        weights = DEFAULT_REWARD_WEIGHTS

    w_event = weights.get("event", 0.5)
    w_timing = weights.get("timing", 0.3)
    w_value = weights.get("value", 0.1)
    w_parse = weights.get("parse", 0.1)

    predicted = parse_trajectory_output(generated_text)
    n_positions = len(ground_truth_events)

    if not ground_truth_events:
        return {
            "reward": 0.0, "n_predicted": len(predicted), "n_actual": 0,
            "per_position": [],
        }

    per_position = []
    total_event = 0.0
    total_timing = 0.0
    total_value = 0.0
    total_parse = 0.0

    for i in range(n_positions):
        actual = ground_truth_events[i]
        pos_info = {"position": i, "actual_type": actual["event_type"], "actual_code": actual["event_code"]}

        if i < len(predicted):
            pred = predicted[i]
            parse_score = 1.0 if pred.event_type != "unknown" else 0.5
            e_score = event_match_score(pred, actual)
            t_score = timing_match_score(pred.age_days, actual["age_days"], tau=tau)
            v_score = value_match_score(pred.value, None)

            pos_info.update({
                "pred_type": pred.event_type,
                "pred_code": pred.event_code,
                "event_score": e_score,
                "timing_score": t_score,
                "value_score": v_score,
                "parse_score": parse_score,
                "timing_diff_days": abs(pred.age_days - actual["age_days"]),
            })
        else:
            e_score = t_score = v_score = parse_score = 0.0
            pos_info.update({
                "pred_type": None, "pred_code": None,
                "event_score": 0.0, "timing_score": 0.0,
                "value_score": 0.0, "parse_score": 0.0,
            })

        total_event += e_score
        total_timing += t_score
        total_value += v_score
        total_parse += parse_score
        per_position.append(pos_info)

    avg_event = total_event / n_positions
    avg_timing = total_timing / n_positions
    avg_value = total_value / n_positions
    avg_parse = total_parse / n_positions

    reward = w_event * avg_event + w_timing * avg_timing + w_value * avg_value + w_parse * avg_parse

    return {
        "reward": reward,
        "avg_event_score": avg_event,
        "avg_timing_score": avg_timing,
        "avg_value_score": avg_value,
        "avg_parse_score": avg_parse,
        "n_predicted": len(predicted),
        "n_actual": n_positions,
        "per_position": per_position,
    }
