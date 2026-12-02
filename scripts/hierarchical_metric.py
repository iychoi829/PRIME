"""Hierarchical ICD-10 partial credit metric.

Uses existing per-event metadata (event_code, icd_chapter, clinical_group,
ccsr_body_system) to compute a graded set-based F1 with partial credit for
near-misses at different granularity levels.

Hierarchy (broadest → strictest):
    1. Chapter letter (e.g., I, E, K) — 26 levels
    2. CCSR body system (e.g., CIR, END, DIG) — ~22 levels
    3. Clinical group (e.g., "Acute Cardiac") — 13 levels
    4. Code category (3-char, e.g., I25) — ~1000 levels

Credit weights (graded, favors strict matches):
    Level 1 only:  0.10
    Level 2:       0.30
    Level 3:       0.60
    Level 4:       1.00 (exact category match)

For a set of predictions vs ground truth, we use graded bipartite matching
via Hungarian algorithm: assign each predicted event to a GT event to maximize
total credit. Then compute:
    precision = total_credit / num_predictions
    recall    = total_credit / num_ground_truth
    F1        = harmonic mean

This rewards clinically close predictions (e.g., predicting I25 when GT is I21)
while still giving full credit for exact matches.
"""
from typing import Dict, List, Tuple
import numpy as np


# Credit levels from broadest to strictest
_CREDIT_LEVELS = {
    'chapter':        0.10,  # same ICD-10 chapter letter
    'ccsr':           0.30,  # same CCSR body system
    'clinical_group': 0.60,  # same clinical specialty group
    'code':           1.00,  # exact 3-char code match
}


def _event_key(event: dict) -> dict:
    """Extract hierarchy keys from an event dict."""
    code = event.get('event_code', '') or ''
    return {
        'code': code[:3].upper() if code else '',
        'clinical_group': event.get('clinical_group', '') or '',
        'ccsr': event.get('ccsr_body_system', '') or '',
        'chapter': event.get('icd_chapter', '') or (code[0].upper() if code else ''),
    }


def _pair_credit(pred_key: dict, gt_key: dict,
                 weights: Dict[str, float] = _CREDIT_LEVELS) -> float:
    """Return the credit for a single (pred, gt) pair.

    Checks deepest match first and returns the weight of the deepest level
    that matches.
    """
    if not pred_key['code'] or not gt_key['code']:
        return 0.0
    if pred_key['code'] == gt_key['code']:
        return weights['code']
    if pred_key['clinical_group'] and pred_key['clinical_group'] == gt_key['clinical_group']:
        # Only give clinical_group credit if the group isn't "Other"
        # (Other is too broad to be clinically meaningful)
        if pred_key['clinical_group'] != 'Other':
            return weights['clinical_group']
    if pred_key['ccsr'] and pred_key['ccsr'] == gt_key['ccsr']:
        if pred_key['ccsr'] not in ('XXX', ''):
            return weights['ccsr']
    if pred_key['chapter'] and pred_key['chapter'] == gt_key['chapter']:
        return weights['chapter']
    return 0.0


def _bipartite_match(pred_keys: List[dict], gt_keys: List[dict],
                     weights: Dict[str, float] = _CREDIT_LEVELS) -> float:
    """Find optimal assignment of predictions to GTs maximizing total credit.

    Uses a greedy approach (sufficient for small N ≤ 10 events).
    Returns total credit across the matching.
    """
    if not pred_keys or not gt_keys:
        return 0.0

    # Build credit matrix
    m = len(pred_keys)
    n = len(gt_keys)
    credit_matrix = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            credit_matrix[i, j] = _pair_credit(pred_keys[i], gt_keys[j], weights)

    # For small N, use scipy's Hungarian algorithm for optimal matching
    try:
        from scipy.optimize import linear_sum_assignment
        # Pad to square: linear_sum_assignment minimizes, so we negate
        k = max(m, n)
        padded = np.zeros((k, k))
        padded[:m, :n] = -credit_matrix
        row_ind, col_ind = linear_sum_assignment(padded)
        total = 0.0
        for i, j in zip(row_ind, col_ind):
            if i < m and j < n:
                total += credit_matrix[i, j]
        return total
    except ImportError:
        # Fallback: greedy matching
        used_gt = set()
        total = 0.0
        # Sort pairs by credit descending
        pairs = [(credit_matrix[i, j], i, j) for i in range(m) for j in range(n)]
        pairs.sort(reverse=True)
        used_pred = set()
        for credit, i, j in pairs:
            if i in used_pred or j in used_gt or credit <= 0:
                continue
            total += credit
            used_pred.add(i)
            used_gt.add(j)
        return total


def hierarchical_f1(predicted_events: List[dict], gt_events: List[dict],
                    weights: Dict[str, float] = _CREDIT_LEVELS) -> Tuple[float, float, float]:
    """Compute graded precision/recall/F1 for a patient.

    Args:
        predicted_events: List of event dicts with 'event_code', etc.
        gt_events: List of ground truth event dicts.
        weights: Credit weights per hierarchy level.

    Returns:
        (precision, recall, f1) with graded partial credit.
    """
    # Filter to diagnosis events (ignore drugs/procedures/labs/vitals)
    pred_dx = [e for e in predicted_events if e.get('event_type') == 'diagnosis']
    gt_dx = [e for e in gt_events if e.get('event_type') == 'diagnosis']

    if not pred_dx and not gt_dx:
        return 1.0, 1.0, 1.0
    if not pred_dx or not gt_dx:
        return 0.0, 0.0, 0.0

    pred_keys = [_event_key(e) for e in pred_dx]
    gt_keys = [_event_key(e) for e in gt_dx]

    total_credit = _bipartite_match(pred_keys, gt_keys, weights)

    precision = total_credit / len(pred_dx) if pred_dx else 0.0
    recall = total_credit / len(gt_dx) if gt_dx else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def hierarchical_f1_unweighted(predicted_events: List[dict], gt_events: List[dict]) -> Tuple[float, float, float]:
    """Unweighted version (only exact-code match, 0/1 credit)."""
    return hierarchical_f1(predicted_events, gt_events, weights={
        'chapter': 0.0, 'ccsr': 0.0, 'clinical_group': 0.0, 'code': 1.0,
    })


if __name__ == "__main__":
    # Sanity tests
    p1 = {'event_type': 'diagnosis', 'event_code': 'I25', 'icd_chapter': 'I',
          'clinical_group': 'Acute Cardiac', 'ccsr_body_system': 'CIR'}
    p2 = {'event_type': 'diagnosis', 'event_code': 'I21', 'icd_chapter': 'I',
          'clinical_group': 'Acute Cardiac', 'ccsr_body_system': 'CIR'}
    p3 = {'event_type': 'diagnosis', 'event_code': 'I10', 'icd_chapter': 'I',
          'clinical_group': 'Hypertension/Vascular', 'ccsr_body_system': 'CIR'}
    p4 = {'event_type': 'diagnosis', 'event_code': 'E11', 'icd_chapter': 'E',
          'clinical_group': 'Diabetes/Metabolic', 'ccsr_body_system': 'END'}

    print("Pair credit tests:")
    print(f"  I25 ↔ I25 (exact):       {_pair_credit(_event_key(p1), _event_key(p1)):.2f} (expect 1.0)")
    print(f"  I25 ↔ I21 (same group):  {_pair_credit(_event_key(p1), _event_key(p2)):.2f} (expect 0.6)")
    print(f"  I25 ↔ I10 (same CCSR):   {_pair_credit(_event_key(p1), _event_key(p3)):.2f} (expect 0.3)")
    print(f"  I25 ↔ E11 (diff chapt):  {_pair_credit(_event_key(p1), _event_key(p4)):.2f} (expect 0.0)")

    print("\nF1 tests:")
    pr, rc, f1 = hierarchical_f1([p1, p2, p3], [p1, p2, p4])
    print(f"  [I25,I21,I10] vs [I25,I21,E11]: P={pr:.3f}, R={rc:.3f}, F1={f1:.3f}")
    print(f"  (expect ~0.67 F1: 2 exact matches + 1 no match)")
