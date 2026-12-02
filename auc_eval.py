"""Per-disease-group AUC evaluation for Delphi vs TinyLoRA+GEPA.

Provides:
  - Group hierarchy mapping (event type, individual event, drug class, ICD chapter)
  - AUC computation with bootstrap 95% CI
  - Side-by-side comparison table printing

Both run_auc_delphi.py and run_auc_tinylora.py produce JSON records of the form:
    {patient_idx, cutoff_fraction, group_probs: {group_name: float}, ground_truth_groups: [group_name, ...]}

This module consumes those records and computes per-group AUC.
"""

import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Optional

from data.prepare_trajectory import parse_event_label
from data.drug_classes import get_drug_class
from distrib_schema import get_icd_chapter


# ---------------------------------------------------------------------------
# ICD-9 → ICD-10 normalization
# ---------------------------------------------------------------------------

# CMS 2018 General Equivalence Mappings (public), ICD-10-CM -> ICD-9-CM.
_DEFAULT_CROSSWALK = str(
    Path(__file__).resolve().parent / "data" / "gem" / "icd10cmtoicd9gem.csv"
)


def _is_icd9_code(code: str) -> bool:
    """Distinguish ICD-9 from ICD-10 codes, handling E-code ambiguity.

    ICD-9 codes are purely numeric (001-999) or V-codes (V01-V91)
    or E-codes for external causes (E800-E999).

    ICD-10 codes start with a letter followed by 2 digits.
    The ambiguity is E-prefix: ICD-10 endocrine chapter is E00-E89,
    while ICD-9 external causes are E800-E999.
    """
    if not code:
        return False
    # Purely numeric → ICD-9
    if code[0].isdigit():
        return True
    # V-codes → ICD-9
    if code[0] == 'V':
        return True
    # E-code disambiguation
    if code[0] == 'E':
        # Try to parse the numeric part
        numeric = code[1:]
        if not numeric:
            return False
        try:
            num = int(numeric[:3] if len(numeric) >= 3 else numeric)
        except ValueError:
            return False
        # ICD-9 E-codes: E800-E999 (3 digits after E, ≥ 800)
        # ICD-10 endocrine: E00-E89 (2 digits after E, ≤ 89)
        if len(numeric) >= 3 and num >= 800:
            return True  # ICD-9 external cause
        if num <= 89:
            return False  # ICD-10 endocrine
        # Ambiguous range 90-799: likely ICD-10 (E90+ are valid ICD-10)
        return False
    # Other letters (A-D, F-Z) → ICD-10
    return False


def _load_icd9_to_icd10_map(
    crosswalk_path: str = _DEFAULT_CROSSWALK,
) -> dict[str, set[str]]:
    """Load GEM crosswalk and build ICD-9 → set of ICD-10 codes (3-char truncated).

    The CSV maps ICD-10 → ICD-9; we invert it.
    """
    icd9_to_icd10: dict[str, set[str]] = defaultdict(set)
    with open(crosswalk_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            icd10_full = row["icd10cm"].strip()
            icd9_full = row["icd9cm"].strip()
            if not icd10_full or not icd9_full:
                continue
            icd10_3 = icd10_full[:3]
            icd9_3 = icd9_full[:3]
            icd9_to_icd10[icd9_3].add(icd10_3)
    return dict(icd9_to_icd10)


# Module-level cache
_icd9_to_icd10_cache: dict[str, set[str]] | None = None
_icd10_to_icd9_cache: dict[str, set[str]] | None = None


def _get_icd9_to_icd10_map() -> dict[str, set[str]]:
    global _icd9_to_icd10_cache
    if _icd9_to_icd10_cache is None:
        _icd9_to_icd10_cache = _load_icd9_to_icd10_map()
    return _icd9_to_icd10_cache


def _build_icd10_to_icd9_map(
    icd9_to_icd10: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Build reverse map: ICD-10 code → set of ICD-9 codes."""
    icd10_to_icd9: dict[str, set[str]] = defaultdict(set)
    for icd9, icd10_set in icd9_to_icd10.items():
        for icd10 in icd10_set:
            icd10_to_icd9[icd10].add(icd9)
    return dict(icd10_to_icd9)


def _get_icd10_to_icd9_map() -> dict[str, set[str]]:
    global _icd10_to_icd9_cache
    if _icd10_to_icd9_cache is None:
        _icd10_to_icd9_cache = _build_icd10_to_icd9_map(_get_icd9_to_icd10_map())
    return _icd10_to_icd9_cache


def normalize_event_groups(
    groups: list[str],
    icd9_to_icd10: dict[str, set[str]] | None = None,
) -> list[str]:
    """Normalize ICD-9 event groups to ICD-10 equivalents.

    For each 'event:XXX' where XXX is an ICD-9 code, replace with
    all corresponding ICD-10 'event:YYY' groups from the crosswalk.
    Other group types (type:, icd_chapter:, drug_class:) pass through unchanged.
    """
    if icd9_to_icd10 is None:
        icd9_to_icd10 = _get_icd9_to_icd10_map()

    normalized = set()
    for g in groups:
        if g.startswith("event:"):
            code = g[len("event:"):]
            if _is_icd9_code(code):
                mapped = icd9_to_icd10.get(code, set())
                if mapped:
                    for icd10_code in mapped:
                        normalized.add(f"event:{icd10_code}")
                else:
                    # No mapping found — keep original
                    normalized.add(g)
            else:
                normalized.add(g)
        else:
            normalized.add(g)
    return sorted(normalized)


# ---------------------------------------------------------------------------
# Group mapping: token/event → list of group names
# ---------------------------------------------------------------------------

def build_token_group_map(labels: list[str]) -> dict[int, list[str]]:
    """Map raw Delphi token_id → list of group names for AUC bucketing.

    Groups (coarse → fine):
      type:drug, type:diagnosis, type:procedure
      event:<EventCode>  (individual event)
      drug_class:<class>  (therapeutic class)
      icd_chapter:<letter>  (ICD-10 chapter)
    """
    token_groups = {}
    for tid, label in enumerate(labels):
        if label in ("Padding", "No event"):
            continue
        parsed = parse_event_label(label)
        etype = parsed["type"]
        if etype == "special":
            continue

        code = parsed.get("code", parsed.get("name", ""))
        groups = [f"type:{etype}"]
        groups.append(f"event:{code}")

        if etype == "drug":
            dc = get_drug_class(code)
            if dc:
                groups.append(f"drug_class:{dc}")
        elif etype == "diagnosis":
            icd_ver = parsed.get("version", "")
            ch = _get_diagnosis_chapter(code, icd_ver)
            if ch:
                groups.append(f"icd_chapter:{ch}")

        token_groups[tid] = groups
    return token_groups


def _icd9_to_chapter(code: str) -> str:
    """Map ICD-9 diagnosis code to approximate ICD-10 chapter letter."""
    if not code:
        return ""
    if code[0] == 'V':
        return "Z"
    if code[0] == 'E':
        return "Y"
    try:
        num = int(code[:3])
    except ValueError:
        return ""
    if 1 <= num <= 139:      return "A"
    if 140 <= num <= 239:    return "C"
    if 240 <= num <= 279:    return "E"
    if 280 <= num <= 289:    return "D"
    if 290 <= num <= 319:    return "F"
    if 320 <= num <= 389:    return "G"
    if 390 <= num <= 459:    return "I"
    if 460 <= num <= 519:    return "J"
    if 520 <= num <= 579:    return "K"
    if 580 <= num <= 629:    return "N"
    if 630 <= num <= 679:    return "O"
    if 680 <= num <= 709:    return "L"
    if 710 <= num <= 739:    return "M"
    if 740 <= num <= 759:    return "Q"
    if 760 <= num <= 779:    return "P"
    if 780 <= num <= 799:    return "R"
    if 800 <= num <= 999:    return "S"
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
        ch = get_icd_chapter(code)
        if ch:
            return ch
        # Numeric code mislabeled as ICD-10 → try ICD-9 mapping
        return _icd9_to_chapter(code)
    elif icd_version == "9":
        return _icd9_to_chapter(code)
    # Unknown version — try both
    if code[0].isalpha():
        return code[0].upper()
    return _icd9_to_chapter(code)


def build_event_group_map(
    event_type: str,
    event_code: str,
    icd_version: str = "",
) -> list[str]:
    """Map a parsed TinyLoRA event → list of group names."""
    groups = [f"type:{event_type}"]
    groups.append(f"event:{event_code}")

    if event_type == "drug":
        dc = get_drug_class(event_code)
        if dc:
            groups.append(f"drug_class:{dc}")
    elif event_type == "diagnosis":
        ch = _get_diagnosis_chapter(event_code, icd_version)
        if ch:
            groups.append(f"icd_chapter:{ch}")

    return groups


# ---------------------------------------------------------------------------
# AUC computation
# ---------------------------------------------------------------------------

def compute_auc_results(
    patient_records: list[dict],
    min_count: int = 5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute per-group AUC and PR-AUC with bootstrap 95% CI.

    Each record in patient_records must have:
      group_probs: {group_name: float}   — model's estimated P(group)
      ground_truth_groups: [group_name, ...]  — groups present in ground truth

    Returns:
      {group_name: {auc, pr_auc, ci_lo, ci_hi, pr_ci_lo, pr_ci_hi, n_pos, n_total}}
      + macro/weighted averages
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    # Build both cross-version maps once
    icd9_to_icd10 = _get_icd9_to_icd10_map()
    icd10_to_icd9 = _get_icd10_to_icd9_map()

    # Collect all groups from raw (un-normalized) GT and predictions
    all_groups = set()
    for rec in patient_records:
        all_groups.update(rec["ground_truth_groups"])
        all_groups.update(rec["group_probs"].keys())

    rng = np.random.default_rng(seed)
    results = {}

    for group in sorted(all_groups):
        y_true = []
        y_score = []
        for rec in patient_records:
            gt_set = set(rec["ground_truth_groups"])

            if group.startswith("event:"):
                code = group[6:]
                if _is_icd9_code(code):
                    # ICD-9 group: augment score with ICD-10 equivalents
                    label = 1 if group in gt_set else 0
                    mapped = icd9_to_icd10.get(code, set())
                    score = rec["group_probs"].get(group, 0.0)
                    for icd10 in mapped:
                        score = max(score, rec["group_probs"].get(f"event:{icd10}", 0.0))
                else:
                    # ICD-10 group: augment label with ICD-9 equivalents
                    label = 1 if group in gt_set else 0
                    if not label:
                        mapped_icd9 = icd10_to_icd9.get(code, set())
                        for icd9 in mapped_icd9:
                            if f"event:{icd9}" in gt_set:
                                label = 1
                                break
                    score = rec["group_probs"].get(group, 0.0)
            else:
                # Non-event groups (type:, icd_chapter:, drug_class:) — unchanged
                label = 1 if group in gt_set else 0
                score = rec["group_probs"].get(group, 0.0)

            y_true.append(label)
            y_score.append(score)

        y_true = np.array(y_true)
        y_score = np.array(y_score)

        n_pos = int(y_true.sum())
        n_neg = len(y_true) - n_pos

        # Skip groups with too few positives or all-positive
        if n_pos < min_count or n_neg < min_count:
            continue

        try:
            auc = roc_auc_score(y_true, y_score)
            pr_auc = average_precision_score(y_true, y_score)
        except ValueError:
            continue

        # Bootstrap CI
        boot_aucs = []
        boot_pr_aucs = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(y_true), size=len(y_true))
            bt = y_true[idx]
            bs = y_score[idx]
            if bt.sum() == 0 or bt.sum() == len(bt):
                continue
            try:
                boot_aucs.append(roc_auc_score(bt, bs))
                boot_pr_aucs.append(average_precision_score(bt, bs))
            except ValueError:
                continue

        if boot_aucs:
            ci_lo = float(np.percentile(boot_aucs, 2.5))
            ci_hi = float(np.percentile(boot_aucs, 97.5))
        else:
            ci_lo = ci_hi = auc

        if boot_pr_aucs:
            pr_ci_lo = float(np.percentile(boot_pr_aucs, 2.5))
            pr_ci_hi = float(np.percentile(boot_pr_aucs, 97.5))
        else:
            pr_ci_lo = pr_ci_hi = pr_auc

        results[group] = {
            "auc": float(auc),
            "pr_auc": float(pr_auc),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "pr_ci_lo": pr_ci_lo,
            "pr_ci_hi": pr_ci_hi,
            "n_pos": n_pos,
            "n_total": len(y_true),
        }

    # Macro and weighted averages
    if results:
        aucs = [v["auc"] for v in results.values()]
        pr_aucs = [v["pr_auc"] for v in results.values()]
        weights = [v["n_pos"] for v in results.values()]
        results["_macro_avg"] = {
            "auc": float(np.mean(aucs)),
            "pr_auc": float(np.mean(pr_aucs)),
            "n_groups": len(aucs),
        }
        total_w = sum(weights)
        if total_w > 0:
            results["_weighted_avg"] = {
                "auc": float(np.average(aucs, weights=weights)),
                "pr_auc": float(np.average(pr_aucs, weights=weights)),
                "n_groups": len(aucs),
            }

    return results


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

_GROUP_ORDER = ["type:", "event:", "drug_class:", "icd_chapter:"]


def _group_sort_key(name: str) -> tuple:
    for i, prefix in enumerate(_GROUP_ORDER):
        if name.startswith(prefix):
            return (i, name)
    return (len(_GROUP_ORDER), name)


def print_auc_table(
    tl_results: dict,
    dl_results: dict,
    label: str = "",
):
    """Print side-by-side AUC + PR-AUC comparison table."""
    header = "PER-DISEASE-GROUP AUC / PR-AUC COMPARISON"
    if label:
        header += f" — {label}"
    print(f"\n{'=' * 120}")
    print(f"  {header}")
    print(f"{'=' * 120}")
    print(f"  {'Group':<30s} {'TL AUC':>7s} {'TL PR-AUC':>9s} {'95% CI':>14s}   "
          f"{'DL AUC':>7s} {'DL PR-AUC':>9s} {'95% CI':>14s}   {'ΔAUC':>7s} {'ΔPR':>7s}")
    print(f"  {'-' * 114}")

    # Collect all groups (excluding summary keys)
    all_groups = set()
    for k in tl_results:
        if not k.startswith("_"):
            all_groups.add(k)
    for k in dl_results:
        if not k.startswith("_"):
            all_groups.add(k)

    # Print by category
    current_prefix = None
    for group in sorted(all_groups, key=_group_sort_key):
        prefix = group.split(":")[0] + ":"
        if prefix != current_prefix:
            current_prefix = prefix
            print()

        tl = tl_results.get(group, {})
        dl = dl_results.get(group, {})

        tl_auc = tl.get("auc")
        dl_auc = dl.get("auc")
        tl_pr = tl.get("pr_auc")
        dl_pr = dl.get("pr_auc")

        tl_auc_s = f"{tl_auc:.4f}" if tl_auc is not None else "   —  "
        dl_auc_s = f"{dl_auc:.4f}" if dl_auc is not None else "   —  "
        tl_pr_s = f"{tl_pr:.4f}" if tl_pr is not None else "   —    "
        dl_pr_s = f"{dl_pr:.4f}" if dl_pr is not None else "   —    "

        tl_ci = ""
        if tl_pr is not None and "pr_ci_lo" in tl:
            tl_ci = f"[{tl['pr_ci_lo']:.3f},{tl['pr_ci_hi']:.3f}]"

        dl_ci = ""
        if dl_pr is not None and "pr_ci_lo" in dl:
            dl_ci = f"[{dl['pr_ci_lo']:.3f},{dl['pr_ci_hi']:.3f}]"

        delta_auc = ""
        if tl_auc is not None and dl_auc is not None:
            delta_auc = f"{tl_auc - dl_auc:+.4f}"

        delta_pr = ""
        if tl_pr is not None and dl_pr is not None:
            delta_pr = f"{tl_pr - dl_pr:+.4f}"

        # Truncate group name for display
        display = group[:30]
        n_pos = tl.get("n_pos") or dl.get("n_pos")
        if n_pos is not None:
            n_info = f" (n={n_pos})"
            display = (display + n_info)[:30]

        print(f"  {display:<30s} {tl_auc_s:>7s} {tl_pr_s:>9s} {tl_ci:>14s}   "
              f"{dl_auc_s:>7s} {dl_pr_s:>9s} {dl_ci:>14s}   {delta_auc:>7s} {delta_pr:>7s}")

    # Summary
    print(f"\n  {'-' * 114}")
    tl_macro = tl_results.get("_macro_avg", {})
    dl_macro = dl_results.get("_macro_avg", {})
    tl_weighted = tl_results.get("_weighted_avg", {})
    dl_weighted = dl_results.get("_weighted_avg", {})

    if tl_macro or dl_macro:
        tl_m = tl_macro.get("auc")
        dl_m = dl_macro.get("auc")
        tl_pr_m = tl_macro.get("pr_auc")
        dl_pr_m = dl_macro.get("pr_auc")
        tl_s = f"{tl_m:.4f}" if tl_m is not None else "   —  "
        dl_s = f"{dl_m:.4f}" if dl_m is not None else "   —  "
        tl_pr_s = f"{tl_pr_m:.4f}" if tl_pr_m is not None else "   —    "
        dl_pr_s = f"{dl_pr_m:.4f}" if dl_pr_m is not None else "   —    "
        delta_auc = ""
        if tl_m is not None and dl_m is not None:
            delta_auc = f"{tl_m - dl_m:+.4f}"
        delta_pr = ""
        if tl_pr_m is not None and dl_pr_m is not None:
            delta_pr = f"{tl_pr_m - dl_pr_m:+.4f}"
        n_tl = tl_macro.get("n_groups", "?")
        n_dl = dl_macro.get("n_groups", "?")
        print(f"  {'Macro avg':<30s} {tl_s:>7s} {tl_pr_s:>9s} {'('+str(n_tl)+' grps)':>14s}   "
              f"{dl_s:>7s} {dl_pr_s:>9s} {'('+str(n_dl)+' grps)':>14s}   {delta_auc:>7s} {delta_pr:>7s}")

    if tl_weighted or dl_weighted:
        tl_w = tl_weighted.get("auc")
        dl_w = dl_weighted.get("auc")
        tl_pr_w = tl_weighted.get("pr_auc")
        dl_pr_w = dl_weighted.get("pr_auc")
        tl_s = f"{tl_w:.4f}" if tl_w is not None else "   —  "
        dl_s = f"{dl_w:.4f}" if dl_w is not None else "   —  "
        tl_pr_s = f"{tl_pr_w:.4f}" if tl_pr_w is not None else "   —    "
        dl_pr_s = f"{dl_pr_w:.4f}" if dl_pr_w is not None else "   —    "
        delta_auc = ""
        if tl_w is not None and dl_w is not None:
            delta_auc = f"{tl_w - dl_w:+.4f}"
        delta_pr = ""
        if tl_pr_w is not None and dl_pr_w is not None:
            delta_pr = f"{tl_pr_w - dl_pr_w:+.4f}"
        print(f"  {'Weighted avg':<30s} {tl_s:>7s} {tl_pr_s:>9s} {'':>14s}   "
              f"{dl_s:>7s} {dl_pr_s:>9s} {'':>14s}   {delta_auc:>7s} {delta_pr:>7s}")

    print()


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------

def save_auc_records(records: list[dict], results: dict, metadata: dict, path: str):
    """Save AUC patient records + computed results to JSON."""
    data = {
        "metadata": metadata,
        "results": results,
        "patient_records": records,
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved AUC data ({len(records)} records, {len(results)} groups) to {path}")


def load_auc_data(path: str) -> tuple[list[dict], dict, dict]:
    """Load AUC JSON → (patient_records, results, metadata)."""
    with open(path) as f:
        data = json.load(f)
    return data["patient_records"], data["results"], data["metadata"]
