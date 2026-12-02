"""Build 5K-patient robustness eval list with last-visit-minus-30d cutoff.

Protocol:
  - Sample 5,000 patients from MIMIC train split
  - Optionally exclude patients listed in --exclude (the paper excluded the
    patients of an earlier evaluation list; see README, "Evaluation records")
  - For each patient: find cutoff_idx = last age_days index such that (last_age - cutoff_age) >= HORIZON_DAYS
  - Keep only patients with:
      (a) at least MIN_HISTORY_DIAGNOSES diagnosis events BEFORE the cutoff
          (insufficient clinical context otherwise)
      (b) at least MIN_TARGET_DIAGNOSES diagnosis events in the target window
  - Deterministic sampling via numpy seed

Output:
  work/eval_records_5k_lvh30.json  — list[{patient_idx, cutoff_idx, horizon_days, n_history_events, n_future_events, n_history_diagnoses, n_target_diagnoses}]
"""
import json
import sys
from pathlib import Path

import numpy as np

_LOCAL = str(Path(__file__).resolve().parent.parent)
if _LOCAL not in sys.path:
    sys.path.insert(0, _LOCAL)

from data.prepare_trajectory import MIMICTextDataset, parse_event_label
from config import PRESETS

HORIZON_DAYS = 30
TARGET_N = 5000
MIN_HISTORY_DIAGNOSES = 5  # at least 5 diagnosis events before cutoff (clinical context)
MIN_TARGET_DIAGNOSES = 1
SEED = 42



def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="work/eval_records_5k_lvh30.json")
    ap.add_argument("--exclude", default=None,
                    help="optional JSON list of records whose patient_idx are skipped")
    args = ap.parse_args()
    OUT_PATH = Path(args.output)
    config = PRESETS["clinical_v3_v26_gepa"]
    ds = MIMICTextDataset(
        split="train",
        data_dir=Path(config.data_dir),
        max_events=config.max_events,
        min_history=config.min_history,
    )
    print(f"Train dataset: {ds.num_patients} patients")

    # Load existing paired set and collect excluded patient_idxs
    excluded = set()
    if args.exclude:
        excluded = {r["patient_idx"] for r in json.load(open(args.exclude))}
    print(f"Excluding {len(excluded)} paired test patients")

    # Iterate all patients, compute last-visit-minus-30d cutoff
    # (We'll iterate in shuffled order and stop when we have TARGET_N candidates.)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(ds.num_patients)
    print(f"Sampling {TARGET_N} candidates from shuffled order (seed={SEED})")

    # Diagnosis event_type id — let's grab from vocab.
    # Events in the tokenized stream have a type encoded in column 2 (event_code).
    # Since we need to count "diagnosis events in target window", we'll rely on
    # the dataset's conversion to structured events. But to stay fast, we'll
    # use a heuristic: count rows where age_days >= cutoff_age. If we need to
    # filter to diagnoses specifically, we'll do it downstream.
    #
    # The critical decision here is only cutoff_idx. Whether the target window
    # contains diagnoses or other event types is checked downstream per eval
    # script. Keep simple: any patient with >= MIN_HISTORY_EVENTS before cutoff
    # and at least 1 event after cutoff qualifies.

    labels = ds.labels

    def _is_diagnosis(token_id: int) -> bool:
        if token_id < 0 or token_id >= len(labels):
            return False
        return parse_event_label(labels[token_id])["type"] == "diagnosis"

    out = []
    scanned = 0
    rejected_short_total = 0
    rejected_no_history_dx = 0
    rejected_few_history_dx = 0
    rejected_no_target_dx = 0
    for pidx in order:
        if len(out) >= TARGET_N:
            break
        scanned += 1
        pidx = int(pidx)
        if pidx in excluded:
            continue

        pdata = ds.get_patient_data(pidx)
        if pdata is None or len(pdata) < 2:
            rejected_short_total += 1
            continue

        ages = pdata[:, 1].astype(np.int64)
        last_age = int(ages.max())
        cutoff_age = last_age - HORIZON_DAYS
        if cutoff_age <= int(ages.min()):
            rejected_no_history_dx += 1
            continue  # no history exists before cutoff

        # cutoff_idx: first event index with age >= cutoff_age (target window starts here)
        cutoff_idx = int(np.searchsorted(ages, cutoff_age, side="left"))
        n_future = len(pdata) - cutoff_idx
        if n_future == 0:
            rejected_no_target_dx += 1
            continue

        # Count diagnosis events specifically (history vs target windows)
        history_codes = pdata[:cutoff_idx, 2]
        target_codes = pdata[cutoff_idx:, 2]
        n_history_dx = sum(1 for tid in history_codes if _is_diagnosis(int(tid)))
        if n_history_dx < MIN_HISTORY_DIAGNOSES:
            rejected_few_history_dx += 1
            continue
        n_target_dx = sum(1 for tid in target_codes if _is_diagnosis(int(tid)))
        if n_target_dx < MIN_TARGET_DIAGNOSES:
            rejected_no_target_dx += 1
            continue

        out.append({
            "patient_idx": pidx,
            "cutoff_idx": cutoff_idx,
            "cutoff_fraction": round(cutoff_idx / len(pdata), 3),
            "horizon_days": HORIZON_DAYS,
            "last_age_days": last_age,
            "cutoff_age_days": cutoff_age,
            "n_history_events": cutoff_idx,
            "n_future_events": int(n_future),
            "n_history_diagnoses": int(n_history_dx),
            "n_target_diagnoses": int(n_target_dx),
        })

    print(f"\nReject reasons (out of {scanned} scanned):")
    print(f"  short_total: {rejected_short_total}")
    print(f"  no_history_before_cutoff: {rejected_no_history_dx}")
    print(f"  fewer than {MIN_HISTORY_DIAGNOSES} history diagnoses: {rejected_few_history_dx}")
    print(f"  fewer than {MIN_TARGET_DIAGNOSES} target diagnosis: {rejected_no_target_dx}")

    print(f"\nKept {len(out)} of {scanned} scanned")
    # Summary stats
    if out:
        n_hist = np.array([r["n_history_events"] for r in out])
        n_fut = np.array([r["n_future_events"] for r in out])
        n_hdx = np.array([r["n_history_diagnoses"] for r in out])
        n_tdx = np.array([r["n_target_diagnoses"] for r in out])
        fracs = np.array([r["cutoff_fraction"] for r in out])
        print(f"  n_history_events:    median={int(np.median(n_hist))} p25={int(np.percentile(n_hist,25))} p75={int(np.percentile(n_hist,75))}")
        print(f"  n_history_diagnoses: median={int(np.median(n_hdx))} p25={int(np.percentile(n_hdx,25))} p75={int(np.percentile(n_hdx,75))}")
        print(f"  n_target_diagnoses:  median={int(np.median(n_tdx))} p25={int(np.percentile(n_tdx,25))} p75={int(np.percentile(n_tdx,75))}")
        print(f"  n_future_events:     median={int(np.median(n_fut))} p25={int(np.percentile(n_fut,25))} p75={int(np.percentile(n_fut,75))}")
        print(f"  cutoff_fraction:     median={float(np.median(fracs)):.3f} p25={float(np.percentile(fracs,25)):.3f} p75={float(np.percentile(fracs,75)):.3f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
