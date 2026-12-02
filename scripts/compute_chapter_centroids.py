"""Compute per-specialty ICD-10 chapter-distribution centroids from training patients.

For each of 8 specialty cohorts, average the ICD-10 chapter distribution across
all training patients in that cohort. Output shape (8, 26) where each row is a
26-dim (A-Z) normalized chapter distribution.

Saved to: work/chapter_centroids.npz (override with --output)
"""
import sys
from pathlib import Path

import numpy as np

_LOCAL = str(Path(__file__).resolve().parent.parent)
if _LOCAL not in sys.path:
    sys.path.insert(0, _LOCAL)

from config import PRESETS
from data.prepare_trajectory import MIMICTextDataset, parse_event_label


def chapter_dist(pdata, labels, cutoff_idx=None, n_chapters=26):
    """Compute ICD-10 chapter distribution from a patient's diagnosis history.

    If cutoff_idx is provided, only events before that index are counted.
    """
    counts = np.zeros(n_chapters, dtype=np.float32)
    end = cutoff_idx if cutoff_idx is not None else len(pdata)
    for row in pdata[:end]:
        tid = int(row[2])
        if tid < 0 or tid >= len(labels):
            continue
        parsed = parse_event_label(labels[tid])
        if parsed.get("type") != "diagnosis":
            continue
        if parsed.get("version") != "10":
            continue
        code = (parsed.get("code") or "")[:3].upper()
        if not code or not code[0].isalpha():
            continue
        idx = ord(code[0]) - ord("A")
        if 0 <= idx < n_chapters:
            counts[idx] += 1
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="work/chapter_centroids.npz")
    args = ap.parse_args()
    config = PRESETS["clinical_v27_phase2_gepa_n5"]
    print("Loading MIMIC dataset...")
    ds = MIMICTextDataset(
        split="train", data_dir=Path(config.data_dir),
        max_events=config.max_events, min_history=config.min_history,
    )
    labels = ds.labels

    print("Loading specialty assignments...")
    spec = np.load(config.embedding_cluster_path)
    patient_indices = spec["patient_indices"]
    patient_labels = spec["labels"]

    n_cohorts = 8
    n_chapters = 26
    centroids = np.zeros((n_cohorts, n_chapters), dtype=np.float32)
    counts_per_cohort = np.zeros(n_cohorts, dtype=np.int64)

    names = ["cardiac", "metabolic", "renal_gu", "digestive",
             "neuro_mental", "onco_heme", "msk_trauma", "generalist"]

    for cid in range(n_cohorts):
        cohort_patients = patient_indices[patient_labels == cid]
        print(f"\n=== {names[cid]} (emb_{cid}) ===")
        print(f"  Patients: {len(cohort_patients)}")

        dist_sum = np.zeros(n_chapters, dtype=np.float32)
        n_valid = 0
        for pidx in cohort_patients:
            pdata = ds.get_patient_data(int(pidx))
            dist = chapter_dist(pdata, labels, cutoff_idx=None, n_chapters=n_chapters)
            if dist.sum() > 0:
                dist_sum += dist
                n_valid += 1
        if n_valid > 0:
            centroids[cid] = dist_sum / n_valid
            counts_per_cohort[cid] = n_valid

        # Report top-3 chapters
        top3 = np.argsort(-centroids[cid])[:3]
        top3_letters = [chr(ord("A") + i) for i in top3]
        top3_fracs = [f"{centroids[cid, i]:.3f}" for i in top3]
        print(f"  Valid patients (with dx): {n_valid}")
        print(f"  Top chapters: {list(zip(top3_letters, top3_fracs))}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        centroids=centroids,
        n_valid_per_cohort=counts_per_cohort,
        cohort_names=np.array(names),
        n_chapters=n_chapters,
    )
    print(f"\nSaved: {out}  shape={centroids.shape}")


if __name__ == "__main__":
    main()
