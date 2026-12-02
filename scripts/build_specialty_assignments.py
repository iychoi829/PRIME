"""Build the v27 specialty assignment .npz file.

Iterates every patient in train + val splits, computes their specialty
distribution from history, and hard-assigns to one of 8 specialties (or
generalist). Saves in the same format as cluster_assignments_v3_clinicalbert_k5.npz
so it's a drop-in replacement for the K-means cohort file.

Output format:
    patient_indices: int64 (N,)             — global patient indices
    labels: int32 (N,)                       — specialty index 0-7
    specialty_distributions: float32 (N, 8)  — per-patient soft distribution
    specialty_names: str (8,)                — index → name mapping (for docs)

Usage:
    python -u scripts/build_specialty_assignments.py \
        --output work/specialty_assignments_train.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.prepare_trajectory import MIMICTextDataset
from data.specialty_assignment import (
    SPECIALTIES,
    SPECIALTY_TO_INDEX,
    assign_specialty,
    patient_specialty_counts,
    specialty_distribution,
)

import os
DEFAULT_DATA_DIR = os.environ.get("PRIME_DATA_DIR", "work/data/clinical")
DEFAULT_OUTPUT = "work/specialty_assignments_train.npz"


def process_split(split: str, data_dir: Path, min_dominance: float):
    print(f"\n=== {split} split ===", flush=True)
    ds = MIMICTextDataset(
        split=split, data_dir=data_dir,
        max_events=200, min_history=1,
    )
    n = ds.num_patients
    print(f"  num_patients: {n}")

    indices = np.zeros(n, dtype=np.int64)
    labels = np.zeros(n, dtype=np.int32)
    distributions = np.zeros((n, len(SPECIALTIES)), dtype=np.float32)

    bucket_counts = {sp: 0 for sp in SPECIALTIES}
    for pid in range(n):
        if pid % 20000 == 0 and pid > 0:
            print(f"  [{pid}/{n}]", flush=True)
        pdata = ds.get_patient_data(pid)
        ccsr_counts = patient_specialty_counts(pdata, ds.labels)
        dist = specialty_distribution(ccsr_counts)
        sp_name = assign_specialty(dist, min_dominance=min_dominance)
        indices[pid] = pid
        labels[pid] = SPECIALTY_TO_INDEX[sp_name]
        for i, sp in enumerate(SPECIALTIES):
            distributions[pid, i] = dist.get(sp, 0.0)
        bucket_counts[sp_name] += 1

    print(f"\n  Bucket sizes (min_dominance={min_dominance}):")
    for sp in SPECIALTIES:
        cnt = bucket_counts[sp]
        print(f"    {sp:15s} {cnt:>8d}  {100*cnt/n:5.1f}%")

    return indices, labels, distributions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-dominance", type=float, default=0.30)
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test", "both"],
                        help="Which split(s) to assign. 'both' produces a single "
                             "combined .npz with offset val indices.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.split in ("train", "both"):
        train_idx, train_lab, train_dist = process_split("train", data_dir, args.min_dominance)
    if args.split in ("val", "both"):
        val_idx, val_lab, val_dist = process_split("val", data_dir, args.min_dominance)
    if args.split == "test":
        test_idx, test_lab, test_dist = process_split("test", data_dir, args.min_dominance)

    if args.split == "train":
        indices, labels, distributions = train_idx, train_lab, train_dist
    elif args.split in ("val", "test"):
        if args.split == "val":
            indices, labels, distributions = val_idx, val_lab, val_dist
        else:
            indices, labels, distributions = test_idx, test_lab, test_dist
    else:  # both — write one file but we save them separately for clarity
        # Train file
        train_out = output.with_name(output.stem + "_train" + output.suffix)
        np.savez(
            train_out,
            patient_indices=train_idx,
            labels=train_lab,
            specialty_distributions=train_dist,
            specialty_names=np.array(SPECIALTIES),
        )
        print(f"\nWrote train: {train_out}")
        # Val file
        val_out = output.with_name(output.stem + "_val" + output.suffix)
        np.savez(
            val_out,
            patient_indices=val_idx,
            labels=val_lab,
            specialty_distributions=val_dist,
            specialty_names=np.array(SPECIALTIES),
        )
        print(f"Wrote val:   {val_out}")
        return

    np.savez(
        output,
        patient_indices=indices,
        labels=labels,
        specialty_distributions=distributions,
        specialty_names=np.array(SPECIALTIES),
    )
    print(f"\nWrote {output}")
    print(f"  Drop-in replacement for cluster_assignments_v3_clinicalbert_k5.npz")
    print(f"  Use --embedding-cluster-path {output} in train/eval scripts")


if __name__ == "__main__":
    main()
