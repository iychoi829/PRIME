#!/usr/bin/env python
"""Filter MIMIC Delphi binary data by event type for trajectory prediction.

Usage:
    python prepare_mimic_data.py --mode clinical       # dx/drug/proc only
    python prepare_mimic_data.py --mode clinical_full   # dx/drug/proc + lab/vital
"""

import argparse
import json
import os
import shutil

import numpy as np

# Source data directory
import os as _os
SRC_DIR = _os.environ.get('PRIME_RAW_DELPHI_DIR', 'work/data/mimic_delphi')

# Output directories (on project space to avoid home quota)
OUTPUT_DIRS = {
    'clinical': _os.environ.get('PRIME_DATA_DIR', 'work/data/clinical'),
    'clinical_full': 'work/data/clinical_full',
}

# Token ranges (raw token IDs from labels.csv, 0-indexed)
# 0: Padding, 1: No event
# 2-26: Demographics (25 tokens) — EXCLUDE from both modes
# 27-2311: Diagnoses (2,285 tokens)
# 2312-2355: Labs (44 tokens)
# 2356-2361: Vitals (6 tokens)
# 2362-3902: Drugs (1,541 tokens)
# 3903-4939: Procedures (1,037 tokens)


def get_keep_mask(tokens, mode):
    """Create boolean mask for tokens to keep based on mode."""
    # Always keep: dx (27-2311), drug (2362-3902), proc (3903-4939)
    mask = (
        ((tokens >= 27) & (tokens <= 2311)) |    # diagnoses
        ((tokens >= 2362) & (tokens <= 3902)) |  # drugs
        ((tokens >= 3903) & (tokens <= 4939))    # procedures
    )
    if mode == 'clinical_full':
        # Also keep: lab (2312-2355), vital (2356-2361)
        mask |= ((tokens >= 2312) & (tokens <= 2361))
    return mask


def filter_data(src_path, dst_path, mode):
    """Filter a binary data file by token type."""
    print(f"Loading {src_path}...")
    data = np.memmap(src_path, dtype=np.uint32, mode='r').reshape(-1, 3)
    print(f"  Total events: {len(data):,}")

    tokens = data[:, 2]
    mask = get_keep_mask(tokens, mode)
    n_keep = int(mask.sum())
    print(f"  Keeping {n_keep:,} events ({100 * n_keep / len(data):.1f}%)")

    # Copy filtered rows to regular array and save
    filtered = np.array(data[mask])
    print(f"  Writing {dst_path}...")
    filtered.astype(np.uint32).tofile(dst_path)

    n_patients = len(np.unique(filtered[:, 0]))
    print(f"  Unique patients: {n_patients:,}")

    return len(data), n_keep, n_patients


def main():
    parser = argparse.ArgumentParser(description='Filter MIMIC data for trajectory prediction')
    parser.add_argument('--mode', choices=['clinical', 'clinical_full'], required=True,
                        help='clinical: dx/drug/proc only; clinical_full: + lab/vital')
    args = parser.parse_args()

    out_dir = OUTPUT_DIRS[args.mode]
    os.makedirs(out_dir, exist_ok=True)

    print(f"Mode: {args.mode}")
    print(f"Source: {SRC_DIR}")
    print(f"Output: {out_dir}\n")

    stats = {}
    for split in ['train', 'val']:
        src = os.path.join(SRC_DIR, f'{split}.bin')
        dst = os.path.join(out_dir, f'{split}.bin')
        total, kept, n_patients = filter_data(src, dst, args.mode)
        stats[split] = {
            'total_events': total,
            'kept_events': kept,
            'keep_fraction': round(kept / total, 4),
            'n_patients': n_patients,
        }
        print()

    # Copy labels.csv (same token IDs, no remapping)
    shutil.copy2(os.path.join(SRC_DIR, 'labels.csv'), os.path.join(out_dir, 'labels.csv'))
    print("Copied labels.csv")

    # Write meta.json
    meta = {
        'mode': args.mode,
        'source': SRC_DIR,
        'vocab_size': 4940,
        'stats': stats,
        'token_ranges': {
            'dx': [27, 2311],
            'lab': [2312, 2355],
            'vital': [2356, 2361],
            'drug': [2362, 3902],
            'proc': [3903, 4939],
        },
        'kept_types': ['dx', 'drug', 'proc'] + (['lab', 'vital'] if args.mode == 'clinical_full' else []),
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print("Wrote meta.json")

    print(f"\nDone!")
    for split, s in stats.items():
        print(f"  {split}: {s['kept_events']:,} / {s['total_events']:,} events "
              f"({100*s['keep_fraction']:.1f}%), {s['n_patients']:,} patients")


if __name__ == '__main__':
    main()
