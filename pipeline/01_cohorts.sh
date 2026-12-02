#!/bin/bash
# Step 1: deterministic CCSR cohort assignment (8 cohorts), routing companion
# files, and per-cohort ICD-10 chapter centroids used by dynamic routing.
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
python -u scripts/build_specialty_assignments.py --data-dir "$PRIME_DATA_DIR" \
    --output "$PRIME_SPECIALTY_PATH" --split train
python -u scripts/build_v27_eval_files.py \
    --train-file "$PRIME_SPECIALTY_PATH" --val-file "$PRIME_SPECIALTY_PATH" \
    --out-cluster "$PRIME_WORK/specialty_cluster.npz" \
    --out-test-emb "$PRIME_WORK/specialty_train_emb.npz"
python -u scripts/compute_chapter_centroids.py --output "$PRIME_WORK/chapter_centroids.npz"
