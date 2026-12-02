#!/bin/bash
# Step 7: macro F1 with paired bootstrap (1,000 resamples, seed 42).
# Add more --system NAME=PATH entries (e.g. baseline outputs) and --common to
# score every system on the records all of them covered.
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
python -u scripts/score_macro_f1.py \
    --system PRIME="$RESULTS_DIR/prime.json" \
    --system "Evolved prompts only"="$RESULTS_DIR/prompts.json" \
    --system "Qwen2.5-7B-Instruct"="$RESULTS_DIR/base.json" \
    --output "$RESULTS_DIR/macro_f1.json" "$@"
