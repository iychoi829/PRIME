#!/bin/bash
# Step 2: evaluation records — one per patient, cutoff 30 days before the last
# visit, >= 5 prior diagnoses and >= 1 diagnosis in the target window.
# Pass an optional exclusion list as $1 (see README, "Evaluation records").
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
EXTRA=()
[ -n "$1" ] && EXTRA=(--exclude "$1")
python -u scripts/build_patient_list_5k_lvh30.py --output "$PRIME_WORK/eval_records.json" "${EXTRA[@]}"
