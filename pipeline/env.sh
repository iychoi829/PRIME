# Source this file before running any pipeline step:  source pipeline/env.sh
# Every path below can be overridden by exporting it before sourcing.
export PRIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PRIME_WORK="${PRIME_WORK:-$PRIME_ROOT/work}"

# Delphi-format MIMIC-IV event files (train.bin, val.bin, labels.csv) — see README, step 0.
export PRIME_RAW_DELPHI_DIR="${PRIME_RAW_DELPHI_DIR:-$PRIME_WORK/data/mimic_delphi}"
# Diagnosis/drug/procedure subset written by step 0.
export PRIME_DATA_DIR="${PRIME_DATA_DIR:-$PRIME_WORK/data/clinical}"
# Cohort (specialty) assignments written by step 1.
export PRIME_SPECIALTY_PATH="${PRIME_SPECIALTY_PATH:-$PRIME_WORK/specialty_assignments_train.npz}"
export PRIME_OUTPUT_ROOT="${PRIME_OUTPUT_ROOT:-$PRIME_WORK/adapters}"

export GEPA_DIR="${GEPA_DIR:-$PRIME_WORK/gepa_prompts_n3}"
export GEPA_N5_DIR="${GEPA_N5_DIR:-$PRIME_WORK/gepa_prompts_n5}"
export ADAPTER_DIR="${ADAPTER_DIR:-$PRIME_WORK/adapters/prime}"
export RESULTS_DIR="${RESULTS_DIR:-$PRIME_WORK/results}"

# Cohort index -> name (data/specialty_assignment.py)
COHORTS=(cardiac metabolic renal_gu digestive neuro_mental onco_heme msk_trauma generalist)
