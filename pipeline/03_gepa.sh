#!/bin/bash
# Step 3: GEPA prompt evolution for one cohort (index 0-7 as $1, or SLURM_ARRAY_TASK_ID).
# Reflection calls an OpenAI-compatible endpoint serving Claude Opus 4.6. Reflection
# prompts contain patient histories: use only an endpoint your MIMIC-IV data use
# agreement permits (the paper used a privately hosted endpoint). Requires
#   DATABRICKS_TOKEN, DATABRICKS_BASE_URL, DATABRICKS_MODEL
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
C=${1:-$SLURM_ARRAY_TASK_ID}
: "${DATABRICKS_TOKEN:?set DATABRICKS_TOKEN}" "${DATABRICKS_BASE_URL:?set DATABRICKS_BASE_URL}"
export DATABRICKS_MODEL="${DATABRICKS_MODEL:-databricks-claude-opus-4-6}"
echo "GEPA: cohort $C (${COHORTS[$C]})"
python -u train.py \
    --preset clinical_v27_phase2_gepa \
    --mode sequential \
    --cohorts emb_${C} \
    --num-steps 0 \
    --gepa-iterations 50 \
    --gepa-val-batch-size 2048 \
    --gepa-train-batch-size 256 \
    --gepa-early-stop 15 \
    --gepa-fitness clinical_group \
    --event-types diagnosis \
    --input-event-types diagnosis drug procedure \
    --gepa-variant strategy \
    --api-reflection \
    --output-dir "$GEPA_DIR"
