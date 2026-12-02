#!/bin/bash
# Step 5: GRPO training of one TinyLoRA cohort adapter (index 0-7 as $1, or
# SLURM_ARRAY_TASK_ID), conditioned on that cohort's evolved prompt.
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
C=${1:-$SLURM_ARRAY_TASK_ID}
export CKPT_INTERVAL=100
echo "Adapter: cohort $C (${COHORTS[$C]})"
python -u train.py \
    --preset clinical_v27_phase2_gepa_n5 \
    --mode sequential \
    --cohorts emb_${C} \
    --num-steps 500 \
    --learning-rate 1e-4 \
    --lora-u 50 \
    --grpo-k 4 \
    --cohort-distrib-weight 0.0 \
    --grpo-reward graded \
    --gepa-iterations 0 \
    --event-types diagnosis \
    --max-gen-tokens 128 \
    --input-event-types diagnosis drug procedure \
    --skip-gepa "$GEPA_N5_DIR" \
    --output-dir "$ADAPTER_DIR"
# The evaluator reads each cohort's prompt next to its adapter.
ln -sfn "$(realpath "$GEPA_N5_DIR/emb_${C}_sequential_trajectory")" \
    "$ADAPTER_DIR/emb_${C}_sequential_trajectory"
