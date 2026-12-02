#!/bin/bash
# Step 6: evaluate on the evaluation records. $1 selects the system:
#   prime       evolved prompts + eight cohort adapters, dynamic routing (tau = 0.5)
#   prompts     evolved cohort prompts, no adapter
#   base        Qwen2.5-7B-Instruct, no adaptation
set -eo pipefail
source "$(dirname "$0")/env.sh"
cd "$PRIME_ROOT"
NAME=${1:-prime}
mkdir -p "$RESULTS_DIR"
COMMON=(
    --preset clinical_v3_v26_gepa
    --adapter-dir "$ADAPTER_DIR"
    --output "$RESULTS_DIR/${NAME}.json"
    --cluster-path "$PRIME_WORK/specialty_cluster.npz"
    --test-emb-path "$PRIME_WORK/specialty_train_emb.npz"
    --n-cohorts 8
    --patient-list "$PRIME_WORK/eval_records.json"
    --data-split train --use-patient-profile
    --prompt-version v25 --seed 42
    --max-patients 6000
    --n-predict 5
)
case "$NAME" in
    prime)
        python -u scripts/eval_traj_softmerge.py "${COMMON[@]}" \
            --dynamic-routing --dynamic-temperature 0.5 \
            --chapter-centroids "$PRIME_WORK/chapter_centroids.npz" ;;
    prompts)
        python -u scripts/eval_traj_softmerge.py "${COMMON[@]}" --no-adapter --top1 ;;
    base)
        python -u scripts/eval_traj_softmerge.py "${COMMON[@]}" --no-adapter --no-guidance --top1 ;;
    *) echo "unknown system: $NAME"; exit 1 ;;
esac
