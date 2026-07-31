#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

set -euo pipefail

PROFILE=${1:-baseline}
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RUN_MODE=hybrid-async

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NUM_GPUS=4
unset SGLANG_DISABLE_RADIX_CACHE

set_baseline_topology() {
    export HYBRID_ACTOR_GPUS=2
    export HYBRID_ROLLOUT_GPUS=2
    export HYBRID_ACTOR_TP_SIZE=2
    export HYBRID_ACTOR_PP_SIZE=1
    export HYBRID_ACTOR_CP_SIZE=1
    export HYBRID_ROLLOUT_TP_SIZE=2
}

case "${PROFILE}" in
    baseline)
        set_baseline_topology
        ;;
    optimized)
        OPTIMIZED_CONFIG=${TASK21_OPTIMIZED_CONFIG:-${SCRIPT_DIR}/configs/task21-qwen35-9b-4xa800-optimized.env}
        if [ ! -f "${OPTIMIZED_CONFIG}" ]; then
            echo "Missing Kimi-selected config: ${OPTIMIZED_CONFIG}" >&2
            echo "Set TASK21_OPTIMIZED_CONFIG to the advisor's selected.env after runtime preflight." >&2
            exit 2
        fi
        # selected.env is generated from a locally validated numeric candidate.
        source "${OPTIMIZED_CONFIG}"
        ;;
    sglang-overlap)
        set_baseline_topology
        export SGLANG_DISABLE_RADIX_CACHE=1
        ;;
    rollout-baseline)
        RUN_MODE=rollout-only
        set_baseline_topology
        ;;
    rollout-sglang-overlap)
        RUN_MODE=rollout-only
        set_baseline_topology
        export SGLANG_DISABLE_RADIX_CACHE=1
        ;;
    *)
        echo "Usage: $0 [baseline|optimized|sglang-overlap|rollout-baseline|rollout-sglang-overlap]" >&2
        exit 2
        ;;
esac

export NUM_ROLLOUT="${NUM_ROLLOUT:-15}"
export ROLLOUT_BATCH_SIZE=4
export N_SAMPLES_PER_PROMPT=4
export ROLLOUT_MAX_PROMPT_LEN=2048
export ROLLOUT_MAX_RESPONSE_LEN=4096
export ROLLOUT_MAX_CONTEXT_LEN=6144
export GLOBAL_BATCH_SIZE=16
export MAX_TOKENS_PER_GPU=8192
export MAX_STALENESS=2
export NUM_ITERS_PER_TRAIN_UPDATE=2
export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.7}"
export ENABLE_CHECKPOINT_SAVE=0
export TRAIN_SEED="${TASK21_SEED:-1234}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/perf/task21-4xa800}"
export TB_EXPERIMENT_NAME="${TB_EXPERIMENT_NAME:-qwen35-9b-task21-4xa800-${PROFILE}-seed${TRAIN_SEED}}"
export LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/../../../../logs/task21-4xa800/${PROFILE}-seed${TRAIN_SEED}}"

exec bash "${SCRIPT_DIR}/run-qwen35-9B-8xgpu-openr1mm-hybrid-async.sh" "${RUN_MODE}"
