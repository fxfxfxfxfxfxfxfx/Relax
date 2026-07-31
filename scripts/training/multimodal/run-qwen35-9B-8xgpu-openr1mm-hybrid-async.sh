#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.5-9B Hybrid-async training script.
#
# Usage:
#   bash scripts/training/multimodal/run-qwen35-9B-8xgpu-openr1mm-hybrid-async.sh [hybrid-async|rollout-only|sync]

set -ex
set -o pipefail

MODE=${1:-"hybrid-async"}

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "当前时间: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# Auto-source local environment when not launched via an external entrypoint
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${MODEL_CONFIG_DIR}/qwen35-9B.sh"
# source "${MODEL_CONFIG_DIR}/qwen3-vl-4B.sh"

PROJECT_NAME="${PROJECT_NAME:=Relax/dev/fully_async_openr1mm}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}/../../../../exps}"
MODEL_DIR="${MODEL_DIR:-${EXP_DIR}}"
DATA_DIR="${DATA_DIR:-${EXP_DIR}}"
NUM_ROLLOUT="${NUM_ROLLOUT:=200}"

case "${MODE}" in
    hybrid-async)
        ACTOR_GPUS="${HYBRID_ACTOR_GPUS:-4}"
        ROLLOUT_GPUS="${HYBRID_ROLLOUT_GPUS:-4}"
        ACTOR_TP_SIZE="${HYBRID_ACTOR_TP_SIZE:-2}"
        ACTOR_PP_SIZE="${HYBRID_ACTOR_PP_SIZE:-1}"
        ACTOR_CP_SIZE="${HYBRID_ACTOR_CP_SIZE:-2}"
        ROLLOUT_TP_SIZE="${HYBRID_ROLLOUT_TP_SIZE:-2}"
        ;;
    rollout-only)
        # Actor parallel sizes are parsed but no actor service is created in debug rollout-only mode.
        ACTOR_GPUS="${HYBRID_ACTOR_GPUS:-2}"
        ROLLOUT_GPUS="${HYBRID_ROLLOUT_GPUS:-2}"
        ACTOR_TP_SIZE="${HYBRID_ACTOR_TP_SIZE:-2}"
        ACTOR_PP_SIZE="${HYBRID_ACTOR_PP_SIZE:-1}"
        ACTOR_CP_SIZE="${HYBRID_ACTOR_CP_SIZE:-1}"
        ROLLOUT_TP_SIZE="${HYBRID_ROLLOUT_TP_SIZE:-2}"
        ;;
    sync)
        ACTOR_GPUS=8
        ROLLOUT_GPUS=8
        ACTOR_TP_SIZE=2
        ACTOR_PP_SIZE=1
        ACTOR_CP_SIZE=2
        ROLLOUT_TP_SIZE=2
        ;;
    *)
        echo "Unknown mode: ${MODE} (expected hybrid-async, rollout-only, or sync)" >&2
        exit 2
        ;;
esac

for value in \
    "${ACTOR_GPUS}" "${ROLLOUT_GPUS}" "${ACTOR_TP_SIZE}" \
    "${ACTOR_PP_SIZE}" "${ACTOR_CP_SIZE}" "${ROLLOUT_TP_SIZE}"; do
    if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Hybrid resource and parallel sizes must be positive integers, got: ${value}" >&2
        exit 2
    fi
done
if [ "${MODE}" = "hybrid-async" ] && [ "$((ACTOR_GPUS + ROLLOUT_GPUS))" -gt "${NUM_GPUS:-8}" ]; then
    echo "Hybrid config requests $((ACTOR_GPUS + ROLLOUT_GPUS)) GPUs, but NUM_GPUS=${NUM_GPUS:-8}" >&2
    exit 2
fi
HYBRID_RESOURCE="{\"actor\": [1, ${ACTOR_GPUS}], \"rollout\": [1, ${ROLLOUT_GPUS}]}"


CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}/Qwen3.5-9B"
   --ref-load "${MODEL_DIR}/Qwen3.5-9B"
   # --hf-checkpoint ${MODEL_DIR}/Qwen3-VL-4B-Instruct
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   # --ref-load ${MODEL_DIR}/Qwen3-VL-4B-Instruct
   # --load ${EXP_DIR}/Qwen3.5-9B_mcore_8xgpu/
)
if [ "${ENABLE_CHECKPOINT_SAVE:-1}" = "1" ]; then
    CKPT_ARGS+=(
       --save "${EXP_DIR}/Qwen3.5-9B_mcore_8xgpu/"
       --save-interval "${SAVE_INTERVAL:-100}"
       --max-actor-ckpt-to-keep 1
    )
fi

PROMPT_SET=${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet

SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_SET}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type openr1mm
   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-32}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-10240}"
   --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN:-2048}"
   --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN:-12288}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE:-0.8}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
   --multimodal-keys '{"image":"image"}'
   --system-prompt "${SYSTEM_PROMPT}"
   --use-streaming-dataset
)

PERF_ARGS=(
   --tensor-model-parallel-size "${ACTOR_TP_SIZE}"
   --sequence-parallel
   --pipeline-model-parallel-size "${ACTOR_PP_SIZE}"
   --context-parallel-size "${ACTOR_CP_SIZE}"
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --calculate-per-token-loss
   # --micro-batch-size 16
   # --qkv-format bshd
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-12288}"
   --no-rope-fusion
)

GRPO_ARGS=(
   # --use-kl-loss
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --clip-grad 1.0
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer

)

WANDB_ARGS=(
   --use-tensorboard
   --use-clearml
   --use-metrics-service
   --tb-project-name ${PROJECT_NAME}
   --tb-experiment-name "${TB_EXPERIMENT_NAME:-qwen35-9b-GRPO-gpu${NUM_GPUS:-8}-${MODE}-${now}}"
)

if [ -n "${TRAIN_SEED:-}" ]; then
    WANDB_ARGS+=(--seed "${TRAIN_SEED}")
fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE}"
   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.8}"
   --num-gpus-per-node "${NUM_GPUS:-8}"
)
if [ "${SGLANG_DISABLE_RADIX_CACHE:-0}" = "1" ]; then
    SGLANG_ARGS+=(--sglang-disable-radix-cache)
fi

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)


LOG_DIR="${LOG_DIR:-log}"
mkdir -p "${LOG_DIR}"
if [ "${MODE}" = "hybrid-async" ]; then
     ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
        --runtime-env-json="${RUNTIME_ENV_JSON}" \
        -- python3 -m relax.entrypoints.train \
        --resource "${HYBRID_RESOURCE}" \
        --max-staleness "${MAX_STALENESS:-2}" \
        --num-data-storage-units 1 \
        --num-iters-per-train-update "${NUM_ITERS_PER_TRAIN_UPDATE:-2}" \
        --balance-data \
        --hybrid \
        "${MODEL_ARGS[@]}" \
        "${CKPT_ARGS[@]}" \
        "${ROLLOUT_ARGS[@]}" \
        "${OPTIMIZER_ARGS[@]}" \
        "${GRPO_ARGS[@]}" \
        "${WANDB_ARGS[@]}" \
        "${PERF_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${MISC_ARGS[@]}"  2>&1 | tee "${LOG_DIR}/qwen35-9b-GRPO-gpu${NUM_GPUS:-8}-hybrid-async-${now}.log"
elif [ "${MODE}" = "rollout-only" ]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
        --runtime-env-json="${RUNTIME_ENV_JSON}" \
        -- python3 -m relax.entrypoints.train \
        --resource "${HYBRID_RESOURCE}" \
        --debug-rollout-only \
        --max-staleness 0 \
        --num-data-storage-units 1 \
        --balance-data \
        "${MODEL_ARGS[@]}" \
        "${CKPT_ARGS[@]}" \
        "${ROLLOUT_ARGS[@]}" \
        "${OPTIMIZER_ARGS[@]}" \
        "${GRPO_ARGS[@]}" \
        "${WANDB_ARGS[@]}" \
        "${PERF_ARGS[@]}" \
        "${SGLANG_ARGS[@]}" \
        "${MISC_ARGS[@]}"  2>&1 | tee "${LOG_DIR}/qwen35-9b-GRPO-gpu${NUM_GPUS:-8}-rollout-only-${now}.log"
else
    ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
         --runtime-env-json="${RUNTIME_ENV_JSON}" \
         -- python3 -m relax.entrypoints.train \
         --resource '{"actor": [1, 8], "rollout": [1, 8]}'\
         --max-staleness 0 \
         --num-data-storage-units 1 \
         --colocate \
         --use-health-check \
         --balance-data \
         "${MODEL_ARGS[@]}" \
         "${CKPT_ARGS[@]}" \
         "${ROLLOUT_ARGS[@]}" \
         "${OPTIMIZER_ARGS[@]}" \
         "${GRPO_ARGS[@]}" \
         "${WANDB_ARGS[@]}" \
         "${PERF_ARGS[@]}" \
         "${SGLANG_ARGS[@]}" \
         "${MISC_ARGS[@]}"  2>&1 | tee "${LOG_DIR}/qwen35-9b-GRPO-gpu${NUM_GPUS:-8}-fully-sync-${now}.log"
fi
