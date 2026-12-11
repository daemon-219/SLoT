#!/bin/bash
# OVO-Bench eval with latent streaming (parallel to scripts/eval/ovo/eval.sh).
#
# Defaults match demo_latent align-eval:
#   ATTENTION_MODE=training_strict  VIDEO_FLEX_WINDOW_SIZE=20  FORCE_LATENT_THINK=1
#
# Example:
#   bash scripts/eval/ovo/eval_latent.sh --ckpt /path/to/ckpt --model_type qwen2.5vl --ngpu 8

set -euo pipefail

while [[ $# -gt 0 ]]; do
    case $1 in
        --ckpt)
            CKPT="$2"
            shift 2
            ;;
        --model_type)
            MODEL_TYPE="$2"
            shift 2
            ;;
        --ngpu)
            NGPU="$2"
            shift 2
            ;;
        --min_pixels)
            MIN_PIXELS="$2"
            shift 2
            ;;
        --max_pixels)
            MAX_PIXELS="$2"
            shift 2
            ;;
        --max_new_tokens)
            MAX_NEW_TOKENS="$2"
            shift 2
            ;;
        --think_budget)
            THINK_BUDGET="$2"
            shift 2
            ;;
        --num_latent_steps)
            NUM_LATENT_STEPS="$2"
            shift 2
            ;;
        --eval_sampling)
            EVAL_SAMPLING="$2"
            shift 2
            ;;
        --attention_mode)
            ATTENTION_MODE="$2"
            shift 2
            ;;
        --video_flex_window_size)
            VIDEO_FLEX_WINDOW_SIZE="$2"
            shift 2
            ;;
        --explicit_bridge)
            EXPLICIT_BRIDGE=1
            shift
            ;;
        --force_latent_think)
            FORCE_LATENT_THINK=1
            shift
            ;;
        --no_force_latent_think)
            FORCE_LATENT_THINK=0
            shift
            ;;
        --force_answer)
            FORCE_ANSWER=1
            shift
            ;;
        --num_workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        *)
            echo "Unknown parameter: $1"
            exit 1
            ;;
    esac
done

NGPU=${NGPU:-8}
MIN_PIXELS=${MIN_PIXELS:-$((100352 * 2))}
MAX_PIXELS=${MAX_PIXELS:-$((100352 * 4))}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-36}
THINK_BUDGET=${THINK_BUDGET:-20}
NUM_LATENT_STEPS=${NUM_LATENT_STEPS:-4}
EVAL_SAMPLING=${EVAL_SAMPLING:-mcq}
EXPLICIT_BRIDGE=${EXPLICIT_BRIDGE:-0}
ATTENTION_MODE=${ATTENTION_MODE:-training_strict}
VIDEO_FLEX_WINDOW_SIZE=${VIDEO_FLEX_WINDOW_SIZE:-20}
FORCE_LATENT_THINK=${FORCE_LATENT_THINK:-1}
FORCE_ANSWER=${FORCE_ANSWER:-0}
NUM_WORKERS=${NUM_WORKERS:-0}
RESUME=${RESUME:-0}

echo "NGPU: ${NGPU}"
echo "PIXELS: ${MIN_PIXELS}-${MAX_PIXELS}"
echo "MAX_NEW_TOKENS: ${MAX_NEW_TOKENS}"
echo "THINK_BUDGET: ${THINK_BUDGET}"
echo "NUM_LATENT_STEPS: ${NUM_LATENT_STEPS}"
echo "EVAL_SAMPLING: ${EVAL_SAMPLING}"
echo "EXPLICIT_BRIDGE: ${EXPLICIT_BRIDGE}"
echo "ATTENTION_MODE: ${ATTENTION_MODE}"
echo "VIDEO_FLEX_WINDOW_SIZE: ${VIDEO_FLEX_WINDOW_SIZE}"
echo "FORCE_LATENT_THINK: ${FORCE_LATENT_THINK}"
echo "FORCE_ANSWER: ${FORCE_ANSWER}"
echo "NUM_WORKERS: ${NUM_WORKERS}"
echo "RESUME: ${RESUME}"

EXTRA_ARGS=(
    --attention_mode "${ATTENTION_MODE}"
    --video_flex_window_size "${VIDEO_FLEX_WINDOW_SIZE}"
)
if [[ "${EXPLICIT_BRIDGE}" == "1" ]]; then
    EXTRA_ARGS+=(--explicit_bridge)
fi
if [[ "${FORCE_LATENT_THINK}" == "1" ]]; then
    EXTRA_ARGS+=(--force_latent_think)
else
    EXTRA_ARGS+=(--no_force_latent_think)
fi
if [[ "${RESUME}" == "1" ]]; then
    EXTRA_ARGS+=(--resume)
fi
if [[ "${FORCE_ANSWER}" == "1" ]]; then
    EXTRA_ARGS+=(--force_answer)
fi

TOKENIZERS_PARALLELISM=false \
torchrun \
    --nproc_per_node="${NGPU}" latentstream/eval/ovo_bench/eval_ovo_latent.py \
    --video_dir /path/to/datasets/OVO-Bench/data/src_videos \
    --benchmark_jsonl /path/to/projects/datasets/eval/ovo-bench-formatted.jsonl \
    --model_path "${CKPT}" \
    --model_type "${MODEL_TYPE}" \
    --min_pixels "${MIN_PIXELS}" \
    --max_pixels "${MAX_PIXELS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --think_budget "${THINK_BUDGET}" \
    --num_latent_steps "${NUM_LATENT_STEPS}" \
    --eval_sampling "${EVAL_SAMPLING}" \
    --num_workers "${NUM_WORKERS}" \
    "${EXTRA_ARGS[@]}"
