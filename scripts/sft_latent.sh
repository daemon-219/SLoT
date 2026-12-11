#!/bin/bash
# Latent SFT training launcher.
#
# Auto-computes GRAD_ACCUM_STEPS to keep EFFECTIVE BATCH = 64 regardless of NPROC
# (eff = per_device_bsz * grad_accum * nproc).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 RUN_NAME=exp \
#     bash scripts/sft_latent.sh

set -euo pipefail

# ============================================================================
# Distributed
# ============================================================================
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${NODE_RANK:-0}
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES

# ============================================================================
# Model & Data
# ============================================================================
resume_ckpt="${RESUME_FROM:-}"
llm="${LLM_PATH:-/path/to/base/model}"
if [ -n "${resume_ckpt}" ]; then
    llm="${resume_ckpt}"
fi
datasets="${DATASETS:-stream_cold_start_80k}"
deepspeed=./scripts/zero3.json
entry_file=latentstream/train.py

# ============================================================================
# Training Hyperparameters
# ============================================================================
lr="${LR:-1e-5}"
batch_size="${BATCH_SIZE:-2}"
# --- Auto grad_accum to hold effective batch = TARGET_EFFECTIVE_BATCH ---
# eff = batch_size * grad_accum * NPROC_PER_NODE  (single node assumed)
target_eff="${TARGET_EFFECTIVE_BATCH:-64}"
if [ -n "${GRAD_ACCUM_STEPS:-}" ]; then
    grad_accum_steps="${GRAD_ACCUM_STEPS}"
else
    _denom=$(( batch_size * NPROC_PER_NODE ))
    if [ "${_denom}" -le 0 ]; then
        echo "ERROR: batch_size*NPROC must be > 0"; exit 1
    fi
    grad_accum_steps=$(( target_eff / _denom ))
    if [ "${grad_accum_steps}" -le 0 ]; then
        grad_accum_steps=1
    fi
    _actual_eff=$(( batch_size * grad_accum_steps * NPROC_PER_NODE ))
    if [ "${_actual_eff}" -ne "${target_eff}" ]; then
        echo "WARN: effective batch=${_actual_eff} != target ${target_eff} "\
"(batch_size=${batch_size} nproc=${NPROC_PER_NODE} grad_accum=${grad_accum_steps}). "\
"Adjust BATCH_SIZE/NPROC so target divides evenly."
    fi
fi
num_train_epochs="${NUM_TRAIN_EPOCHS:-1.0}"
max_steps="${MAX_STEPS:-}"
warmup_ratio="${WARMUP_RATIO:-0.03}"
max_grad_norm="${MAX_GRAD_NORM:-1.0}"
lr_scheduler_type="${LR_SCHEDULER_TYPE:-cosine}"
save_steps="${SAVE_STEPS:-300}"

# ============================================================================
# Latent Reasoning / Curriculum
# ============================================================================
num_latent_slots="${NUM_LATENT_SLOTS:-4}"
latent_parallel_window="${LATENT_PARALLEL_WINDOW:-20}"
max_chunks="${MAX_CHUNKS:-100}"

# ============================================================================
# Latent K warmup
# ============================================================================
export STREAMING_LATENT_K_WARMUP_STEPS="${STREAMING_LATENT_K_WARMUP_STEPS:-0}"
export STREAMING_LATENT_K_WARMUP_RATIO="${STREAMING_LATENT_K_WARMUP_RATIO:-0.6}"
export STREAMING_LATENT_LAST_STEP_LABEL="${STREAMING_LATENT_LAST_STEP_LABEL:-0}"

# Latent-step RMSNorm (stabilizes recurrent latent optimization).
# Fresh training defaults to rmsnorm; resuming auto-detects from checkpoint weights.
if [ -n "${resume_ckpt}" ]; then
    _default_norm=auto
else
    _default_norm=rmsnorm
fi
export STREAMING_LATENT_NORM_TYPE="${STREAMING_LATENT_NORM_TYPE:-${_default_norm}}"

# ============================================================================
# Performance
# ============================================================================
export STREAMING_LATENT_SDPA_KV="${STREAMING_LATENT_SDPA_KV:-1}"
export STREAMING_LATENT_STAGE1_CHECKPOINT="${STREAMING_LATENT_STAGE1_CHECKPOINT:-0}"

num_workers="${DATALOADER_WORKERS:-1}"
if [ "${num_workers}" -le 0 ]; then
    persistent_workers=False
else
    persistent_workers=True
fi
empty_cache_steps="${EMPTY_CACHE_STEPS:-1}"
debug_profile="${DEBUG_PROFILE:-True}"
debug_profile_every="${DEBUG_PROFILE_EVERY:-20}"
stage1_detach_prompt_video="${STAGE1_DETACH_PROMPT_VIDEO:-True}"
export STREAMING_LATENT_GC_DESIGN_SHOW_SEQ="${STREAMING_LATENT_GC_DESIGN_SHOW_SEQ:-0}"

export STREAMING_LATENT_MASK_MOD="${STREAMING_LATENT_MASK_MOD:-auto}"
export STREAMING_LATENT_MASK_MOD_THRESHOLD="${STREAMING_LATENT_MASK_MOD_THRESHOLD:-2048}"
export STREAMING_LATENT_FLEX_COMPILE="${STREAMING_LATENT_FLEX_COMPILE:-1}"
export STREAMING_LATENT_EMPTY_CACHE="${STREAMING_LATENT_EMPTY_CACHE:-after_stage1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

if [ "${empty_cache_steps}" -le 0 ]; then
  echo "EMPTY_CACHE_STEPS=${empty_cache_steps} is invalid; fallback to 1"
  empty_cache_steps=1
fi

# ============================================================================
# Output
# ============================================================================
run_name="${RUN_NAME:-latentstream-exp}"
output_dir=./output/${run_name}

# ============================================================================
# Print config
# ============================================================================
echo "=== Config (exp / OFAT) ==="
echo "  run_name:    $run_name"
echo "  model:       $llm"
echo "  datasets:    $datasets"
echo "  output_dir:  $output_dir"
echo "  GPUs:        CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  NPROC=$NPROC_PER_NODE"
echo "  bsz=$batch_size  grad_acc=$grad_accum_steps  eff_batch=$(( batch_size * grad_accum_steps * NPROC_PER_NODE ))  (target=$target_eff)"
echo "  lr=$lr  scheduler=$lr_scheduler_type  warmup=$warmup_ratio  epochs=$num_train_epochs  max_steps=${max_steps:-auto}"
echo "  latent: K=$num_latent_slots  W=$latent_parallel_window  max_chunks=$max_chunks  norm=$STREAMING_LATENT_NORM_TYPE"
echo "  resume_from=${resume_ckpt:-none}"
echo "==========================="

# ============================================================================
# Build args
# ============================================================================
args="
    sft_latent_parallel_opt \
    --args.train.deepspeed ${deepspeed} \
    --args.model.name_or_path ${llm} \
    --args.model.model_type qwen2.5vl \
    --args.model.max_length 32768 \
    --args.data.dataset_use ${datasets} \
    --args.data.num_latent_slots ${num_latent_slots} \
    --args.data.latent_parallel_window ${latent_parallel_window} \
    --args.data.max_chunks ${max_chunks} \
    --args.data.flatten False \
    --args.data.video_max_pixels 150528 \
    --args.data.video_min_pixels 100352 \
    --args.train.bf16 True \
    --args.train.output_dir ${output_dir} \
    --args.train.num_train_epochs ${num_train_epochs} \
    --args.train.per_device_train_batch_size ${batch_size} \
    --args.train.gradient_accumulation_steps ${grad_accum_steps} \
    --args.train.save_steps ${save_steps} \
    --args.train.learning_rate ${lr} \
    --args.train.weight_decay 0.0 \
    --args.train.warmup_ratio ${warmup_ratio} \
    --args.train.gradient_checkpointing True \
    --args.train.max_grad_norm ${max_grad_norm} \
    --args.train.lr_scheduler_type ${lr_scheduler_type} \
    --args.train.torch_empty_cache_steps ${empty_cache_steps} \
    --args.train.group_by_length True \
    --args.train.dataloader.num_workers ${num_workers} \
    --args.train.dataloader.pin_memory True \
    --args.train.dataloader.persistent_workers ${persistent_workers} \
    --args.train.debug_profile ${debug_profile} \
    --args.train.debug_profile_every ${debug_profile_every} \
    --args.train.stage1_detach_prompt_video ${stage1_detach_prompt_video} \
"

if [ -n "${max_steps}" ]; then
    args="${args} --args.train.max_steps ${max_steps}"
fi

if [ -n "${resume_ckpt}" ]; then
    args="${args} --args.train.resume_from_checkpoint ${resume_ckpt}"
fi

# ============================================================================
# Launch
# ============================================================================
TOKENIZERS_PARALLELISM=false \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         --node-rank=${NODE_RANK} \
         --nnodes=${NNODES} \
         ${entry_file} ${args} "$@"
