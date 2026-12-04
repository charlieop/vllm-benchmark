#!/usr/bin/env bash
# Multi-task ablations on NYUv2 (depth + NYUv2-40 segmentation), run back to back on one GPU.
#   1. sequential: stage 1 = existing depth-only run (d1_depth_nyuv2/best.pt), stage 2 = segmentation only, 4000 steps
#   2. uniform in batch: depth + segmentation from SD2, 11 + 11 per batch, 8000 steps (same samples per task)
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=/mnt/HDD14TB/ahmadanis/dl_project/runs
PY="${PY:-../vllm-benchmark/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/mnt/HDD14TB/ahmadanis/hf_cache}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
log() { echo "[queue $(date +%H:%M:%S)] $*"; }
wait_gpu() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 4000 ]; do sleep 60; done; }

wait_gpu
log "ablation 1/2: sequential (segmentation stage from the depth checkpoint)"
mkdir -p $RUNS/d1_mt_sequential
"$PY" train_multitask.py --config configs/multitask_nyuv2.yaml \
  train.output_dir=$RUNS/d1_mt_sequential train.tasks=[segmentation] \
  train.init_checkpoint=$RUNS/d1_depth_nyuv2/checkpoints/best.pt train.eval_at_start=true train.max_steps=4000 \
  > $RUNS/d1_mt_sequential/train.out 2>&1
log "ablation 1/2 finished with exit code $?"

wait_gpu
log "ablation 2/2: uniform in batch (depth + segmentation from scratch)"
mkdir -p $RUNS/d1_mt_uniform
"$PY" train_multitask.py --config configs/multitask_nyuv2.yaml \
  train.output_dir=$RUNS/d1_mt_uniform > $RUNS/d1_mt_uniform/train.out 2>&1
log "ablation 2/2 finished with exit code $?"
log "ALL_ABLATIONS_DONE"
