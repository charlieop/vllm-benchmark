#!/usr/bin/env bash
# Launch Direction-2 (distillation) depth training. HF weights live on the HDD.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-/mnt/HDD14TB/ahmadanis/hf_cache}"
PY="${PY:-../vllm-benchmark/.venv/bin/python}"
exec "$PY" train.py --config configs/distill_depth_nyuv2.yaml "$@"
