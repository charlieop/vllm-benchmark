#!/usr/bin/env bash
# Queue Direction-1 training on Virtual KITTI 2: wait for the download, extract, sanity-check,
# wait for a free GPU, then train. All output goes to stdout (redirect it to a log).
set -euo pipefail
cd "$(dirname "$0")/.."
TARS=/mnt/HDD14TB/ahmadanis/dl_project/data/vkitti2_tars
ROOT=/mnt/HDD14TB/ahmadanis/dl_project/data/vkitti2
PY="${PY:-../vllm-benchmark/.venv/bin/python}"
export HF_HOME="${HF_HOME:-/mnt/HDD14TB/ahmadanis/hf_cache}" HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
log() { echo "[queue $(date +%H:%M:%S)] $*"; }

declare -A SIZE=([vkitti_2.0.3_rgb.tar]=7532472320 [vkitti_2.0.3_depth.tar]=8145715200)
log "waiting for downloads"
for f in "${!SIZE[@]}"; do
  until [ "$(stat -c %s "$TARS/$f" 2>/dev/null || echo 0)" = "${SIZE[$f]}" ]; do sleep 30; done
done
while pgrep -f "curl.*vkitti_2.0.3" >/dev/null; do sleep 10; done
log "downloads complete; extracting to $ROOT"

mkdir -p "$ROOT"
for part in rgb depth; do tar -xf "$TARS/vkitti_2.0.3_$part.tar" -C "$ROOT"; done
log "extracted: $(find "$ROOT" -name 'rgb_*.jpg' | wc -l) rgb, $(find "$ROOT" -name 'depth_*.png' | wc -l) depth"

"$PY" -c "
from d1.engine import load_config
from d1.vkitti import build_splits
tr, va, _ = build_splits(**load_config('configs/depth_vkitti2.yaml')['data'])
missing = [d for _, d in tr.pairs + va.pairs if not d.is_file()]
assert not missing, f'{len(missing)} depth files missing, e.g. {missing[0]}'
s = tr[0]
print('sanity: train', len(tr), 'val', len(va), 'image', tuple(s['image'].shape), 'target', tuple(s['target'].shape),
      'target range', float(s['target'].min()), float(s['target'].max()), 'scored px', float((s['depth'] > 0).float().mean()))
"

log "waiting for a free GPU"
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 4000 ]; do sleep 60; done
log "starting training"
exec "$PY" train_vkitti.py --config configs/depth_vkitti2.yaml
