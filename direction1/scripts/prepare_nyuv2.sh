#!/usr/bin/env bash
# Extract NYUv2 labeled train (795) + Eigen test (654) splits from Marigold's tarball.
# The root disk is nearly full, so data defaults to the 14TB HDD.
set -euo pipefail
cd "$(dirname "$0")/../.."

TAR="${TAR:-data/nyu_labeled_extracted.tar}"
TARGET="${1:-/mnt/HDD14TB/ahmadanis/dl_project/data/nyuv2}"

mkdir -p "$TARGET"
tar -xf "$TAR" -C "$TARGET"
for split in train test; do
  listed=$(grep -c . "$TARGET/filename_list_$split.txt")
  found=$(find "$TARGET/$split" -name 'rgb_*.png' | wc -l)
  echo "NYUv2 $split: $found images found, $listed listed"
  [ "$found" -ge "$listed" ] || { echo "Missing NYUv2 $split images" >&2; exit 1; }
done
