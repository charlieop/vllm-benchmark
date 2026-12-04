"""Write dense (in-painted) NYUv2 depth next to Marigold's extraction.

Marigold's ``filled_XXXX.png`` is byte-identical to the raw sensor depth (22–74% holes), so
training targets need the official in-painted ``depths`` from ``nyu_depth_v2_labeled.mat``
(Silberman et al., colorization-filled). For every ``rgb_XXXX.png`` in the train/test lists,
this writes ``dense_XXXX.png`` (uint16 millimetres) and verifies that the RGB in the .mat
matches the extracted PNG pixel for pixel, so the index mapping is proven, not assumed.

    python scripts/make_dense_nyuv2.py --mat <nyu_depth_v2_labeled.mat> --root <data/nyuv2>
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)

    with h5py.File(args.mat, "r") as f:
        images, depths = f["images"], f["depths"]  # (1449, 3, 640, 480) uint8, (1449, 640, 480) metres
        count, worst_rgb, worst_raw = 0, 0, 0.0
        for split in ("train", "test"):
            for line in (root / f"filename_list_{split}.txt").read_text().splitlines():
                if not line.strip():
                    continue
                rgb_rel, raw_rel = line.split()[:2]
                rgb_path = root / rgb_rel
                index = int(rgb_path.stem.removeprefix("rgb_")) - 1  # 1-based in file names
                mat_rgb = np.asarray(images[index]).transpose(2, 1, 0)
                png_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
                rgb_diff = int(np.abs(mat_rgb.astype(int) - png_rgb.astype(int)).max())
                if rgb_diff > 2:
                    raise ValueError(f"{rgb_rel}: .mat image {index} does not match the PNG (max diff {rgb_diff})")

                dense = np.asarray(depths[index]).T  # (480, 640) metres
                raw = np.asarray(Image.open(root / raw_rel), dtype=np.float32) / 1000.0
                valid = raw > 0
                raw_diff = float(np.median(np.abs(dense[valid] - raw[valid]))) if valid.any() else 0.0
                if not np.all(dense > 0):
                    raise ValueError(f"{rgb_rel}: dense depth still has {np.mean(dense <= 0):.1%} holes")

                out = rgb_path.with_name(rgb_path.name.replace("rgb_", "dense_"))
                Image.fromarray(np.clip(np.round(dense * 1000.0), 1, 65535).astype(np.uint16)).save(out)
                count += 1
                worst_rgb, worst_raw = max(worst_rgb, rgb_diff), max(worst_raw, raw_diff)
            print(f"{split}: done, {count} dense maps so far")
    print(f"wrote {count} dense_*.png; max RGB diff vs PNG = {worst_rgb}; "
          f"worst per-image median |dense - raw| on valid pixels = {worst_raw * 1000:.1f} mm")


if __name__ == "__main__":
    main()
