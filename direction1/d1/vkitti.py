"""Virtual KITTI 2 depth as (image, task, target) triples, same sample format as ``d1.data``.

Layout (official tars ``vkitti_2.0.3_rgb.tar`` + ``vkitti_2.0.3_depth.tar`` extracted side by side)::

    <root>/<Scene>/<variation>/frames/rgb/Camera_<c>/rgb_XXXXX.jpg       # 1242x375
    <root>/<Scene>/<variation>/frames/depth/Camera_<c>/depth_XXXXX.png   # uint16 centimetres, sky = 65535

Synthetic depth is dense (no sensor holes). As in Marigold, depth is clipped at
``max_depth`` (80 m) so the sky becomes the farthest value of the target; for scoring the
sky is invalid. The validation split holds out whole scenes, because the 10 variations of
a scene (clone, fog, rain, 15/30-deg rotations, ...) are near-duplicate frames.
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def find_frames(root: Path, cameras=("Camera_0",), variations=None) -> list[tuple[Path, Path]]:
    pairs = []
    for rgb in sorted(root.glob("Scene*/*/frames/rgb/Camera_*/rgb_*.jpg")):
        camera, variation = rgb.parent.name, rgb.parents[3].name
        if camera not in cameras or (variations and variation not in variations):
            continue
        depth = rgb.parents[2] / "depth" / camera / rgb.name.replace("rgb_", "depth_").replace(".jpg", ".png")
        pairs.append((rgb, depth))
    if not pairs:
        raise ValueError(f"No Virtual KITTI 2 frames under {root}")
    return pairs


def normalize_depth_far(depth: np.ndarray, max_depth: float, lo_pct=2.0, hi_pct=98.0) -> np.ndarray:
    """Metric depth -> [-1, 1] (near = -1); percentiles over non-sky pixels, sky saturates at +1."""
    near = depth[depth < max_depth]
    lo, hi = np.percentile(near if near.size else depth, [lo_pct, hi_pct])
    out = (np.minimum(depth, max_depth) - lo) / max(hi - lo, 1e-6) * 2.0 - 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class VKITTI2Depth(Dataset):
    task = "depth"

    def __init__(self, pairs, *, train: bool, crop_hw, max_depth: float = 80.0, depth_scale: float = 100.0,
                 hflip: bool = True):
        self.pairs = pairs
        self.train = train
        self.crop_hw = tuple(crop_hw)
        self.max_depth = max_depth
        self.depth_scale = depth_scale
        self.hflip = hflip and train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        rgb_path, depth_path = self.pairs[index]
        image = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        depth = np.asarray(Image.open(depth_path), dtype=np.float32) / self.depth_scale
        h, w = self.crop_hw
        if self.train:  # random crop
            top, left = random.randint(0, depth.shape[0] - h), random.randint(0, depth.shape[1] - w)
        else:  # centre crop
            top, left = (depth.shape[0] - h) // 2, (depth.shape[1] - w) // 2
        image, depth = image[top:top + h, left:left + w], depth[top:top + h, left:left + w]
        target = normalize_depth_far(depth, self.max_depth)
        scored = np.where(depth < self.max_depth, depth, 0.0).astype(np.float32)  # sky -> invalid
        if self.hflip and random.random() < 0.5:
            image, target, scored = image[:, ::-1], target[:, ::-1], scored[:, ::-1]
        scene, variation = rgb_path.parents[4].name, rgb_path.parents[3].name
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "target": torch.from_numpy(np.ascontiguousarray(target))[None].expand(3, -1, -1).clone(),
            "depth": torch.from_numpy(np.ascontiguousarray(scored)),
            "crop_offset": torch.tensor([top, left]),
            "task": self.task,
            "id": f"{scene}_{variation}_{rgb_path.parent.name}_{rgb_path.stem.removeprefix('rgb_')}",
        }


def build_splits(root: str | Path, val_scenes=("Scene20",), cameras=("Camera_0",), variations=None,
                 train_crop=(368, 736), eval_crop=(368, 1240), max_depth: float = 80.0, depth_scale: float = 100.0,
                 val_stride: int = 10):
    """Returns (train, val, val) so it is drop-in for ``d1.data.build_splits``; there is no VKITTI test split.
    ``val_stride`` keeps every N-th held-out frame (consecutive frames are near-identical)."""
    pairs = find_frames(Path(root), tuple(cameras), variations)
    train = [p for p in pairs if p[0].parents[4].name not in val_scenes]
    val = [p for p in pairs if p[0].parents[4].name in val_scenes][::val_stride]
    kwargs = {"max_depth": max_depth, "depth_scale": depth_scale}
    val_set = VKITTI2Depth(val, train=False, crop_hw=eval_crop, **kwargs)
    return VKITTI2Depth(train, train=True, crop_hw=train_crop, **kwargs), val_set, val_set
