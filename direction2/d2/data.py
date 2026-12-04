"""NYUv2 labeled depth (795 train / 654 Eigen test) as (image, task, target) triples (same as Direction 1).

Layout (Marigold's ``nyu_labeled_extracted.tar``, see ``scripts/prepare_nyuv2.sh``)::

    filename_list_{train,test}.txt   # "<rgb> <depth> <filled>" per line
    {train,test}/<scene>/rgb_XXXX.png     # 640x480 RGB
    {train,test}/<scene>/depth_XXXX.png   # uint16 raw sensor depth, mm, 0 = invalid
    {train,test}/<scene>/filled_XXXX.png  # NOT in-painted: byte-identical to depth_XXXX.png
    {train,test}/<scene>/dense_XXXX.png   # official in-painted depth, mm (scripts/make_dense_nyuv2.py)

Targets are task-agnostic 3-channel images in [-1, 1] so the same VAE / decoder can
later take segmentation or normals. For depth, the dense map is normalised per image to
an affine-invariant range with its 2nd/98th percentiles, as in Marigold.

Every sample is cropped to ``crop`` (top, bottom, left, right). The default 432x568 window
is divisible by 8 (VAE) and contains the Eigen evaluation crop, so the projection border
(no depth, white RGB) never becomes a training target and train/test see the same window.
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _read_list(root: Path, split: str) -> list[tuple[Path, Path, Path]]:
    triples = []
    for line in (root / f"filename_list_{split}.txt").read_text().splitlines():
        if line.strip():
            rgb, depth, filled = line.split()[:3]
            triples.append((root / rgb, root / depth, root / filled))
    return triples


def _scene(path: Path) -> str:
    return path.parent.name


def split_by_scene(triples, val_frac: float, seed: int):
    """Hold out whole scenes so validation does not leak near-duplicate frames."""
    scenes = sorted({_scene(t[0]) for t in triples})
    random.Random(seed).shuffle(scenes)
    val_scenes = set(scenes[: max(1, round(len(scenes) * val_frac))])
    train = [t for t in triples if _scene(t[0]) not in val_scenes]
    val = [t for t in triples if _scene(t[0]) in val_scenes]
    return train, val


def normalize_depth(depth: np.ndarray, valid: np.ndarray, lo_pct=2.0, hi_pct=98.0) -> np.ndarray:
    """Metric depth -> [-1, 1] (near = -1, far = +1); invalid pixels get the valid median."""
    values = depth[valid]
    if values.size == 0:
        return np.zeros_like(depth, dtype=np.float32)
    lo, hi = np.percentile(values, [lo_pct, hi_pct])
    out = (depth - lo) / max(hi - lo, 1e-6) * 2.0 - 1.0
    out = np.clip(out, -1.0, 1.0)
    out[~valid] = np.median(out[valid])
    return out.astype(np.float32)


DEFAULT_CROP = (40, 472, 40, 608)  # top, bottom, left, right on the 480x640 frame


class NYUv2Depth(Dataset):
    """Yields cropped ``image`` (3,H,W) in [0,1], ``target`` (3,H,W) in [-1,1] from dense depth,
    raw sensor ``depth`` (H,W) metres (0 = invalid, used only for scoring) and ``crop_offset``."""

    task = "depth"

    def __init__(self, triples, *, train: bool, depth_scale: float = 1000.0, hflip: bool = True,
                 crop=DEFAULT_CROP):
        if not triples:
            raise ValueError("Empty NYUv2 split; run scripts/prepare_nyuv2.sh")
        self.triples = triples
        self.train = train
        self.depth_scale = depth_scale
        self.hflip = hflip and train
        self.crop = tuple(crop) if crop else None

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, index: int) -> dict:
        rgb_path, depth_path, _ = self.triples[index]
        dense_path = rgb_path.with_name(rgb_path.name.replace("rgb_", "dense_"))
        image = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        raw = np.asarray(Image.open(depth_path), dtype=np.float32) / self.depth_scale
        dense = np.asarray(Image.open(dense_path), dtype=np.float32) / self.depth_scale
        top, left = 0, 0
        if self.crop:
            top, bottom, left, right = self.crop
            image, raw, dense = image[top:bottom, left:right], raw[top:bottom, left:right], dense[top:bottom, left:right]
        target = normalize_depth(dense, dense > 0)
        if self.hflip and random.random() < 0.5:
            image, raw, target = image[:, ::-1], raw[:, ::-1], target[:, ::-1]
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "target": torch.from_numpy(np.ascontiguousarray(target))[None].expand(3, -1, -1).clone(),
            "depth": torch.from_numpy(np.ascontiguousarray(raw)),
            "crop_offset": torch.tensor([top, left]),
            "task": self.task,
            "id": f"{_scene(rgb_path)}_{rgb_path.stem.removeprefix('rgb_')}",
        }


def build_splits(root: str | Path, val_frac: float = 0.1, seed: int = 0, depth_scale: float = 1000.0,
                 crop=DEFAULT_CROP):
    root = Path(root)
    train, val = split_by_scene(_read_list(root, "train"), val_frac, seed)
    return (
        NYUv2Depth(train, train=True, depth_scale=depth_scale, crop=crop),
        NYUv2Depth(val, train=False, depth_scale=depth_scale, crop=crop),
        NYUv2Depth(_read_list(root, "test"), train=False, depth_scale=depth_scale, crop=crop),
    )
