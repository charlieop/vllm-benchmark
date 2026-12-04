"""NYUv2 depth + NYUv2-40 semantic segmentation for the unified decoder.

Every task output is an RGB image so one diffusion decoder and one diffusion loss serve all tasks:
    depth         -> affine-invariant depth, grey, [-1, 1] (as in d1.data)
    segmentation  -> class colour from a fixed 41-entry palette (0 = unlabeled, black)

Segmentation is decoded by nearest palette colour (classes 1..40) and scored with a 40x40 confusion
matrix over labelled pixels (mIoU, pixel accuracy, mean class accuracy), the NYUv2-40 protocol.

Each dataset index is (task, image): index = task_id * N + image_id. ``BalancedTaskBatchSampler`` draws
an equal number of samples per task in every batch ("uniform in batch"); with a single task it is a
plain shuffled sampler (the "sequential" stages).
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import DEFAULT_CROP, _read_list, _scene, normalize_depth, split_by_scene

NUM_CLASSES = 40


def make_palette(num_classes: int = NUM_CLASSES, levels=(0, 85, 170, 255)) -> np.ndarray:
    """(num_classes + 1, 3) uint8; index 0 (unlabeled) is black. Greedy farthest-point picks from a
    4-level RGB grid, so every pair of class colours differs by >= 85 in at least one channel."""
    grid = [np.array(c, dtype=np.float64) for c in np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1).reshape(-1, 3)]
    chosen = [np.zeros(3)]
    rest = [c for c in grid if c.any()]
    while len(chosen) < num_classes + 1:
        dist = np.min(np.linalg.norm(np.stack(rest)[:, None] - np.stack(chosen)[None], axis=2), axis=1)
        chosen.append(rest.pop(int(np.argmax(dist))))
    return np.stack(chosen).astype(np.uint8)


PALETTE = make_palette()


def colorize(labels: np.ndarray) -> np.ndarray:
    return PALETTE[labels]


def decode_segmentation(output: torch.Tensor) -> torch.Tensor:
    """Decoded (B,3,H,W) in [-1,1] -> (B,H,W) class ids 1..40 by nearest palette colour."""
    rgb = (output.float().clamp(-1, 1) + 1) * 127.5
    palette = torch.as_tensor(PALETTE[1:], dtype=torch.float32, device=output.device)  # (40, 3)
    dist = ((rgb.permute(0, 2, 3, 1)[..., None, :] - palette) ** 2).sum(-1)  # (B,H,W,40)
    return dist.argmin(-1) + 1


class NYUv2MultiTask(Dataset):
    """Yields ``image``, task-specific ``target`` (3,H,W) in [-1,1], plus raw ``depth`` and ``seg`` labels
    for scoring (always both, so mixed-task batches collate)."""

    def __init__(self, triples, tasks, *, train: bool, depth_scale: float = 1000.0, hflip: bool = True,
                 crop=DEFAULT_CROP):
        if not triples:
            raise ValueError("Empty NYUv2 split")
        unknown = set(tasks) - {"depth", "segmentation"}
        if unknown:
            raise ValueError(f"Unknown tasks {unknown}")
        self.triples, self.tasks = triples, list(tasks)
        self.train, self.depth_scale = train, depth_scale
        self.hflip = hflip and train
        self.crop = tuple(crop) if crop else None

    @property
    def num_images(self) -> int:
        return len(self.triples)

    def __len__(self) -> int:
        return len(self.triples) * len(self.tasks)

    def __getitem__(self, index: int) -> dict:
        task = self.tasks[index // self.num_images]
        rgb_path, depth_path, _ = self.triples[index % self.num_images]
        image = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        raw = np.asarray(Image.open(depth_path), dtype=np.float32) / self.depth_scale
        seg = np.asarray(Image.open(rgb_path.with_name(rgb_path.name.replace("rgb_", "seg40_"))), dtype=np.int64)
        top, left = 0, 0
        if self.crop:
            top, bottom, left, right = self.crop
            image, raw, seg = image[top:bottom, left:right], raw[top:bottom, left:right], seg[top:bottom, left:right]
        if task == "depth":
            dense = np.asarray(Image.open(rgb_path.with_name(rgb_path.name.replace("rgb_", "dense_"))),
                               dtype=np.float32) / self.depth_scale
            if self.crop:
                dense = dense[top:bottom, left:right]
            target = np.repeat(normalize_depth(dense, dense > 0)[..., None], 3, -1)
        else:
            target = colorize(seg).astype(np.float32) / 127.5 - 1.0
        if self.hflip and random.random() < 0.5:
            image, raw, seg, target = image[:, ::-1], raw[:, ::-1], seg[:, ::-1], target[:, ::-1]
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "target": torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1))),
            "depth": torch.from_numpy(np.ascontiguousarray(raw)),
            "seg": torch.from_numpy(np.ascontiguousarray(seg)),
            "crop_offset": torch.tensor([top, left]),
            "task": task,
            "id": f"{_scene(rgb_path)}_{rgb_path.stem.removeprefix('rgb_')}",
        }


class BalancedTaskBatchSampler:
    """Infinite batches with batch_size / len(tasks) samples of every task, each task cycling through
    its own shuffled image order (so every task sees every image once per epoch)."""

    def __init__(self, num_images: int, num_tasks: int, batch_size: int, seed: int = 0):
        if batch_size % num_tasks:
            raise ValueError(f"batch_size {batch_size} must be divisible by {num_tasks} tasks")
        self.n, self.t, self.per_task = num_images, num_tasks, batch_size // num_tasks
        self.rng = random.Random(seed)

    def __iter__(self):
        streams = [self._stream(k) for k in range(self.t)]
        while True:
            yield [next(s) for s in streams for _ in range(self.per_task)]

    def _stream(self, task_id: int):
        while True:
            order = list(range(self.n))
            self.rng.shuffle(order)
            for i in order:
                yield task_id * self.n + i


def build_multitask_splits(root, tasks, val_frac: float = 0.1, seed: int = 0, depth_scale: float = 1000.0,
                           crop=DEFAULT_CROP):
    """Train set over ``tasks``; val/test triples are returned raw so evaluation can pick tasks."""
    root = Path(root)
    train, val = split_by_scene(_read_list(root, "train"), val_frac, seed)
    return (NYUv2MultiTask(train, tasks, train=True, depth_scale=depth_scale, crop=crop),
            val, _read_list(root, "test"))


def segmentation_scores(confusion: np.ndarray) -> dict[str, float]:
    """confusion[gt - 1, pred - 1] over labelled pixels. mIoU / mAcc average classes present in GT or prediction."""
    tp = np.diag(confusion).astype(np.float64)
    gt, pred = confusion.sum(1), confusion.sum(0)
    union = gt + pred - tp
    present = union > 0
    return {
        "miou": float(np.mean(tp[present] / union[present])),
        "pixel_acc": float(tp.sum() / max(confusion.sum(), 1)),
        "mean_acc": float(np.mean(tp[gt > 0] / gt[gt > 0])),
    }
