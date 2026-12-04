"""Unified canonical multi-task dataset & bucketed sampler for Direction 1.

Reads the canonical store built by ``vllm-benchmark-lc660/scripts/build_finetune_data.sh``
(NYUv2, Virtual KITTI 2, Hypersim, COCO pose) and renders all 4 vision tasks as RGB targets
matching VisionBench's evaluators 1-to-1:

    depth         -> grayscale disparity (near = +1, far/invalid = -1), 1st-99th percentiles
    segmentation  -> palette.json flat colours in [-1, 1] (void = black = -1), keyed per label space
    normals       -> R=(1-x)/2, G=(1+y)/2, B=(1+z)/2 in [-1, 1] (invalid = black = -1)
    pose          -> OpenPose skeleton on 512x768 black canvas (joint_radius=6, bone_width=2)

Every ``(task, source)`` bucket keeps its native aspect ratio (rounded to multiples of 32) so
panoramic driving scenes (VKITTI2) and portrait person crops (COCO) are never distorted.
``BalancedBucketBatchSampler`` yields ``len(tasks)`` micro-batches per optimizer step — one
micro-batch from each task, choosing among that task's sources according to source weights —
so every gradient update is strictly balanced across all tasks and every micro-batch has a
uniform ``(H, W)`` tensor shape.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

DEFAULT_VBENCH_ROOT = Path(__file__).resolve().parents[2]


def ensure_vbench_on_path(vbench_root: str | Path = DEFAULT_VBENCH_ROOT) -> Path:
    root = Path(vbench_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def prompt_key_for(task: str, label_space: str | None) -> str:
    """Unique prompt key separating segmentation label spaces (nyu40 vs vkitti2)."""
    if task == "segmentation":
        if not label_space:
            raise ValueError("Segmentation source must define a label_space")
        return f"segmentation:{label_space}"
    return task


def build_canonical_prompts(
    vbench_root: str | Path = DEFAULT_VBENCH_ROOT,
    *,
    label_spaces: tuple[str, ...] = ("nyu40", "vkitti2"),
    colour_format: str = "name",
) -> dict[str, str]:
    """Exact VisionBench / finetune_data instructions keyed by ``prompt_key``."""
    ensure_vbench_on_path(vbench_root)
    from finetune_data import palette, prompts

    out: dict[str, str] = {
        "depth": prompts.DEPTH,
        "normals": prompts.NORMALS,
        "pose": prompts.POSE,
    }
    for space in label_spaces:
        pal = palette.load_palette(space)
        out[f"segmentation:{space}"] = prompts.segmentation(
            pal, list(range(1, len(pal) + 1)), colour_format=colour_format
        )
    return out


class CanonicalMultiTaskDataset(Dataset):
    """Wraps the canonical store for Direction 1 training and validation.

    Returns tensors ready for ``TaskConditionedDiffusionDecoder``:
        image:      float32 (3, H, W) in [0, 1]
        target:     float32 (3, H, W) in [-1, 1]
        prompt_key: str  ("depth" | "normals" | "pose" | "segmentation:nyu40" | "segmentation:vkitti2")
        task:       str
        source:     str
        id:         str
    """

    def __init__(
        self,
        store_root: str | Path,
        *,
        splits: list[str] | tuple[str, ...],
        sources_cfg: dict[str, dict[str, Any]],
        tasks_cfg: dict[str, dict[str, Any]],
        size_cfg: dict[str, Any] | None = None,
        vbench_root: str | Path = DEFAULT_VBENCH_ROOT,
        train: bool = True,
        hflip_tasks: list[str] | tuple[str, ...] = ("depth", "segmentation"),
        return_eval_meta: bool = False,
    ):
        ensure_vbench_on_path(vbench_root)
        from finetune_data import dataset as fdata
        from finetune_data import encoders, palette, store

        self._fdata = fdata
        self._encoders = encoders
        self._store = store
        self._rino_pose = fdata.RINO_POSE

        self.store_root = Path(store_root)
        self.train = train
        self.hflip_tasks = set(hflip_tasks) if train else set()
        self.return_eval_meta = return_eval_meta
        self.size_cfg = dict(size_cfg or {"max_area": 307200, "size_multiple": 32})
        self.tasks_cfg = tasks_cfg

        enabled_tasks = {t: o for t, o in tasks_cfg.items() if o.get("enabled", True)}
        split_set = set(splits)

        self.sources: dict[str, dict[str, Any]] = {}
        self.items: list[tuple[str, dict[str, Any], str]] = []  # (source, manifest_row, task)
        self.buckets: dict[tuple[str, str], list[int]] = defaultdict(list)

        for source, sopts in sources_cfg.items():
            if not sopts.get("enabled", True):
                continue
            sdir = self.store_root / source
            if not (sdir / "meta.json").is_file():
                raise FileNotFoundError(f"Canonical source {source!r} not found under {self.store_root}")
            meta = store.read_meta(sdir)
            label_space = meta.get("label_space")
            self.sources[source] = {
                "dir": sdir,
                "meta": meta,
                "weight": float(sopts.get("weight", 1.0)),
                "label_space": label_space,
                "palette": palette.load_palette(label_space) if label_space else None,
                "size": sopts.get("size"),
            }
            allowed_tasks = sopts.get("tasks")
            for row in store.read_manifest(sdir):
                if row["split"] not in split_set:
                    continue
                for task in enabled_tasks:
                    if allowed_tasks is not None and task not in allowed_tasks:
                        continue
                    if row.get(store.ANNOTATIONS[task]):
                        idx = len(self.items)
                        self.items.append((source, row, task))
                        self.buckets[(task, source)].append(idx)

        if not self.items:
            raise ValueError(f"No samples matched splits={splits} under {self.store_root}")
        self.buckets = dict(self.buckets)

    def __len__(self) -> int:
        return len(self.items)

    def bucket_counts(self) -> dict[tuple[str, str], int]:
        return {k: len(v) for k, v in self.buckets.items()}

    def _effective_size_opts(self, source: str, task: str) -> dict[str, Any]:
        opts = dict(self.size_cfg)
        task_size = self.tasks_cfg[task].get("size")
        if task_size:
            opts.update(task_size)
        source_size = self.sources[source].get("size")
        if source_size:
            opts.update(source_size)
        return opts

    def __getitem__(self, index: int) -> dict[str, Any]:
        source, row, task = self.items[index]
        src = self.sources[source]
        tcfg = self.tasks_cfg[task]
        prompt_key = prompt_key_for(task, src["label_space"])
        image = self._store.load_image(src["dir"] / row["image"])

        if task == "pose":
            canvas_size = tuple(tcfg.get("canvas", (512, 768)))
            canvas, scale, ox, oy = self._rino_pose.letterbox(image, canvas_size)
            raw_kpts = np.asarray(row["pose"]["keypoints"], dtype=np.float32)
            kpts = self._rino_pose.letterbox_kpts(raw_kpts, scale, ox, oy)
            target_pil = self._rino_pose.render_skeleton(
                kpts,
                canvas_size,
                joint_radius=int(tcfg.get("joint_radius", 6)),
                bone_width=int(tcfg.get("bone_width", 2)),
            )
            img_np = np.asarray(canvas, dtype=np.float32) / 255.0
            tgt_np = np.asarray(target_pil, dtype=np.float32) / 127.5 - 1.0
            sample = {
                "image": torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1))),
                "target": torch.from_numpy(np.ascontiguousarray(tgt_np.transpose(2, 0, 1))),
                "prompt_key": prompt_key,
                "task": task,
                "source": source,
                "id": row["id"],
            }
            if self.return_eval_meta:
                sample["eval_meta"] = {
                    "keypoints": raw_kpts,
                    "bbox_wh": tuple(row["pose"]["bbox_wh"]),
                    "letterbox": {"scale": scale, "ox": ox, "oy": oy},
                    "canvas": canvas_size,
                }
            return sample

        size_opts = self._effective_size_opts(source, task)
        transform = self._fdata.geometry(image.size, size_opts)
        x_pil = transform.transform_image(image, resample=Image.Resampling.LANCZOS)
        ann_path = src["dir"] / row[self._store.ANNOTATIONS[task]]

        if task == "depth":
            units = float(src["meta"].get("depth_units_per_m", 1000.0))
            depth_orig = self._store.load_depth(ann_path, units)
            depth_m = self._fdata._resize_array(depth_orig, transform)
            target_pil = self._encoders.depth(
                depth_m,
                encoding=tcfg.get("encoding", "disparity"),
                percentiles=tuple(tcfg.get("percentiles", (1.0, 99.0))),
            )
        elif task == "segmentation":
            label_orig = self._store.load_label(ann_path)
            label = self._fdata._resize_array(label_orig, transform).astype(np.uint8)
            pal = src["palette"]
            label[label > len(pal)] = 0
            target_pil = self._encoders.segmentation(label, pal)
        elif task == "normals":
            xyz_orig = self._store.load_normals(ann_path)
            xyz = self._fdata._resize_array(xyz_orig, transform)
            valid = np.isfinite(xyz).all(axis=-1)
            target_pil = self._encoders.normals(np.nan_to_num(xyz), valid)
        else:
            raise ValueError(f"Unsupported task {task!r}")

        img_np = np.asarray(x_pil, dtype=np.float32) / 255.0
        tgt_np = np.asarray(target_pil, dtype=np.float32) / 127.5 - 1.0

        # Horizontal flip ONLY on flip-safe tasks (depth, segmentation).
        # Never flip normals (invalid pixels + x sign) or pose (left/right joint colours).
        if task in self.hflip_tasks and random.random() < 0.5:
            img_np = img_np[:, ::-1]
            tgt_np = tgt_np[:, ::-1]

        sample = {
            "image": torch.from_numpy(np.ascontiguousarray(img_np.transpose(2, 0, 1))),
            "target": torch.from_numpy(np.ascontiguousarray(tgt_np.transpose(2, 0, 1))),
            "prompt_key": prompt_key,
            "task": task,
            "source": source,
            "id": row["id"],
        }
        if self.return_eval_meta:
            meta_out: dict[str, Any] = {
                "transform": transform.to_dict(),
                "ann_path": str(ann_path),
                "label_space": src["label_space"],
                "depth_units_per_m": float(src["meta"].get("depth_units_per_m", 1000.0)),
            }
            sample["eval_meta"] = meta_out
        return sample


class BalancedBucketBatchSampler:
    """Infinite batch sampler yielding ``len(tasks)`` uniform-resolution micro-batches per step.

    For every optimizer step, yields one micro-batch of size ``micro_batch_size`` for EACH task
    (exact equal gradient weight per task). When a task has multiple sources (e.g. depth has
    nyuv2, vkitti2, hypersim), each micro-batch picks one source according to source weights
    (deterministic weighted schedule), so all images in a micro-batch share the exact same
    ``(H, W)`` without padding or aspect-ratio distortion, while every source gets its exact
    configured share over training.
    """

    def __init__(
        self,
        dataset: CanonicalMultiTaskDataset,
        tasks: list[str],
        micro_batch_size: int,
        *,
        seed: int = 0,
        step_offset: int = 0,
    ):
        self.dataset = dataset
        self.tasks = list(tasks)
        self.micro_batch_size = int(micro_batch_size)
        self.seed = int(seed)
        self.step_offset = int(step_offset)

        self.task_sources: dict[str, list[str]] = {}
        self.source_weights: dict[str, list[float]] = {}
        for task in self.tasks:
            srcs = sorted(s for (t, s) in dataset.buckets if t == task)
            if not srcs:
                raise ValueError(f"Task {task!r} has no samples in dataset")
            self.task_sources[task] = srcs
            ws = [dataset.sources[s]["weight"] for s in srcs]
            total = sum(ws)
            self.source_weights[task] = [w / total for w in ws]

    def _bucket_stream(self, task: str, source: str, rng: random.Random):
        indices = list(self.dataset.buckets[(task, source)])
        while True:
            order = list(indices)
            rng.shuffle(order)
            yield from order

    def __iter__(self):
        rng = random.Random(self.seed)
        streams = {
            (t, s): self._bucket_stream(t, s, random.Random(rng.randrange(2**31)))
            for t in self.tasks
            for s in self.task_sources[t]
        }
        # Advance cleanly on resume so we don't repeat earlier batches.
        source_rng = random.Random(self.seed + 1009)
        for _ in range(self.step_offset):
            for task in self.tasks:
                src = source_rng.choices(self.task_sources[task], weights=self.source_weights[task], k=1)[0]
                s = streams[(task, src)]
                for _ in range(self.micro_batch_size):
                    next(s)
        while True:
            for task in self.tasks:
                src = source_rng.choices(self.task_sources[task], weights=self.source_weights[task], k=1)[0]
                s = streams[(task, src)]
                yield [next(s) for _ in range(self.micro_batch_size)]
