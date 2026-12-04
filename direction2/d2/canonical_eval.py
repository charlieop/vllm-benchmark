"""VisionBench-parity evaluators for Direction 1 across all 4 tasks (depth, seg, normals, pose).

Reuses the exact decoding, coordinate-unwarping and scoring logic from ``vllm-benchmark-lc660``:
- depth:        tasks/evaluators/nyuv2_depth.py  (BT.709 luma, disparity-space & depth-space fits)
- segmentation: tasks/evaluators/semseg.py       (nearest palette colour, dataset-level mIoU/mAcc/aAcc)
- normals:      tasks/evaluators/surface_normal.py (rgb_to_gt=[-r,+g,+b], angular errors & thresholds)
- pose:         tasks/evaluators/_rino_pose.py   (both colour_* and rino_* decoders, micro-avg PCK & OKS)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .canonical import CanonicalMultiTaskDataset, DEFAULT_VBENCH_ROOT, ensure_vbench_on_path


def _load_evaluators(vbench_root: str | Path = DEFAULT_VBENCH_ROOT):
    root = ensure_vbench_on_path(vbench_root)
    from visionbench.plugins import load_module
    from visionbench.transforms import CoordinateTransform

    ev_dir = root / "tasks" / "evaluators"
    return {
        "depth": load_module(ev_dir / "nyuv2_depth.py"),
        "semseg": load_module(ev_dir / "semseg.py"),
        "normals": load_module(ev_dir / "surface_normal.py"),
        "rino_pose": load_module(ev_dir / "_rino_pose.py"),
        "CoordinateTransform": CoordinateTransform,
    }


def tensor_to_pil(tensor_m1_1: torch.Tensor) -> Image.Image:
    """(3, H, W) float tensor in [-1, 1] -> uint8 RGB PIL.Image."""
    arr = np.round((tensor_m1_1.detach().float().clamp(-1.0, 1.0).permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def input_tensor_to_pil(tensor_0_1: torch.Tensor) -> Image.Image:
    """(3, H, W) float tensor in [0, 1] -> uint8 RGB PIL.Image."""
    arr = np.round(tensor_0_1.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save_triplet_panel(path: Path, inp: Image.Image, target: Image.Image, pred: Image.Image) -> None:
    """Save RGB input | GT target | Predicted output side-by-side."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = inp.size
    panel = Image.new("RGB", (w * 3, h))
    panel.paste(inp, (0, 0))
    panel.paste(target.resize((w, h), Image.Resampling.NEAREST), (w, 0))
    panel.paste(pred.resize((w, h), Image.Resampling.NEAREST), (w * 2, 0))
    panel.save(path)


def _to_original_seg(pred_map: np.ndarray, transform) -> np.ndarray:
    """Map processed-frame class-id map back to original image grid (nearest-neighbour; crop-out = 255)."""
    width, height = transform.original_size
    xs, _ = np.asarray(transform.forward_points([(x + 0.5, 0) for x in range(width)])).T
    _, ys = np.asarray(transform.forward_points([(0, y + 0.5) for y in range(height)])).T
    xs, ys = np.floor(xs).astype(int), np.floor(ys).astype(int)
    out_w, out_h = transform.output_size
    valid_x, valid_y = (xs >= 0) & (xs < out_w), (ys >= 0) & (ys < out_h)
    out = pred_map[np.clip(ys, 0, out_h - 1)[:, None], np.clip(xs, 0, out_w - 1)[None, :]].copy()
    out[~(valid_y[:, None] & valid_x[None, :])] = 255
    return out


def _collate_eval(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate uniform-resolution eval items while keeping variable eval_meta dicts as a list."""
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "target": torch.stack([b["target"] for b in batch]),
        "prompt_key": [b["prompt_key"] for b in batch],
        "task": [b["task"] for b in batch],
        "source": [b["source"] for b in batch],
        "id": [b["id"] for b in batch],
        "eval_meta": [b["eval_meta"] for b in batch],
    }


def score_depth_pil(
    pred_pil: Image.Image,
    gt_depth: np.ndarray,
    transform,
    *,
    ev_depth,
    min_depth: float = 1e-3,
    max_depth: float = 10.0,
    eigen_crop: bool = False,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    luma = ev_depth.decode_luminance(pred_pil)
    pred_orig = ev_depth.to_ground_truth_frame(luma, transform)
    gt = gt_depth.astype(np.float64)
    if valid_mask is not None:
        gt = np.where(valid_mask, gt, 0.0)
    return ev_depth.score_relative(
        pred_orig, gt, min_depth=min_depth, max_depth=max_depth, eigen_crop=eigen_crop
    )


def score_seg_pil(
    pred_pil: Image.Image,
    gt_raw_label: np.ndarray,
    palette_entries: list[tuple[str, str, tuple[int, int, int]]],
    transform,
    *,
    ev_semseg,
    refine: bool = False,
) -> dict[str, np.ndarray | int]:
    """gt_raw_label uses 1..N for classes and 0 for void (canonical store convention)."""
    n_classes = len(palette_entries)
    colors = [rgb for _, _, rgb in palette_entries]
    class_ids = list(range(n_classes))
    pred = ev_semseg.decode(pred_pil, class_ids, colors, space="rgb")
    if refine:
        pred = ev_semseg.refine(pred, n_classes)
    pred_orig = _to_original_seg(pred, transform)

    # Convert canonical 1..N (0=void) -> evaluator 0..N-1 (255=IGNORE)
    gt = np.full(gt_raw_label.shape, ev_semseg.IGNORE, dtype=np.int32)
    valid_cls = (gt_raw_label >= 1) & (gt_raw_label <= n_classes)
    gt[valid_cls] = gt_raw_label[valid_cls].astype(np.int32) - 1
    # Exclude pixels outside the processed crop (exact parity with semseg.evaluable)
    outside = _to_original_seg(np.zeros((transform.output_size[1], transform.output_size[0]), dtype=np.uint8), transform) == 255
    gt[outside] = ev_semseg.IGNORE
    return ev_semseg.counts(pred_orig, gt, n_classes)


def aggregate_seg_counts(count_list: list[dict[str, np.ndarray | int]]) -> dict[str, float]:
    if not count_list:
        return {}
    inter = np.sum([c["intersection"] for c in count_list], axis=0).astype(np.float64)
    union = np.sum([c["union"] for c in count_list], axis=0).astype(np.float64)
    gt = np.sum([c["gt"] for c in count_list], axis=0).astype(np.float64)
    correct = sum(int(c["correct"]) for c in count_list)
    total = sum(int(c["total"]) for c in count_list)
    sup_u = union > 0
    sup_g = gt > 0
    return {
        "miou": float(np.mean(inter[sup_u] / union[sup_u])) if sup_u.any() else 0.0,
        "macc": float(np.mean(inter[sup_g] / gt[sup_g])) if sup_g.any() else 0.0,
        "aacc": float(correct / max(total, 1)),
    }


def score_normals_pil(
    pred_pil: Image.Image,
    gt_xyz: np.ndarray,
    transform_dict: dict[str, Any],
    *,
    ev_normals,
    rgb_to_gt: list[str] = ("-r", "+g", "+b"),
) -> dict[str, float]:
    gt_size = (gt_xyz.shape[1], gt_xyz.shape[0])
    vectors, covered = ev_normals.decode_to_gt_frame(pred_pil, {"transform": transform_dict}, gt_size)
    errors, degenerate = ev_normals.angular_errors(vectors, covered, gt_xyz, rgb_to_gt=list(rgb_to_gt))
    return ev_normals.summarize(errors, degenerate)


def score_pose_pil(
    pred_pil: Image.Image,
    eval_meta: dict[str, Any],
    *,
    ev_rino,
) -> dict[str, float]:
    canvas = tuple(eval_meta["canvas"])
    if pred_pil.size != canvas:
        pred_pil = pred_pil.resize(canvas, Image.Resampling.BILINEAR)
    gt = eval_meta["keypoints"]
    box = eval_meta["letterbox"]
    bbox_wh = eval_meta["bbox_wh"]
    out: dict[str, float] = {}
    for name, decoder in (("colour", ev_rino.decode_pose_colour), ("rino", ev_rino.decode_pose)):
        pred = ev_rino.unletterbox_kpts(decoder(pred_pil), box["scale"], box["ox"], box["oy"])
        row = ev_rino.metrics(pred, gt, bbox_wh)
        if not row:
            return {}
        out["n_vis"] = row["n_vis"]
        for c in ("c05", "c10", "c20", "p05", "p10", "p20"):
            out[f"{name}_{c}"] = row[c]
        out[f"{name}_oks"] = row["oks"]
    return out


def aggregate_pose_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    rows = [r for r in rows if r]
    if not rows:
        return {}
    n_vis = sum(r["n_vis"] for r in rows)
    out: dict[str, float] = {}
    for name in ("colour", "rino"):
        for c, label in (("c05", "pck05"), ("c10", "pck10"), ("c20", "pck20"),
                         ("p05", "pa_pck05"), ("p10", "pa_pck10"), ("p20", "pa_pck20")):
            out[f"{name}_{label}"] = float(sum(r[f"{name}_{c}"] for r in rows) / max(n_vis, 1))
        out[f"{name}_oks"] = float(np.mean([r[f"{name}_oks"] for r in rows]))
    return out


@torch.no_grad()
def evaluate_canonical_split(
    model,
    dataset: CanonicalMultiTaskDataset,
    *,
    device: torch.device,
    steps: int = 20,
    ensemble: int = 1,
    batch_size: int = 8,
    limit_per_bucket: int | None = None,
    visual_dir: Path | None = None,
    num_visuals: int = 4,
    seed: int = 0,
    vbench_root: str | Path = DEFAULT_VBENCH_ROOT,
) -> dict[str, Any]:
    """Evaluate every ``(task, source)`` bucket in ``dataset`` with exact VisionBench metrics."""
    if not dataset.return_eval_meta:
        raise ValueError("dataset must be constructed with return_eval_meta=True for evaluation")

    ev = _load_evaluators(vbench_root)
    from finetune_data import store

    model.eval()
    bucket_results: dict[str, dict[str, float]] = {}

    for (task, source), indices in sorted(dataset.buckets.items()):
        bucket_key = f"{task}/{source}"
        use_indices = indices[:limit_per_bucket] if limit_per_bucket else indices
        loader = DataLoader(
            Subset(dataset, use_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=_collate_eval,
        )
        generator = torch.Generator(device=device).manual_seed(seed)
        rows: list[dict[str, float]] = []
        seg_counts_raw: list[dict] = []
        seg_counts_ref: list[dict] = []
        saved = 0

        for batch in loader:
            output = model.predict(
                batch["image"].to(device),
                batch["prompt_key"],
                steps=steps,
                ensemble=ensemble,
                generator=generator,
            )
            for i in range(len(batch["id"])):
                pred_pil = tensor_to_pil(output[i])
                meta = batch["eval_meta"][i]

                if visual_dir is not None and saved < num_visuals:
                    save_triplet_panel(
                        visual_dir / f"{task}_{source}" / f"{batch['id'][i]}.png",
                        input_tensor_to_pil(batch["image"][i]),
                        tensor_to_pil(batch["target"][i]),
                        pred_pil,
                    )
                    saved += 1

                if task == "depth":
                    gt_depth = store.load_depth(Path(meta["ann_path"]), meta["depth_units_per_m"])
                    transform = ev["CoordinateTransform"].from_dict(meta["transform"])
                    max_d = 10.0 if source == "nyuv2" else 80.0
                    eigen = source == "nyuv2"
                    s = score_depth_pil(
                        pred_pil, gt_depth, transform, ev_depth=ev["depth"],
                        min_depth=1e-3, max_depth=max_d, eigen_crop=eigen,
                    )
                    if s:
                        rows.append(s)
                elif task == "segmentation":
                    gt_label = store.load_label(Path(meta["ann_path"]))
                    transform = ev["CoordinateTransform"].from_dict(meta["transform"])
                    pal = dataset.sources[source]["palette"]
                    seg_counts_raw.append(
                        score_seg_pil(pred_pil, gt_label, pal, transform, ev_semseg=ev["semseg"], refine=False)
                    )
                    seg_counts_ref.append(
                        score_seg_pil(pred_pil, gt_label, pal, transform, ev_semseg=ev["semseg"], refine=True)
                    )
                elif task == "normals":
                    gt_xyz = store.load_normals(Path(meta["ann_path"]))
                    s = score_normals_pil(pred_pil, gt_xyz, meta["transform"], ev_normals=ev["normals"])
                    rows.append(s)
                elif task == "pose":
                    s = score_pose_pil(pred_pil, meta, ev_rino=ev["rino_pose"])
                    if s:
                        rows.append(s)

        if task == "depth":
            metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
        elif task == "segmentation":
            raw_m = aggregate_seg_counts(seg_counts_raw)
            ref_m = aggregate_seg_counts(seg_counts_ref)
            metrics = {**raw_m, **{f"{k}_refined": v for k, v in ref_m.items()}}
        elif task == "normals":
            metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
        elif task == "pose":
            metrics = aggregate_pose_rows(rows)
        else:
            metrics = {}
        metrics["num_images"] = len(use_indices)
        bucket_results[bucket_key] = metrics

    # Compute normalized [0, 1] per-task summary and overall composite score (higher = better)
    task_scores: dict[str, float] = {}
    depth_d1 = [m["delta1"] for k, m in bucket_results.items() if k.startswith("depth/") and "delta1" in m]
    if depth_d1:
        task_scores["depth"] = float(np.mean(depth_d1))
    seg_miou = [m["miou"] for k, m in bucket_results.items() if k.startswith("segmentation/") and "miou" in m]
    if seg_miou:
        task_scores["segmentation"] = float(np.mean(seg_miou))
    norm_acc = [
        m["pct_within_22_5"] / 100.0
        for k, m in bucket_results.items()
        if k.startswith("normals/") and "pct_within_22_5" in m
    ]
    if norm_acc:
        task_scores["normals"] = float(np.mean(norm_acc))
    pose_pck = [m["colour_pck10"] for k, m in bucket_results.items() if k.startswith("pose/") and "colour_pck10" in m]
    if pose_pck:
        task_scores["pose"] = float(np.mean(pose_pck))

    overall = float(np.mean(list(task_scores.values()))) if task_scores else 0.0
    return {
        "buckets": bucket_results,
        "task_scores": task_scores,
        "overall_score": overall,
    }
