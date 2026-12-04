"""Comprehensive benchmark evaluation for a trained Direction 1 canonical checkpoint.

Evaluates both in-domain test sets AND out-of-domain test sets using VisionBench's exact
protocols and raw datasets under ``vllm-benchmark-lc660/raw``:

  In-domain:
    - nyuv2_depth_raw     (654 Eigen test, raw sensor depth — matches Marigold / RINO Table 1)
    - nyuv2_semseg        (654 test, NYU-40 all classes)
    - vkitti2_depth       (282 Scene02 test, max_depth=80)
    - vkitti2_semseg      (282 Scene02 test, 10 classes)
    - coco_pose           (COCO val2017 RINO protocol, optional --pose-stride)

  Out-of-domain:
    - diode_depth         (771 val images, 0.6-350 m)
    - normals_nyuv2       (654 test images)
    - normals_ibims       (100 test images)
    - normals_diode       (325 indoor test images)
    - cityscapes_semseg   (500 val images, 19-class Cityscapes prompt)

Usage:
    cd direction1
    PYTHONPATH=.:.. uv run python evaluate_canonical.py --ckpt ../runs/d1_canonical_all/checkpoints/best_overall.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from d1.canonical import CanonicalMultiTaskDataset, build_canonical_prompts, ensure_vbench_on_path
from d1.canonical_eval import (
    _load_evaluators,
    _to_original_seg,
    aggregate_pose_rows,
    aggregate_seg_counts,
    evaluate_canonical_split,
    input_tensor_to_pil,
    save_triplet_panel,
    score_depth_pil,
    score_normals_pil,
    score_pose_pil,
    tensor_to_pil,
)
from d1.model import TaskConditionedDiffusionDecoder


@torch.no_grad()
def _predict_pil(
    model: TaskConditionedDiffusionDecoder,
    pil_images: list[Image.Image],
    prompt_key: str,
    *,
    device: torch.device,
    steps: int,
    ensemble: int,
    generator: torch.Generator,
) -> list[Image.Image]:
    tensors = [
        torch.from_numpy(np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0).transpose(2, 0, 1))
        for im in pil_images
    ]
    batch = torch.stack(tensors).to(device)
    out = model.predict(batch, [prompt_key] * len(pil_images), steps=steps, ensemble=ensemble, generator=generator)
    return [tensor_to_pil(out[i]) for i in range(len(pil_images))]


def eval_raw_nyuv2_depth(model, raw_root: Path, size_cfg: dict, *, device, steps, ensemble, batch_size, seed, vbench_root):
    ensure_vbench_on_path(vbench_root)
    from finetune_data import dataset as fdata

    ev = _load_evaluators(vbench_root)
    nyu_root = raw_root / "nyuv2"
    lines = [l.strip() for l in (nyu_root / "filename_list_test.txt").read_text().splitlines() if l.strip()]
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for i in range(0, len(lines), batch_size):
        chunk = lines[i:i + batch_size]
        imgs, gts, transforms = [], [], []
        for line in chunk:
            rgb_rel, depth_rel = line.split()[:2]
            im = Image.open(nyu_root / rgb_rel).convert("RGB")
            gt = np.asarray(Image.open(nyu_root / depth_rel), dtype=np.float64) / 1000.0
            tr = fdata.geometry(im.size, size_cfg)
            imgs.append(tr.transform_image(im, resample=Image.Resampling.LANCZOS))
            gts.append(gt)
            transforms.append(tr)
        preds = _predict_pil(model, imgs, "depth", device=device, steps=steps, ensemble=ensemble, generator=generator)
        for pred, gt, tr in zip(preds, gts, transforms):
            s = score_depth_pil(pred, gt, tr, ev_depth=ev["depth"], min_depth=1e-3, max_depth=10.0, eigen_crop=True)
            if s:
                rows.append(s)
    return {**({k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}), "num_images": len(rows)}


def eval_diode_depth(model, raw_root: Path, size_cfg: dict, *, device, steps, ensemble, batch_size, seed, vbench_root):
    ensure_vbench_on_path(vbench_root)
    from finetune_data import dataset as fdata

    ev = _load_evaluators(vbench_root)
    root = raw_root / "diode_depth"
    lines = [l.strip() for l in (root / "diode_val_all_filename_list.txt").read_text().splitlines() if l.strip()]
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for i in range(0, len(lines), batch_size):
        chunk = lines[i:i + batch_size]
        imgs, gts, masks, transforms = [], [], [], []
        for line in chunk:
            rgb_rel, depth_rel, mask_rel = line.split()[:3]
            im = Image.open(root / rgb_rel).convert("RGB")
            gt = np.load(root / depth_rel).squeeze()
            mask = np.load(root / mask_rel).squeeze().astype(bool)
            tr = fdata.geometry(im.size, size_cfg)
            imgs.append(tr.transform_image(im, resample=Image.Resampling.LANCZOS))
            gts.append(gt)
            masks.append(mask)
            transforms.append(tr)
        preds = _predict_pil(model, imgs, "depth", device=device, steps=steps, ensemble=ensemble, generator=generator)
        for pred, gt, mask, tr in zip(preds, gts, masks, transforms):
            s = score_depth_pil(
                pred, gt, tr, ev_depth=ev["depth"], min_depth=0.6, max_depth=350.0, eigen_crop=False, valid_mask=mask
            )
            if s:
                rows.append(s)
    return {**({k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}), "num_images": len(rows)}


def eval_surface_normal_set(
    model, normal_dir: Path, split_file: str, size_cfg: dict, *,
    device, steps, ensemble, batch_size, seed, vbench_root, filter_prefix: str | None = None
):
    ensure_vbench_on_path(vbench_root)
    from finetune_data import dataset as fdata

    ev = _load_evaluators(vbench_root)
    lines = [l.strip() for l in (normal_dir / split_file).read_text().splitlines() if l.strip()]
    if filter_prefix:
        lines = [l for l in lines if l.startswith(filter_prefix)]
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for i in range(0, len(lines), batch_size):
        chunk = lines[i:i + batch_size]
        imgs, gts, tr_dicts = [], [], []
        for line in chunk:
            rgb_rel, norm_rel = line.split()[:2]
            im = Image.open(normal_dir / rgb_rel).convert("RGB")
            gt = np.load(normal_dir / norm_rel).astype(np.float32)
            if gt.ndim == 3 and gt.shape[0] == 3 and gt.shape[-1] != 3:
                gt = np.transpose(gt, (1, 2, 0))
            tr = fdata.geometry(im.size, size_cfg)
            imgs.append(tr.transform_image(im, resample=Image.Resampling.LANCZOS))
            gts.append(gt)
            tr_dicts.append(tr.to_dict())
        preds = _predict_pil(model, imgs, "normals", device=device, steps=steps, ensemble=ensemble, generator=generator)
        for pred, gt, tr_d in zip(preds, gts, tr_dicts):
            rows.append(score_normals_pil(pred, gt, tr_d, ev_normals=ev["normals"]))
    return {**({k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}), "num_images": len(rows)}


def eval_cityscapes_ood(model, raw_root: Path, size_cfg: dict, *, device, steps, ensemble, batch_size, seed, vbench_root):
    ensure_vbench_on_path(vbench_root)
    from finetune_data import dataset as fdata
    from finetune_data import palette
    from visionbench.plugins import load_module

    ev = _load_evaluators(vbench_root)
    cs_loader = load_module(Path(vbench_root) / "tasks" / "dataloaders" / "cityscapes.py")
    cs_root = raw_root / "cityscapes"
    images = sorted((cs_root / "leftImg8bit" / "val").rglob("*_leftImg8bit.png"))
    pal = palette.load_palette("cityscapes19")
    colors = [rgb for _, _, rgb in pal]
    n_classes = len(pal)
    class_ids = list(range(n_classes))
    lut = np.asarray(cs_loader.FINE_LUT, dtype=np.uint8)

    generator = torch.Generator(device=device).manual_seed(seed)
    counts_raw, counts_ref = [], []
    for i in range(0, len(images), batch_size):
        chunk = images[i:i + batch_size]
        imgs, gts, transforms = [], [], []
        for img_path in chunk:
            lbl_path = cs_root / "gtFine" / "val" / img_path.parent.name / img_path.name.replace(
                "_leftImg8bit.png", "_gtFine_labelIds.png"
            )
            im = Image.open(img_path).convert("RGB")
            gt = lut[np.asarray(Image.open(lbl_path), dtype=np.uint8)].astype(np.int32)
            tr = fdata.geometry(im.size, size_cfg)
            imgs.append(tr.transform_image(im, resample=Image.Resampling.LANCZOS))
            gts.append(gt)
            transforms.append(tr)
        preds = _predict_pil(
            model, imgs, "segmentation:cityscapes19", device=device, steps=steps, ensemble=ensemble, generator=generator
        )
        for pred_pil, gt, tr in zip(preds, gts, transforms):
            outside = _to_original_seg(np.zeros((tr.output_size[1], tr.output_size[0]), dtype=np.uint8), tr) == 255
            gt_eval = np.where(outside, ev["semseg"].IGNORE, gt)
            pred_raw = ev["semseg"].decode(pred_pil, class_ids, colors, space="rgb")
            pred_ref = ev["semseg"].refine(pred_raw, n_classes)
            counts_raw.append(ev["semseg"].counts(_to_original_seg(pred_raw, tr), gt_eval, n_classes))
            counts_ref.append(ev["semseg"].counts(_to_original_seg(pred_ref, tr), gt_eval, n_classes))
    raw_m = aggregate_seg_counts(counts_raw)
    ref_m = aggregate_seg_counts(counts_ref)
    return {**raw_m, **{f"{k}_refined": v for k, v in ref_m.items()}, "num_images": len(images)}


def eval_coco_val_pose(model, raw_root: Path, *, device, steps, ensemble, batch_size, seed, vbench_root, stride: int = 1):
    ensure_vbench_on_path(vbench_root)
    ev = _load_evaluators(vbench_root)
    rino = ev["rino_pose"]
    coco_root = raw_root / "coco2017"
    ann_data = json.loads((coco_root / "annotations" / "person_keypoints_val2017.json").read_text())
    images_by_id = {im["id"]: im["file_name"] for im in ann_data["images"]}
    anns = [a for a in ann_data["annotations"] if rino.keep_annotation(a)][::stride]
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = []
    for i in range(0, len(anns), batch_size):
        chunk = anns[i:i + batch_size]
        imgs, metas = [], []
        for a in chunk:
            im = Image.open(coco_root / "val2017" / images_by_id[a["image_id"]]).convert("RGB")
            crop, kpts, bbox_wh, _ = rino.crop_person(im, a["bbox"], a["keypoints"])
            canvas, scale, ox, oy = rino.letterbox(crop, rino.CANVAS)
            imgs.append(canvas)
            metas.append({
                "keypoints": kpts,
                "bbox_wh": bbox_wh,
                "letterbox": {"scale": scale, "ox": ox, "oy": oy},
                "canvas": rino.CANVAS,
            })
        preds = _predict_pil(model, imgs, "pose", device=device, steps=steps, ensemble=ensemble, generator=generator)
        for pred, meta in zip(preds, metas):
            s = score_pose_pil(pred, meta, ev_rino=rino)
            if s:
                rows.append(s)
    return {**aggregate_pose_rows(rows), "num_images": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default=None, help="Output JSON path (defaults alongside ckpt)")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pose-stride", type=int, default=3, help="Stride over COCO val2017 (1=all 3061, 3=1021)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--suites",
        nargs="+",
        default=[
            "canonical_test", "nyuv2_depth_raw", "diode_depth",
            "normals_nyuv2", "normals_ibims", "normals_diode",
            "cityscapes_ood", "coco_pose",
        ],
    )
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    dcfg = cfg["data"]
    vbench_root = dcfg["vbench_root"]
    raw_root = Path(dcfg["raw_root"])
    size_cfg = dcfg["size"]

    device = torch.device("cuda")
    model = TaskConditionedDiffusionDecoder(cfg["model"]).to(device)
    model.load_trainable_state_dict(ckpt["model"])
    model.eval()

    # Add cityscapes19 prompt if evaluating cityscapes_ood
    if "cityscapes_ood" in args.suites:
        prompts = build_canonical_prompts(
            vbench_root, label_spaces=("nyu40", "vkitti2", "cityscapes19"),
            colour_format=dcfg["tasks"].get("segmentation", {}).get("colour_format", "name"),
        )
        model.set_task_prompts(prompts)

    results: dict[str, Any] = {"ckpt": str(ckpt_path), "step": ckpt.get("step"), "steps": args.steps, "ensemble": args.ensemble}
    common = dict(device=device, steps=args.steps, ensemble=args.ensemble, batch_size=args.batch_size, seed=args.seed, vbench_root=vbench_root)

    if "canonical_test" in args.suites:
        test_set = CanonicalMultiTaskDataset(
            dcfg["store_root"],
            splits=["test"],
            sources_cfg={k: v for k, v in dcfg["sources"].items() if k in {"nyuv2", "vkitti2"}},
            tasks_cfg={k: {**v, "enabled": k in {"depth", "segmentation"}} for k, v in dcfg["tasks"].items()},
            size_cfg=size_cfg,
            vbench_root=vbench_root,
            train=False,
            hflip_tasks=(),
            return_eval_meta=True,
        )
        results["canonical_test"] = evaluate_canonical_split(model, test_set, **common)
        print("canonical_test:", json.dumps(results["canonical_test"]["task_scores"]), flush=True)

    if "nyuv2_depth_raw" in args.suites:
        results["nyuv2_depth_raw"] = eval_raw_nyuv2_depth(model, raw_root, size_cfg, **common)
        print("nyuv2_depth_raw:", json.dumps(results["nyuv2_depth_raw"]), flush=True)

    if "diode_depth" in args.suites:
        results["diode_depth"] = eval_diode_depth(model, raw_root, size_cfg, **common)
        print("diode_depth:", json.dumps(results["diode_depth"]), flush=True)

    if "normals_nyuv2" in args.suites:
        results["normals_nyuv2"] = eval_surface_normal_set(model, raw_root / "surface_normal/nyuv2/test", "nyuv2_test.txt", size_cfg, **common)
        print("normals_nyuv2:", json.dumps(results["normals_nyuv2"]), flush=True)

    if "normals_ibims" in args.suites:
        results["normals_ibims"] = eval_surface_normal_set(model, raw_root / "surface_normal/ibims/ibims", "ibims_test.txt", size_cfg, **common)
        print("normals_ibims:", json.dumps(results["normals_ibims"]), flush=True)

    if "normals_diode" in args.suites:
        results["normals_diode"] = eval_surface_normal_set(
            model, raw_root / "surface_normal/diode/val", "diode_test.txt", size_cfg, filter_prefix="indoors/", **common
        )
        print("normals_diode:", json.dumps(results["normals_diode"]), flush=True)

    if "cityscapes_ood" in args.suites:
        results["cityscapes_ood"] = eval_cityscapes_ood(model, raw_root, size_cfg, **common)
        print("cityscapes_ood:", json.dumps(results["cityscapes_ood"]), flush=True)

    if "coco_pose" in args.suites:
        results["coco_pose"] = eval_coco_val_pose(model, raw_root, stride=args.pose_stride, **common)
        print("coco_pose:", json.dumps(results["coco_pose"]), flush=True)

    out_path = Path(args.out) if args.out else ckpt_path.parents[1] / f"eval_{ckpt_path.stem}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved full evaluation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
