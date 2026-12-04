"""Train Direction 2 (DINOv2 ViT-L/14 -> unfrozen-last-blocks ViT-S/14 + MLP projector + SD2 UNet)
on the complete canonical multi-task dataset.

Covers all 4 vision tasks (depth, segmentation, normals, pose) across all 4 sources
(NYUv2, Virtual KITTI 2, Hypersim, COCO pose) with aspect-ratio-preserving buckets,
exact per-step task balancing via gradient accumulation, VisionBench-parity validation
metrics, separate diffusion + distillation loss tracking, triplet visual logging,
and full resumability.

Usage:
    cd direction2
    PYTHONPATH=.:.. uv run python train_canonical.py --config configs/canonical_distill.yaml [section.key=value ...]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader

from d2.canonical import (
    BalancedBucketBatchSampler,
    CanonicalMultiTaskDataset,
    build_canonical_prompts,
)
from d2.canonical_eval import evaluate_canonical_split
from d2.engine import load_config
from d2.model import DistilledDiffusionDecoder


def _format_val_summary(val: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested validation output for concise jsonl logging."""
    flat: dict[str, Any] = {"val/overall_score": round(val["overall_score"], 5)}
    for t, score in val["task_scores"].items():
        flat[f"val/task_score/{t}"] = round(score, 5)
    for bucket, metrics in val["buckets"].items():
        if bucket.startswith("depth/"):
            for k in ("abs_rel", "delta1", "abs_rel_depthspace", "delta1_depthspace"):
                if k in metrics:
                    flat[f"val/{bucket}/{k}"] = round(metrics[k], 5)
        elif bucket.startswith("segmentation/"):
            for k in ("miou", "miou_refined", "macc", "aacc"):
                if k in metrics:
                    flat[f"val/{bucket}/{k}"] = round(metrics[k], 5)
        elif bucket.startswith("normals/"):
            for k in ("mean_angular_error", "median_angular_error", "pct_within_11_25", "pct_within_22_5", "pct_within_30"):
                if k in metrics:
                    flat[f"val/{bucket}/{k}"] = round(metrics[k], 4)
        elif bucket.startswith("pose/"):
            for k in ("colour_pck10", "colour_pck20", "colour_oks", "rino_pck10", "rino_pa_pck10"):
                if k in metrics:
                    flat[f"val/{bucket}/{k}"] = round(metrics[k], 5)
    return flat


def _save_checkpoint(
    path: Path,
    model: DistilledDiffusionDecoder,
    *,
    step: int,
    cfg: dict[str, Any],
    best_overall: float,
    optimizer=None,
    lr_scheduler=None,
    include_optim: bool = False,
) -> None:
    payload: dict[str, Any] = {
        "model": model.trainable_state_dict(),
        "task_names": list(model.task_names),
        "step": step,
        "best_overall": best_overall,
        "config": cfg,
    }
    if include_optim and optimizer is not None and lr_scheduler is not None:
        payload["optimizer"] = optimizer.state_dict()
        payload["lr_scheduler"] = lr_scheduler.state_dict()
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/canonical_distill.yaml")
    parser.add_argument("--resume", action="store_true", help="Resume from <output_dir>/checkpoints/last.pt")
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    dcfg, mcfg, tcfg, ecfg = cfg["data"], cfg["model"], cfg["train"], cfg["eval"]

    if int(mcfg.get("student_trainable_blocks", 0)) == 0:
        raise ValueError(
            "Direction 2 canonical training expects model.student_trainable_blocks != 0 "
            "(unfreeze the last N blocks of DINOv2 ViT-S/14 so distillation updates the student)."
        )

    seed = int(tcfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    out = Path(tcfg["output_dir"])
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.jsonl"

    vbench_root = dcfg["vbench_root"]
    store_root = dcfg["store_root"]
    colour_fmt = dcfg["tasks"].get("segmentation", {}).get("colour_format", "name")

    train_set = CanonicalMultiTaskDataset(
        store_root,
        splits=["train"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=vbench_root,
        train=True,
        hflip_tasks=dcfg.get("hflip_tasks", ("depth", "segmentation")),
        return_eval_meta=False,
    )
    val_set = CanonicalMultiTaskDataset(
        store_root,
        splits=["val"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=vbench_root,
        train=False,
        hflip_tasks=(),
        return_eval_meta=True,
    )

    label_spaces = tuple(sorted({s["label_space"] for s in train_set.sources.values() if s["label_space"]}))
    canonical_prompts = build_canonical_prompts(
        vbench_root, label_spaces=label_spaces, colour_format=colour_fmt
    )
    mcfg = {**mcfg, "task_prompts": canonical_prompts}
    cfg["model"] = mcfg

    tasks = list(tcfg["tasks"])
    micro_bs = int(tcfg["micro_batch_size"])
    max_steps = int(tcfg["max_steps"])
    load_teacher = float(mcfg.get("distill_weight", 1.0)) > 0.0

    model = DistilledDiffusionDecoder(mcfg, load_teacher=load_teacher).to(device)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if tcfg.get("gradient_checkpointing", False):
        model.unet.enable_gradient_checkpointing()

    groups = model.trainable_parameter_groups(tcfg)
    if tcfg.get("use_8bit_adam", False):
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(groups)
    else:
        optimizer = torch.optim.AdamW(groups, fused=True)
    lr_scheduler = get_scheduler(
        tcfg.get("lr_schedule", "cosine"),
        optimizer,
        num_warmup_steps=int(tcfg.get("warmup_steps", 0)),
        num_training_steps=max_steps,
    )
    params = [p for g in groups for p in g["params"]]
    trainable_params = sum(p.numel() for p in params)
    student_trainable_params = sum(p.numel() for p in model.student.parameters() if p.requires_grad)
    projector_params = sum(p.numel() for p in model.projector.parameters())

    start_step = 0
    best_overall = -1.0
    last_ckpt = ckpt_dir / "last.pt"
    if args.resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "lr_scheduler" in ckpt:
            lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        start_step = int(ckpt["step"])
        best_overall = float(ckpt.get("best_overall", -1.0))
        print(f"Resumed from {last_ckpt} at step={start_step} (best_overall={best_overall:.4f})", flush=True)

    sampler = BalancedBucketBatchSampler(
        train_set, tasks, micro_bs, seed=seed, step_offset=start_step
    )
    num_workers = int(tcfg.get("num_workers", 4))
    loader = DataLoader(
        train_set,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    log_file = log_path.open("a", encoding="utf-8")

    def write_log(record: dict[str, Any]) -> None:
        line = json.dumps(record)
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    write_log({
        "event": "startup",
        "start_step": start_step,
        "max_steps": max_steps,
        "tasks": tasks,
        "micro_batch_size": micro_bs,
        "effective_batch_size": micro_bs * len(tasks),
        "distill_weight": model.distill_weight,
        "load_teacher": load_teacher,
        "student_trainable_blocks": model.student_trainable_blocks,
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "student_trainable_params_m": round(student_trainable_params / 1e6, 2),
        "projector_params_m": round(projector_params / 1e6, 2),
        "train_total": len(train_set),
        "train_buckets": {f"{t}/{s}": n for (t, s), n in sorted(train_set.bucket_counts().items())},
        "val_buckets": {f"{t}/{s}": n for (t, s), n in sorted(val_set.bucket_counts().items())},
        "prompt_keys": list(model.task_names),
    })

    def run_validation(step: int) -> None:
        nonlocal best_overall
        torch.cuda.empty_cache()
        val_start = time.time()
        val_res = evaluate_canonical_split(
            model,
            val_set,
            device=device,
            steps=int(ecfg.get("steps", 20)),
            ensemble=int(ecfg.get("ensemble", 1)),
            batch_size=int(ecfg.get("batch_size", 8)),
            limit_per_bucket=ecfg.get("val_limit_per_bucket"),
            visual_dir=out / "visuals" / f"step_{step:06d}",
            num_visuals=int(ecfg.get("num_visuals", 4)),
            seed=seed,
            vbench_root=vbench_root,
        )
        val_elapsed = round(time.time() - val_start, 1)
        (out / f"val_step_{step:06d}.json").write_text(json.dumps({"step": step, **val_res}, indent=2))
        write_log({"step": step, "event": "val", "val_elapsed_s": val_elapsed, **_format_val_summary(val_res)})
        if step > 0 and val_res["overall_score"] > best_overall:
            best_overall = val_res["overall_score"]
            _save_checkpoint(
                ckpt_dir / "best_overall.pt",
                model,
                step=step,
                cfg=cfg,
                best_overall=best_overall,
                include_optim=False,
            )
            write_log({"step": step, "event": "new_best", "best_overall": round(best_overall, 5)})
        torch.cuda.empty_cache()

    if tcfg.get("eval_at_start", False) and start_step == 0:
        run_validation(0)

    autocast_dtype = model.weight_dtype if model.weight_dtype != torch.float32 else torch.bfloat16
    batches = iter(loader)
    wall_start = time.time()
    step_window_start = time.time()
    step_window_count = 0
    running_task_diff: dict[str, list[float]] = {t: [] for t in tasks}
    running_distill: list[float] = []
    running_total: list[float] = []
    nan_skips = 0

    for step in range(start_step + 1, max_steps + 1):
        model.set_train_mode()
        optimizer.zero_grad(set_to_none=True)

        step_valid = True
        step_total = 0.0
        step_distill = 0.0
        step_diff_by_task: dict[str, float] = {}

        for _ in range(len(tasks)):
            batch = next(batches)
            if not step_valid:
                continue  # consume remaining micro-batches to preserve exact task alignment
            task_name = batch["task"][0]
            with torch.autocast("cuda", dtype=autocast_dtype):
                loss, parts = model.training_loss(
                    batch["image"].to(device, non_blocking=True),
                    batch["target"].to(device, non_blocking=True),
                    batch["prompt_key"],
                    multires=bool(tcfg.get("multires_noise", True)),
                )
            if not torch.isfinite(loss):
                step_valid = False
                nan_skips += 1
                write_log({"step": step, "event": "nan_skip", "task": task_name, "nan_skips": nan_skips})
                optimizer.zero_grad(set_to_none=True)
                continue
            (loss / len(tasks)).backward()
            step_total += float(loss.item()) / len(tasks)
            step_distill += float(parts["distill"].item()) / len(tasks)
            step_diff_by_task[task_name] = float(parts["diffusion"].item())

        if step_valid:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(tcfg.get("max_grad_norm", 1.0))))
            if not np.isfinite(grad_norm):
                nan_skips += 1
                write_log({"step": step, "event": "nan_grad_skip", "nan_skips": nan_skips})
                optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()
                lr_scheduler.step()
                running_total.append(step_total)
                running_distill.append(step_distill)
                for t_name, d_val in step_diff_by_task.items():
                    running_task_diff[t_name].append(d_val)
        else:
            grad_norm = float("nan")

        step_window_count += 1
        log_every = int(tcfg.get("log_every", 20))
        if step % log_every == 0 or step == start_step + 1 or step == max_steps:
            now = time.time()
            s_per_step = (now - step_window_start) / max(step_window_count, 1)
            avg_diff = {
                f"loss_diff/{t}": round(float(np.mean(running_task_diff[t])), 5)
                for t in tasks
                if running_task_diff[t]
            }
            mean_diff = round(float(np.mean(list(avg_diff.values()))), 5) if avg_diff else float("nan")
            mean_distill = round(float(np.mean(running_distill)), 5) if running_distill else float("nan")
            mean_total = round(float(np.mean(running_total)), 5) if running_total else float("nan")
            write_log({
                "step": step,
                "loss": mean_total,
                "loss_diff": mean_diff,
                "loss_distill": mean_distill,
                **avg_diff,
                "grad_norm": round(grad_norm, 4) if np.isfinite(grad_norm) else None,
                "lr_unet": lr_scheduler.get_last_lr()[0],
                "s_per_step": round(s_per_step, 3),
                "elapsed_s": round(now - wall_start, 1),
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            })
            running_task_diff = {t: [] for t in tasks}
            running_distill = []
            running_total = []
            step_window_start = now
            step_window_count = 0

        if step % int(tcfg.get("eval_every", 1000)) == 0 or step == max_steps:
            run_validation(step)

        if step % int(tcfg.get("save_every", 1000)) == 0 or step == max_steps:
            _save_checkpoint(
                last_ckpt,
                model,
                step=step,
                cfg=cfg,
                best_overall=best_overall,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                include_optim=True,
            )

    # Final evaluation on canonical held-out test split (NYUv2 654 + VKITTI2 Scene02 282)
    if ecfg.get("run_final_test", True):
        torch.cuda.empty_cache()
        test_sources = {
            k: v for k, v in dcfg["sources"].items() if k in {"nyuv2", "vkitti2"} and v.get("enabled", True)
        }
        if test_sources:
            test_set = CanonicalMultiTaskDataset(
                store_root,
                splits=["test"],
                sources_cfg=test_sources,
                tasks_cfg={k: {**v, "enabled": k in {"depth", "segmentation"}} for k, v in dcfg["tasks"].items()},
                size_cfg=dcfg["size"],
                vbench_root=vbench_root,
                train=False,
                hflip_tasks=(),
                return_eval_meta=True,
            )
            test_res = evaluate_canonical_split(
                model,
                test_set,
                device=device,
                steps=int(ecfg.get("test_steps", 20)),
                ensemble=int(ecfg.get("test_ensemble", 1)),
                batch_size=int(ecfg.get("batch_size", 8)),
                visual_dir=out / "eval_test" / "visuals",
                num_visuals=8,
                seed=seed,
                vbench_root=vbench_root,
            )
            (out / "eval_test").mkdir(parents=True, exist_ok=True)
            (out / "eval_test" / "canonical_test_metrics.json").write_text(
                json.dumps({"step": max_steps, **test_res}, indent=2)
            )
            write_log({"step": max_steps, "event": "canonical_test", **_format_val_summary(test_res)})

    log_file.close()


if __name__ == "__main__":
    main()
