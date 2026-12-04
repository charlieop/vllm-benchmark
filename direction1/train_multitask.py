"""Multi-task training of the unified decoder on NYUv2: depth ("depth") + NYUv2-40 segmentation ("segment").

Same model and the same diffusion loss for every task; only the T5 prompt and the RGB target differ.
Ablations (configs/multitask_nyuv2.yaml):
  * uniform in batch:  train.tasks=[depth, segmentation]  -> every batch is 50% depth, 50% segmentation
  * sequential stages: train.tasks=[segmentation] train.init_checkpoint=<depth-only checkpoint>
                       (stage 1 = the existing NYU depth run; stage 2 trains segmentation only)
Validation and the final test evaluation always score every task in eval.tasks, so forgetting is visible.

    python train_multitask.py --config configs/multitask_nyuv2.yaml [section.key=value ...]
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from diffusers.optimization import get_scheduler
from PIL import Image
from torch.utils.data import DataLoader

from d1.engine import load_config, save_panel
from d1.metrics import mean_metrics, score_relative_depth
from d1.model import FROZEN_PREFIXES, TaskConditionedDiffusionDecoder
from d1.multitask import (NUM_CLASSES, PALETTE, BalancedTaskBatchSampler, NYUv2MultiTask, build_multitask_splits,
                          decode_segmentation, segmentation_scores)

TASK_BUFFERS = ("task_embeds", "task_mask")


def load_init(model: TaskConditionedDiffusionDecoder, path: str) -> None:
    """Initialise from a (possibly single-task) checkpoint; task embeddings are recomputed from this config's prompts."""
    state = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=False)["model"].items()
             if k not in TASK_BUFFERS}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(FROZEN_PREFIXES) and k not in TASK_BUFFERS]
    if missing or unexpected:
        raise RuntimeError(f"Init checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")


@torch.no_grad()
def evaluate_tasks(model, triples, tasks, *, device, steps, batch_size, crop, limit=None, visual_dir=None,
                   num_visuals=4, per_image_path=None, seed=0) -> dict:
    model.eval()
    triples = triples[:limit] if limit else triples
    if per_image_path:
        per_image_path.parent.mkdir(parents=True, exist_ok=True)
    per_image = per_image_path.open("w") if per_image_path else None
    results = {}
    for task in tasks:
        loader = DataLoader(NYUv2MultiTask(triples, [task], train=False, crop=crop), batch_size=batch_size,
                            shuffle=False, num_workers=2)
        generator = torch.Generator(device=device).manual_seed(seed)
        rows, confusion, saved = [], np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64), 0
        if visual_dir:
            (visual_dir / task).mkdir(parents=True, exist_ok=True)
        for batch in loader:
            output = model.predict(batch["image"].to(device), batch["task"], steps=steps, generator=generator)
            if task == "depth":
                rel = model.to_relative_depth(output).cpu().numpy()
            else:
                pred = decode_segmentation(output).cpu().numpy()
            for i in range(len(batch["id"])):
                if task == "depth":
                    scores = score_relative_depth(rel[i], batch["depth"][i].numpy(),
                                                  crop_offset=tuple(batch["crop_offset"][i].tolist()))
                    rows.append(scores)
                    if visual_dir and saved < num_visuals:
                        save_panel(visual_dir / task / f"{batch['id'][i]}.png", batch["image"][i], batch["depth"][i], rel[i])
                else:
                    gt = batch["seg"][i].numpy()
                    valid = gt > 0
                    conf = np.bincount((gt[valid] - 1) * NUM_CLASSES + (pred[i][valid] - 1),
                                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
                    confusion += conf
                    scores = segmentation_scores(conf)
                    if visual_dir and saved < num_visuals:
                        rgb = (batch["image"][i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        tiles = [rgb, PALETTE[gt], PALETTE[pred[i]]]
                        Image.fromarray(np.concatenate(tiles, 1)).save(visual_dir / task / f"{batch['id'][i]}.png")
                if per_image:
                    per_image.write(json.dumps({"id": batch["id"][i], "task": task, **scores}) + "\n")
                saved += 1
        results[task] = {**(mean_metrics(rows) if task == "depth" else segmentation_scores(confusion)),
                         "num_images": len(triples)}
    if per_image:
        per_image.close()
    return results


def better(task: str, new: dict, old: dict | None) -> bool:
    if old is None:
        return True
    return new["abs_rel"] < old["abs_rel"] if task == "depth" else new["miou"] > old["miou"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/multitask_nyuv2.yaml")
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    dcfg, tcfg, ecfg = cfg["data"], cfg["train"], cfg["eval"]

    seed = int(tcfg.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    out = Path(tcfg["output_dir"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    log = (out / "log.jsonl").open("a")

    def write(record: dict) -> None:
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n"), log.flush()

    tasks = list(tcfg["tasks"])
    train_set, val_triples, test_triples = build_multitask_splits(dcfg["root"], tasks, val_frac=dcfg["val_frac"],
                                                                  seed=dcfg["seed"], depth_scale=dcfg["depth_scale"],
                                                                  crop=dcfg["crop"])
    sampler = BalancedTaskBatchSampler(train_set.num_images, len(tasks), tcfg["batch_size"], seed=seed)
    loader = DataLoader(train_set, batch_sampler=sampler, num_workers=tcfg.get("num_workers", 4), pin_memory=True,
                        persistent_workers=True)
    print(f"tasks={tasks} train images={train_set.num_images} val images={len(val_triples)} "
          f"per-batch per-task={sampler.per_task}", flush=True)

    model = TaskConditionedDiffusionDecoder(cfg["model"]).to(device)
    if tcfg.get("init_checkpoint"):
        load_init(model, tcfg["init_checkpoint"])
        print(f"initialised from {tcfg['init_checkpoint']}", flush=True)
    if tcfg.get("gradient_checkpointing", False):
        model.unet.enable_gradient_checkpointing()
    groups = model.trainable_parameter_groups(tcfg["lr_unet"], tcfg["lr_adapters"], tcfg.get("weight_decay", 0.0))
    optimizer = torch.optim.AdamW(groups, fused=True)
    max_steps = int(tcfg["max_steps"])
    lr_scheduler = get_scheduler(tcfg.get("lr_schedule", "cosine"), optimizer,
                                 num_warmup_steps=tcfg.get("warmup_steps", 0), num_training_steps=max_steps)
    params = [p for g in groups for p in g["params"]]

    eval_kwargs = {"device": device, "steps": ecfg["steps"], "batch_size": ecfg.get("batch_size", 8), "crop": dcfg["crop"]}
    best: dict[str, dict | None] = {t: None for t in ecfg["tasks"]}

    def validate(step: int) -> None:
        results = evaluate_tasks(model, val_triples, ecfg["tasks"], limit=ecfg.get("val_limit"),
                                 visual_dir=out / "visuals" / f"step_{step:06d}", **eval_kwargs)
        write({"step": step, **{f"val/{t}/{k}": v for t, r in results.items() for k, v in r.items()}})
        for t, r in results.items():
            if step > 0 and better(t, r, best[t]):
                best[t] = r
                torch.save({"model": model.trainable_state_dict(), "step": step, "config": cfg},
                           out / "checkpoints" / f"best_{t}.pt")

    if tcfg.get("eval_at_start", False):
        validate(0)

    batches = iter(loader)
    start = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        model.vae.eval(), model.dino.eval()
        batch = next(batches)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.training_loss(batch["image"].to(device, non_blocking=True),
                                       batch["target"].to(device, non_blocking=True), batch["task"],
                                       multires=tcfg.get("multires_noise", True))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % tcfg.get("log_every", 20) == 0 or step == 1:
            counts = {t: batch["task"].count(t) for t in tasks}
            write({"step": step, "loss": loss.item(), "grad_norm": float(grad_norm), "batch_tasks": counts,
                   "lr_unet": lr_scheduler.get_last_lr()[0], "elapsed_s": round(time.time() - start, 1),
                   "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        if step % tcfg.get("eval_every", 500) == 0 or step == max_steps:
            validate(step)
        if step % tcfg.get("save_every", 1000) == 0 or step == max_steps:
            torch.save({"model": model.trainable_state_dict(), "step": step, "config": cfg}, out / "checkpoints" / "last.pt")

    # Final test evaluation of the last weights on every task (no checkpoint selection).
    test = evaluate_tasks(model, test_triples, ecfg["tasks"], limit=ecfg.get("test_limit"),
                          visual_dir=out / "eval_test" / "visuals",
                          num_visuals=16, per_image_path=out / "eval_test" / "per_image.jsonl", **eval_kwargs)
    (out / "eval_test" / "metrics.json").write_text(json.dumps({"step": max_steps, **test}, indent=2))
    write({"step": max_steps, **{f"test/{t}/{k}": v for t, r in test.items() for k, v in r.items()}})
    log.close()


if __name__ == "__main__":
    main()
