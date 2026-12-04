"""Train Direction 2 (diffusion decoder + feature distillation) on NYUv2 depth.

    python train.py --config configs/distill_depth_nyuv2.yaml [train.batch_size=8 model.distill_weight=0.5 ...]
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
from torch.utils.data import DataLoader

from d2.data import build_splits
from d2.engine import evaluate, load_config
from d2.model import DistilledDiffusionDecoder


def infinite(loader):
    while True:
        yield from loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/distill_depth_nyuv2.yaml")
    parser.add_argument("--resume", help="checkpoint .pt to initialise the trainable weights from")
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    tcfg, ecfg = cfg["train"], cfg["eval"]

    seed = int(tcfg.get("seed", 0))
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    out = Path(tcfg["output_dir"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")

    train_set, val_set, _ = build_splits(**cfg["data"])
    print(f"train={len(train_set)} val={len(val_set)} images")
    loader = DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tcfg.get("num_workers", 4), pin_memory=True, persistent_workers=True)

    model = DistilledDiffusionDecoder(cfg["model"]).to(device)  # fills cfg["model"]["teacher_dim"]
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    if args.resume:
        model.load_trainable_state_dict(torch.load(args.resume, map_location="cpu")["model"])
    if tcfg.get("gradient_checkpointing", False):
        model.unet.enable_gradient_checkpointing()
    groups = model.trainable_parameter_groups(tcfg)
    trainable = sum(p.numel() for g in groups for p in g["params"])
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params {trainable / 1e6:.1f}M / total {total / 1e6:.1f}M "
          f"(projector {sum(p.numel() for p in model.projector.parameters()) / 1e6:.1f}M)")

    if tcfg.get("use_8bit_adam", False):
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(groups)
    else:
        optimizer = torch.optim.AdamW(groups, fused=True)
    max_steps, accum = int(tcfg["max_steps"]), int(tcfg.get("grad_accum", 1))
    lr_scheduler = get_scheduler(tcfg.get("lr_schedule", "cosine"), optimizer,
                                 num_warmup_steps=tcfg.get("warmup_steps", 0), num_training_steps=max_steps)
    params = [p for g in groups for p in g["params"]]
    autocast_dtype = model.weight_dtype if model.weight_dtype != torch.float32 else torch.bfloat16

    batches = infinite(loader)
    best = math.inf
    start = time.time()
    for step in range(1, max_steps + 1):
        model.set_train_mode()
        running = {"loss": 0.0, "diffusion": 0.0, "distill": 0.0}
        for _ in range(accum):
            batch = next(batches)
            with torch.autocast("cuda", dtype=autocast_dtype):
                loss, parts = model.training_loss(batch["image"].to(device, non_blocking=True),
                                                  batch["target"].to(device, non_blocking=True), batch["task"],
                                                  multires=tcfg.get("multires_noise", True))
            (loss / accum).backward()
            running["loss"] += loss.item() / accum
            for name, value in parts.items():
                running[name] += value.item() / accum
        grad_norm = torch.nn.utils.clip_grad_norm_(params, tcfg.get("max_grad_norm", 1.0))
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % tcfg.get("log_every", 20) == 0 or step == 1:
            record = {"step": step, **running, "grad_norm": float(grad_norm),
                      "lr_unet": lr_scheduler.get_last_lr()[0], "elapsed_s": round(time.time() - start, 1),
                      "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n"), log.flush()

        if step % tcfg.get("eval_every", 500) == 0 or step == max_steps:
            metrics = evaluate(model, val_set, device=device, steps=ecfg["steps"], ensemble=1,
                               batch_size=ecfg.get("batch_size", 4), limit=ecfg.get("val_limit"),
                               visual_dir=out / "visuals" / f"step_{step:06d}", num_visuals=4)
            record = {"step": step, **{f"val/{k}": v for k, v in metrics.items()}}
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n"), log.flush()
            if metrics.get("abs_rel", math.inf) < best:
                best = metrics["abs_rel"]
                torch.save({"model": model.trainable_state_dict(), "step": step, "config": cfg},
                           out / "checkpoints" / "best.pt")

        if step % tcfg.get("save_every", 1000) == 0 or step == max_steps:
            torch.save({"model": model.trainable_state_dict(), "step": step, "config": cfg},
                       out / "checkpoints" / "last.pt")
    log.close()


if __name__ == "__main__":
    main()
