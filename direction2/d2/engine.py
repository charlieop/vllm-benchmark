"""Config loading and the evaluation loop shared by train.py and evaluate.py (copied from Direction 1)."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .metrics import mean_metrics, score_relative_depth


def load_config(path: str, overrides: list[str] = ()) -> dict:
    """YAML config plus ``section.key=value`` overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def _gray(x: np.ndarray) -> Image.Image:
    lo, hi = np.nanpercentile(x, [1, 99])
    return Image.fromarray((np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8))


def save_panel(path: Path, image: torch.Tensor, gt: torch.Tensor, pred: np.ndarray) -> None:
    """RGB | GT depth | predicted relative depth, side by side (near = dark)."""
    rgb = Image.fromarray((image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    gt_np = gt.cpu().numpy()
    gt_img = _gray(np.where(gt_np > 0, gt_np, np.nan)).convert("RGB")
    panel = Image.new("RGB", (rgb.width * 3, rgb.height))
    for i, tile in enumerate((rgb, gt_img, _gray(pred).convert("RGB"))):
        panel.paste(tile, (i * rgb.width, 0))
    panel.save(path)


@torch.no_grad()
def evaluate(model, dataset, *, device, steps: int, ensemble: int, batch_size: int = 4, limit: int | None = None,
             visual_dir: Path | None = None, num_visuals: int = 8, per_image_path: Path | None = None,
             seed: int = 0) -> dict[str, float]:
    model.eval()
    if limit:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    generator = torch.Generator(device=device).manual_seed(seed)
    rows, saved = [], 0
    if visual_dir:
        visual_dir.mkdir(parents=True, exist_ok=True)
    per_image = per_image_path.open("w") if per_image_path else None
    for batch in loader:
        image = batch["image"].to(device)
        output = model.predict(image, batch["task"], steps=steps, ensemble=ensemble, generator=generator)
        rel = model.to_relative_depth(output).cpu().numpy()
        for i in range(len(rel)):
            scores = score_relative_depth(rel[i], batch["depth"][i].numpy(),
                                          crop_offset=tuple(batch["crop_offset"][i].tolist()))
            rows.append(scores)
            if per_image:
                per_image.write(json.dumps({"id": batch["id"][i], **scores}) + "\n")
            if visual_dir and saved < num_visuals:
                save_panel(visual_dir / f"{batch['id'][i]}.png", batch["image"][i], batch["depth"][i], rel[i])
                saved += 1
    if per_image:
        per_image.close()
    return {**mean_metrics(rows), "num_images": len(rows)}
