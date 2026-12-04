"""Zero-shot evaluation: score any checkpoint (e.g. trained on Virtual KITTI 2) on the NYUv2 Eigen test split.

Uses the NYU data settings from configs/depth_nyuv2.yaml regardless of what the checkpoint was trained on.

    python evaluate_zeroshot.py --ckpt <run>/checkpoints/best.pt [--ensemble 5 --limit 50]
"""

import argparse
import json
from pathlib import Path

import torch

from d1.data import build_splits
from d1.engine import evaluate, load_config
from d1.model import TaskConditionedDiffusionDecoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--nyu-config", default="configs/depth_nyuv2.yaml")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--visuals", type=int, default=16)
    parser.add_argument("--out", help="output directory (default: <run>/eval_zeroshot_nyuv2)")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    steps = args.steps or cfg["eval"]["steps"]
    out = Path(args.out) if args.out else Path(args.ckpt).parent.parent / "eval_zeroshot_nyuv2"
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model = TaskConditionedDiffusionDecoder(cfg["model"]).to(device)
    model.load_trainable_state_dict(ckpt["model"])
    _, _, test_set = build_splits(**load_config(args.nyu_config)["data"])

    metrics = evaluate(model, test_set, device=device, steps=steps, ensemble=args.ensemble,
                       batch_size=args.batch_size, limit=args.limit, visual_dir=out / "visuals",
                       num_visuals=args.visuals, per_image_path=out / "per_image.jsonl")
    result = {"checkpoint": str(args.ckpt), "step": ckpt.get("step"), "trained_on": cfg["data"].get("root"),
              "eval": "nyuv2_test_zeroshot", "steps": steps, "ensemble": args.ensemble, **metrics}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
