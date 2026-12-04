"""Evaluate a Direction 2 checkpoint on the NYUv2 Eigen test split (654 images).

The teacher is not loaded: inference uses only the student, P(·) and the decoder.

    python evaluate.py --ckpt <run>/checkpoints/best.pt [--steps 20 --ensemble 5 --limit 50]
"""

import argparse
import json
from pathlib import Path

import torch

from d2.data import build_splits
from d2.engine import evaluate
from d2.model import DistilledDiffusionDecoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--ensemble", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--visuals", type=int, default=16)
    parser.add_argument("--out", help="output directory (default: <run>/eval_<split>)")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["config"]
    steps = args.steps or cfg["eval"]["steps"]
    ensemble = args.ensemble or cfg["eval"].get("ensemble", 1)
    out = Path(args.out) if args.out else Path(args.ckpt).parent.parent / f"eval_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model = DistilledDiffusionDecoder(cfg["model"], load_teacher=False).to(device)
    model.load_trainable_state_dict(ckpt["model"])
    _, val_set, test_set = build_splits(**cfg["data"])
    dataset = test_set if args.split == "test" else val_set

    metrics = evaluate(model, dataset, device=device, steps=steps, ensemble=ensemble, batch_size=args.batch_size,
                       limit=args.limit, visual_dir=out / "visuals", num_visuals=args.visuals,
                       per_image_path=out / "per_image.jsonl")
    result = {"checkpoint": str(args.ckpt), "step": ckpt.get("step"), "split": args.split, "steps": steps,
              "ensemble": ensemble, **metrics}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
