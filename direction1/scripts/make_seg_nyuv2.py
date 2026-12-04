"""Write NYUv2-40 semantic labels next to the Marigold extraction.

Uses Gupta et al.'s 40-class labels (``labels40.mat`` from github.com/ankurhanda/nyuv2-meta-data):
values 1..40 are classes, 0 is unlabeled. For every ``rgb_XXXX.png`` in the train/test lists this
writes ``seg40_XXXX.png`` (uint8) and ``classes40.json`` (names) in the data root.

    python scripts/make_seg_nyuv2.py --labels <labels40.mat> --mapping <classMapping40.mat> --root <data/nyuv2>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)

    labels = sio.loadmat(args.labels)["labels40"]  # (480, 640, 1449), 0 = unlabeled
    names = [str(x[0]) for x in sio.loadmat(args.mapping)["className"][0]]
    (root / "classes40.json").write_text(json.dumps({"0": "unlabeled", **{str(i + 1): n for i, n in enumerate(names)}}, indent=1))

    count, unlabeled = 0, []
    for split in ("train", "test"):
        for line in (root / f"filename_list_{split}.txt").read_text().splitlines():
            if not line.strip():
                continue
            rgb_path = root / line.split()[0]
            index = int(rgb_path.stem.removeprefix("rgb_")) - 1
            seg = labels[:, :, index].astype(np.uint8)
            Image.fromarray(seg).save(rgb_path.with_name(rgb_path.name.replace("rgb_", "seg40_")))
            unlabeled.append(float((seg == 0).mean()))
            count += 1
        print(f"{split}: done, {count} label maps so far")
    print(f"wrote {count} seg40_*.png; classes: {names}; mean unlabeled fraction {np.mean(unlabeled):.1%}")


if __name__ == "__main__":
    main()
