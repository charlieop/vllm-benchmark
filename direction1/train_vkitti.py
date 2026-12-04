"""Train Direction 1 on Virtual KITTI 2 (synthetic outdoor driving) instead of NYUv2.

Reuses train.py unchanged; only swaps the dataset builder and the validation scoring range
(outdoor: up to 80 m, no Eigen crop).

    python train_vkitti.py --config configs/depth_vkitti2.yaml [overrides...]
"""

import functools

import d1.engine
import train
from d1.metrics import score_relative_depth
from d1.vkitti import build_splits

if __name__ == "__main__":
    train.build_splits = build_splits
    d1.engine.score_relative_depth = functools.partial(score_relative_depth, max_depth=80.0, eigen_crop=False)
    train.main()
