"""Affine-invariant depth metrics on NYUv2 (Marigold / Depth Anything protocol).

Per image: valid pixels are ``min_depth < gt < max_depth`` inside the Eigen crop; the
relative prediction is aligned to metric GT with least-squares scale + shift in depth
space (our targets are affine-invariant depth, not disparity). This matches the
``*_depthspace`` metrics of vllm-benchmark/tasks/evaluators/nyuv2_depth.py, so numbers
compare directly with the zero-shot Qwen-Image-Edit baseline.
"""

import numpy as np

EIGEN_CROP = (45, 471, 41, 601)  # rows, cols on the 480x640 NYUv2 frame
METRIC_NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "mae", "delta1", "delta2", "delta3")


def depth_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "sq_rel": float(np.mean((pred - gt) ** 2 / gt)),
        "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(pred) - np.log(gt)) ** 2))),
        "mae": float(np.mean(np.abs(pred - gt))),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
    }


def _fit(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    design = np.stack([pred, np.ones_like(pred)], axis=-1)
    scale, shift = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(scale), float(shift)


def score_relative_depth(pred: np.ndarray, gt: np.ndarray, *, min_depth: float = 1e-3, max_depth: float = 10.0,
                         eigen_crop: bool = True, crop_offset: tuple[int, int] = (0, 0)) -> dict[str, float]:
    """``pred``: (H,W) relative depth (larger = farther); ``gt``: (H,W) metric depth, 0 = invalid.
    ``crop_offset`` is the (top, left) of ``gt`` within the 480x640 frame, to place the Eigen crop."""
    valid = (gt > min_depth) & (gt < max_depth) & np.isfinite(pred)
    if eigen_crop:
        crop = np.zeros_like(valid)
        r0, r1, c0, c1 = EIGEN_CROP
        dy, dx = crop_offset
        crop[max(r0 - dy, 0):max(r1 - dy, 0), max(c0 - dx, 0):max(c1 - dx, 0)] = True
        valid &= crop
    if valid.sum() < 10:
        return {}
    p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)

    scale, shift = _fit(p, g)
    return depth_metrics(np.clip(scale * p + shift, min_depth, max_depth), g)


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    rows = [r for r in rows if r]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
