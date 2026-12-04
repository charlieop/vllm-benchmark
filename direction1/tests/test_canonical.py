"""Unit and GPU integration tests for Direction 1 on the complete canonical dataset.

Run with:
    cd direction1
    PYTHONPATH=.:.. uv run pytest -v tests/test_canonical.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from d1.canonical import (
    BalancedBucketBatchSampler,
    CanonicalMultiTaskDataset,
    build_canonical_prompts,
)
from d1.canonical_eval import (
    _load_evaluators,
    aggregate_pose_rows,
    aggregate_seg_counts,
    score_depth_pil,
    score_normals_pil,
    score_pose_pil,
    score_seg_pil,
    tensor_to_pil,
)
from d1.engine import load_config
from d1.model import TaskConditionedDiffusionDecoder

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "canonical_all.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(str(CONFIG_PATH))


@pytest.fixture(scope="module")
def val_dataset(cfg):
    dcfg = cfg["data"]
    return CanonicalMultiTaskDataset(
        dcfg["store_root"],
        splits=["val"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=dcfg["vbench_root"],
        train=False,
        hflip_tasks=(),
        return_eval_meta=True,
    )


def test_dataset_buckets_and_shapes(cfg):
    dcfg = cfg["data"]
    ds = CanonicalMultiTaskDataset(
        dcfg["store_root"],
        splits=["train"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=dcfg["vbench_root"],
        train=True,
        hflip_tasks=dcfg["hflip_tasks"],
        return_eval_meta=False,
    )
    counts = ds.bucket_counts()
    expected_buckets = {
        ("depth", "nyuv2"): 745,
        ("depth", "vkitti2"): 2230,
        ("depth", "hypersim"): 3965,
        ("segmentation", "nyuv2"): 745,
        ("segmentation", "vkitti2"): 2230,
        ("segmentation", "hypersim"): 3965,
        ("normals", "hypersim"): 3965,
        ("pose", "coco_pose"): 4000,
    }
    assert counts == expected_buckets

    expected_hw = {
        "nyuv2": (480, 640),
        "hypersim": (480, 640),
        "vkitti2": (288, 992),
        "coco_pose": (768, 512),
    }
    for (task, source), idxs in ds.buckets.items():
        item = ds[idxs[0]]
        assert item["image"].shape == (3, *expected_hw[source]), f"bad image shape for {task}/{source}"
        assert item["target"].shape == (3, *expected_hw[source]), f"bad target shape for {task}/{source}"
        assert 0.0 <= float(item["image"].min()) and float(item["image"].max()) <= 1.0
        assert -1.0 <= float(item["target"].min()) and float(item["target"].max()) <= 1.0
        assert item["task"] == task and item["source"] == source


def test_balanced_bucket_sampler_and_resume(cfg):
    dcfg = cfg["data"]
    ds = CanonicalMultiTaskDataset(
        dcfg["store_root"],
        splits=["train"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=dcfg["vbench_root"],
        train=True,
        hflip_tasks=dcfg["hflip_tasks"],
        return_eval_meta=False,
    )
    tasks = ["depth", "segmentation", "normals", "pose"]
    sampler = BalancedBucketBatchSampler(ds, tasks, micro_batch_size=4, seed=42)
    it = iter(sampler)

    # Check 30 steps: every step yields 4 micro-batches in exact task order, uniform source within each micro-batch
    depth_sources = Counter()
    all_batches = []
    for _ in range(30):
        step_tasks = []
        for _ in range(4):
            idxs = next(it)
            all_batches.append(idxs)
            assert len(idxs) == 4
            ts = {ds.items[i][2] for i in idxs}
            ss = {ds.items[i][0] for i in idxs}
            assert len(ts) == 1 and len(ss) == 1
            t = next(iter(ts))
            s = next(iter(ss))
            step_tasks.append(t)
            if t == "depth":
                depth_sources[s] += 1
        assert step_tasks == tasks
    assert set(depth_sources) == {"nyuv2", "vkitti2", "hypersim"}

    # Verify resume step_offset=10 produces the exact same batch as step 11 of fresh run
    resumed = BalancedBucketBatchSampler(ds, tasks, micro_batch_size=4, seed=42, step_offset=10)
    it_r = iter(resumed)
    for k in range(8):
        assert next(it_r) == all_batches[10 * 4 + k]


def test_multiworker_dataloader(cfg):
    dcfg = cfg["data"]
    ds = CanonicalMultiTaskDataset(
        dcfg["store_root"],
        splits=["val"],
        sources_cfg=dcfg["sources"],
        tasks_cfg=dcfg["tasks"],
        size_cfg=dcfg["size"],
        vbench_root=dcfg["vbench_root"],
        train=False,
        hflip_tasks=(),
        return_eval_meta=False,
    )
    tasks = ["depth", "segmentation", "normals", "pose"]
    sampler = BalancedBucketBatchSampler(ds, tasks, micro_batch_size=2, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2)
    it = iter(loader)
    for _ in range(4):
        batch = next(it)
        assert batch["image"].shape[0] == 2
        assert batch["target"].shape == batch["image"].shape


def test_evaluator_oracle_ceilings(cfg, val_dataset):
    """Feeding ground-truth target images into canonical_eval must achieve near-perfect scores."""
    dcfg = cfg["data"]
    ev = _load_evaluators(dcfg["vbench_root"])
    from finetune_data import store

    # 1. Depth oracle (NYUv2 & VKITTI2)
    for source, max_d, eigen, max_abs_rel in [("nyuv2", 10.0, True, 0.015), ("vkitti2", 80.0, False, 0.05)]:
        rows = []
        for idx in val_dataset.buckets[("depth", source)][:10]:
            item = val_dataset[idx]
            pred_pil = tensor_to_pil(item["target"])
            meta = item["eval_meta"]
            gt_depth = store.load_depth(Path(meta["ann_path"]), meta["depth_units_per_m"])
            tr = ev["CoordinateTransform"].from_dict(meta["transform"])
            rows.append(score_depth_pil(pred_pil, gt_depth, tr, ev_depth=ev["depth"], max_depth=max_d, eigen_crop=eigen))
        abs_rel = float(np.mean([r["abs_rel"] for r in rows]))
        delta1 = float(np.mean([r["delta1"] for r in rows]))
        assert abs_rel < max_abs_rel, f"depth/{source} oracle abs_rel too high: {abs_rel}"
        assert delta1 > 0.985, f"depth/{source} oracle delta1 too low: {delta1}"

    # 2. Segmentation oracle (NYUv2 & VKITTI2)
    for source, min_miou in [("nyuv2", 0.995), ("vkitti2", 0.90)]:
        counts = []
        pal = val_dataset.sources[source]["palette"]
        for idx in val_dataset.buckets[("segmentation", source)][:10]:
            item = val_dataset[idx]
            pred_pil = tensor_to_pil(item["target"])
            meta = item["eval_meta"]
            gt_lbl = store.load_label(Path(meta["ann_path"]))
            tr = ev["CoordinateTransform"].from_dict(meta["transform"])
            counts.append(score_seg_pil(pred_pil, gt_lbl, pal, tr, ev_semseg=ev["semseg"], refine=False))
        m = aggregate_seg_counts(counts)
        assert m["miou"] >= min_miou, f"seg/{source} oracle mIoU too low: {m}"

    # 3. Surface normals oracle (Hypersim)
    norm_rows = []
    for idx in val_dataset.buckets[("normals", "hypersim")][:10]:
        item = val_dataset[idx]
        pred_pil = tensor_to_pil(item["target"])
        meta = item["eval_meta"]
        gt_xyz = store.load_normals(Path(meta["ann_path"]))
        norm_rows.append(score_normals_pil(pred_pil, gt_xyz, meta["transform"], ev_normals=ev["normals"]))
    mean_ang = float(np.mean([r["mean_angular_error"] for r in norm_rows]))
    pct11 = float(np.mean([r["pct_within_11_25"] for r in norm_rows]))
    assert mean_ang < 2.0, f"normals/hypersim oracle angle too high: {mean_ang}"
    assert pct11 > 98.0, f"normals/hypersim oracle pct11 too low: {pct11}"

    # 4. Pose oracle (COCO pose)
    pose_rows = []
    for idx in val_dataset.buckets[("pose", "coco_pose")][:10]:
        item = val_dataset[idx]
        pred_pil = tensor_to_pil(item["target"])
        pose_rows.append(score_pose_pil(pred_pil, item["eval_meta"], ev_rino=ev["rino_pose"]))
    pm = aggregate_pose_rows(pose_rows)
    assert pm["colour_pck10"] > 0.93, f"pose oracle colour_pck10 too low: {pm}"
    assert pm["colour_oks"] > 0.90, f"pose oracle colour_oks too low: {pm}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_model_all_buckets_mask_and_checkpoint(cfg, tmp_path):
    """End-to-end GPU check: forward/backward on all 3 bucket shapes, attention masking, predict, save/load."""
    dcfg = cfg["data"]
    prompts = build_canonical_prompts(dcfg["vbench_root"], label_spaces=("nyu40", "vkitti2"))
    mcfg = {**cfg["model"], "task_prompts": prompts}
    device = torch.device("cuda")
    model = TaskConditionedDiffusionDecoder(mcfg).to(device)

    # 1. Verify padded T5 tokens are strictly masked in cross-attention
    model.eval()
    img = torch.rand(1, 3, 256, 256, device=device)
    lat = torch.randn(1, 4, 32, 32, device=device)
    t = torch.tensor([500], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sp, ctx, msk = model.condition(img, ["depth"], (32, 32))
        out1 = model.denoise(lat, t, sp, ctx, msk)
        # Mutate masked pad token embeddings massively; output must remain identical
        ctx_mut = ctx.clone()
        ctx_mut[~msk] = 999.0
        out2 = model.denoise(lat, t, sp, ctx_mut, msk)
    max_diff = (out1.float() - out2.float()).abs().max().item()
    assert max_diff < 1e-3, f"Attention mask leaked padded tokens: max_diff={max_diff}"

    # 2. Training loss + backward across all 3 bucket resolutions
    model.train()
    model.vae.eval()
    model.dino.eval()
    test_cases = [
        ((480, 640), "depth"),
        ((480, 640), "segmentation:nyu40"),
        ((288, 992), "segmentation:vkitti2"),
        ((480, 640), "normals"),
        ((768, 512), "pose"),
    ]
    model.zero_grad(set_to_none=True)
    for (h, w), pkey in test_cases:
        x = torch.rand(1, 3, h, w, device=device)
        y = torch.rand(1, 3, h, w, device=device) * 2 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.training_loss(x, y, [pkey], multires=True)
        assert torch.isfinite(loss), f"Non-finite loss for {pkey} {(h, w)}"
        (loss / len(test_cases)).backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.unet.parameters())
    # Step 1: conv_in's zero-init extra channels receive grad, so spatial_adapter gets grad starting on step 2.
    assert model.unet.conv_in.weight.grad[:, model.latent_channels:].abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.task_tokens.parameters())
    assert all(p.grad is None for p in model.dino.parameters())
    assert all(p.grad is None for p in model.vae.parameters())

    # Step 2: after one optimizer step unzeros conv_in extra channels, spatial_adapter must receive non-zero grad.
    opt = torch.optim.SGD(
        [p for g in model.trainable_parameter_groups(1e-3, 1e-3, 0.0) for p in g["params"]], lr=1e-3
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss2 = model.training_loss(
            torch.rand(1, 3, 480, 640, device=device),
            torch.rand(1, 3, 480, 640, device=device) * 2 - 1,
            ["depth"],
            multires=True,
        )
    loss2.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.spatial_adapter.parameters())

    # 3. Predict + save/reload + OOD set_task_prompts
    model.eval()
    x_pred = torch.rand(1, 3, 288, 992, device=device)
    gen1 = torch.Generator(device=device).manual_seed(123)
    out_before = model.predict(x_pred, ["segmentation:vkitti2"], steps=2, generator=gen1)
    assert out_before.shape == (1, 3, 288, 992)
    assert -1.0 <= out_before.min().item() and out_before.max().item() <= 1.0

    ckpt_path = tmp_path / "test.pt"
    torch.save({"model": model.trainable_state_dict()}, ckpt_path)
    model.load_trainable_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"])
    gen2 = torch.Generator(device=device).manual_seed(123)
    out_after = model.predict(x_pred, ["segmentation:vkitti2"], steps=2, generator=gen2)
    assert torch.allclose(out_before, out_after, atol=1e-4)

    # 4. Dynamic OOD prompt registration (cityscapes19)
    ood_prompts = build_canonical_prompts(dcfg["vbench_root"], label_spaces=("nyu40", "vkitti2", "cityscapes19"))
    model.set_task_prompts(ood_prompts)
    out_cs = model.predict(torch.rand(1, 3, 288, 576, device=device), ["segmentation:cityscapes19"], steps=2,
                           generator=torch.Generator(device=device).manual_seed(0))
    assert out_cs.shape == (1, 3, 288, 576)
