"""CPU-only unit and model integration tests for Direction 2 on the complete canonical dataset.

Designed to run with ``CUDA_VISIBLE_DEVICES=""``:
    cd direction2
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:.. uv run pytest -v tests/test_canonical.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from d2.canonical import (
    BalancedBucketBatchSampler,
    CanonicalMultiTaskDataset,
    build_canonical_prompts,
)
from d2.canonical_eval import (
    _load_evaluators,
    aggregate_pose_rows,
    aggregate_seg_counts,
    score_depth_pil,
    score_normals_pil,
    score_pose_pil,
    score_seg_pil,
    tensor_to_pil,
)
from d2.engine import load_config
from d2.model import DistilledDiffusionDecoder, Projector

CFG_MAIN = Path(__file__).resolve().parents[1] / "configs" / "canonical_distill.yaml"
CFG_CTRL = Path(__file__).resolve().parents[1] / "configs" / "canonical_distill_control_lam0.yaml"


def test_configs_valid():
    c_main = load_config(str(CFG_MAIN))
    c_ctrl = load_config(str(CFG_CTRL))
    assert c_main["model"]["student"] == "facebook/dinov2-small"
    assert c_main["model"]["teacher"] == "facebook/dinov2-large"
    assert c_main["model"]["student_trainable_blocks"] == 4
    assert c_main["model"]["projector_blocks"] == 0
    assert c_main["model"]["distill_weight"] == 1.0
    assert c_ctrl["model"]["student_trainable_blocks"] == 4
    assert c_ctrl["model"]["distill_weight"] == 0.0
    assert c_main["train"]["output_dir"] != c_ctrl["train"]["output_dir"]


def test_projector_and_distill_loss_math():
    proj = Projector(384, 1024, hidden=1024, blocks=0)
    x = torch.randn(2, 50, 384)
    out = proj(x)
    assert out.shape == (2, 50, 1024)

    # LayerNorm standardization makes distill target invariant to positive rescaling of teacher features
    teacher = torch.randn(2, 50, 1024)
    target1 = F.layer_norm(teacher, teacher.shape[-1:])
    target2 = F.layer_norm(teacher * 17.5, teacher.shape[-1:])
    assert torch.allclose(target1, target2, atol=1e-5)


def test_canonical_dataset_and_sampler():
    cfg = load_config(str(CFG_MAIN))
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
    )
    assert len(ds) == 21845
    tasks = ["depth", "segmentation", "normals", "pose"]
    sampler = BalancedBucketBatchSampler(ds, tasks, micro_batch_size=4, seed=7)
    it = iter(sampler)
    batches = [next(it) for _ in range(12)]
    resumed = iter(BalancedBucketBatchSampler(ds, tasks, micro_batch_size=4, seed=7, step_offset=2))
    assert [next(resumed) for _ in range(4)] == batches[8:12]


def test_eval_oracles_quick():
    cfg = load_config(str(CFG_MAIN))
    dcfg = cfg["data"]
    val_ds = CanonicalMultiTaskDataset(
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
    ev = _load_evaluators(dcfg["vbench_root"])
    from finetune_data import store

    # Depth NYUv2
    item = val_ds[val_ds.buckets[("depth", "nyuv2")][0]]
    gt_d = store.load_depth(Path(item["eval_meta"]["ann_path"]), item["eval_meta"]["depth_units_per_m"])
    tr = ev["CoordinateTransform"].from_dict(item["eval_meta"]["transform"])
    sd = score_depth_pil(tensor_to_pil(item["target"]), gt_d, tr, ev_depth=ev["depth"], max_depth=10.0, eigen_crop=True)
    assert sd["delta1"] > 0.99

    # Seg NYUv2
    item = val_ds[val_ds.buckets[("segmentation", "nyuv2")][0]]
    gt_l = store.load_label(Path(item["eval_meta"]["ann_path"]))
    tr = ev["CoordinateTransform"].from_dict(item["eval_meta"]["transform"])
    sc = aggregate_seg_counts([
        score_seg_pil(tensor_to_pil(item["target"]), gt_l, val_ds.sources["nyuv2"]["palette"], tr, ev_semseg=ev["semseg"])
    ])
    assert sc["miou"] > 0.99

    # Normals Hypersim
    item = val_ds[val_ds.buckets[("normals", "hypersim")][0]]
    gt_n = store.load_normals(Path(item["eval_meta"]["ann_path"]))
    sn = score_normals_pil(tensor_to_pil(item["target"]), gt_n, item["eval_meta"]["transform"], ev_normals=ev["normals"])
    assert sn["mean_angular_error"] < 2.0

    # Pose COCO
    item = val_ds[val_ds.buckets[("pose", "coco_pose")][0]]
    sp = aggregate_pose_rows([score_pose_pil(tensor_to_pil(item["target"]), item["eval_meta"], ev_rino=ev["rino_pose"])])
    assert sp["colour_pck10"] > 0.90


def test_distilled_model_unfrozen_student_grads_and_teacherless_reload(tmp_path):
    """End-to-end CPU check of real DistilledDiffusionDecoder (dinov2-large -> unfrozen last-4 dinov2-small + MLP + SD2)."""
    cfg = load_config(str(CFG_MAIN))
    dcfg = cfg["data"]
    prompts = build_canonical_prompts(dcfg["vbench_root"], label_spaces=("nyu40", "vkitti2"))
    mcfg = {**cfg["model"], "task_prompts": prompts, "weight_dtype": "fp32"}

    model = DistilledDiffusionDecoder(mcfg, load_teacher=True)
    model.set_train_mode()

    # 1. Verify exact parameter freezing/unfreezing: blocks 0..7 frozen, blocks 8..11 + layernorm trainable
    assert all(not p.requires_grad for p in model.vae.parameters())
    assert all(not p.requires_grad for p in model.teacher.parameters())
    assert all(not p.requires_grad for p in model.student.embeddings.parameters())
    for i in range(8):
        assert all(not p.requires_grad for p in model.student.encoder.layer[i].parameters()), f"block {i} should be frozen"
    for i in range(8, 12):
        assert all(p.requires_grad for p in model.student.encoder.layer[i].parameters()), f"block {i} should be trainable"
    assert all(p.requires_grad for p in model.student.layernorm.parameters())
    assert all(p.requires_grad for p in model.projector.parameters())

    groups = model.trainable_parameter_groups(cfg["train"])
    assert len(groups) == 3  # unet, adapters+projector, unfrozen student blocks
    assert groups[2]["lr"] == cfg["train"]["lr_student"]

    # 2. Forward + backward on CPU at small 128x128 resolution (fast, exact)
    x = torch.rand(1, 3, 128, 128)
    y = torch.rand(1, 3, 128, 128) * 2 - 1
    loss, parts = model.training_loss(x, y, ["depth"], multires=True)
    assert torch.isfinite(loss)
    assert parts["diffusion"] > 0 and parts["distill"] > 0
    assert torch.isclose(loss.detach(), parts["diffusion"] + mcfg["distill_weight"] * parts["distill"], atol=1e-5)

    loss.backward()
    # Both projector AND unfrozen student blocks 8..11 must receive non-zero grads
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())
    for i in range(8, 12):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.student.encoder.layer[i].parameters())
    # Frozen blocks 0..7, teacher, and vae must have NO grads
    for i in range(8):
        assert all(p.grad is None for p in model.student.encoder.layer[i].parameters())
    assert all(p.grad is None for p in model.teacher.parameters())
    assert all(p.grad is None for p in model.vae.parameters())

    # 3. Save trainable checkpoint and reload WITHOUT teacher (load_teacher=False)
    ckpt_path = tmp_path / "d2_test.pt"
    torch.save({"model": model.trainable_state_dict(), "config": {"model": mcfg}}, ckpt_path)

    model.eval()
    out_with_teacher = model.predict(x, ["segmentation:vkitti2"], steps=1, generator=torch.Generator().manual_seed(9))
    assert out_with_teacher.shape == (1, 3, 128, 128)

    # Reload into a teacher-free inference model and verify identical outputs
    del model
    eval_model = DistilledDiffusionDecoder(mcfg, load_teacher=False)
    assert eval_model.teacher is None
    eval_model.load_trainable_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"])
    eval_model.eval()
    out_no_teacher = eval_model.predict(x, ["segmentation:vkitti2"], steps=1, generator=torch.Generator().manual_seed(9))
    assert torch.allclose(out_with_teacher, out_no_teacher, atol=1e-5)

    # 4. Verify λ=0 control mode works with load_teacher=False during training_loss
    eval_model.distill_weight = 0.0
    eval_model.set_train_mode()
    loss_ctrl, parts_ctrl = eval_model.training_loss(x, y, ["normals"], multires=False)
    assert torch.isfinite(loss_ctrl) and parts_ctrl["distill"].item() == 0.0

    # 5. Verify OOD Cityscapes-19 prompt registration
    ood_prompts = build_canonical_prompts(dcfg["vbench_root"], label_spaces=("nyu40", "vkitti2", "cityscapes19"))
    eval_model.set_task_prompts(ood_prompts)
    eval_model.eval()
    out_cs = eval_model.predict(x, ["segmentation:cityscapes19"], steps=1, generator=torch.Generator().manual_seed(0))
    assert out_cs.shape == (1, 3, 128, 128)
