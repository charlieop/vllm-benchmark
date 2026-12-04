# Direction 1: unified task-conditioned diffusion decoder (depth only first)

See `../18_794_Group_4_Project_Proposal.pdf` §3. One decoder learns `p(y | x, t)`. Here `x`
is the RGB image, `t` is the task prompt and `y` is the task output rendered as an image.
The first milestone uses only `t = "depth"` on NYUv2.

```
RGB x ─► DINOv2 ViT-S/14 (frozen) ─► f_s(x) ─┬─► 1x1/3x3 conv adapter ─► upsample ─► concat ─┐
                                              └─► Linear+LN ─► tokens ─┐                       │
"depth" ─► Flan-T5-base (frozen) ─► z_t ──────► Linear+LN ─► tokens ──┴─► cross-attn ──► SD2 UNet (fine-tuned)
depth y ─► normalise to [-1,1] ─► SD VAE (frozen) ─► latent ─► + noise ──────────────────────┘      │
                                                         L_diff = ‖v̂ − v‖²  (v-prediction) ◄────────┘
```

| Part | Model | Status | Params |
|---|---|---|---|
| Vision backbone | `facebook/dinov2-small` | frozen | 22M |
| Text encoder | `google/flan-t5-base` | frozen; runs once on CPU, then only `z_t` is kept | 110M (not on GPU) |
| Target autoencoder | SD2 VAE | frozen | 84M |
| Diffusion decoder | SD2 UNet (`sd2-community/stable-diffusion-2`, 768-v) | **fine-tuned** | 866M |
| Adapters | spatial conv, visual-token and task-token projections | trained | ~1.2M |

Design notes:
- **Two ways the image enters the decoder.** Cross-attention alone gives no pixel
  alignment, and dense prediction needs it. So DINOv2 patch features are projected to 16
  channels, upsampled to the 60×80 latent grid and concatenated to the noisy latent, as in
  Marigold. The same features, together with the T5 task tokens, also form the
  cross-attention context. The new `conv_in` channels are zero-initialised, so training
  starts from the pretrained UNet.
- **Task-agnostic targets.** Every target is a 3-channel image in [-1, 1] that the VAE
  encodes. For depth, the filled depth map is normalised per image by its 2nd and 98th
  percentiles, giving affine-invariant depth with near = −1. Adding segmentation later
  needs only a colour-coded target, a new entry in `task_prompts`, and a dataset that
  emits `task="segmentation"`.
- **Evaluation.** Uses the Eigen crop on raw sensor depth, with depth between 1e-3 and
  10 m. Each prediction is aligned to the ground truth by per-image least-squares
  scale + shift. Metrics: AbsRel, δ1–δ3, RMSE, MAE. The protocol matches the
  `*_depthspace` numbers from the zero-shot Qwen baseline in `vllm-benchmark`.
- **Validation.** 10% of the *train scenes* are held out to pick the best checkpoint.
  The test split is only used by `evaluate.py`.

## Running (not run yet)

```bash
cd direction1
scripts/prepare_nyuv2.sh                 # extracts ../data/nyu_labeled_extracted.tar → /mnt/HDD14TB/.../nyuv2 (~1.1 GB)
scripts/train.sh train.max_steps=20 train.eval_every=10 eval.val_limit=8   # smoke test: check max_mem_gb, s/step
scripts/train.sh                         # full run
HF_HOME=/mnt/HDD14TB/ahmadanis/hf_cache ../vllm-benchmark/.venv/bin/python evaluate.py \
    --ckpt /mnt/HDD14TB/ahmadanis/dl_project/runs/d1_depth_nyuv2/checkpoints/best.pt --ensemble 5
```

Any config key can be overridden on the command line as `section.key=value`.
The code uses the existing `vllm-benchmark/.venv` (torch 2.14, diffusers 0.41, transformers 5.17).

**Disk:** `/` has about 7 GB free, so the HF cache (about 5 GB of weights), the data, and
the checkpoints (about 3.5 GB each, with `best.pt` and `last.pt` kept) all go to
`/mnt/HDD14TB`.

## A6000 (48 GB) budget, measured

Peak `torch.cuda.max_memory_reserved` for one full step (forward, backward, AdamW) at 480×640:

| Micro-batch | Grad checkpointing | Peak VRAM | fwd+bwd |
|---|---|---|---|
| 8 | on | 18.1 GB | 0.95 s |
| 24 | on | 32.4 GB | 2.69 s |
| 36 | on | 44.1 GB | 4.05 s (40 → OOM) |
| 8 | off | 28.0 GB | 0.84 s |
| 16 | off | 37.5 GB | 1.59 s |
| **18** | **off** | **43.9 GB** | **1.80 s** (default) |

The fixed cost is about 14 GB: UNet fp32 weights and gradients plus AdamW state. Each extra
sample adds about 0.6 GB with checkpointing and about 1.6 GB without it. Both settings come to
about 0.1 s per sample, so checkpointing only pays off when you need an effective batch above 18
without accumulating gradients. The default of 5k steps should take about 3 h including validation.
If the GPU is shared, `train.batch_size=8` (28 GB) or `train.gradient_checkpointing=true` (18 GB at bs 8)
are the fallbacks.

## TODO (future work)

- [ ] **Ablation without DINOv2 cross-attention tokens.** Run with `model.dino_tokens_in_xattn=false`, so DINOv2 enters only through the spatial input channels and cross-attention sees only z_t. This matches the proposal figure exactly and is cheaper. Compare with the default run.
- [ ] **RAE-style latent space.** Replace the SD VAE with a Representation Autoencoder: frozen DINOv2 as the encoder plus a trained pixel decoder, with diffusion in DINO feature space instead of VAE latents.
- [ ] **Newer diffusion backbone.** Survey current, more efficient diffusion and flow models (DiT / MMDiT / flow-matching families, distilled few-step models) and replace SD2 (2022, 866M UNet, ε/v-prediction) with something stronger or cheaper.
- [ ] **Train on synthetic data (Hypersim / Virtual KITTI 2), evaluate zero-shot.** *(VKITTI2 run queued: `scripts/queue_vkitti.sh`, `configs/depth_vkitti2.yaml`, `train_vkitti.py`, `evaluate_zeroshot.py`; Hypersim still to do.)* The current NYU result is in-domain: we train on NYU and test on NYU's held-out scenes. Marigold and the Qwen-Image baseline are zero-shot. For a fair comparison, train on Hypersim (~54k indoor renders; dense depth with no sensor holes) and/or Virtual KITTI 2 (~21k outdoor driving frames), as Marigold does, then test on NYUv2, plus DIODE / ScanNet / KITTI, without any NYU training. Both datasets are already in the proposal (Table 1). Mixing them also gives the multi-task data needed later, since both have segmentation labels.
- [x] **Multi-task ablations: sequential vs uniform in batch** *(done 2026-10-15; runs `d1_mt_sequential`, `d1_mt_uniform`. NYU test, 654 images: sequential = depth AbsRel 0.321 (collapsed from 0.061) / seg mIoU 0.402; uniform = depth AbsRel 0.059 / seg mIoU 0.424. Uniform beats both single-task results; sequential forgets depth within 500 steps and outputs segmentation for the "depth" prompt. Code: `scripts/queue_multitask.sh`, `train_multitask.py`, `configs/multitask_nyuv2.yaml`)*. Both tasks use the same decoder and the same diffusion loss; only the T5 prompt (`"depth"` / `"segment"`) and the RGB target (grey depth / NYUv2-40 class colours) differ. (1) Sequential: start from the depth-only checkpoint, then train segmentation only for 4000 steps. Depth is scored throughout to measure forgetting. (2) Uniform in batch: train depth + segmentation together from SD2, with 11 + 11 samples in every batch for 8000 steps, giving the same number of samples per task. Segmentation labels: Gupta et al. NYUv2-40 (`scripts/make_seg_nyuv2.py`), decoded by nearest palette colour and scored by mIoU.
- [ ] **Referring segmentation: `segment <object name>`.** Prompt T5 with `"segment chair"`, `"segment table"`, … and train the decoder to output a binary mask (white = that class, black = everything else). The dataset can be built from the existing NYUv2-40 labels: for each image, sample one class present in it (optionally weighted toward rarer classes), render its mask, and pair it with the prompt. Add negatives (absent classes → all-black mask) so the model learns to say "not here". Metrics: per-class IoU, plus mIoU over prompts. This tests whether the text conditioning really generalises (open vocabulary via T5), unlike a fixed set of task tokens.
