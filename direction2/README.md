# Direction 2: feature distillation from a large vision model (depth only first)

See `../18_794_Group_4_Project_Proposal.pdf` §3. This uses the same single diffusion decoder
and diffusion loss as Direction 1. The difference is the decoder's visual features: they come
from the small DINOv2 ViT-S/14 student, passed through a trainable projector P(·), and
P(f_s(x)) is trained to match the large frozen ViT-L/14 teacher f_T(x).

```
L = L_diff + λ · L_distill,   L_distill = ‖P(f_s(x)) − LN(f_T(x))‖²   (mean over tokens and dims)
```

| Part | Model | Status | Used at inference |
|---|---|---|---|
| Teacher | `facebook/dinov2-large` (ViT-L/14, 1024-d, 304M) | frozen, no grad | **no** |
| Student | `facebook/dinov2-small` (ViT-S/14, 384-d, 22M) | frozen (figure); `student_trainable_blocks: N` fine-tunes the last N blocks (proposal text) | yes |
| Projector P(·) | MLP 384→1024→1024 (+ optional transformer blocks) | trained by L_diff **and** L_distill | yes |
| Text encoder | `google/flan-t5-base` | frozen, run once | (cached z_t) |
| Target autoencoder | SD2 VAE | frozen | decoder only |
| Diffusion decoder | SD2 UNet + the Direction 1 adapters, fed P(f_s(x)) | fine-tuned | yes |

Design notes:
- **Token alignment.** Teacher and student both use patch size 14 at the same input size,
  476×644, so they produce matching 34×46 patch grids and the distillation loss is per token.
- **Target scale.** Teacher tokens are standardised with LayerNorm, without the learned
  scale and shift, before the MSE. This makes λ independent of the teacher's feature
  scale, and L_distill starts around 1.
- **What reaches the decoder.** P(f_s(x)), in the teacher's 1024-d space, replaces f_s(x).
  It feeds both the spatial input channels and the cross-attention tokens, exactly as in
  Direction 1. Gradients from both losses flow into P.
- **Inference cost** equals Direction 1 plus P. The teacher is not loaded by `evaluate.py`.
- Code is a self-contained copy: `d2/data.py`, `d2/metrics.py` and `d2/engine.py` are
  copied from Direction 1. Nothing in `../direction1` is imported or modified.

## Running (not run yet)

```bash
cd direction2
scripts/train.sh train.max_steps=20 train.eval_every=10 eval.val_limit=8   # smoke test: check max_mem_gb, s/step
scripts/train.sh                                                           # full run
HF_HOME=/mnt/HDD14TB/ahmadanis/hf_cache ../vllm-benchmark/.venv/bin/python evaluate.py \
    --ckpt /mnt/HDD14TB/ahmadanis/dl_project/runs/d2_distill_depth_nyuv2/checkpoints/best.pt
```

The data is the same NYUv2 extraction as Direction 1 (`scripts/prepare_nyuv2.sh`). The
DINOv2-L weights are already in `/mnt/HDD14TB/ahmadanis/hf_cache`.

**Memory:** not measured yet, because the GPU is busy with Direction 1. Batch 16 is a guess:
Direction 1 used 43.9 GB at batch 18, and the teacher adds roughly 1–2 GB. Run the smoke
test before the full run.

## Suggested ablations
- `model.student_trainable_blocks=0` (the figure) vs `2` or `4` (the proposal text: the student is also trained).
- `model.distill_weight`: 0 (P trained by diffusion loss only, the control) vs 0.1, 1, 10.
- `model.projector_blocks=2`: lets P use spatial context, which a per-token MLP cannot.
- Compare with Direction 1 at the same steps and seed. The main question is whether teacher
  supervision on P helps beyond Direction 1's plain f_s(x).
