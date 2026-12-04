"""Direction 2: feature distillation from a large vision model into the unified decoder.

    teacher (train only)  x ─► DINOv2 ViT-L/14 (frozen, no grad) ─► f_T(x) ──────────────┐
                                                                                         ▼
    student               x ─► DINOv2 ViT-S/14 (frozen*) ─► f_s(x) ─► P(·) (trainable) ─► L_distill = ‖P(f_s(x)) − f_T(x)‖²
                                                                         │
                                                                         ▼  (P(f_s(x)) replaces f_s(x) as the decoder's visual input)
    task                  t ─► T5 (frozen) ─► z_t ───────────────► single diffusion decoder (SD2 UNet, fine-tuned) ─► L_diff
    target                y ─► SD VAE (frozen) ─► noisy latent ──┘

    L = L_diff + λ · L_distill

The decoder is wired exactly as in Direction 1 (spatial concat to the UNet input + cross-
attention tokens) but its visual features are the projected student features, which live
in the teacher's 1024-d space. The teacher runs only during training, so inference costs
the same as Direction 1 plus the small projector.

* The proposal figure keeps the student frozen (only P learns). ``student_trainable_blocks``
  unfreezes the student's last N transformer blocks, as described in the proposal text.
"""

import random

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from torch import nn
from transformers import AutoTokenizer, Dinov2Model, T5EncoderModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def multires_noise(shape, generator=None, device=None, levels: int = 6, discount: float = 0.6):
    """Pyramid noise (as in Marigold) so low frequencies get corrupted too; unit variance."""
    batch, channels, height, width = shape
    noise = torch.randn(shape, generator=generator, device=device)
    for level in range(1, levels):
        factor = (random.random() * 2 + 2) ** level
        h, w = max(1, int(height / factor)), max(1, int(width / factor))
        if h == 1 and w == 1:
            break
        coarse = torch.randn((batch, channels, h, w), generator=generator, device=device)
        noise = noise + F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False) * discount**level
    return noise / noise.std()


class Projector(nn.Module):
    """P(·): student tokens -> teacher feature space. MLP, optionally followed by transformer blocks."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, blocks: int = 0, heads: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(out_dim, heads, dim_feedforward=4 * out_dim, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(blocks)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.mlp(tokens)
        for block in self.blocks:
            x = block(x)
        return x


class DistilledDiffusionDecoder(nn.Module):
    def __init__(self, cfg: dict, *, load_teacher: bool = True):
        super().__init__()
        self.cfg = cfg
        sd = cfg["diffusion"]
        self.weight_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.get("weight_dtype", "bf16")]

        # Frozen target autoencoder.
        self.vae = AutoencoderKL.from_pretrained(sd, subfolder="vae", torch_dtype=self.weight_dtype)
        self.vae.requires_grad_(False).eval()
        self.latent_scale = self.vae.config.scaling_factor

        # Student backbone: frozen (0), last N blocks fine-tuned (N > 0), or all blocks (-1).
        self.student_trainable_blocks = int(cfg.get("student_trainable_blocks", 0))
        student_dtype = torch.float32 if self.student_trainable_blocks != 0 else self.weight_dtype
        self.student = Dinov2Model.from_pretrained(cfg["student"], torch_dtype=student_dtype)
        self.student.requires_grad_(False).eval()
        if self.student_trainable_blocks != 0:
            layers = self.student.encoder.layer
            blocks = layers if self.student_trainable_blocks < 0 else layers[-self.student_trainable_blocks:]
            for block in blocks:
                block.requires_grad_(True)
            self.student.layernorm.requires_grad_(True)

        # Teacher: frozen, training only (skipped for evaluation or λ=0 control to save memory).
        self.teacher = None
        if load_teacher:
            self.teacher = Dinov2Model.from_pretrained(cfg["teacher"], torch_dtype=self.weight_dtype)
            self.teacher.requires_grad_(False).eval()
            if self.teacher.config.patch_size != self.student.config.patch_size:
                raise ValueError("Teacher and student must share a patch size so their token grids align")
        teacher_dim = cfg.get("teacher_dim") or (self.teacher.config.hidden_size if self.teacher is not None else None)
        if teacher_dim is None:
            raise ValueError("Specify model.teacher_dim in config when load_teacher=False")
        cfg["teacher_dim"] = int(teacher_dim)  # stored in checkpoints so evaluation can skip the teacher

        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self._encode_tasks(cfg["text"], cfg["task_prompts"])

        # P(·): student (384-d) -> teacher (1024-d) space.
        self.projector = Projector(self.student.config.hidden_size, teacher_dim,
                                   hidden=int(cfg.get("projector_hidden", 1024)),
                                   blocks=int(cfg.get("projector_blocks", 0)))

        # Fine-tuned decoder: SD2 UNet with a widened input conv.
        self.unet = UNet2DConditionModel.from_pretrained(sd, subfolder="unet")
        latent_channels = self.unet.config.in_channels
        extra = int(cfg.get("spatial_channels", 16))
        old = self.unet.conv_in
        conv_in = nn.Conv2d(latent_channels + extra, old.out_channels, old.kernel_size, old.stride, old.padding)
        with torch.no_grad():
            conv_in.weight.zero_()
            conv_in.weight[:, :latent_channels].copy_(old.weight)
            conv_in.bias.copy_(old.bias)
        self.unet.conv_in = conv_in
        self.unet.register_to_config(in_channels=latent_channels + extra)
        self.latent_channels = latent_channels

        # Adapters from P(f_s(x)) (teacher-dim) and z_t into the UNet.
        ctx_dim = self.unet.config.cross_attention_dim
        self.spatial_adapter = nn.Sequential(
            nn.Conv2d(teacher_dim, 256, 1), nn.SiLU(), nn.Conv2d(256, extra, 3, padding=1),
        )
        self.visual_tokens = nn.Sequential(nn.Linear(teacher_dim, ctx_dim), nn.LayerNorm(ctx_dim))
        self.task_tokens = nn.Sequential(nn.Linear(self.task_embeds.shape[-1], ctx_dim), nn.LayerNorm(ctx_dim))
        self.dino_tokens_in_xattn = bool(cfg.get("dino_tokens_in_xattn", True))

        self.noise_scheduler = DDPMScheduler.from_pretrained(sd, subfolder="scheduler")
        self.prediction_type = cfg.get("prediction_type") or self.noise_scheduler.config.prediction_type
        self.noise_scheduler.register_to_config(prediction_type=self.prediction_type)
        self.distill_weight = float(cfg.get("distill_weight", 1.0))
        self.distill_cls = bool(cfg.get("distill_cls", True))

    # ------------------------------------------------------------------ conditioning
    @torch.no_grad()
    def _encode_tasks(self, text_model: str, prompts: dict[str, str]) -> None:
        """Run the frozen T5 once on CPU and keep only the per-task embeddings (z_t)."""
        tokenizer = AutoTokenizer.from_pretrained(text_model)
        encoder = T5EncoderModel.from_pretrained(text_model).eval()
        batch = tokenizer(list(prompts.values()), padding=True, truncation=True, max_length=512, return_tensors="pt")
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].bool()
        self.task_names = list(prompts)
        self.register_buffer("task_embeds", hidden * mask[..., None])
        self.register_buffer("task_mask", mask)
        del encoder

    @torch.no_grad()
    def set_task_prompts(self, prompts: dict[str, str]) -> None:
        """Re-encode task prompts on CPU (useful for evaluating unseen label spaces like Cityscapes/ADE20K)."""
        device = self.task_embeds.device
        tokenizer = AutoTokenizer.from_pretrained(self.cfg["text"])
        encoder = T5EncoderModel.from_pretrained(self.cfg["text"]).eval()
        batch = tokenizer(list(prompts.values()), padding=True, truncation=True, max_length=512, return_tensors="pt")
        hidden = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].bool()
        self.task_names = list(prompts)
        self.task_embeds = (hidden * mask[..., None]).to(device)
        self.task_mask = mask.to(device)
        del encoder

    def task_ids(self, tasks: list[str]) -> torch.Tensor:
        return torch.tensor([self.task_names.index(t) for t in tasks], device=self.task_embeds.device)

    def _vit_tokens(self, vit: Dinov2Model, image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """image (B,3,H,W) in [0,1] -> ViT tokens (B, 1+R+N, C) and the patch grid size."""
        patch = vit.config.patch_size
        scale = float(self.cfg.get("dino_scale", 1.0))
        h = max(patch, round(image.shape[-2] * scale / patch) * patch)
        w = max(patch, round(image.shape[-1] * scale / patch) * patch)
        x = F.interpolate(image, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)
        x = ((x - self.pixel_mean) / self.pixel_std).to(next(vit.parameters()).dtype)
        return vit(pixel_values=x).last_hidden_state, (h // patch, w // patch)

    def student_features(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """P(f_s(x)): projected student tokens (B, 1+N, teacher_dim) and the patch grid size."""
        with torch.set_grad_enabled(bool(self.student_trainable_blocks) and torch.is_grad_enabled()):
            tokens, grid = self._vit_tokens(self.student, image)
        return self.projector(tokens.float()), grid

    @torch.no_grad()
    def teacher_features(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """f_T(x): frozen teacher tokens (B, 1+N, teacher_dim)."""
        return self._vit_tokens(self.teacher, image)

    def condition(self, tokens: torch.Tensor, grid_hw: tuple[int, int], tasks: list[str], latent_hw: tuple[int, int]):
        gh, gw = grid_hw
        num_registers = tokens.shape[1] - 1 - gh * gw
        grid = tokens[:, 1 + num_registers:].transpose(1, 2).reshape(tokens.shape[0], -1, gh, gw)
        spatial = F.interpolate(self.spatial_adapter(grid), size=latent_hw, mode="bilinear", align_corners=False)

        ids = self.task_ids(tasks)
        context = [self.task_tokens(self.task_embeds[ids])]
        mask = [self.task_mask[ids]]
        if self.dino_tokens_in_xattn:
            context.insert(0, self.visual_tokens(tokens))
            mask.insert(0, torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device))
        return spatial, torch.cat(context, 1), torch.cat(mask, 1)

    def denoise(self, noisy, t, spatial, context, mask):
        return self.unet(torch.cat([noisy, spatial.to(noisy.dtype)], 1), t,
                         encoder_hidden_states=context, encoder_attention_mask=mask).sample

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def encode_target(self, target: torch.Tensor) -> torch.Tensor:
        """target (B,3,H,W) in [-1,1] -> scaled VAE latent."""
        return self.vae.encode(target.to(self.weight_dtype)).latent_dist.mean.float() * self.latent_scale

    def distill_loss(self, projected: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        """‖P(f_s(x)) − f_T(x)‖² per token, averaged; teacher tokens are LayerNorm-standardised
        (no affine) so the target has unit scale per token regardless of the teacher's norm."""
        if projected.shape != teacher.shape:
            raise ValueError(f"Student {tuple(projected.shape)} and teacher {tuple(teacher.shape)} tokens do not align")
        target = F.layer_norm(teacher.float(), teacher.shape[-1:])
        if not self.distill_cls:
            projected, target = projected[:, 1:], target[:, 1:]
        return F.mse_loss(projected.float(), target)

    def training_loss(self, image, target, tasks, *, multires: bool = True) -> tuple[torch.Tensor, dict]:
        """L = L_diff + λ L_distill; returns the total and its detached parts for logging."""
        latents = self.encode_target(target)
        projected, grid = self.student_features(image)
        spatial, context, mask = self.condition(projected, grid, tasks, latents.shape[-2:])

        if multires:
            noise = multires_noise(latents.shape, device=latents.device,
                                   levels=int(self.cfg.get("multires_levels", 6)),
                                   discount=float(self.cfg.get("multires_discount", 0.6)))
        else:
            noise = torch.randn_like(latents)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device)
        noisy = self.noise_scheduler.add_noise(latents, noise, t)
        pred = self.denoise(noisy, t, spatial, context, mask)
        goal = noise if self.prediction_type == "epsilon" else self.noise_scheduler.get_velocity(latents, noise, t)
        diffusion = F.mse_loss(pred.float(), goal.float())

        if self.distill_weight > 0.0:
            if self.teacher is None:
                raise RuntimeError("Teacher must be loaded when distill_weight > 0")
            teacher, _ = self.teacher_features(image)
            distill = self.distill_loss(projected, teacher)
            total = diffusion + self.distill_weight * distill
        else:
            distill = torch.zeros((), device=diffusion.device, dtype=diffusion.dtype)
            total = diffusion
        return total, {"diffusion": diffusion.detach(), "distill": distill.detach()}

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, image, tasks, *, steps: int = 20, ensemble: int = 1, generator=None,
                timestep_spacing: str = "trailing") -> torch.Tensor:
        """Returns the decoded task output (B,3,H,W) in [-1,1], averaged over ``ensemble`` samples.
        Uses only student + P; the teacher is not needed."""
        height, width = image.shape[-2:]
        latent_hw = (height // 8, width // 8)
        projected, grid = self.student_features(image)
        spatial, context, mask = self.condition(projected, grid, tasks, latent_hw)
        scheduler = DDIMScheduler.from_config(self.noise_scheduler.config, timestep_spacing=timestep_spacing)
        scheduler.set_timesteps(steps, device=image.device)
        outputs = []
        for _ in range(ensemble):
            latents = torch.randn((image.shape[0], self.latent_channels, *latent_hw),
                                  generator=generator, device=image.device)
            for t in scheduler.timesteps:
                with torch.autocast("cuda", dtype=self.weight_dtype, enabled=image.is_cuda):
                    pred = self.denoise(latents, t, spatial, context, mask)
                latents = scheduler.step(pred.float(), t, latents).prev_sample
            decoded = self.vae.decode((latents / self.latent_scale).to(self.weight_dtype)).sample.float()
            outputs.append(decoded.clamp(-1, 1))
        return torch.stack(outputs).mean(0)

    @staticmethod
    def to_relative_depth(output: torch.Tensor) -> torch.Tensor:
        """Decoded (B,3,H,W) in [-1,1] -> (B,H,W) affine-invariant depth in [0,1] (near = 0)."""
        return (output.mean(1) + 1) / 2

    # ------------------------------------------------------------------ training plumbing
    @property
    def frozen_prefixes(self) -> tuple[str, ...]:
        frozen = ("vae.", "teacher.")
        return frozen if self.student_trainable_blocks else frozen + ("student.",)

    def set_train_mode(self) -> None:
        self.train()
        for module in (self.vae, self.student, self.teacher):
            if module is not None:
                module.eval()

    def trainable_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.frozen_prefixes)}

    def load_trainable_state_dict(self, state: dict) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith(self.frozen_prefixes)]
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")

    def trainable_parameter_groups(self, tcfg: dict) -> list[dict]:
        wd = tcfg.get("weight_decay", 0.0)
        adapters = [p for m in (self.projector, self.spatial_adapter, self.visual_tokens, self.task_tokens)
                    for p in m.parameters()]
        groups = [
            {"params": list(self.unet.parameters()), "lr": tcfg["lr_unet"], "weight_decay": wd},
            {"params": adapters, "lr": tcfg["lr_adapters"], "weight_decay": wd},
        ]
        student = [p for p in self.student.parameters() if p.requires_grad]
        if student:
            groups.append({"params": student, "lr": tcfg.get("lr_student", 1e-5), "weight_decay": wd})
        return groups
