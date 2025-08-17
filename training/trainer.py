import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from .loss_func import perceptual_loss
from typing import Any, Iterable
from .checkpoint import save_checkpoint


class EfficientTrainer:
    def __init__(self, model, dataloader, optimizer, device, config):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.scaler = GradScaler(enabled=(device.type == "cuda"))
        # Optional scheduler
        self.scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=getattr(getattr(config, "training", {}), "t_max", 100),
                eta_min=getattr(getattr(config, "training", {}), "eta_min", 1e-6),
            )
            if hasattr(config, "training")
            else None
        )
        # Gradient clipping and accumulation
        self.max_grad_norm = getattr(getattr(config, "training", object()), "max_grad_norm", 1.0)
        self.grad_accum_steps = getattr(getattr(config, "training", object()), "grad_accum_steps", 1)
        self._accum_count = 0

    # ------------------------------- helpers -------------------------------
    def _to_device(self, x: Any):
        if isinstance(x, torch.Tensor):
            return x.to(self.device, non_blocking=True)
        if isinstance(x, dict):
            return {k: self._to_device(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(self._to_device(v) for v in x)
        return x

    def _sample_timesteps(self, batch_size: int) -> torch.Tensor:
        strategy = self.config.training.get("timestep_sampling", "uniform")
        importance_power = self.config.sampling.get("importance_power", 1.0) if hasattr(self.config, 'sampling') else 1.0
        T = self.config.diffusion["timesteps"]
        if strategy == "uniform":
            return torch.randint(0, T, (batch_size,), device=self.device)
        # importance: p(t) ∝ (1-ᾱ_t)^p
        beta = self.model.snn_swarm.backbone.beta.to(self.device)
        alpha = 1 - beta
        alphabar = torch.cumprod(alpha, dim=0)
        weights = (1 - alphabar).pow(importance_power)
        probs = weights / weights.sum()
        return torch.multinomial(probs, batch_size, replacement=True)

    def diffuse(self, x: torch.Tensor, t: int):
        """Apply forward diffusion at timestep t (scalar). Supports x: [B, 3, T, H, W]."""
        beta_schedule = self.model.snn_swarm.blocks[0].beta.to(x.device)
        beta_t = beta_schedule[t]  # scalar tensor
        noise = torch.randn_like(x)
        noisy = torch.sqrt(1 - beta_t) * x + torch.sqrt(beta_t) * noise
        return noisy, noise, t

    # ------------------------------- training ------------------------------
    def train_step(self, batch: dict):
        # Move whole batch to device; expect dict with text/images/audio/videos
        batch = self._to_device(batch)
        # reset energy counters per batch for normalized stats
        if hasattr(self.model, 'energy'):
            self.model.energy = {k: 0.0 for k in self.model.energy.keys()}
        B = batch["videos"].size(0)
        t_batch = self._sample_timesteps(B)
        with autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
            diff_loss = self.model.diffusion_loss(batch, t_batch)
            with torch.no_grad():
                rec_video = self.model.video_dec(self.model.video_enc(batch["videos"]))
            rec_loss = nn.MSELoss()(rec_video, batch["videos"]) * 0.1
            p_loss = perceptual_loss(rec_video, batch["videos"]) * 0.1
            loss = (diff_loss + rec_loss + p_loss) / max(int(self.grad_accum_steps), 1)

        if self._accum_count % max(int(self.grad_accum_steps), 1) == 0:
            self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        stepped = False
        if (self._accum_count + 1) % max(int(self.grad_accum_steps), 1) == 0:
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()
            stepped = True
        self._accum_count += 1
        return {
            "loss": float((loss * max(int(self.grad_accum_steps), 1)).detach().item()),
            "diff_loss": float(diff_loss.detach().item()),
            "rec_loss": float(rec_loss.detach().item()),
            "p_loss": float(p_loss.detach().item()),
            "t0": int(t_batch[0].item()),
            "stepped": stepped,
        }

    def train(self, epochs: int):
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            total_rec = 0.0
            total_p = 0.0
            total_diff = 0.0
            n = 0
            for batch in self.dataloader:
                stats = self.train_step(batch)
                total_loss += stats["loss"]
                total_diff += stats["diff_loss"]
                total_rec += stats["rec_loss"]
                total_p += stats["p_loss"]
                n += 1
            # Save checkpoint end of epoch
            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "config": self.config.config if hasattr(self.config, "config") else {},
                },
                checkpoint_dir="checkpoints",
                step=epoch + 1,
                max_keep=5,
            )
            # Flush remaining grads if accumulation not aligned with epoch length
            if self._accum_count % max(int(self.grad_accum_steps), 1) != 0:
                if self.max_grad_norm is not None and self.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
                self._accum_count = 0

            avg_loss = total_loss / max(n, 1)
            avg_rec = total_rec / max(n, 1)
            avg_p = total_p / max(n, 1)
            avg_diff = total_diff / max(n, 1)
            print(f"Epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | diff: {avg_diff:.4f} | rec: {avg_rec:.4f} | p: {avg_p:.4f} | EMA: {getattr(self.model, 'use_ema', False)} | MACs(epoch): {self.model.energy['macs']:.2e}")