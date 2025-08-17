import torch
import torch.nn as nn
from .snn_diffusion import SNNDiffusionBlock, SNNDiffusionBackbone, SNNAdapter, timestep_embedding
from typing import Literal, Optional
import math
from torch.utils.checkpoint import checkpoint

class CrossModalBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4*dim),
            nn.GELU(),
            nn.Linear(4*dim, dim)
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
    def forward(self, q, k, v, key_padding_mask=None):
        attn_out, _ = self.attn(self.ln1(q), self.ln1(k), self.ln1(v), key_padding_mask=key_padding_mask)
        x = q + attn_out
        x = x + self.ff(self.ln2(x))
        return x

class ModalityFusion(nn.Module):
    """Cross-attention fusion: project each modality then iteratively refine a shared latent."""
    def __init__(self, text_dim, img_dim, audio_dim, video_dim, hidden_dim=512, heads=8, layers=2, cross_attn=True):
        super().__init__()
        self.cross_attn = cross_attn
        self.proj_text = nn.Linear(text_dim, hidden_dim)
        self.proj_img = nn.Linear(img_dim, hidden_dim)
        self.proj_audio = nn.Linear(audio_dim, hidden_dim)
        self.proj_video = nn.Linear(video_dim, hidden_dim)
        self.latent_tokens = nn.Parameter(torch.randn(8, hidden_dim))  # 8 latent aggregation tokens
        if cross_attn:
            self.blocks = nn.ModuleList([CrossModalBlock(hidden_dim, heads) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(hidden_dim)

    def forward(self, text, img, audio, video):
        def to_seq(x):
            return x.unsqueeze(1) if x.dim()==2 else x
        text, img, audio, video = map(to_seq, (text, img, audio, video))
        pt = self.proj_text(text)
        pi = self.proj_img(img)
        pa = self.proj_audio(audio)
        pv = self.proj_video(video)
        concat = torch.cat([pt, pi, pa, pv], dim=1)  # [B, S, H]
        if not self.cross_attn:
            return concat
        B = concat.size(0)
        latents = self.latent_tokens.unsqueeze(0).expand(B, -1, -1)
        for blk in self.blocks:
            latents = checkpoint(lambda q,k,v: blk(q,k,v), latents, concat, concat) if torch.is_grad_enabled() else blk(latents, concat, concat)
        fused = torch.cat([latents, concat], dim=1)
        return self.out_ln(fused)

class SNNSwarm(nn.Module):
    def __init__(
        self,
        input_dim,
        num_instances: int = 42,
        timesteps: int = 1000,
        adapter_rank: int = 8,
        use_film: bool = True,
        beta_schedule: Literal["linear", "cosine"] = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        cosine_s: float = 0.008,
        threshold: float = 0.5,
        tau: float = 0.25,
    ):
        super().__init__()
        self.num_instances = num_instances
        # Shared backbone
        self.backbone = SNNDiffusionBackbone(
            input_dim=input_dim,
            timesteps=timesteps,
            threshold=threshold,
            tau=tau,
            beta_schedule=beta_schedule,
            beta_start=beta_start,
            beta_end=beta_end,
            cosine_s=cosine_s,
        )
        # Per-expert adapters
        self.adapters = nn.ModuleList([
            SNNAdapter(hidden_dim=input_dim, rank=adapter_rank, use_film=use_film)
            for _ in range(num_instances)
        ])
        
    def forward(self, x, weights, t, return_all: bool = False):
        """x: [B, D] clean latent; t: int or tensor of shape [B]
        Args:
            weights: [B, E] gating distribution (sparse top-k)
            return_all: if True, also return stacked per-expert outputs [B,E,D] pre-aggregation
        Returns:
            aggregated: [B,D] (and optionally per_expert [B,E,D])
        """
        if isinstance(t, int):
            t_tensor = torch.full((x.size(0),), t, device=x.device, dtype=torch.long)
        else:
            t_tensor = t.to(x.device)
        # forward diffuse per-sample (vectorized approximation uses first t for all if scalar provided)
        noisy_list = []
        for i_b, tb in enumerate(t_tensor.tolist()):
            noisy_list.append(self.backbone.forward_diffusion(x[i_b:i_b+1], tb))
        noisy = torch.cat(noisy_list, dim=0)
        t_emb = timestep_embedding(t_tensor, x.size(-1))  # [B, D]
        outputs = []  # weighted outputs for aggregation
        raw_outputs = []  # unweighted expert outputs if requested
        total_spikes = 0.0
        for i, adapter in enumerate(self.adapters):
            expert_weight = weights[:, i].unsqueeze(1)
            def run_adapter(noisy_in, adpt):
                return self.backbone.reverse_with_adapter(noisy_in, adpt, t_emb=t_emb)
            if torch.is_grad_enabled():
                spk_out = checkpoint(run_adapter, noisy, adapter)
            else:
                spk_out = run_adapter(noisy, adapter)
            if hasattr(spk_out, '_spike_count'):
                total_spikes += spk_out._spike_count
            if return_all:
                raw_outputs.append(spk_out.unsqueeze(1))
            outputs.append(expert_weight * spk_out)
        out = torch.stack(outputs, dim=1).sum(dim=1)
        out._total_spikes = total_spikes
        if return_all:
            per_expert = torch.cat(raw_outputs, dim=1)  # [B,E,D]
            return out, per_expert
        return out

class EMAWrapper:
    def __init__(self, module: nn.Module, decay: float):
        self.module = module
        self.decay = decay
        self.shadow = {k: p.detach().clone() for k,p in module.state_dict().items() if p.dtype.is_floating_point}
    @torch.no_grad()
    def update(self):
        if self.decay <= 0: return
        for k, p in self.module.state_dict().items():
            if p.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(p.detach(), alpha=1-self.decay)
    @torch.no_grad()
    def apply_to(self, module: nn.Module):
        for k, p in module.state_dict().items():
            if k in self.shadow:
                p.copy_(self.shadow[k])