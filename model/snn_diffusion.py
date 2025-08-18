import torch
from snntorch import surrogate, spikegen
import torch.nn as nn
import math
from typing import Literal, Optional

def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings.

    Args:
        t: int64 tensor of shape [B]
        dim: embedding dimension
        max_period: controls minimum frequency of the embeddings
    Returns:
        [B, dim] float tensor
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, device=t.device, dtype=torch.float32) / half
    )  # [half]
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # [B, half]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0,1))
    return emb

class SNNDiffusionBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        timesteps: int = 1000,
        threshold: float = 0.5,
        tau: float = 0.25,
        beta_schedule: Literal["linear", "cosine"] = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        cosine_s: float = 0.008,
    ):
        super().__init__()
        self.spike_grad = surrogate.fast_sigmoid()
        self.fc = nn.Linear(input_dim, input_dim)
        self.beta = self._make_beta_schedule(
            timesteps, beta_schedule, beta_start, beta_end, cosine_s
        )  # [T]
        self.threshold = threshold
        self.tau = tau  # temperature for surrogate spike probability
        
    @staticmethod
    def _make_beta_schedule(
        T: int,
        schedule: str,
        beta_start: float,
        beta_end: float,
        cosine_s: float,
    ) -> torch.Tensor:
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, T)
        # cosine schedule per Nichol & Dhariwal
        def f(t):
            return math.cos(((t / T + cosine_s) / (1 + cosine_s)) * math.pi / 2) ** 2
        alphas_bar = torch.tensor([f(t) for t in range(T + 1)], dtype=torch.float32)
        betas = []
        for t in range(1, T + 1):
            a_bar_t = alphas_bar[t]
            a_bar_prev = alphas_bar[t - 1]
            beta_t = 1 - (a_bar_t / a_bar_prev)
            betas.append(min(0.999, max(1e-8, float(beta_t))))
        return torch.tensor(betas, dtype=torch.float32)
        
    def forward_diffusion(self, x, t: int):
        sqrt_alpha = torch.sqrt(1 - self.beta[t])
        noise = torch.randn_like(x)
        return sqrt_alpha * x + torch.sqrt(self.beta[t]) * noise
    
    def reverse_diffusion(self, spk_in, t: int):
        """Differentiable reverse step using surrogate spikes.
        Returns a continuous spike proxy in [0,1] with STE for gradients.
        """
        mem = self.fc(spk_in.float())  # membrane / logits
        x = (mem - self.threshold) / self.tau
        # Hard forward, soft backward (straight-through estimator)
        hard = (x > 0).float()
        soft = torch.sigmoid(x)
        spk_out = hard + (soft - soft.detach())
        return spk_out, mem

# ------------------------------
# Shared-backbone + per-expert adapters
# ------------------------------

class SNNAdapter(nn.Module):
    """Per-expert lightweight adapter: LoRA(+FiLM) on top of a shared backbone.

    LoRA: x @ A @ B (rank r) added to the shared linear output.
    FiLM: gamma * h + beta modulation per feature (optional).
    """
    def __init__(self, hidden_dim: int, rank: int = 8, use_film: bool = True, lora_scale: float = 1.0):
        super().__init__()
        self.rank = rank
        self.use_film = use_film
        self.lora_A = nn.Parameter(torch.zeros(hidden_dim, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, hidden_dim))
        # Initialize LoRA A/B with small values
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.lora_scale = lora_scale / max(1, rank)
        # time conditioning projection
        self.time_linear = nn.Linear(hidden_dim, hidden_dim)
        if use_film:
            self.gamma = nn.Parameter(torch.ones(hidden_dim))
            self.beta = nn.Parameter(torch.zeros(hidden_dim))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def apply(self, x: torch.Tensor, base_h: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply adapter to base hidden state.
        Args:
            x: input to the shared linear (for LoRA path) [B, D]
            base_h: result of shared linear [B, D]
        Returns:
            adapted hidden [B, D]
        """
        # LoRA path: x @ A @ B
        lora_delta = x @ self.lora_A @ self.lora_B
        h = base_h + self.lora_scale * lora_delta
        if t_emb is not None:
            h = h + self.time_linear(t_emb)
        if self.use_film:
            h = h * self.gamma + self.beta
        return h

class SNNDiffusionBackbone(nn.Module):
    """Shared diffusion + spiking backbone. Experts specialize via SNNAdapter.
    """
    def __init__(
        self,
        input_dim: int,
        timesteps: int = 1000,
        threshold: float = 0.5,
        tau: float = 0.25,
        beta_schedule: Literal["linear", "cosine"] = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        cosine_s: float = 0.008,
    ):
        super().__init__()
        self.spike_grad = surrogate.fast_sigmoid()
        self.fc = nn.Linear(input_dim, input_dim)
        self.time_proj = nn.Linear(input_dim, input_dim)
        self.beta = SNNDiffusionBlock._make_beta_schedule(
            timesteps, beta_schedule, beta_start, beta_end, cosine_s
        )  # [T]
        self.register_parameter('threshold_param', nn.Parameter(torch.tensor(float(threshold))))
        self.tau = tau

    def forward_diffusion(self, x: torch.Tensor, t: int) -> torch.Tensor:
        sqrt_alpha = torch.sqrt(1 - self.beta[t])
        noise = torch.randn_like(x)
        return sqrt_alpha * x + torch.sqrt(self.beta[t]) * noise

    def encode(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Shared linear transform (membrane logits) with optional time embedding."""
        if t_emb is not None:
            x = x + self.time_proj(t_emb)
        return self.fc(x.float())

    def spike(self, mem: torch.Tensor) -> torch.Tensor:
        thresh = self.threshold_param
        x = (mem - thresh) / self.tau
        hard = (x > 0).float()
        soft = torch.sigmoid(x)
        return hard + (soft - soft.detach())

    def reverse_with_adapter(self, noisy_x: torch.Tensor, adapter: Optional[SNNAdapter], t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run a single reverse (denoise) step with an optional adapter.

        Attaches attribute `_spike_count` on the returned spike tensor for energy accounting.
        """
        base_mem = self.encode(noisy_x, t_emb=t_emb)
        if adapter is not None:
            mem = adapter.apply(noisy_x, base_mem, t_emb=t_emb)
        else:
            mem = base_mem
        spk = self.spike(mem)
        # record spike count (number of active spikes) as float for later aggregation
        try:
            spk._spike_count = float(spk.sum().item())
        except Exception:
            spk._spike_count = 0.0
        return spk