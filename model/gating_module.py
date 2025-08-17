import torch
import torch.nn as nn


class GatingRouter(nn.Module):
    def __init__(self, input_dim, num_experts: int = 42, top_k: int = 3):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.fc1 = nn.Linear(input_dim, 256)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(256, num_experts)

    def forward(self, x: torch.Tensor, temperature: float = 1.0, warmup: bool = False, return_full: bool = False) -> torch.Tensor | tuple:
        """Compute (optionally sparse) expert probabilities.
        Args:
            x: [B, S, D]
            temperature: softmax temperature (higher = flatter)
            warmup: if True, skip top-k sparsification (dense distribution)
            return_full: if True, also return dense distribution prior to top-k masking
        Returns:
            sparse_probs or (sparse_probs, full_probs)
        """
        pooled = x.mean(dim=1)
        logits = self.fc2(self.act(self.fc1(pooled)))  # [B,E]
        full = torch.softmax(logits / max(1e-6, temperature), dim=-1)
        if warmup:
            return (full, full) if return_full else full
        k = min(self.top_k, full.size(-1))
        topk_val, topk_idx = torch.topk(full, k=k, dim=-1)
        sparse = torch.zeros_like(full).scatter(-1, topk_idx, topk_val)
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        if return_full:
            return sparse, full
        return sparse