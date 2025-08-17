import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]

class SimpleEmbeddingProjector(nn.Module):
    def __init__(self, in_dim: int = 768, out_dim: int = 512):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.pos = PositionalEncoding(out_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos(self.linear(x))
