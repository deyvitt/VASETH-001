import torch
import torch.nn as nn
import warnings

try:
    from performer_pytorch import Performer
    _HAS_PERFORMER = True
except Exception:  # Optional dependency
    Performer = None  # type: ignore
    _HAS_PERFORMER = False


class VideoPerformer(nn.Module):
    """Performer-based decoder with a Transformer fallback.

    Inputs: x [B, T, C_in]. Projects to `dim`, applies attention stack, returns
    [B, T, dim] or a pooled vector when requested.
    """

    def __init__(
        self,
        dim: int = 768,
        depth: int = 6,
        heads: int = 12,
        in_dim: int | None = None,
        causal: bool = False,
        dropout: float = 0.0,
        dim_head: int | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.causal = causal
        self.use_performer = _HAS_PERFORMER

        # Input projection: if in_dim provided, use it; else lazily infer at first forward
        if in_dim is None:
            self.input_proj = nn.LazyLinear(dim)
        else:
            self.input_proj = nn.Identity() if in_dim == dim else nn.Linear(in_dim, dim)

        if self.use_performer:
            self.decoder = Performer(
                dim=dim,
                depth=depth,
                heads=heads,
                dim_head=(dim // heads) if dim_head is None else dim_head,
                causal=causal,
                dropout=dropout,
            )
        else:
            warnings.warn(
                "Performer dependency not available; falling back to standard Transformer. Training dynamics (attention scaling, memory) may differ.",
                RuntimeWarning,
            )
            # Fallback to standard TransformerEncoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=4 * dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.decoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,  # True = valid token
        return_pooled: bool = False,
        pool: str = "mean",
    ) -> torch.Tensor:
        # Project to model dimension
        x = self.input_proj(x)

        if self.use_performer:
            y = self.decoder(x, mask=mask)
        else:
            # PyTorch uses padding mask with True=PAD/ignore
            pad_mask = None
            if mask is not None:
                pad_mask = (~mask.bool())  # [B, T]
            attn_mask = None
            if self.causal:
                T = x.size(1)
                attn_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            y = self.decoder(x, mask=attn_mask, src_key_padding_mask=pad_mask)

        y = self.norm(y)

        if return_pooled:
            if pool == "cls":
                return y[:, 0]
            if mask is not None:
                m = mask.float().unsqueeze(-1)
                summed = (y * m).sum(dim=1)
                denom = m.sum(dim=1).clamp_min(1e-6)
                return summed / denom
            return y.mean(dim=1)

        return y