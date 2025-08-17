import torch
import torch.nn as nn
from typing import Dict, List, Tuple

"""Feature Specialization Registry
Each expert index maps to a (feature_group, feature_dim) and a small projection head that
produces a scalar or vector feature prediction to be matched against statistics extracted
from the video latent (or decoded video) at training time.

Initial lightweight feature set:
- color_mean: per-channel RGB mean (3)
- color_var: per-channel variance (3)
- edge_strength: Sobel gradient magnitude mean (1)
- motion_energy: frame-to-frame absolute diff mean over all pixels (1)
- spatial_texture: Laplacian variance (1)

We allocate 42 experts across repeated or finer-grained slices of these primitives to
encourage redundancy + diversity; can be extended later with semantics.
"""

BASIC_FEATURES: List[Tuple[str,int]] = [
    ("color_mean", 3),
    ("color_var", 3),
    ("edge_strength", 1),
    ("motion_energy", 1),
    ("spatial_texture", 1),
]

# Repeat pattern to cover 42 experts (8 cycles + 2 extras)
FEATURE_MAP: List[Tuple[str,int]] = []
for i in range(8):
    FEATURE_MAP.extend(BASIC_FEATURES)  # 5 + 5 + ... -> 40 after 8 cycles (5*8 = 40)
# Add two more to reach 42
FEATURE_MAP.append(("edge_strength",1))
FEATURE_MAP.append(("motion_energy",1))
assert len(FEATURE_MAP) == 42

class FeatureHeads(nn.Module):
    def __init__(self, in_dim: int, feature_map: List[Tuple[str,int]] = FEATURE_MAP):
        super().__init__()
        self.feature_map = feature_map
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, in_dim//2),
                nn.GELU(),
                nn.Linear(in_dim//2, fdim)
            ) for (_, fdim) in feature_map
        ])

    def forward(self, expert_embeddings: torch.Tensor) -> List[torch.Tensor]:
        """expert_embeddings: [B, E, D] -> list length E of [B, fdim]"""
        outs = []
        for i, head in enumerate(self.heads):
            outs.append(head(expert_embeddings[:, i]))
        return outs

@torch.no_grad()
def extract_basic_features(video: torch.Tensor) -> Dict[str, torch.Tensor]:
    """video: [B,3,T,H,W] in [-1,1]
    Returns dict mapping feature name to tensor [B, dim].
    """
    B, C, T, H, W = video.shape
    # Normalize to [0,1]
    vid = (video + 1)/2
    # Color stats
    color_mean = vid.mean(dim=(2,3,4))  # [B,3]
    color_var = vid.var(dim=(2,3,4), unbiased=False)  # [B,3]
    # Edge strength (Sobel on central frame or mean over frames)
    import torch.nn.functional as F
    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], device=video.device, dtype=video.dtype).view(1,1,3,3)
    sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], device=video.device, dtype=video.dtype).view(1,1,3,3)
    gray = vid.mean(dim=1, keepdim=True).mean(dim=2)  # [B,1,H,W] average over time
    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    edge_strength = (gx.pow(2)+gy.pow(2)).sqrt().mean(dim=(1,2,3), keepdim=True)  # [B,1]
    # Motion energy
    diffs = vid[:,:,1:] - vid[:,:,:-1]
    motion_energy = diffs.abs().mean(dim=(1,2,3,4), keepdim=True)  # [B,1]
    # Spatial texture (Laplacian variance)
    lap_kernel = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], device=video.device, dtype=video.dtype).view(1,1,3,3)
    lap = F.conv2d(gray, lap_kernel, padding=1)
    spatial_texture = lap.var(dim=(1,2,3), unbiased=False, keepdim=True)
    return {
        "color_mean": color_mean,
        "color_var": color_var,
        "edge_strength": edge_strength,
        "motion_energy": motion_energy,
        "spatial_texture": spatial_texture,
    }

