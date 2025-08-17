import torch
import torch.nn as nn


class SpatialGlobalAvgPool3d(nn.Module):
    """Average pool over spatial dims (H, W) while keeping time (T)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, H, W] -> [B, C, T, 1, 1]
        return x.mean(dim=(-1, -2), keepdim=True)


class Video3DCNN(nn.Module):
    def __init__(self, frame_size: int = 112, clip_len: int = 16):
        super().__init__()
        self.frame_size = frame_size
        self.clip_len = clip_len

        self.model = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),  # [B, 64, T,   H/2, W/2]

            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),  # [B, 128, T/2, H/2, W/2]

            SpatialGlobalAvgPool3d(),  # [B, 128, T/2, 1, 1]
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video: [batch, channels=3, time, height, width]
        Returns:
            Tensor of shape [batch, time//2, features=128]
        """
        features = self.model(video)  # [B, 128, T/2, 1, 1]
        return features.squeeze(-1).squeeze(-1).permute(0, 2, 1)