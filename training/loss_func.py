import torch
import torch.nn as nn
from torchvision.models import vgg16

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(pretrained=True).features[:16]
        vgg.requires_grad_(False)
        self.vgg = vgg
        self.mse = nn.MSELoss()
        
    def forward(self, pred, target):
        # Accept 4D images [B,3,H,W] or 5D videos [B,3,T,H,W]
        def to_4d(x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 5:
                B, C, T, H, W = x.shape
                x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            return x

        pred = to_4d(pred)
        target = to_4d(target)
        # Normalize to ImageNet stats
        pred = (pred + 1) / 2  # [-1,1] -> [0,1]
        target = (target + 1) / 2
        
        # VGG features
        pred_features = self.vgg(pred)
        target_features = self.vgg(target)
        return self.mse(pred_features, target_features)

def perceptual_loss(pred, target):
    return PerceptualLoss()(pred, target)