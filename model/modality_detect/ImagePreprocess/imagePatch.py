import torch
import torch.nn as nn

class ImagePatcher(nn.Module):
    def __init__(self, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.conv = nn.Conv2d(
            3, 768, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, images):
        # images: [batch, channels, height, width]
        patches = self.conv(images)
        patches = patches.flatten(2).transpose(1, 2)
        return patches  # [batch, num_patches, features] 