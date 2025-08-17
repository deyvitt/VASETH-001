import torch
from typing import Dict


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return 100.0
    return 20 * torch.log10(max_val / torch.sqrt(mse)).item()


def ssim_placeholder(pred: torch.Tensor, target: torch.Tensor) -> float:
    # Placeholder; integrate torchmetrics or piq for real SSIM
    return float(1.0 - torch.clamp(torch.mean(torch.abs(pred - target)), 0, 1).item())


def video_metric_batch(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    return {
        "psnr": psnr(pred, target, max_val=1.0),
        "ssim": ssim_placeholder(pred, target),
    }
