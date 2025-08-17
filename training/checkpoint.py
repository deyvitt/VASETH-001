import os
import torch
from typing import Any, Dict


def save_checkpoint(state: Dict[str, Any], checkpoint_dir: str, step: int, max_keep: int = 5) -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"step_{step}.pth")
    torch.save(state, path)

    # Cleanup old checkpoints
    ckpts = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.startswith("step_")],
        key=lambda x: int(x.split("_")[1].split(".")[0]),
    )
    excess = len(ckpts) - max_keep
    for i in range(excess):
        try:
            os.remove(os.path.join(checkpoint_dir, ckpts[i]))
        except OSError:
            pass
    return path


def load_checkpoint(model, optimizer, path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])  # type: ignore[arg-type]
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])  # type: ignore[arg-type]
    return ckpt
