#!/usr/bin/env python3
"""Smoke runner for VASETH-001
- Uses a tiny T5 stub to avoid HF downloads.
- Runs a single forward pass on CPU with random inputs to validate wiring.
"""
import traceback
import torch

# Monkeypatch lightweight T5 stub before importing model to avoid HF downloads
try:
    import model.model as _mm
    class TinyT5(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
        def forward(self, input_ids, attention_mask=None):
            B = input_ids.size(0)
            seq_len = input_ids.size(1) if input_ids is not None else 8
            return torch.randn(B, seq_len, 768, device=input_ids.device if hasattr(input_ids, 'device') else 'cpu')
    _mm.T5TextEncoder = TinyT5
    print("[smoke] Patched TinyT5 into model.module to avoid HF downloads.")
except Exception as e:
    print("[smoke] Could not patch TinyT5:", e)

from configurations.config import config
from model.model import VASETHModel

def run_smoke(batch_size=1, t=0):
    DEVICE = torch.device('cpu')
    print('[smoke] Instantiating model on', DEVICE)
    model = VASETHModel(config).to(DEVICE).eval()

    # build dummy batch according to config
    video_cfg = config.modalities.get('video', {})
    clip_len = int(video_cfg.get('clip_len', 4))
    frame_size = int(video_cfg.get('frame_size', 64))

    B = max(1, int(batch_size))
    videos = torch.randn(B, 3, clip_len, frame_size, frame_size, device=DEVICE)
    images = torch.randn(B, 3, frame_size, frame_size, device=DEVICE)
    audio = torch.randn(B, 16000, device=DEVICE)
    seq_len = 8
    input_ids = torch.zeros(B, seq_len, dtype=torch.long, device=DEVICE)
    attention_mask = torch.ones(B, seq_len, dtype=torch.long, device=DEVICE)

    batch = {
        'videos': videos,
        'images': images,
        'audio': audio,
        'text': {'input_ids': input_ids, 'attention_mask': attention_mask}
    }

    try:
        with torch.no_grad():
            out = model.forward(batch, t)
        print('[smoke] Forward pass OK. Output keys:', list(out.keys()))
        for k, v in out.items():
            try:
                print(f' - {k}:', getattr(v, 'shape', type(v)))
            except Exception:
                print(f' - {k}:', type(v))
    except Exception as e:
        print('[smoke] Forward pass failed — traceback below')
        traceback.print_exc()

if __name__ == '__main__':
    run_smoke(batch_size=1, t=0)
