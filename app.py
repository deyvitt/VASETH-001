from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from configurations.config import config
from model.model import VASETHModel

app = FastAPI(title="VASETH Inference")

class DummyRequest(BaseModel):
    batch_size: int = 1

# load model at startup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[startup] Using device: {DEVICE}")
model = None
try:
    model = VASETHModel(config).to(DEVICE)
    model.eval()
    print("[startup] VASETHModel loaded")
except Exception as e:
    print("[startup] Failed to load full model:", e)

@app.get("/health")
async def health():
    return {"status": "ok", "device": str(DEVICE)}

@app.post("/predict-dummy")
async def predict_dummy(req: DummyRequest):
    """Run a small dummy forward pass to validate the model loads and runs on the target device.
    This endpoint generates random tensors matching expected modality shapes and returns metadata.
    """
    B = max(1, int(req.batch_size))
    # Build dummy batch according to config heuristics
    video_cfg = config.modalities["video"]
    clip_len = int(video_cfg.get("clip_len", 4))
    frame_size = int(video_cfg.get("frame_size", 64))

    videos = torch.randn(B, 3, clip_len, frame_size, frame_size, device=DEVICE)
    images = torch.randn(B, 3, frame_size, frame_size, device=DEVICE)
    # audio: short waveform placeholder
    audio = torch.randn(B, 16000, device=DEVICE)
    # text: simple token ids and mask stub
    seq_len = 8
    input_ids = torch.zeros(B, seq_len, dtype=torch.long, device=DEVICE)
    attention_mask = torch.ones(B, seq_len, dtype=torch.long, device=DEVICE)

    batch = {
        "videos": videos,
        "images": images,
        "audio": audio,
        "text": {"input_ids": input_ids, "attention_mask": attention_mask},
    }

    if model is None:
        return {"ok": False, "error": "Model not loaded on startup"}

    try:
        with torch.no_grad():
            out = model.forward(batch, 0)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    # summarize output
    summary = {k: (v.shape if hasattr(v, 'shape') else type(v).__name__) for k, v in out.items()}
    return {"ok": True, "summary": {k: str(s) for k, s in summary.items()}}
