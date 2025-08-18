import torch
import sys
sys.path.append(r'c:\Users\User\OneDrive\Documents\VASETH\VASETH-001')
from configurations.config import config
from model.model import VASETHModel

# create model
m = VASETHModel(config)
device = torch.device('cpu')
m = m.to(device)

# build dummy batch
B = 2
videos = torch.randn(B, 3, config.modalities['video']['clip_len'], config.modalities['video']['frame_size']//4, config.modalities['video']['frame_size']//4, device=device)
# text dummy: if transformers not installed, we pass small tensors matching stub expectations
try:
    # try to use tokenizer shapes
    input_ids = torch.randint(0, 1000, (B, 8), device=device)
    attention_mask = torch.ones_like(input_ids)
    text = {'input_ids': input_ids, 'attention_mask': attention_mask}
except Exception:
    text = {'input_ids': torch.zeros(B,8,dtype=torch.long), 'attention_mask': torch.ones(B,8,dtype=torch.long)}
images = torch.randn(B, 3, 64, 64, device=device)
audio = torch.randn(B, 16000, device=device)

batch = {'videos': videos, 'text': text, 'images': images, 'audio': audio}

# run forward
out = m.forward(batch, t_batch=10)
print('forward output keys:', out.keys())
# run diffusion_loss
t_batch = torch.randint(0, m.snn_swarm.backbone.beta.size(0), (B,), dtype=torch.long)
loss = m.diffusion_loss(batch, t_batch)
print('loss:', loss.item())
