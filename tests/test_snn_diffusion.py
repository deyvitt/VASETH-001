import torch
from model.snn_diffusion import SNNDiffusionBackbone, SNNAdapter

def test_backbone_forward():
    B = 2
    D = 32
    backbone = SNNDiffusionBackbone(input_dim=D, timesteps=10)
    x = torch.randn(B, D)
    out = backbone.forward_diffusion(x, 3)
    assert out.shape == x.shape

def test_adapter_and_reverse():
    B = 2
    D = 32
    backbone = SNNDiffusionBackbone(input_dim=D, timesteps=10)
    adapter = SNNAdapter(hidden_dim=D, rank=4)
    x = torch.randn(B, D)
    t_emb = torch.randn(B, D)
    base = backbone.encode(x, t_emb)
    adapted = adapter.apply(x, base, t_emb)
    spk = backbone.reverse_with_adapter(x, adapter, t_emb)
    assert spk.shape == x.shape

if __name__ == '__main__':
    test_backbone_forward()
    test_adapter_and_reverse()
    print('snn_diffusion smoke OK')
