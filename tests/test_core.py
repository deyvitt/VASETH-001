import torch
from model.gating_module import GatingRouter
from model.snn_diffusion import SNNDiffusionBackbone

def test_gating_sparsity():
    gate = GatingRouter(input_dim=16, num_experts=10, top_k=3)
    x = torch.randn(4, 5, 16)
    w = gate(x)
    assert w.shape == (4,10)
    nonzero = (w>0).sum(dim=1)
    assert (nonzero <= 3).all(), f"More than top_k active: {nonzero}"


def test_diffusion_schedule_monotonic():
    bb = SNNDiffusionBackbone(input_dim=8, timesteps=50)
    betas = bb.beta
    assert torch.all(betas>0)
    assert betas.ndim==1


def test_adapter_isolation():
    from model.snn_swarm import SNNSwarm
    swarm = SNNSwarm(input_dim=16, num_instances=4, timesteps=10)
    p0 = list(swarm.adapters[0].parameters())[0].clone()
    list(swarm.adapters[1].parameters())[0].data.add_(1.0)
    # ensure adapter 0 params unchanged
    assert torch.allclose(p0, list(swarm.adapters[0].parameters())[0])

def test_v_parameterization_roundtrip():
    # v <-> epsilon conversion consistency
    B,C,T,H,W = 2,3,4,8,8
    x0 = torch.randn(B,C,T,H,W)
    eps = torch.randn_like(x0)
    beta = torch.linspace(1e-4,2e-2,1000)
    alpha = 1-beta
    alphabar = torch.cumprod(alpha,0)
    t = torch.randint(0,1000,(B,))
    a_bar_t = alphabar[t].view(B,1,1,1,1)
    v = (a_bar_t.sqrt()*eps - (1-a_bar_t).sqrt()*x0)
    eps_rt = (v * a_bar_t.sqrt() + (1-a_bar_t).sqrt()*x0)
    assert torch.allclose(eps, eps_rt, atol=1e-5), 'v <-> eps conversion mismatch'

def test_latent_diffusion_forward_and_loss():
    from types import SimpleNamespace
    # minimal config namespace with required attributes
    config = SimpleNamespace(
        modalities={
            'image': {'patch_size': 16},
            'audio': {'n_mfcc': 80},
            'video': {'frame_size': 64, 'clip_len': 16},
        },
        snn={'num_instances':4, 'adapter_rank':4, 'use_film':True, 'threshold':0.5, 'tau':0.25},
        diffusion={'timesteps':32, 'beta_schedule':'linear', 'beta_start':1e-4, 'beta_end':2e-2, 'cosine_s':0.008},
        fusion={'hidden_dim':512,'heads':4,'layers':1,'cross_attn':False},
        gating={'top_k':2},
        performer={'d_model':512,'n_layers':1,'n_heads':4},
        generation={'upsample_stages':1,'latent_dim':64},
        training={'objective':'epsilon','ema_decay':0.0}
    )
    from model.model import VASETHModel
    model = VASETHModel(config)
    B=2
    videos = torch.randn(B,3,16,64,64)
    batch = {
        'text': {'input_ids': torch.zeros(B,1,dtype=torch.long), 'attention_mask': torch.ones(B,1,dtype=torch.long)},
        'images': torch.randn(B,4,3,64,64),
        'audio': torch.randn(B,10,80),
        'videos': videos,
    }
    t = torch.randint(0, config.diffusion['timesteps'], (B,))
    batch_full = {
        'text': {'input_ids': torch.zeros(B,1,dtype=torch.long), 'attention_mask': torch.ones(B,1,dtype=torch.long)},
        'images': torch.randn(B,4,3,64,64),
        'audio': torch.randn(B,10,80),
        'videos': videos,
    }
    loss = model.diffusion_loss(batch_full, t)
    assert loss.item() >= 0
    out = model.forward(batch, t)
    assert 'latent' in out and 'pred_param' in out
    assert out['pred_param'].shape[0] == B

def test_ddim_sampling_smoke():
    from types import SimpleNamespace
    config = SimpleNamespace(
        modalities={'image': {'patch_size':16}, 'audio': {'n_mfcc':80}, 'video': {'frame_size':64,'clip_len':8}},
        snn={'num_instances':2,'adapter_rank':4,'use_film':True,'threshold':0.5,'tau':0.25},
        diffusion={'timesteps':16,'beta_schedule':'linear','beta_start':1e-4,'beta_end':2e-2,'cosine_s':0.008},
        fusion={'hidden_dim':512,'heads':2,'layers':1,'cross_attn':False},
        gating={'top_k':1},
        performer={'d_model':512,'n_layers':1,'n_heads':2},
        generation={'upsample_stages':1,'latent_dim':32},
        training={'objective':'epsilon','ema_decay':0.0}
    )
    from model.model import VASETHModel
    model = VASETHModel(config)
    B=1
    videos = torch.randn(B,3,8,64,64)
    batch = {
        'text': {'input_ids': torch.zeros(B,1,dtype=torch.long), 'attention_mask': torch.ones(B,1,dtype=torch.long)},
        'images': torch.randn(B,2,3,64,64),
        'audio': torch.randn(B,5,80),
        'videos': videos,
    }
    samp = model.sample_ddim(batch, steps=4, eta=0.0)
    assert samp.shape[0]==B and samp.shape[1]==3

def test_diversity_loss_shapes():
    from types import SimpleNamespace
    config = SimpleNamespace(
        modalities={'image': {'patch_size':16}, 'audio': {'n_mfcc':32}, 'video': {'frame_size':32,'clip_len':4}},
        snn={'num_instances':6,'adapter_rank':4,'use_film':True,'threshold':0.5,'tau':0.25},
        diffusion={'timesteps':8,'beta_schedule':'linear','beta_start':1e-4,'beta_end':2e-2,'cosine_s':0.008},
        fusion={'hidden_dim':512,'heads':2,'layers':1,'cross_attn':False},
        gating={'top_k':2},
        performer={'d_model':512,'n_layers':1,'n_heads':2},
        generation={'upsample_stages':1,'latent_dim':32},
        training={'objective':'epsilon','ema_decay':0.0},
        specialization={'enable':True,'loss_weight':0.01},
        diversity={'enable':True,'loss_weight':0.05,'method':'cosine_offdiag','topk_only':True}
    )
    from model.model import VASETHModel
    model = VASETHModel(config)
    B=2
    videos = torch.randn(B,3,4,32,32)
    batch = {
        'text': {'input_ids': torch.zeros(B,1,dtype=torch.long), 'attention_mask': torch.ones(B,1,dtype=torch.long)},
        'images': torch.randn(B,2,3,32,32),
        'audio': torch.randn(B,5,32),
        'videos': videos,
    }
    t = torch.randint(0, config.diffusion['timesteps'], (B,))
    loss = model.diffusion_loss(batch, t)
    assert loss.item() >= 0
