import torch
import torch.nn as nn

# Try to import project modules; if any are missing, provide lightweight local stubs
try:
    from .modality_detect.T5_Encoder import T5TextEncoder
except Exception:
    class T5TextEncoder(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, input_ids, attention_mask=None):
            B = input_ids.size(0)
            seq_len = 8
            return torch.randn(B, seq_len, 768, device=input_ids.device)

try:
    from .gating_module import GatingRouter
except Exception:
    class GatingRouter(nn.Module):
        def __init__(self, input_dim, num_experts, top_k=1):
            super().__init__()
            self.num_experts = num_experts
        def forward(self, x, temperature=1.0, warmup=False, return_full=False):
            B = x.size(0)
            weights = torch.ones(B, self.num_experts, device=x.device)
            weights = weights / self.num_experts
            full = weights.clone()
            if return_full:
                return weights, full
            return weights

from .snn_swarm import ModalityFusion, SNNSwarm, EMAWrapper

try:
    from .snn_diffusion import timestep_embedding
except Exception:
    def timestep_embedding(t, dim):
        return torch.randn(t.size(0), dim, device=t.device)

try:
    from .performer_decoder import VideoPerformer
except Exception:
    class VideoPerformer(nn.Module):
        def __init__(self, dim, depth, heads, in_dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        def forward(self, x):
            # x: [B, N, D]
            B, N, D = x.shape
            out = self.net(x.view(B*N, D)).view(B, N, -1)
            return out

try:
    from .modality_detect.ImagePreprocess.imagePatch import ImagePatcher
except Exception:
    class ImagePatcher(nn.Module):
        def __init__(self, patch_size):
            super().__init__()
        def forward(self, images):
            B = images.size(0)
            return torch.randn(B, 4, 768, device=images.device)

try:
    from .modality_detect.audioPreprocess.audioWav import AudioProcessor
except Exception:
    class AudioProcessor(nn.Module):
        def __init__(self, n_mfcc):
            super().__init__()
        def forward(self, audio):
            B = audio.size(0)
            return torch.randn(B, 4, 40, device=audio.device)

try:
    from .modality_detect.videoPreprocess.video3DCNN import Video3DCNN
except Exception:
    class Video3DCNN(nn.Module):
        def __init__(self, frame_size, clip_len):
            super().__init__()
        def forward(self, v):
            B = v.size(0)
            # return a dummy latent of shape [B, C, T, H, W]
            return torch.randn(B, 256, 2, 4, 4, device=v.device)

try:
    from .topic_detector import TopicDetector
except Exception:
    class TopicDetector(nn.Module):
        def __init__(self, num_experts=4):
            super().__init__()
            self.num_experts = num_experts
        def forward(self, raw_prompts):
            B = len(raw_prompts) if isinstance(raw_prompts, (list, tuple)) else raw_prompts.size(0)
            return torch.ones(B, self.num_experts)

try:
    from .feature_registry import FeatureHeads, extract_basic_features, FEATURE_MAP
except Exception:
    class FeatureHeads(nn.Module):
        def __init__(self, in_dim, feature_map):
            super().__init__()
        def forward(self, per_expert):
            # return a list of small preds matching feature_map length
            B, E, D = per_expert.shape
            return [torch.randn(B, D, device=per_expert.device) for _ in range(3)]
    def extract_basic_features(x):
        # return dict of three dummy features
        return {f"f{i}": torch.randn(x.size(0), 16, device=x.device) for i in range(3)}
    FEATURE_MAP = [("f0", 16), ("f1", 16), ("f2", 16)]

class VASETHModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # energy bookkeeping used by _register_energy_hooks
        self.energy = {"macs": 0}
        # ---------------- Modality processors ----------------
        # wire real T5TextEncoder; optionally specify model name in config.modalities.text.model_name
        t5_name = None
        try:
            t5_name = config.modalities.get('text', {}).get('model_name', None)
        except Exception:
            t5_name = None
        self.text_encoder = T5TextEncoder(t5_name) if t5_name else T5TextEncoder()
        self.image_processor = ImagePatcher(config.modalities["image"]["patch_size"])
        self.audio_processor = AudioProcessor(config.modalities["audio"]["n_mfcc"])
        self.video_processor = Video3DCNN(
            config.modalities["video"]["frame_size"],
            config.modalities["video"]["clip_len"],
        )

        # ---------------- Topic detector ----------------
        self.topic_detector = TopicDetector(num_experts=config.snn["num_instances"])

        # ---------------- Fusion & routing ----------------
        self.fusion = ModalityFusion(
            text_dim=768,
            img_dim=768,
            audio_dim=config.modalities["audio"]["n_mfcc"],
            video_dim=128,
            hidden_dim=config.fusion.get("hidden_dim", 512),
            heads=config.fusion.get("heads", 8),
            layers=config.fusion.get("layers", 2),
            cross_attn=config.fusion.get("cross_attn", True),
        )
        self.gating_router = GatingRouter(
            input_dim=512,
            num_experts=config.snn["num_instances"],
            top_k=config.gating.get("top_k", 3),
        )
        # per-modality projection adapters to ensure shapes match fusion
        self.text_proj = None  # text encoder already outputs 768
        self.img_proj = nn.Identity()  # ImagePatcher outputs 768
        # project modalities to fusion hidden dim
        fusion_hidden = config.fusion.get("hidden_dim", 512)
        self.audio_proj = nn.Linear(config.modalities["audio"]["n_mfcc"], fusion_hidden)
        self.video_proj = nn.Linear(128, fusion_hidden)

        # ---------------- Training dynamics config ----------------
        tr = config.training
        self.gating_warmup_steps = tr.get('gating_warmup_steps', 0)
        self.gating_temp_start = tr.get('gating_temperature_start', 1.0)
        self.gating_temp_end = tr.get('gating_temperature_end', 0.3)
        self.load_balance_weight = tr.get('load_balance_weight', 0.0)
        self.entropy_weight = tr.get('entropy_weight', 0.0)
        self.register_buffer('_step_counter', torch.zeros(1, dtype=torch.long), persistent=False)
        # surrogate tau schedule
        self.tau_start = tr.get('tau_start', 0.25)
        self.tau_end = tr.get('tau_end', self.tau_start)
        self.tau_anneal_steps = tr.get('tau_anneal_steps', 1)
        # curriculum for diffusion timesteps
        self.timestep_curriculum_steps = tr.get('timestep_curriculum_steps', 0)
        self.total_timesteps = config.diffusion['timesteps']
        # firing rate regularization
        self.fire_target = tr.get('firing_rate_target', None)
        self.fire_weight = tr.get('firing_rate_weight', 0.0)

        # ---------------- SNN Swarm ----------------
        self.snn_swarm = SNNSwarm(
            input_dim=fusion_hidden,
            num_instances=config.snn["num_instances"],
            timesteps=config.diffusion["timesteps"],
            adapter_rank=config.snn.get("adapter_rank", 8),
            use_film=config.snn.get("use_film", True),
            beta_schedule=config.diffusion.get("beta_schedule", "linear"),
            beta_start=config.diffusion.get("beta_start", 1e-4),
            beta_end=config.diffusion.get("beta_end", 2e-2),
            cosine_s=config.diffusion.get("cosine_s", 0.008),
            threshold=config.snn.get("threshold", 0.5),
            tau=config.snn.get("tau", 0.25),
        )

        # ---------------- Latent video autoencoder ----------------
        latent_dim = config.generation.get('latent_dim', 256)
        self.video_enc = nn.Sequential(
            nn.Conv3d(3, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(128, latent_dim, 3, stride=2, padding=1), nn.GELU(),
        )
        self.video_dec = nn.Sequential(
            nn.ConvTranspose3d(latent_dim, 128, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(128, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(64, 3, 4, stride=2, padding=1), nn.Tanh(),
        )
        self.latent_dim = latent_dim

        # ---------------- Diffusion parameter predictor ----------------
        self.decoder = VideoPerformer(
            dim=config.performer["d_model"],
            depth=config.performer["n_layers"],
            heads=config.performer["n_heads"],
            in_dim=512,
        )
        self.param_head = nn.Sequential(
            nn.Linear(config.performer['d_model'], 2*latent_dim),
            nn.GELU(),
            nn.Linear(2*latent_dim, latent_dim),
        )
        self.latent_proj = nn.Linear(latent_dim, 512)

        # ---------------- Specialization heads ----------------
        self.specialization_enabled = config.specialization.get('enable', True) if hasattr(config, 'specialization') else True
        if self.specialization_enabled:
            self.feature_heads = FeatureHeads(in_dim=512, feature_map=FEATURE_MAP)
            self.spec_loss_weight = config.specialization.get('loss_weight', 0.05)
            self.spec_topk_only = config.specialization.get('topk_only', True)
            self.spec_eps = config.specialization.get('feature_scale_eps', 1e-6)
        else:
            self.feature_heads = None

        # ---------------- EMA ----------------
        self.use_ema = tr.get("ema_decay", 0.0) > 0
        if self.use_ema:
            self.ema_decoder = EMAWrapper(self.decoder, tr["ema_decay"])
            self.ema_snn = EMAWrapper(self.snn_swarm, tr["ema_decay"])  # type: ignore
        else:
            self.ema_decoder = None
            self.ema_snn = None

        self.objective = tr.get("objective", "v-parameterization")
        self.register_buffer("_alpha_beta_cache", self.snn_swarm.backbone.beta.clone(), persistent=False)

    # end of initialization
        

    def _register_energy_hooks(self):
        def hook_macs(module, inp, out):
            if isinstance(module, nn.Linear):
                in_f = inp[0].shape[-1]
                out_f = out.shape[-1]
                self.energy["macs"] += in_f * out_f
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.register_forward_hook(hook_macs)

    def _timestep_sampling(self, B, device, strategy: str, importance_power: float):
        T = self.snn_swarm.backbone.beta.size(0)
        if strategy == "uniform":
            return torch.randint(0, T, (B,), device=device)
        # importance: p(t) ∝ (1-ᾱ_t)^p
        beta = self.snn_swarm.backbone.beta.to(device)
        alpha = 1 - beta
        alphabar = torch.cumprod(alpha, dim=0)
        weights = (1 - alphabar).pow(importance_power)
        probs = weights / weights.sum()
        return torch.multinomial(probs, B, replacement=True)

    def _epsilon_to_v(self, x0, eps, alphabar_t):
        return (alphabar_t.sqrt() * eps - (1 - alphabar_t).sqrt() * x0)
    def _v_to_epsilon(self, v, x0, alphabar_t):
        return (v * alphabar_t.sqrt() + (1 - alphabar_t).sqrt() * x0)

    def _video_features_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Derive low-dim video features (128) from latent for fusion (simple pooling)."""
        B, C, Tm, Hm, Wm = latent.shape
        pooled = latent.mean(dim=(2,3,4))  # [B, C]
        feat128 = pooled[:, :128] if C >= 128 else torch.nn.functional.pad(pooled, (0, 128-C))
        return feat128.unsqueeze(1).repeat(1, 4, 1)  # [B,4,128]

    def _spatial_tokens(self, latent: torch.Tensor) -> torch.Tensor:
        """Flatten latent to sequence tokens and project to model hidden 512 for conditioning fusion downstream.
        Returns [B, N_tokens, 512]."""
        B, C, Tm, Hm, Wm = latent.shape
        seq = latent.view(B, C, -1).permute(0,2,1)  # [B,N,C]
        return self.latent_proj(seq)  # [B,N,512]

    def forward(self, batch, t_batch):
        if isinstance(t_batch, int):
            t_batch = torch.full((batch['videos'].size(0),), t_batch, device=batch['videos'].device, dtype=torch.long)
        text = batch['text']; images = batch['images']; audio = batch['audio']; video = batch['videos']
        raw_prompts = batch.get('raw_text')
        with torch.no_grad():
            latent = self.video_enc(video)
        B, C, Tm, Hm, Wm = latent.shape
        video_features = self._video_features_from_latent(latent)
        latent_tokens = self._spatial_tokens(latent)
        text_features = self.text_encoder(text['input_ids'], text['attention_mask'])
        image_features = self.image_processor(images)
        audio_features = self.audio_processor(audio)
        # project modalities if needed
        if self.img_proj is not None:
            image_features = self.img_proj(image_features)
        if self.audio_proj is not None:
            audio_features = self.audio_proj(audio_features)
        if self.video_proj is not None:
            video_features = torch.relu(self.video_proj(video_features)) if video_features.dim()==3 else video_features
        fused_seq = self.fusion(text_features, image_features, audio_features, video_features)
        # schedule temperature & tau anneal
        step = int(self._step_counter.item())
        temp_alpha = min(1.0, step / max(1, self.gating_warmup_steps))
        temperature = self.gating_temp_start + (self.gating_temp_end - self.gating_temp_start) * temp_alpha
        warmup = step < self.gating_warmup_steps
        tau_alpha = min(1.0, step / max(1, self.tau_anneal_steps))
        current_tau = self.tau_start + (self.tau_end - self.tau_start) * tau_alpha
        self.snn_swarm.backbone.tau = current_tau  # apply surrogate slope anneal
        gate_out = self.gating_router(fused_seq, temperature=temperature, warmup=warmup, return_full=True)
        weights, full_dist = gate_out
        if raw_prompts is not None:
            prior = self.topic_detector(raw_prompts).to(weights.device)
            weights = (weights * prior)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        snn_input = fused_seq.mean(dim=1)
        snn_out = self.snn_swarm(snn_input, weights, int(t_batch[0].item()), return_all=self.specialization_enabled)
        if self.specialization_enabled:
            snn_output, per_expert = snn_out
        else:
            snn_output = snn_out
        if self.use_ema:
            self.ema_snn.update()
        max_latent_tokens = 64
        latent_tokens_sampled = latent_tokens[:, :max_latent_tokens]
        tokens = torch.cat([snn_output.unsqueeze(1), latent_tokens_sampled], dim=1)
        decoded_seq = self.decoder(tokens)
        pred_tokens = self.param_head(decoded_seq)
        pred_latent = pred_tokens.mean(dim=1).view(B, self.latent_dim, 1,1,1).expand(B, self.latent_dim, Tm, Hm, Wm)
        out = {"latent": latent.detach(), "pred_param": pred_latent}
        if self.specialization_enabled:
            out["per_expert"] = per_expert
            out["gating_weights"] = weights
            out["gating_full"] = full_dist
        return out

    def diffusion_loss(self, batch, t_batch):
        clean_video = batch['videos']
        latent = self.video_enc(clean_video)
        beta = self.snn_swarm.backbone.beta.to(clean_video.device)
        alpha = 1 - beta
        alphabar = torch.cumprod(alpha, dim=0)
        eps = torch.randn_like(latent)
        a_bar_t = alphabar[t_batch].view(-1, *([1] * (latent.dim()-1)))
        noisy = (a_bar_t.sqrt()) * latent + ((1 - a_bar_t).sqrt()) * eps
        # conditioning batch with noisy video reconstruction
        batch_noisy = dict(batch)
        batch_noisy['videos'] = self.video_dec(noisy)
        model_out = self.forward(batch_noisy, t_batch)
        pred = model_out['pred_param']
        if self.objective == 'epsilon':
            target = eps
            diff_loss = torch.mean((pred - target)**2)
        else:  # v parameterization
            v_target = self._epsilon_to_v(latent, eps, a_bar_t)
            diff_loss = torch.mean((pred - v_target)**2)
        if not self.specialization_enabled:
            total_loss = diff_loss
        else:
            with torch.no_grad():
                decoded_noisy = self.video_dec(noisy)
                feats = extract_basic_features(decoded_noisy)
            targets = [feats[name] for name,_ in FEATURE_MAP]
            per_expert = model_out['per_expert']
            preds = self.feature_heads(per_expert)
            spec_losses = []
            weights_gate = model_out['gating_weights']
            for i,(pred_i,target_i) in enumerate(zip(preds, targets)):
                t_norm = (target_i - target_i.mean(dim=0, keepdim=True)) / (target_i.std(dim=0, keepdim=True) + self.spec_eps)
                p_norm = (pred_i - pred_i.mean(dim=0, keepdim=True)) / (pred_i.std(dim=0, keepdim=True) + self.spec_eps)
                l2 = (p_norm - t_norm).pow(2).mean(dim=1)
                if self.spec_topk_only:
                    gate_w = weights_gate[:, i]
                    spec_losses.append((l2 * gate_w).sum() / gate_w.sum().clamp_min(1e-6))
                else:
                    spec_losses.append(l2.mean())
            spec_loss = torch.stack(spec_losses).mean()
            total_loss = diff_loss + self.spec_loss_weight * spec_loss
            # diversity loss (cosine off-diagonal)
            if hasattr(self.config, 'diversity') and self.config.diversity.get('loss_weight', 0.0) > 0:
                div_w = self.config.diversity.get('loss_weight', 0.0)
                normed = per_expert / (per_expert.norm(dim=-1, keepdim=True)+1e-6)
                sim = torch.einsum('bed,bfd->bef', normed, normed)  # [B,E,E]
                E = sim.size(-1)
                eye = torch.eye(E, device=sim.device).unsqueeze(0)
                off = (sim - eye)
                div_loss = (off**2).mean()
                total_loss = total_loss + div_w * div_loss
        # firing rate / threshold regularization
        if self.fire_target is not None and self.fire_weight > 0 and hasattr(self.snn_swarm.backbone, 'threshold_param'):
            target_thresh = self.config.snn.get('threshold_target', 0.5)
            thr = self.snn_swarm.backbone.threshold_param
            thresh_reg = (thr - target_thresh).pow(2)
            total_loss = total_loss + self.config.snn.get('threshold_reg_weight', 0.0005) * thresh_reg
        # load balance & entropy early phase
        step_now = int(self._step_counter.item())
        if step_now < self.gating_warmup_steps and ('gating_full' in model_out):
            full = model_out['gating_full']
            mean_p = full.mean(dim=0)
            lb_loss = mean_p.pow(2).sum() - (mean_p.sum()**2)/mean_p.numel()
            ent = -(full * (full.clamp_min(1e-9).log())).sum(dim=-1).mean()
            total_loss = total_loss + self.load_balance_weight * lb_loss - self.entropy_weight * ent
        self._step_counter += 1
        return total_loss

    @torch.no_grad()
    def sample_ddim(self, cond_batch, steps: int = 50, eta: float = 0.0):
        self.eval()
        device = cond_batch['videos'].device
        beta = self.snn_swarm.backbone.beta.to(device)
        alpha = 1 - beta
        alphabar = torch.cumprod(alpha, dim=0)  # [T]
        T_total = beta.size(0)
        # choose sampling timesteps uniformly
        step_indices = torch.linspace(0, T_total-1, steps, device=device).long().flip(0)
        B = cond_batch['videos'].size(0)
        latent_shape = self.video_enc(cond_batch['videos']).shape
        x = torch.randn(latent_shape, device=device)
        for i, t in enumerate(step_indices):
            # curriculum restrict
            step = int(self._step_counter.item())
            if self.timestep_curriculum_steps > 0:
                frac = min(1.0, step / float(self.timestep_curriculum_steps))
                max_t_allowed = max(1, int(frac * (self.total_timesteps-1)))
                t = t.clamp(max=max_t_allowed)
            t_batch = torch.full((B,), int(t.item()), device=device, dtype=torch.long)
            a_bar_t = alphabar[t_batch].view(-1, *([1]*(x.dim()-1)))
            # Predict parameter
            # Build conditioning with current decoded approximation
            cond_batch_iter = dict(cond_batch)
            cond_batch_iter['videos'] = self.video_dec(x)
            out = self.forward(cond_batch_iter, t_batch)
            pred = out['pred_param']
            if self.objective == 'epsilon':
                eps_hat = pred
                x0_hat = (x - (1 - a_bar_t).sqrt() * eps_hat) / a_bar_t.sqrt().clamp_min(1e-8)
            else:  # v-param
                eps_hat = self._v_to_epsilon(pred, x, a_bar_t)
                x0_hat = (x - (1 - a_bar_t).sqrt() * eps_hat) / a_bar_t.sqrt().clamp_min(1e-8)
            if i == len(step_indices)-1:
                x = x0_hat
                break
            t_prev = step_indices[i+1]
            a_bar_prev = alphabar[t_prev].view(-1, *([1]*(x.dim()-1)))
            # DDIM update
            sigma_t = eta * ((1 - a_bar_prev)/(1 - a_bar_t) * (1 - a_bar_t / a_bar_prev)).sqrt().clamp_min(0)
            dir_xt = (1 - a_bar_prev - sigma_t**2).sqrt() * eps_hat
            x = a_bar_prev.sqrt() * x0_hat + dir_xt
            if eta > 0:
                x = x + sigma_t * torch.randn_like(x)
        return self.video_dec(x)

