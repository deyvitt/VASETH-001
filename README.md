Project VASETH/
├── configurations/
│   ├── config.py
│   └── config.yml
├── model/
│   ├── feature_registry.py          # specialization feature heads & extraction
│   ├── gating_module.py             # top-k router
│   ├── model.py                     # VASETHModel (latent diffusion + experts)
│   ├── performer_decoder.py         # Performer-based decoder
│   ├── snn_diffusion.py             # spiking diffusion backbone & adapters
│   ├── snn_swarm.py                 # swarm wrapper & fusion
│   ├── topic_detector.py            # zero-shot topic prior
│   └── modality_detect/
│       ├── T5_Encoder.py
│       ├── audioPreprocess/
│       │   ├── audioWav.py
│       │   └── __init__.py
│       ├── ImagePreprocess/
│       │   ├── imagePatch.py
│       │   └── __init__.py
│       ├── textProcess/
│       │   ├── tokenizer.py
│       │   ├── vectorEmbedding.py
│       │   └── __init__.py
│       ├── videoPreprocess/
│       │   ├── video3DCNN.py
│       │   └── __init__.py
│       └── __init__.py
├── training/
│   ├── checkpoint.py
│   ├── dataloader.py
│   ├── datasets.json
│   ├── loss_func.py
│   ├── trainer.py
│   ├── vocab.json
│   └── __init__.py
├── evaluation/
│   ├── test.py
│   └── utils.py
├── tests/
│   └── test_core.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

## Status (Aug 16 2025)
Architecture runnable end‑to‑end in latent diffusion mode. Remaining work: large‑scale training + quality tuning.

### Recent Stability Enhancements (NEW)
Added training stabilization features for the Mixture‑of‑Spiking‑Experts diffusion core:
- Gating warm‑up: dense (soft) routing before enforcing strict top‑k to prevent early expert starvation.
- Temperature annealing: configurable schedule (`training.gating_temperature_start/end`) cooling the router distribution.
- Surrogate slope (tau) anneal: gradually sharpens spiking surrogate gradient (`training.tau_start/end`, `tau_anneal_steps`).
- Timestep curriculum: caps maximum diffusion timestep early, expanding over `training.timestep_curriculum_steps` to ease optimization.
- Adaptive thresholds: learnable SNN firing threshold parameter with mild L2 regularization toward target (`snn.threshold_target`, `snn.threshold_reg_weight`).
- Firing rate proxy regularizer: stabilizes spike activity via threshold proximity (hook point for future true spike‑rate metric).
- Load balance & entropy regularizers: (early phase) encourage expert utilization spread and avoid premature collapse; decay after warm‑up window.

Configuration keys introduced (see `configurations/config.yml`):
```
training:
  gating_warmup_steps: <int>
  gating_temperature_start: <float>
  gating_temperature_end: <float>
  tau_start: <float>
  tau_end: <float>
  tau_anneal_steps: <int>
  timestep_curriculum_steps: <int>
  load_balance_weight: <float>
  entropy_weight: <float>
  firing_rate_target: <float|null>
  firing_rate_weight: <float>

snn:
  adaptive_thresholds: true
  threshold_target: <float>
  threshold_reg_weight: <float>
```
Loss composition now (if enabled):
```
Total = Diffusion + spec_w * Specialization + div_w * Diversity
        + thresh_reg_w * ThresholdReg
        + lb_w * LoadBalance - ent_w * Entropy
```
Spike rate metric placeholder: planned upgrade will replace threshold proxy with actual spike count normalization (per expert & batch) once spike tracking buffer is finalized.

### What’s ready
1. Multimodal front‑end: T5 text, image patcher, audio MFCC, lightweight 3D CNN video encoder.
2. Latent video autoencoder: video encoded to compact 3D latent grid; diffusion operates in latent space (efficiency & quality headroom).
3. Diffusion core: cosine/linear beta schedules, ε or v parameterization, importance / uniform timestep sampling, DDIM sampler stub.
4. Mixture‑of‑Spiking‑Experts: 42 SNN adapters on a shared spiking backbone with top‑k gating (conditional compute + energy efficiency).
5. Expert specialization layer: per‑expert lightweight heads predicting low‑level feature primitives (color stats, edges, motion, texture) with auxiliary loss weighted by gating.
6. Diversity / orthogonality loss: cosine off‑diagonal penalty (configurable) to discourage expert collapse; covariance alternative available.
7. Topic prior injection: zero‑shot topic detector rescales gating logits for semantic biasing.
8. Performer decoder: merges expert + latent tokens; scalable linear attention.
9. Energy hooks: (MACs & spike counts) scaffold present for future profiling.
10. EMA (decoder + swarm) optional for sampling stability.
11. Test suite: gating sparsity, diffusion schedule, adapter isolation, v<->ε roundtrip, latent forward & loss, DDIM sampling, specialization/diversity smoke tests.

### What you still need to do
1. Real data + tokenizer integration in `training/dataloader.py` (current stubs for smoke tests only).
2. Large‑scale latent diffusion training (consider progressive resolution or curriculum on timesteps).
3. Potential upgrades: cross‑attention latent reconstruction (replace mean pooling), classifier‑free guidance, advanced sampling schedules, semantic + perceptual expert heads, energy logging dashboards.
4. Upsampling / super‑resolution stages (currently placeholder upsampler path only in config).
5. Checkpoint orchestration for multi‑stage pretraining (independent expert denoisers → joint fine‑tune).
6. Evaluate diversity strength; tune `diversity.loss_weight` to avoid over‑separation.
7. (Optional) Replace primitive feature heads with learned or pretrained perceptual/semantic heads once base specialization stabilizes.

### Run checklist
1. Install dependencies (see below) and ensure GPU acceleration for spiking + diffusion loops.
2. Run from project root: `python -m main` (adjust config path if needed).
3. Internet access (or local cache) required for: T5 weights, zero‑shot topic model.
4. Confirm input video tensor shape `[B,3,T,H,W]` with values in `[-1,1]` (matches Tanh decoder + perceptual normalization).
5. Inspect test suite: `pytest -q` to validate environment.

## Quick smoke-run (no GPU, no HF downloads)

If you want to validate the repository wiring quickly on a laptop (CPU-only) without downloading large pretrained weights, use the provided `smoke_run.py` which patches a tiny T5 stub and runs a single forward pass.

Steps (PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
# Install CPU-only PyTorch first (example):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python smoke_run.py
```

What this does:
- Instantiates `VASETHModel` with a tiny stubbed T5 encoder (so no HF downloads).
- Runs a single forward pass with random tensors that match expected input shapes.
- Prints the output keys and tensor shapes or a traceback if something fails.

Important note on functionality vs training
- The codebase is executable: core model, SNN diffusion backbone, fusion, and trainer scaffolding are implemented and importable. The smoke run verifies wiring and shapes.
- However, high-quality outputs require training and pretrained expert/checkpoint weights (not included). The smoke run does not perform any real inference quality check — it validates codepaths only.

Recommended next steps after smoke-run:
- If the smoke run succeeds and you plan to run experiments on GPUs, follow `README_deploy_multi-cloud.md` to build the GPU image and deploy to a GPU-enabled Kubernetes cluster or AWS instance.
- Prepare datasets and integrate real tokenizers/dataloaders in `training/dataloader.py` before large-scale training.

## Prototype status & resource requirements (please read)

Short summary: VASETH-001 is an experimental research prototype with functioning model code, fusion, SNN diffusion core, and trainer scaffolding. It is executable for smoke-testing and development (see `smoke_run.py`) but it is not a fully trained production model. High‑quality video generation or robust multimodal performance requires substantial datasets, pretrained checkpoints, and significant GPU compute.

What data you need
- Data types: paired video + text captions (video-level or clip-level captions), optional aligned audio and still images. For best results include diverse domains (web video, instructional, cinematic, instructional). Text should be natural language captions describing the clip; audio should be raw waveforms or precomputed features (16 kHz recommended). Frame rate and clip length: typical research setups use 8–16 frame clips at 112–256px resolution for initial experiments.
- Minimum (very small experiments): 10k–100k paired video+caption clips (useful only for debugging / proof-of-concept). Expect low-quality or overfit models.
- Practical research-scale: 100k–1M clips — reasonable baseline for topic‑specialized experts and initial multi‑modal training.
- Competitive scale: 1M–10M+ paired clips (e.g., WebVid, HowTo100M scale) for strong generalization and good text-to-video quality.

Estimated storage (preprocessed dataset, examples)
- Per 16-frame clip @112×112 (float32 latent or compressed representation) ~ 0.1–0.5 MB (highly dependent on encoding and preprocessing). Rough estimate: 1M clips -> 100–500 GB (preprocessed). Raw video storage will be much larger (TBs) depending on resolution and length.

Minimum hardware (estimates)
- Inference (single-request, CPU+GPU):
  - GPU: 16–24 GB VRAM (e.g., NVIDIA RTX 3090 / A10 / T4 for small/medium models) can run small batches and single-sample sampling, possibly with quantization.
  - Host RAM: 32 GB recommended.
  - Notes: DDIM sampling and T5 text encoder increase memory use; reduce batch size and frame resolution to fit smaller GPUs.
- Training (research/production):
  - Small-scale experiments / fine-tuning: single GPU with 24–48 GB VRAM (RTX 3090 / A100 40GB / A10) and 64 GB host RAM can run short experiments, per‑expert pretraining, and small batches.
  - Large-scale training: multi‑GPU (4+ GPUs) with 40–80 GB VRAM each (A100 40/80GB or equivalent) and 128+ GB host RAM. For fast iteration and reasonable batch sizes you will want 2–8 GPUs or a cluster.
  - Disk: working datasets (preprocessed) of hundreds of GB to multiple TB depending on dataset size.

Power usage & cost (very approximate)
- Example power draw (typical modern GPU servers under load):
  - Single GPU node (A100-class): GPU ~300–400 W; host CPU + memory + storage ~100–200 W. Total ~400–600 W under load.
  - Single RTX 3090-class node: GPU ~250–350 W; host ~100–200 W. Total ~350–550 W.
- Energy per hour: 0.35–0.6 kWh. Per day (24h): ~8.4–14.4 kWh.
- Cost: at $0.12/kWh electricity, one GPU node running 24h costs roughly $1.0–$1.7/day (not including datacenter or cloud instance markups). Cloud GPU rental rates (on-demand) are orders of magnitude higher (e.g., several dollars to tens of dollars per GPU-hour depending on instance type and region).

Practical recommendation
- Start with smoke‑runs and small-scale experiments on a single 24–48 GB GPU to validate workflows. Move to multi‑GPU A100/A10 instances for large experiments and pretraining. Use spot/spot-instance equivalents for cost savings for long runs and checkpoint frequently.

Final note
- This repository provides the implementation and deployment scaffolding. It does not include pretrained SNN expert weights, large datasets, or tuned hyperparameters for full production-quality text-to-video generation. Treat this as a research prototype: executable and useful for development, but requiring significant compute + data to reach production-level results.

## Contributing

We welcome contributions — see `CONTRIBUTING.md` for practical guidance on submitting pretrained artifacts, datasets, code, and infra changes. Start by reading this `README.md`, then follow the contributor notes in `CONTRIBUTING.md`.

### Configuration highlights (`configurations/config.yml`)
Sections now include (new stability keys appended):
- `modalities`: preprocessing hyperparams.
- `gating`: `top_k` for sparse activation.
- `snn`: swarm size (42), spiking thresholds, surrogate grad, optional `adaptive_thresholds`, `threshold_target`, `threshold_reg_weight`.
- `diffusion`: timesteps, beta schedule (cosine/linear), future: alt schedules.
- `performer`: decoder depth/head dims.
- `generation`: latent & upsampling scaffolding.
- `fusion`: cross‑modal attention control.
- `sampling`: importance exponent for timestep sampling.
- `specialization`: enable flag, loss weighting, gating‑restricted training, feature normalization epsilon.
- `diversity`: enable flag, method (`cosine_offdiag` | `covariance`), loss weight, top‑k restriction, epsilon.
- `training` (stability): `gating_warmup_steps`, temperature schedule, tau anneal, timestep curriculum, load balance + entropy weights, firing rate target/weight.

### Specialization & Diversity Losses
During diffusion training (`VASETHModel.diffusion_loss`):
1. Predicted diffusion parameter loss (ε or v) in latent space.
2. Specialization loss: per‑expert head predicts primitive feature vector extracted from current decoded noisy sample; weighted by gating probability (optionally only active experts).
3. Diversity loss: encourages orthogonality / decorrelation among aggregated expert embeddings to prevent collapse and improve coverage.
Total loss = diffusion + `specialization.loss_weight` * spec + `diversity.loss_weight` * diversity.

Switching off either: set `enable: false` in the corresponding config block.

### DDIM Sampling
`sample_ddim(cond_batch, steps, eta)` performs deterministic or stochastic (if `eta>0`) reverse diffusion in latent space, decoding final latent to video.
Future work: variable schedules (quadratic, cosine subsets), classifier‑free guidance, feature‑aware masking.

### Energy & Efficiency
Spiking adapters + top‑k gating constrain active compute; diversity ensures each active expert contributes unique information, maximizing information per MAC/spike.

### Training Strategy Suggestions
Augmented recommendations:
1. Warm‑up Phase (steps < gating_warmup_steps): keep higher temperature; monitor load balance & entropy losses; low diversity weight.
2. Anneal Phase: temperature and tau decrease; timestep curriculum expands; diversity weight can increase moderately.
3. Stabilization Phase: disable early regularizers (lb/entropy) by setting weights low or after warm‑up; introduce semantic heads or spike‑rate accurate regularizer.
4. Fine‑Tune: freeze well‑specialized experts; adjust threshold_reg to maintain target spiking sparsity.

### Roadmap (next)
- True firing rate measurement & regularizer (replace threshold proxy)
- Dynamic expert pruning / expansion
- Curriculum-aware adaptive sampling schedule
- Cross‑attention latent reconstruction
- Classifier‑free guidance & guidance scaling
- Advanced sampling schedules (quadratic, learned)
- Semantic expert heads (CLIP / motion models)
- Detailed energy profiler & dashboard
- Progressive super‑resolution stages

Suggested sources:

Video–text (for end‑to‑end training)

WebVid-2M / WebVid-10M (Hugging Face Datasets)
MSR‑VTT, MSVD (YouTube2Text), ActivityNet Captions, LSMDC, YouCook2
HowTo100M (narrated video; external download/scripts)
Video-only (denoising/SR/HD upscaling for expert pretraining)

Vimeo‑90K, REDS, GOPRO (deblurring), DAVIS 2017/2019
UCF101, HMDB51, Kinetics‑400/600/700 (for generic video pretraining)
Audio–video

VGGSound (HF), AVSpeech, AudioSet (YouTube; weak labels)
Pretrained weights you can reuse

Text: T5‑base loads automatically from Hugging Face.
Topic detector: facebook/bart‑large‑mnli loads automatically.
3D video backbones: torchvision video models (r3d_18, mc3_18, r2plus1d_18) pretrained on Kinetics; PyTorchVideo (SlowFast, X3D) model zoo.
Image backbone (optional): timm ViT (vit_base_patch16_224) if you replace/augment the simple patcher.
Performer/Transformer decoder: typically train from scratch.
SNN diffusion experts: no public weights; must pretrain per topic/domain.
Practical start

For text‑to‑video: start with WebVid‑2M (HF datasets), sample 16‑frame clips at 112×112, train end‑to‑end.
For expert pretraining: cluster data by topic using the TopicDetector; train each SNN expert as a denoiser on its subset (use your cosine beta schedule), then finetune router+decoder.
For feature warm‑starts: initialize your video encoder with torchvision r3d_18 Kinetics weights; optionally swap in a pretrained ViT for images.

Reminder: check each dataset’s license/usage terms and attribution requirements.