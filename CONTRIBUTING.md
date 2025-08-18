# Contributing to VASETH-001

Thank you for considering contributing to VASETH-001. This document expands on the `README.md` and gives practical guidance for adding pretrained artifacts, datasets, code changes, and deployment improvements.

If you are reading this, please start with `README.md` which contains an overview, quick smoke-run instructions, and deployment guides.

Guidelines & workflow
- Please fork the repository and create topic branches for your changes. Open a pull request against `master` with a clear description and motivation.
- Keep commits small and focused. Use conventional commit messages when convenient (e.g., `feat:`, `fix:`, `docs:`).
- Do not commit large model checkpoints or raw datasets to the repository. Use external storage (S3, GCS, HF Hub, or GitHub Releases) and add links in your PR.

Pretrained models & checkpoints
- Preferred hosting options:
  - Hugging Face Hub (recommended for model checkpoints). Use `transformers`/`huggingface_hub` upload tools.
  - Cloud storage (S3/GCS) with public or signed URLs.
  - GitHub Releases or Git LFS for small artifacts (<1GB). For larger artifacts, use cloud storage.
- When adding a pretrained artifact, include in your PR:
  - A `MODEL_REGISTRY.md` entry or a short note in your PR describing artifact name, download URL, required config, and how to load it using `torch.load()` or `transformers` APIs.
  - A small example script showing how to load the checkpoint into `VASETHModel` (preferably a loader function in `scripts/`).
- For sensitive or private checkpoints, provide instructions for private storage and how to configure credentials (do NOT commit secrets).

Datasets
- Do not upload raw datasets to the repo. Instead, provide a dataset manifest and a small script to download or preprocess data into the repository's expected format.
- Recommended dataset format for each clip:
  - `videos/` — raw video files or pre-extracted frames per clip.
  - `captions.jsonl` — newline-delimited JSON with {"clip_id":..., "caption":...} mapping to clips.
  - `audio/` — optional raw wave files aligned by clip id.
- For reproducibility, include a `datasets/README.md` in your PR describing download steps, license, and preprocessing commands.

Testing & CI
- Add pytest tests for new behavior under `tests/` and update `requirements.txt` if needed.
- The repository includes `smoke_run.py` for a lightweight wiring test — run this in CI to ensure imports and forward pass remain functional.
- If your change requires new system dependencies (CUDA, libsndfile, ffmpeg), document them clearly in the README and CI yaml.

Code style & quality
- Follow existing project style. Running `black .` and `flake8` (if configured) before committing is encouraged.
- Keep optional heavy dependencies guarded behind try/except at import time (as the repo currently uses) so that the codebase remains importable in lightweight CI environments.

Deployment & infra contributions
- Helm charts and k8s manifests live in `helm/vaseth` and `k8s/`. When changing these, include a short test (e.g., `helm template` output or an example `kubectl apply --dry-run=client`).
- Do not add provider credentials to the repo. Use GitHub Secrets or cloud-native secret stores in CI/CD.

Security & licensing
- Ensure any contributed datasets or pretrained models are compatible with the project's license and do not violate third-party terms.
- If you add third-party weights, include attribution and licensing notes in your PR description and update documentation.

Acknowledgements and support
- If your PR introduces large data or model assets, please add a short `MAINTAINERS.md` note describing who will be the primary contact.

Thanks again for contributing — your improvements make this research prototype more useful and robust for the community.
