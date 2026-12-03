# Repository instructions

## Project and source of truth

This repository is a ComfyUI custom-node scaffold for reference-guided MiniMax
H3 image/video restoration. `docs/SPEC.md` is the source of truth for goals,
verified boundaries, and roadmap.

The current implementation is not pretrained H3 inference. Without an
explicitly installed `H3RuntimeAdapter`, `H3RefUpscaler` runs a logged bicubic
preview. Do not describe the preview as learned restoration, reference
conditioning, or colorization.

## Node and Registry conventions

- Keep ComfyUI runtime imports optional so core math and node schemas can be
  tested without a running ComfyUI installation.
- Preserve `NODE_CLASS_MAPPINGS`, documented node IDs/ports, and
  `INPUT_TYPES`/`RETURN_TYPES`. Validate prompt JSON against actual node schemas.
- Ship exactly one starter workflow: `workflows/H3_RefUpscale_Master.json`.
  Do not add task-specific starter graphs. Optional stages should be
  toggleable/bypassable without stale state or hidden side effects.
- Keep Registry metadata in `pyproject.toml`; PyTorch is supplied by ComfyUI.
  Keep tests in Git but excluded from Registry archives by `.comfyignore`.

## Architecture and invariants

- H3-specific loading, conditioning, sampling, VAE temporal mapping, and device
  placement belong to the injected `H3RuntimeAdapter`, not guessed ComfyUI APIs.
- Keep temporal chunks on the supported `17k+1` cycle and spatial tiles
  32-pixel-aligned. Normalize raised-cosine overlaps and use consistent padding
  and crop coordinates.
- VRAM figures are estimates, not OOM guarantees. Manual settings must not be
  silently replanned. Default latent caches are temporary; explicit cache
  directories may persist. Namespace cache entries by model/adapter identity,
  settings, tensor roles/shapes, and source/reference data.
- Do not claim bounded RAM for full-video ComfyUI IMAGE batches; disk caching
  only bounds intermediate latents.
- Treat color space and precision explicitly. Rec.709 thresholds/LAB math apply
  only to documented normalized sRGB-compatible input. Do not silently clamp,
  convert, or relabel HDR, scene-linear, or wide-gamut data. Update the SPEC
  when changing these boundaries.
- Optional ColorMNet/pose/LoRA integrations must fail or bypass explicitly;
  never fake model output or hide unrelated runtime errors.

## Validation

Run `ruff check .` and CPU-only `pytest`. CI covers Python 3.10 and 3.11 without
ComfyUI, CUDA, external weights, or optional integrations. Add targeted tests
for math, adapter boundaries, node schemas, cache isolation, and the single
master workflow. Do not add a new build/lint/test tool unless necessary.
