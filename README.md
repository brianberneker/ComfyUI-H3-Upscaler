# ComfyUI-H3-RefUpscale

Reference-guided MiniMax H3 video and image restoration scaffold. See
[`docs/SPEC.md`](docs/SPEC.md) for the architecture and roadmap.

> **Current runtime status:** without an installed H3 adapter, `H3RefUpscaler`
> runs an explicitly logged bicubic preview. It does not run H3 inference,
> reference-guided reconstruction, or learned colorization. Real inference
> requires an integration implementing `H3RuntimeAdapter`; model weights are
> not bundled.

## Unified master workflow

Use the single ComfyUI API-prompt template at
[`workflows/H3_RefUpscale_Master.json`](workflows/H3_RefUpscale_Master.json).
It combines the source, reference, colorization/relighting controls, memory
planning, continuation, and audio passthrough in one graph. The restoration
mode and auto/manual VRAM controls are changed on the core node; optional
connections can be bypassed without maintaining separate workflow files.

The current implementation exposes `H3RefUpscaler` and the deterministic
`H3RefPoseRouter`. The SPEC describes the planned toggleable
`H3LikenessGuide`, `H3Colorizer`, `H3DynamicRangeRelight`, and
`H3ContinuationProfiler` module boundaries. Those named modules are not
implemented nodes yet; the current core node accepts their controls directly.
The master workflow is an API prompt, not a frontend canvas export. Replace
placeholder model names and adapt generic ComfyUI loaders to the installed H3
runtime. Connect video loader IMAGE batches and AUDIO outputs as appropriate.

## Installation and model prerequisites

Install this repository under `ComfyUI/custom_nodes/ComfyUI-H3-RefUpscale`,
install `requirements.txt` in ComfyUI's Python environment, and restart.
ComfyUI supplies PyTorch. The Registry package is `h3-ref-upscale` version
`0.1.0`. Replace the PublisherId and repository URL placeholders in
`pyproject.toml` before publishing. Project code is Apache-2.0; model licenses
remain their respective owners' terms.

An H3 adapter must be compatible with:

- A MiniMax H3 base checkpoint and **24-channel VAE**.
- `LBH-123-AI/Minimax_h3_latent_Upscaler` in the
  `latent_upscale_models` category.
- `SOLRICKS/MiniMax-H3-Upscaler` refiner LoRA in the `loras` category.
- Optional ColorMNet weights and a real external inference adapter.

These are prerequisites, not claims that arbitrary releases are compatible.
The runtime must supply model loading, reference conditioning, sampling, VAE
packing/temporal mapping, and device placement. No weights are downloaded
automatically. ColorMNet weights alone cannot instantiate an unknown runtime.

## Implemented architecture

- `core/vram_profiler.py`: AOT estimates from fp16 24-channel latents and
  workspace allowances. Temporal candidates are `18, 35, 52, 69, 86, 103, 120,
  137` (`17k+1`) and spatial tiles are 512–1536 pixels in 32-pixel increments.
  Automatic mode treats requested values as ceilings; manual mode preserves
  snapped selections, even if estimated over budget. Estimates are not OOM
  guarantees.
- `core/continuation.py`: gap-free chunk windows, raised-cosine latent blending,
  zero-noise frame-0 mask and decode-halo hooks, and atomic `.safetensors`
  caching. Explicit cache paths persist for resume; default caches are temporary.
- `core/latent_tiling.py`: 32-aligned tiles with positive raised-cosine
  feathering and overlap-add normalization.
- `core/exposure_masks.py` and `core/lab_harmonizer.py`: soft exposure masks
  and scikit-image LAB luminance locking for normalized nonlinear RGB.
- `core/lora_compat.py`: structural patch filtering through ComfyUI's LoRA API;
  unsupported or mismatched patches are warned and skipped.
- `core/colormnet_bridge.py`: optional injected ColorMNet adapter with explicit
  fallback/error and cleanup hooks.
- `nodes/h3_ref_upscaler.py`: `H3RuntimeAdapter` protocol and an explicit
  bicubic `PreviewAdapter` fallback.

ComfyUI passes full input and output IMAGE batches to this node. Disk-backed
latent caching bounds intermediate latent storage, **not** full video memory;
external streaming video IO is required for constant-RAM file processing.
Likewise the node passes audio through but does not mux, resample, or trim it.

The color utilities operate on normalized nonlinear RGB with Rec.709 primaries
and an sRGB/D65 LAB conversion. They do not perform HDR recovery, transfer
function conversion, gamut tagging, or OCIO/ACES colorspace management.
Clipped source detail cannot be physically recovered without a model prior.

## Nodes

Both nodes are in `video/MinimaxH3/upscale`.

### H3 Reference Upscaler

Required inputs: `model`, `vae`, `latent_upscaler`, `refiner_lora`,
`refiner_strength`, restoration and sampler controls, exposure controls,
`auto_profile_vram`, `vram_headroom_gb`, chunk/overlap, and tile size/overlap.
Optional inputs: `source_images` (must be connected to execute), `likeness_refs`,
`ref_mods`, `color_refs`, `lighting_refs`, `audio`, `extra_lora`,
`extra_lora_strength`, and `disk_cache_dir`. See `INPUT_TYPES` for exact
defaults and types.

Outputs are `images` (IMAGE), `recovery_mask` (MASK), and `audio` (AUDIO
passthrough). Empty `disk_cache_dir` uses a disposable system temporary cache;
an explicit directory enables resumable cache reuse. A nonempty adapter
`cache_key` must fingerprint adapter code, model/VAE/upscaler/LoRA weights, and
configuration.

An H3 adapter attaches as `model.h3_refupscale_adapter` and implements
`encode`, `upscale`, `refine`, `decode`, and `latent_overlap_steps`. The
orchestrator supplies a zero noise mask at the first latent and source-frame
context halos; adapters must map them to the VAE's actual temporal layout.

### H3 Reference Pose Router

Selects one reference per temporal window with deterministic 8×8 luminance
layout similarity. This dependency-free fallback is not anatomical pose
estimation. It returns selected reference images and `ref_mods` containing
windows, indices, and normalized weights. An H3 adapter may replace the
fallback with actual pose analysis.

## Development

With Python 3.10+ and CPU PyTorch installed:

```sh
python -m pip install -e ".[dev]"
ruff check .
pytest
```

CI tests Python 3.10 and 3.11 without CUDA, ComfyUI, weights, or a server.
The tests are kept in Git but omitted from Registry archives by `.comfyignore`.
