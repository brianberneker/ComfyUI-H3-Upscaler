# ComfyUI-H3-RefUpscale

Reference-guided MiniMax H3 video and image restoration scaffold. See
[`docs/SPEC.md`](docs/SPEC.md) for the architecture and roadmap.

> **Current runtime status:** without an installed H3 adapter, `H3RefUpscaler`
> runs an explicitly logged bicubic preview. It does not run H3 inference,
> reference-guided reconstruction, or learned colorization. Real inference
> requires an integration implementing `H3RuntimeAdapter`; model weights are
> not bundled.

## Unified master workflow

Drag and drop [`workflows/H3_RefUpscale_Master.json`](workflows/H3_RefUpscale_Master.json)
directly onto the ComfyUI canvas. Every model loader node includes verified
`properties.models` metadata so ComfyUI's **Missing Models** dialog offers
one-click auto-download out of the box:

1. **Models & Prompt:** All required H3 models (`Ref2VA`, `Open-H3 2K` refiner
   LoRA, `Qwen3-VL` text encoder, 3D-conv latent upscaler, and 24-ch Video/Audio
   VAEs) auto-detect or prompt to download; adjust any dropdown if your local
   subfolders differ.
2. **Source & References:** Select a video in `LoadVideo` (optionally trim with
   `Video Slice` for fast tests), set output resolution in `ResolutionSelector`,
   and connect your likeness (`<Picture 1>`) and optional color/lighting
   (`<Picture 2>`, `Ctrl+B` to enable) references.
3. **Decode VAE Choice (Speed vs. Detail):** All VAEs below were benchmarked on
   the identical cached `1440 × 1088` (22-frame) H3 refined latent. The
   differences are subtle — `stock_int8` maximizes fine micro-detail, while
   `sol_int8` runs **2.2× faster** with a slightly smoother look that some users
   may prefer:

| Decode VAE | Size | Decode Time | Face Sharpness (Laplacian Var) | PSNR vs `fp16` | SSIM vs `fp16` | Role |
| --- | --- | --- | --- | --- | --- | --- |
| **`minimax_h3_video_vae_int8_convrot`** *(default)* | 2.7 GB | 10.5s | **28.15** | **54.42 dB** | **0.9979** | **Best quality** (matches `fp16`, 22% faster, 45% less VRAM) |
| **`minimax_h3_sol_vae_int8_convrot`** | 2.0 GB | **6.1s** | 20.91 | 42.79 dB | 0.9848 | **2.2× faster** (decode-only; slightly smoother look) |
| `minimax_h3_video_vae_fp16` | 4.9 GB | 13.5s | 27.70 | ref | 1.0000 | Stock baseline |
| `minimax_h3_mt_video_vae_int8_convrot` | 2.7 GB | 10.5s | 20.02 | 41.18 dB | 0.9798 | Softer single-pass; multi-round encode/decode loops |

The current implementation exposes `H3VRAMPlanner`, `H3ExposureAndLumaRestore`,
`H3RefPoseRouter`, and `H3RefUpscaler` via ComfyUI's V3 `comfy_entrypoint` API
(with V1 headless fallback).

## Installation and model prerequisites

Install this repository under `ComfyUI/custom_nodes/ComfyUI-H3-RefUpscale`,
install `requirements.txt` in ComfyUI's Python environment, and restart.
ComfyUI supplies PyTorch. The Registry package is `h3-ref-upscale` version
`0.1.0` (`requires-python = ">=3.10"`, targeting ComfyUI's V3 `comfy_api.latest`
extension API with V1 fallback). Project code is Apache-2.0; model licenses
remain their respective owners' terms.

An H3 adapter targets ComfyUI's native MiniMax H3 stack (`comfy/ldm/minimax/`
and `comfy_extras/nodes_minimax_h3.py`) with pluggable model choices (no single
third-party LoRA or prepass is hardcoded as a requirement):

- A MiniMax H3 base checkpoint (`ref2va` / `omniref` for multi-reference
  guidance, or `fl2va` for fast first/last-frame workflows) and **24-channel
  video VAE** (or optional fast decoder such as StreamRender-H3).
- An optional H3 latent upscaler in `latent_upscale_models` compatible with
  ComfyUI's native `MiniMaxH3LatentUpscaleWithModel`.
- Optional refiner or few-step LoRAs/adapters in `loras` (e.g., NVIDIA
  Open-H3-Regenerate-2K, `pi-H3` DWD, H3 Turbo LoRAs, or custom user LoRAs).
- Optional external colorization prepasses (such as ColorMNet) via an injected
  adapter when not relying purely on native H3 reference conditioning.

No weights are downloaded automatically, and model compatibility is validated
at runtime boundaries.

## Implemented architecture

- `core/vram_profiler.py`: AOT estimates from fp16 24-channel latents and
  workspace allowances. Temporal candidates match ComfyUI's `17k+5` H3 grid
  (`5, 22, 39, 56, 73, 90, 107, 124, 141`) with `video_latent_t(n) = 2 if n <= 5
  else ((n - 5) // 17) * 5 + 2`, and spatial tiles are 512–1536 pixels in
  32-pixel increments. Automatic mode treats requested values as ceilings;
  manual mode preserves snapped selections, even if estimated over budget.
  Estimates are not OOM guarantees.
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

Use a repository-local virtual environment. Supported interpreters are Python
3.10–3.13 (Python 3.13 matches current ComfyUI releases); a system or ComfyUI
environment must not be modified for these checks.

```sh
uv venv --python 3.13 .venv
. .venv/bin/activate
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu torch
ruff check .
pytest
```

Deactivate the environment with `deactivate`. The `.venv/` directory is ignored
by Git and can be recreated at any time. On Windows, create and activate it
with `uv venv --python 3.13 .venv` and `.venv\Scripts\Activate.ps1`.

CI creates `.venv` under Python 3.10, 3.12, and 3.13 and tests without CUDA,
ComfyUI, weights, or a server. The tests are kept in Git but omitted from
Registry archives by `.comfyignore`.
