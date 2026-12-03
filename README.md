# ComfyUI-H3-RefUpscale

Reference-guided MiniMax H3 video/image super-resolution, B&W colorization,
highlight/shadow recovery, and VRAM-profiled long-form continuation for ComfyUI.

**Status: scaffold, not a pretrained H3 inference implementation.** The default
backend is an explicitly logged **bicubic CPU preview**. It exercises tiling,
chunking, caching, masks, and LAB harmonization end-to-end, but does **not** load
H3 weights, reconstruct lost detail, apply reference conditioning/LoRAs, or
colorize monochrome footage. Real inference requires an adapter implementing
`H3RuntimeAdapter`. No model weights or third-party model code are bundled.

## Installation and prerequisites

Place this repository in ComfyUI's `custom_nodes/ComfyUI-H3-RefUpscale` directory,
install `requirements.txt` using ComfyUI's Python environment, and restart
ComfyUI. PyTorch is supplied by ComfyUI. The node pack is registered as
`h3-ref-upscale` version `0.1.0`. Before publishing to the Comfy Registry,
replace `PublisherId` and the repository URL placeholder in `pyproject.toml`.
The code is Apache-2.0; pretrained models have their own licenses.

For **real inference**, provision compatible versions of:

| Model | Purpose / location |
| --- | --- |
| MiniMax H3 base checkpoint | H3 diffusion backbone, loaded as a ComfyUI `MODEL` |
| Compatible H3 **24-channel VAE** | Packed `[B,24,T_v,H/16,W/16]` latents, loaded as `VAE` |
| `LBH-123-AI/Minimax_h3_latent_Upscaler` | Latent upscaler in `ComfyUI/models/latent_upscale_models/` |
| `SOLRICKS/MiniMax-H3-Upscaler` | Refiner LoRA in `ComfyUI/models/loras/` |
| ColorMNet weights, optional | External temporal colorization runtime and adapter |

These are model prerequisites, not claims that arbitrary releases are
interchangeable. An H3 runtime must supply compatible loaders, sampling, VAE
packing, conditioning, and temporal mapping. The generic ComfyUI loaders in
the examples may need replacement with your H3 integration's loaders.
`latent_upscale_models` must be registered with `folder_paths` by that
integration; absent categories produce a safe `none` selection, not an import
failure. There are no automatic downloads or mandatory landmark packages.

## Architecture

- `core/vram_profiler.py`: conservative AOT estimates from fp16 24-channel
  latents, activation/workspace multipliers, and a model/offload allowance.
  Uses ComfyUI free memory, then CUDA, then a 4 GiB CPU planning default.
  Temporal candidates are exactly **18, 35, 52, 69, 86, 103, 120, 137** (`17k+1`);
  tiles are **512–1536**, in 32-pixel increments. Estimates assume causal
  temporal stride four, which an actual VAE integration must verify.
- `core/continuation.py`: gap-free half-open windows, raised-cosine latent
  crossfades, frame-0 zero-noise-mask and decode-halo hooks, and atomic
  `.safetensors` cache writes. No pickle deserialization.
- `core/latent_tiling.py`: 32-aligned tile origins, cropped image edges,
  positive separable raised-cosine weights, and overlap-add normalization.
  Always divide accumulated predictions by accumulated weights.
- `core/exposure_masks.py`: Rec.709-weighted luma thresholds with soft
  spatial feathering, plus `downsample_mask_to_latent` for B1HW masks.
- `core/lab_harmonizer.py`: keep source L* outside clipped regions, allow
  restored L* within them, and retain restored reference a*/b* chroma.
- `core/lora_compat.py`: clone the shared model, map LoRA keys through ComfyUI,
  and structurally filter incompatible/unsupported patches and audio/output
  branches. Unsupported formats are warned about, not guessed; unrelated
  runtime failures propagate. Supports known LoRA/LoCon and diff/set formats.
- `core/colormnet_bridge.py`: optional callable adapter, explicit fallback
  warning (or strict error), and `gc.collect()` / CUDA cache cleanup in `finally`.

Memory estimates are **not a guarantee against OOM**. Full model residency,
attention kernels, adapter buffers, and VAE decode peaks depend on the installed
runtime. Automatic mode treats selected chunk/tile sizes as upper bounds and
selects a plan within free VRAM minus headroom. It raises a clear error if the
minimum cannot fit. Manual mode snaps down to valid geometry but retains your
choices even when the estimate is over budget. Overlap must remain smaller
than the selected chunk/tile; spatial overlap snaps down to 32 pixels.

## Nodes

Both nodes are under `video/MinimaxH3/upscale`.

### H3 Reference Upscaler (`H3RefUpscaler`)

| Inputs | Meaning |
| --- | --- |
| `model`, `vae` | Compatible H3 MODEL/VAE; required graph sockets |
| `latent_upscaler` | Filename from `folder_paths.get_filename_list("latent_upscale_models")` |
| `refiner_lora`, `refiner_strength` | Optional selected refiner (`none` disables), signed strength |
| `extra_lora`, `extra_lora_strength` | Additional optional LoRA and signed strength |
| `source_images` | IMAGE batch `[frames,height,width,3]`, float `[0,1]`; must be connected to execute |
| `likeness_refs`, `color_refs`, `lighting_refs` | Optional reference IMAGE batches |
| `ref_mods` | Optional `H3_REF_MODS` from the pose router |
| `audio` | Optional AUDIO, passed through unchanged |
| `restoration_mode` | `Color -> Color (Likeness & Relight)` or `B&W -> Rec.709 Colorization` |
| `use_colormnet_prepass` | Request optional ColorMNet; warns and bypasses if unavailable |
| `likeness_strength`, `color_strength`, `lighting_strength` | Adapter conditioning weights `[0,1]` |
| `ref_retention` | Adapter reference-retention control `[0,1]` |
| `highlight_recovery`, `shadow_recovery` | Mask/recovery amounts `[0,1]` |
| `luma_lock_strength` | Source L* lock outside recovery masks; zero disables |
| `scale_factor` | Spatial multiplier `1–4` |
| `sharpness_tier` | `soft`, `balanced`, `sharp` adapter presets |
| `denoise`, `steps` | Adapter sampler controls |
| `auto_profile_vram`, `vram_headroom_gb` | Automatic fit and reserved free VRAM (GiB) |
| `temporal_chunk_frames`, `overlap_frames` | Chunk ceiling/manual length and temporal overlap |
| `tile_size`, `tile_overlap` | Output-space tile geometry in pixels |
| `disk_cache_dir` | Empty: disposable temporary cache; explicit path: persist/resume |

Outputs: **`images` (IMAGE)**, **`recovery_mask` (MASK, `[frames,H,W]`)**,
**`audio` (AUDIO)**. An unconnected optional audio input returns `None`.
Recovery masks are confidence regions, not recovered HDR data.

### H3 Reference Pose Router (`H3RefPoseRouter`)

Inputs: `source_images`, `likeness_refs`, `temporal_chunk_frames`.
Outputs: selected `likeness_refs` (one still per chunk) and `ref_mods` containing
half-open windows, selected reference indices, and normalized reference weights.
The dependency-free deterministic fallback compares normalized 8×8 luminance
layouts; it is **not anatomical pose estimation**. Equal scores choose the
first reference. Router windows use one-frame overlap and snapped manual chunk
lengths. An inference adapter should use `ref_mods["windows"]` to remap guidance
if automatic VRAM planning chooses different chunk boundaries.

## Runtime adapter contract

Attach an implementation to `model.h3_refupscale_adapter` before executing.
The protocol and `BoundaryContext` are in `nodes/h3_ref_upscaler.py`:

1. `encode(frames, vae)` returns packed 24-channel BCTHW latents.
2. `upscale(latents, checkpoint, height, width)` loads/applies the selected
   latent upscaler to the requested output tile geometry.
3. `refine(latents, model, controls, boundary)` performs H3 inference with the
   supplied references, strengths, and sampler settings. `controls` includes
   `chunk_index`. **Honor `boundary.noise_mask == 0`** for the first temporal
   latent and use the original `boundary.frame0` as the frozen global keyframe
   anchor, rather than allowing identity drift at each chunk.
4. `decode(latents, vae, frames, height, width, boundary)` returns normalized
   BHWC RGB. Apply the provided before/after source-frame context halos through
   your VAE's temporal mapping and crop the halo output. The scaffold cannot
   infer a third-party VAE's context length or packing layout.
5. `latent_overlap_steps(frames)` supplies the actual temporal packing rule.

The orchestrator repeats the last frame to the planned valid temporal length,
replicate-pads encode inputs to stride 16, and rounds decode tile dimensions
to 32 based on the padded source extent at the requested scale. It samples
decoded tiles on the original output grid to remove scaled padding without
stretching edge content, blends latent overlap per tile, then
spatially normalizes predictions and crossfades decoded chunk overlap.
Boundary images/halos are unpadded source-resolution tile crops;
`source_bounds` is `(y0,x0,y1,x1)` in original-image coordinates. The adapter
must align, encode, and apply those anchors/halos to its own latent layout.
It also owns device placement, inference/no-grad scopes, checkpoint loading,
reference conditioning, and any temporal positional offsets.

An adapter's nonempty **`cache_key` must fingerprint its implementation,
base/VAE/upscaler/LoRA weights and configuration**. It enables resume reads;
an empty key disables reuse. Persistent cache namespaces also hash source
frames, references, plan, and node settings. Cached tensors load on CPU;
adapters must move them as needed. Do not reuse a cache key after changing
weights. Delete a persistent cache directory yourself when no longer needed.

ColorMNet can be integrated separately through
`run_colormnet_prepass(frames, color_refs, weights_path=..., adapter=...)`.
Without an explicitly supplied inference adapter the node's prepass currently
bypasses with a warning; supplying weights alone cannot instantiate an unknown
external architecture. Adapter errors propagate rather than silently pretending
to colorize. The bridge always runs its cleanup hooks.

## Color and long-form limitations

Inputs/outputs are normalized nonlinear RGB with Rec.709 primaries (sRGB/D65
for scikit-image LAB conversion). This is **not** BT.709 transfer-function
conversion, gamut tagging, HDR mastering, or restoration of physically
recoverable clipped information. LAB-to-RGB gamut clipping can slightly change
L* for strongly saturated reconstructed colors. Preserve/export the desired
video color metadata in your video IO pipeline.

The latent cache bounds *working latent* RAM to current chunks and overlap
tails, not total ComfyUI IMAGE memory: ComfyUI supplies the complete input
batch, and this node must return the complete output batch and mask. Thus
“long-form” does **not** mean infinite-duration constant-RAM video IO.
Use external chunked video IO for truly streaming files. The node does not
mux, resample, trim, or time-stretch audio.

## Starter workflows

`workflows/` contains **ComfyUI API prompt JSON** (not frontend canvas graphs):

1. `01_Color_Likeness_Upscale.json`: color source with likeness guidance.
2. `02_BW_to_Rec709_Colorize_Relight.json`: monochrome source with color and
   lighting references; real colorization requires the H3 adapter.
3. `03_LongForm_4K_Continuation_12GB.json`: conservative 512px tiles, 35-frame
   ceiling, one-frame overlap, and persistent cache. The “12GB” name is a
   starting profile, not a measured hardware guarantee; 4K requires an
   appropriately sized source and selected scale.

Replace every `REPLACE_WITH_*` filename, select installed models from the node
dropdowns, and adapt loaders to your H3 runtime. LoadImage is an image-only
starter; replace it with a compatible video loader for a multi-frame IMAGE
batch and connect its AUDIO output to `audio`. SaveImage demonstrates image
outputs; use an installed video combine/export node to mux audio/video.
Submit API templates in a `/prompt` request's `prompt` field. The H3 adapter
must be installed before these templates perform learned restoration.

## Development

With Python 3.10+ and a CPU PyTorch installation:

```sh
python -m pip install -e ".[dev]"
ruff check .
pytest
```

CI checks Python 3.10 and 3.11 without CUDA, ComfyUI, model weights, a server,
or optional landmark packages. Tests cover planning and memory fallbacks,
temporal/spatial overlap math, cache persistence, masks/LAB behavior,
optional adapters, node schemas, registry loading, and preview execution.
Tests stay in Git but are excluded from Comfy Registry archives by `.comfyignore`.
