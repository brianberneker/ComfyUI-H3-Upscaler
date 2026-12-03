# ComfyUI-H3-RefUpscale — Product and Architecture Specification

## 1. Product and delivery status

ComfyUI-H3-RefUpscale is a ComfyUI node pack for reference-guided MiniMax H3
image/video restoration. Its goals are latent super-resolution, identity and
appearance guidance, reference-guided colorization, highlight/shadow recovery,
long-sequence continuation, and user LoRA compatibility.

The repository is an **integration scaffold**, not a pretrained H3 inference
implementation. The checked-in `H3RefUpscaler` currently runs an explicitly
logged bicubic preview when no runtime adapter is attached. The preview
validates orchestration, not learned reconstruction, colorization, or H3 model
compatibility. No model weights or third-party model implementation are
distributed.

“Infinite length,” “4K,” and “12–16 GB” describe design targets, not verified
performance guarantees. In particular, the current ComfyUI IMAGE interface
receives and returns whole batches; disk-backed intermediate latents do not
make those batches constant-RAM. Genuine streaming requires a chunked video
reader/writer integration.

## 2. User-facing topology: one master workflow

Ship exactly one starter drag-and-drop ComfyUI canvas workflow:

```text
workflows/H3_RefUpscale_Master.json
```

The graph is the single entry point for color-to-color restoration,
B&W-to-reference colorization, reference guidance, exposure recovery,
continuation, VRAM planning, and optional audio passthrough. Users drag the
JSON directly onto the ComfyUI canvas, adjust model dropdowns if folder paths
differ, pick a source video (or image) and optional references, toggle/bypass
optional stages (`Ctrl+B`), and run. Separate starter graphs for each task or
hardware profile must not be added.

The current graph wires ComfyUI's native `LoadVideo` → `GetVideoComponents`,
`UNETLoader`, `VAELoader`, `CLIPLoader` (`minimax`), `CLIPTextEncode`,
bypassable `LoadImage` + `H3RefPoseRouter` references, `H3RefUpscaler`, and
`CreateVideo` → `SaveVideo`.

### Modular node boundaries

The intended topology decomposes the core orchestration into independently
bypassable capabilities:

| Component | Responsibility |
| --- | --- |
| `H3RefUpscaler` | Execute the H3 runtime adapter and pass through compatible audio |
| `H3LikenessGuide` | Prepare likeness references, RefMods, and optional per-chunk pose routing |
| `H3Colorizer` | Select color mode and provide color references/prepass controls |
| `H3DynamicRangeRelight` | Produce exposure masks and relighting controls |
| `H3ContinuationProfiler` | Resolve an execution plan and continuation/cache settings |

These named subnodes are **architecture targets, not currently registered
classes**. Today, their controls are exposed directly on `H3RefUpscaler`, and
the only additional node is the deterministic `H3RefPoseRouter`. Do not
represent planned nodes as implemented in workflow metadata or documentation.
When extracted, each stage must have a typed output that preserves the
downstream payload when disabled; bypassing must not leave stale global state,
silently change unrelated controls, or invoke a missing optional dependency.

## 3. Runtime and model integration

`nodes/h3_ref_upscaler.py` defines `H3RuntimeAdapter`. Integrations attach an
implementation as `model.h3_refupscale_adapter`; the adapter owns H3-specific
model loading, device/offload policy, conditioning, sampling, VAE temporal
packing, decode mapping, and reference use. The node must not assume an
undocumented sampler or checkpoint layout.

Modern ComfyUI (`v0.47+`, <https://github.com/Comfy-Org/ComfyUI>) ships native
MiniMax H3 primitives in `comfy/ldm/minimax/` and
`comfy_extras/nodes_minimax_h3.py` (`MiniMaxH3ImageToVideo`,
`MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide`, `MiniMaxH3FunControlNetApply`,
`MiniMaxH3LatentUpscaleWithModel`, `MiniMaxH3SigmaShift`). A real ComfyUI
adapter should target these native primitives and keep model/LoRA/prepass
choices **pluggable rather than hardcoded**:

- **Base model & 24-channel VAE:** Any compatible MiniMax H3 checkpoint
  (`ref2va` / `omniref` for multi-reference guidance, or `fl2va` for fast
  first/last-frame continuation) paired with an H3 24-channel video VAE (or
  optional fast decoder such as StreamRender-H3 / `sol_vae`).
- **Latent upscaler (optional/pluggable):** Any checkpoint compatible with
  ComfyUI's native `MiniMaxH3LatentUpscaleWithModel` (e.g., community 3D-conv
  H3 latent upscalers in `latent_upscale_models`).
- **Refiner / distillation LoRAs (optional/pluggable):** Users may attach any
  compatible H3 refiner or few-step adapter (e.g., NVIDIA
  Open-H3-Regenerate-2K, `pi-H3` 2/4-step DWD, `ref2v` / `fl2v` Turbo LoRAs,
  or custom user LoRAs) via `loras` or upstream model patching.
- **Colorization / structural prepasses (optional/pluggable):** Native H3
  `ref2va` / `FunControlNet` conditioning is preferred over mandatory external
  prepasses. External prepasses such as ColorMNet remain strictly optional
  injected adapters — never a hard requirement.

Do not silently download or bundle weights. Validate model/adapter compatibility
at integration boundaries. Incompatible optional reference/LoRA targets should
be skipped with actionable diagnostics; unrelated runtime exceptions must
propagate.

## 4. Core invariants

### 4.1 Temporal and spatial geometry

- H3 temporal candidates match ComfyUI's native `comfy_extras/nodes_minimax_h3.py`
  `17k + 5` grid: `5, 22, 39, 56, 73, 90, 107, 124, 141` frames. Video latent
  length is `video_latent_t(n) = 2 if n <= 5 else ((n - 5) // 17) * 5 + 2`
  (5 latent steps per 17 frames plus 2 initial steps). Native ComfyUI H3 AV
  latents are `comfy.nested_tensor.NestedTensor((video [B,24,T,H/16,W/16], audio [B,32,2,T40]))`.
  Padding, latent stride, and crop mapping belong to the adapter's verified VAE
  contract.
- Spatial tiles are 512–1536 pixels with 32-pixel alignment. Tile origins,
  padding, feather weights, and output crop coordinates must be consistent.
- Adjacent temporal windows use half-open frame bounds and explicit overlap.
  Raised-cosine weights must be normalized so crossfades neither darken nor
  brighten constant inputs.
- A continuation adapter receives a zero-noise mask for its frozen first
  latent and source-frame decode halos. Only the adapter can map these hooks
  correctly to a particular VAE's temporal latent layout.

### 4.2 VRAM and continuation

`core/vram_profiler.py` is an AOT estimate from the packed
`[B,24,T_v,H/16,W/16]` latent shape plus explicit workspace/model allowances.
Use ComfyUI free memory when available, CUDA free memory next, and a documented
safe planning fallback otherwise. Subtract the caller's VRAM headroom.
Automatic planning selects within requested chunk/tile ceilings; manual mode
validates/snaps requested values and reports estimates without secretly
replanning the request.

An estimate is not a peak-memory measurement or an OOM guarantee: model
residency, attention backend, dtype, VAE decode, allocator fragmentation, and
adapter workspaces vary. Raise a clear error if the requested minimum cannot
fit the available budget. Never claim a specific GPU-size guarantee without
reproducible benchmarks on the exact runtime and models.

The safetensors cache must be atomic, CPU-readable, safe from pickle execution,
and correctly namespaced by adapter/model identity, settings, tensor roles,
shapes, and input/reference data. Default cache storage is temporary; explicit
directories may persist for resume. Document cleanup and the limitations of
whole-batch IMAGE memory.

### 4.3 Color management and precision

The product goal is **colorspace-agnostic interoperation**, not an implicit
conversion to Rec.709. Preserve input tensor dtype/precision and avoid clipping
or gamut conversion in the main node path. Color metadata/space must be
explicitly preserved or passed through by any IO/integration layer.

Rec.709-weighted exposure thresholds and CIELAB harmonization are valid only
when their input is known to be normalized nonlinear sRGB/Rec.709-compatible
RGB. Implement these as explicit working-space operations: convert a copy to
the documented working space, calculate masks/harmonization there, and map
results back without silently redefining scene-linear, HDR, Rec.2020, or
Display-P3 tensors. If color-space metadata or a valid conversion is missing,
make a clearly documented safe bypass/error choice. Clipping recovery is
model-guided estimation, not recovery of physically observed detail.

The current `core/lab_harmonizer.py` accepts normalized `[0,1]` sRGB-like
values and clips its LAB-to-sRGB result. It is **not** yet a
colorspace-agnostic, unclamped float32 pipeline. Do not claim that broader
behavior until it is implemented and tested, including non-sRGB/linear/HDR
inputs.

### 4.4 Optional stages and LoRA behavior

- Optional ColorMNet runs only through a real injected adapter. Missing optional
  support must warn or raise according to an explicit strictness setting, and
  always clean up resources. Never fake successful colorization.
- Apply LoRAs to cloned ComfyUI model patchers. Filter against structural target
  keys and shapes; warn when audio/output-head or otherwise incompatible keys
  are skipped. Do not catch and disguise unrelated runtime errors.
- Pose routing without landmark dependencies is only a deterministic
  luminance-layout fallback, not facial or anatomical pose detection.

## 5. Current registered API and future compatibility

The package targets ComfyUI's V3 extension API (`comfy_api.latest` via
`comfy_entrypoint()` in `nodes/v3_extension.py`; see
<https://docs.comfy.org/custom-nodes/v3_migration>) and falls back to V1
`NODE_CLASS_MAPPINGS` when `comfy_api.latest` is absent (headless tests or
legacy ComfyUI).

The current registered node set is:

- `H3RefUpscaler`: `IMAGE`, `MASK`, `AUDIO` outputs; full schemas are defined in
  `nodes/h3_ref_upscaler.py` and `nodes/v3_extension.py`.
- `H3RefPoseRouter`: selected reference images and `H3_REF_MODS`, using a
  documented deterministic fallback until an optional pose adapter exists.

The one master workflow must validate against these actual schemas. When
introducing modular nodes, preserve existing node IDs/ports where practical,
provide migration guidance for graph changes, and include headless schema and
API-JSON validation tests. `H3RefUpscaler` without an H3 adapter must continue
to identify its preview behavior clearly.

## 6. Packaging, quality, and acceptance criteria

- Registry project metadata lives in `pyproject.toml` following
  <https://docs.comfy.org/registry/specifications>.
- Keep runtime dependencies minimal and compatible with `requires-python = ">=3.10"`
  (supporting Python 3.10–3.13, matching ComfyUI's CI and official releases).
  PyTorch is supplied by the ComfyUI installation.
- Development and CI use a repository-local `.venv` (Python 3.13 locally;
  Python 3.10, 3.12, and 3.13 in CI). CI creates the environment explicitly and
  runs Ruff and CPU-only pytest without a live ComfyUI server, GPU, external
  weights, or optional pose/color packages.
- Keep tests in version control and exclude them from Registry archives with
  `.comfyignore`.
- Verify math invariants, memory fallback/manual planning, cache isolation,
  image masks and LAB bounds, adapter fallback, exact node schemas, and the one
  connected master workflow.
- Do not claim visual quality, identity fidelity, HDR restoration, or device
  performance without model-backed integration tests and disclosed test
  conditions.
