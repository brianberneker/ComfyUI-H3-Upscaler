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

Ship exactly one starter ComfyUI API-prompt graph:

```text
workflows/H3_RefUpscale_Master.json
```

The graph is the single entry point for color-to-color restoration,
B&W-to-reference colorization, reference guidance, exposure recovery,
continuation, VRAM planning, and optional audio passthrough. Users change mode,
strengths, reference inputs, chunk/tile settings, and bypassable stages within
that graph; separate starter graphs for each task or hardware profile must not
be added.

The current graph uses the implemented `H3RefUpscaler` and
`H3RefPoseRouter`, with generic ComfyUI model/image loaders as replaceable
placeholders. API prompt JSON is not a frontend canvas workflow; loaders and
video IO nodes must be adapted to installed ComfyUI extensions. The image
preview path is not a substitute for an H3 runtime.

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

Required model ecosystem prerequisites for a real deployment:

- A compatible MiniMax H3 base model and 24-channel VAE.
- `LBH-123-AI/Minimax_h3_latent_Upscaler` in a registered
  `latent_upscale_models` folder.
- `SOLRICKS/MiniMax-H3-Upscaler` refiner LoRA in the `loras` folder.
- Optional ColorMNet weights **and** an explicitly integrated real inference
  adapter; a weights file alone does not identify a loadable architecture.

Do not silently download or bundle weights. Validate model/adapter compatibility
at integration boundaries. Incompatible optional reference/LoRA targets should
be skipped with actionable diagnostics; unrelated runtime exceptions must
propagate.

## 4. Core invariants

### 4.1 Temporal and spatial geometry

- H3 temporal candidates are `18, 35, 52, 69, 86, 103, 120, 137` frames
  (`17k + 1`). Padding, latent stride, and crop mapping belong to the adapter's
  verified VAE contract.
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

The current registered node set is:

- `H3RefUpscaler`: `IMAGE`, `MASK`, `AUDIO` outputs; full schemas are defined in
  `nodes/h3_ref_upscaler.py`.
- `H3RefPoseRouter`: selected reference images and `H3_REF_MODS`, using a
  documented deterministic fallback until an optional pose adapter exists.

The one master workflow must validate against these actual schemas. When
introducing modular nodes, preserve existing node IDs/ports where practical,
provide migration guidance for graph changes, and include headless schema and
API-JSON validation tests. `H3RefUpscaler` without an H3 adapter must continue
to identify its preview behavior clearly.

## 6. Packaging, quality, and acceptance criteria

- Registry project metadata lives in `pyproject.toml`; replace the publisher
  and repository placeholders before release.
- Keep runtime dependencies minimal and compatible with the Python versions
  declared by the project. PyTorch is supplied by the ComfyUI installation.
- CI runs Ruff and CPU-only pytest on Python 3.10 and 3.11 without a live
  ComfyUI server, GPU, external weights, or optional pose/color packages.
- Keep tests in version control and exclude them from Registry archives with
  `.comfyignore`.
- Verify math invariants, memory fallback/manual planning, cache isolation,
  image masks and LAB bounds, adapter fallback, exact node schemas, and the one
  connected master workflow.
- Do not claim visual quality, identity fidelity, HDR restoration, or device
  performance without model-backed integration tests and disclosed test
  conditions.
