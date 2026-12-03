# Repository instructions

## Project and source of truth

This repository is a ComfyUI custom-node scaffold for reference-guided MiniMax
H3 image/video restoration. `docs/SPEC.md` is the source of truth for goals,
verified boundaries, and roadmap.

**Scope-preservation rule:** Requested refactors, simplifications, or
built-in-node migrations must **never** drop, remove, or narrow any capability
defined in `docs/SPEC.md` (reference-guided super-resolution, likeness/color/
lighting references, multi-angle pose routing, B&W-to-color and color-to-color
restoration, highlight/shadow recovery, long-form VRAM-bounded continuation,
and user LoRA compatibility) unless the user explicitly overrides the spec.
When replacing custom code with built-in ComfyUI nodes, preserve every spec
capability in `workflows/H3_RefUpscale_Master.json` (using bypassable/toggleable
nodes where optional).

The current implementation is not pretrained H3 inference. Without an
explicitly installed `H3RuntimeAdapter`, `H3RefUpscaler` runs a logged bicubic
preview. Do not describe the preview as learned restoration, reference
conditioning, or colorization.

## Current ComfyUI documentation references

Verify APIs against today's ComfyUI rather than outdated training assumptions:

- ComfyUI Documentation Index: <https://docs.comfy.org/llms.txt>
- ComfyUI Agent Tools & Official MCP/Skills: <https://docs.comfy.org/agent-tools>
  - Workspace MCP config: `.vscode/mcp.json` (`comfy-local` via `uvx comfy-mcp`,
    <https://github.com/Comfy-Org/comfy-mcp>)
  - Official ComfyUI skills: <https://github.com/Comfy-Org/comfy-skills>
  - Community ComfyUI MCP & skills (live `/object_info` explorer, VRAM hooks):
    <https://github.com/artokun/comfyui-mcp>
- ComfyUI V3 Custom Node Schema & Migration (`comfy_api.latest`):
  <https://docs.comfy.org/custom-nodes/v3_migration>
- ComfyUI Registry `pyproject.toml` Specification:
  <https://docs.comfy.org/registry/specifications>
- Upstream ComfyUI Repository (including `comfy/ldm/minimax/` and
  `comfy_extras/nodes_minimax_h3.py`):
  <https://github.com/Comfy-Org/ComfyUI>

## Node and Registry conventions

- Target **ComfyUI V3 (`comfy_api.latest`)** via `comfy_entrypoint()` returning
  a `ComfyExtension` (`nodes/v3_extension.py`). Note that ComfyUI's loader
  checks `NODE_CLASS_MAPPINGS` before `comfy_entrypoint`, so `__init__.py`
  exports `comfy_entrypoint` when `comfy_api.latest` is installed and falls
  back to `NODE_CLASS_MAPPINGS` only when running headlessly or on legacy V1.
- Keep ComfyUI runtime imports optional so core math and node schemas can be
  tested without a running ComfyUI installation.
- Preserve documented node IDs/ports (`H3RefUpscaler`, `H3RefPoseRouter`),
  V3 `define_schema()` inputs/outputs, and V1 `INPUT_TYPES`/`RETURN_TYPES`
  parity. Validate prompt JSON against actual node schemas.
- Ship exactly one starter workflow: `workflows/H3_RefUpscale_Master.json`.
  Do not add task-specific starter graphs. Optional stages should be
  toggleable/bypassable without stale state or hidden side effects.
- Keep Registry metadata in `pyproject.toml` with `requires-python = ">=3.10"`
  (ComfyUI supports Python 3.10–3.13, with 3.12 in CI and 3.13 in current
  official releases); PyTorch is supplied by ComfyUI. Keep tests in Git but
  excluded from Registry archives by `.comfyignore`.

## Architecture and invariants

- H3-specific loading, conditioning, sampling, VAE temporal mapping, and device
  placement belong to the injected `H3RuntimeAdapter` (or a real ComfyUI native
  adapter built against `comfy/ldm/minimax/` and `comfy_extras/nodes_minimax_h3.py`),
  not guessed private APIs.
- **MiniMax H3 temporal grid (verified against ComfyUI `nodes_minimax_h3.py`):**
  Supported chunk lengths follow **`17k + 5`** (`5, 22, 39, 56, 73, 90, 107,
  124, 141` frames — **not** `17k + 1`). Video latent length is
  `video_latent_t(n) = 2 if n <= 5 else ((n - 5) // 17) * 5 + 2` (5 latent
  steps per 17 frames plus 2 initial steps). Native H3 AV latents in ComfyUI
  are `comfy.nested_tensor.NestedTensor((video [B,24,T,H/16,W/16], audio [B,32,2,T40]))`.
- Keep spatial tiles 32-pixel-aligned. Normalize raised-cosine overlaps and use
  consistent padding and crop coordinates.
- VRAM figures are estimates, not OOM guarantees. Manual settings must not be
  silently replanned. Default latent caches are temporary (and skip frame
  hashing); explicit cache directories may persist and must be namespaced by
  model/adapter identity, settings, tensor roles/shapes, and source/reference
  data.
- Do not claim bounded RAM for full-video ComfyUI IMAGE batches; disk caching
  only bounds intermediate latents.
- Treat color space and precision explicitly. Rec.709 thresholds/LAB math apply
  only to documented normalized `[0, 1]` sRGB-compatible working-space copies.
  Do not silently clamp unclamped `float32` HDR/scene-linear/wide-gamut tensors
  when `luma_lock_strength == 0`. Update `docs/SPEC.md` when changing these
  boundaries.
- Optional ColorMNet/pose/LoRA integrations must fail or bypass explicitly;
  never fake model output or hide unrelated runtime errors.

## Validation

Use a repository-local `.venv` with Python 3.13 (or 3.10/3.12):

```sh
uv venv --python 3.13 .venv
. .venv/bin/activate
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu torch
ruff check .
pytest
```

Do not install validation dependencies into the system interpreter or a ComfyUI
environment. CI covers Python 3.10, 3.12, and 3.13 without ComfyUI, CUDA,
external weights, or optional integrations. Add targeted tests for math,
adapter boundaries, V3/V1 node schemas, cache isolation, and the single master
workflow. Do not add a new build/lint/test tool unless necessary.

### Live ComfyUI verification & console inspection

When a local ComfyUI instance is running (default `http://127.0.0.1:8188`),
agents can verify workflows autonomously without requiring manual UI checks:

- **HTTP API:** Query `/object_info/<NodeType>` to verify exact node schemas,
  `/queue` for active jobs, and `/history/<prompt_id>` for completion status,
  output metadata, and full execution tracebacks.
- **Browser / Playwright:** Load `workflows/H3_RefUpscale_Master.json` via
  ComfyUI's file input (`input[type="file"][accept*="json"]`), check
  `window.app.graph._nodes` for missing nodes or invalid combo widgets, submit
  via `await window.app.graphToPrompt()` → `POST /prompt`, and read live
  backend console logs from the bottom **LOGS** panel (`[role="tabpanel"]`).
- Use the built-in `Video Slice` node (`start_time`, `duration`) to test short
  slices quickly before running full-length clips.
