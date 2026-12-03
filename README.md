# ComfyUI-H3-RefUpscale

**Reference-Guided Video & Image Super-Resolution, Modern Full-Color Restoration, Dynamic Range Recovery, and Infinite-Length Continuation for ComfyUI.**

> **Project Status: Initial Architecture & Scaffold (`v0.1.0-spec`)**  
> This repository is currently in its initial specification and scaffold phase. Core mathematical utilities, modular subnode interfaces, and the unified workflow template are in place, and active implementation is underway. Contributions, architectural feedback, and PRs from the ComfyUI and open-source video community are welcome—see [`docs/SPEC.md`](docs/SPEC.md) for the full technical blueprint.

---

## Why This Exists

Modern AI upscalers have gotten remarkably good at **blind restoration**—guessing high-frequency details from generalized model priors. When the source footage is reasonably clean, blind upscaling works well.

When restoring heavily degraded, low-resolution, or archival footage, blind guessing breaks down in three predictable ways:

1. **Identity Drift & Waxy Reconstruction:**  
   Take a choppy, low-resolution 1940s film clip of **Humphrey Bogart**. A blind upscaler doesn't know what Bogart actually looked like at 40—it guesses eye shape, skin pores, and suit texture from generic priors, producing plastic skin or subtle deepfake-style drift. Yet if you accompany that footage with high-resolution studio stills of Bogart from the exact same era, the pipeline theoretically has every detail it needs to reconstruct his true likeness.
2. **Dated, Sepia-Washed Colorization:**  
   Existing black-and-white restoration tools frequently produce muddy, blobby, or "two-strip" vintage color—giving actors golden-brown skin tones instead of natural complexions, or desaturating shadows into sepia. Almost nothing converts black-and-white archival footage into clean, modern, full-gamut color grounded in real period photography.
3. **Sharpened Clipping & Blown-Out Highlights:**  
   Consider classic live performance footage like **John Coltrane’s *"So What"***—shot under harsh 1959 television studio spotlights that blow out highlights on skin and brass while crushing dark suits into flat black. Standard upscalers treat blown-out `(255, 255, 255)` plateaus as real geometry and sharpen the harsh clipping edges instead of recovering the missing tonal roll-off underneath.

**`ComfyUI-H3-RefUpscale`** is built to close this gap natively inside **MiniMax H3’s 24-channel latent space**—turning archival restoration from blind hallucination into **reference-anchored reconstruction**.

---

## What It Aspires to Do

Rather than forcing users to juggle separate workflows for different restoration tasks, `ComfyUI-H3-RefUpscale` separates restoration into four decoupled control axes inside **one unified ComfyUI workflow**:

### 1. Reference-Guided Super-Resolution (`H3LikenessGuide` & `RefMods`)
* Upscales degraded video and still images directly in MiniMax H3’s 24-channel latent space using learned neural latent upscalers (`LBH-123-AI/Minimax_h3_latent_Upscaler`) and H3’s upscale refinement LoRA (`SOLRICKS/MiniMax-H3-Upscaler`), avoiding expensive VAE decode/re-encode ghosting.
* Anchors facial geometry, pores, instruments, and fabric weave to high-resolution reference stills—or pre-encoded `.safetensors` **RefMods** (`ComfyUI-MiniMaxH3Mod`)—with built-in multi-angle pose routing (`enable_pose_routing`) so profile shots pull from profile references rather than frontal portraits.

### 2. Colorspace-Agnostic Modern Colorization (`H3Colorizer`)
* Separates **Likeness Guidance** from **Color Guidance** with an explicit `B&W -> Reference Colorization` mode.
* Eliminates grayscale latent drag (with optional isolated `ColorMNet` semantic chroma pre-seeding) and pairs H3’s multi-reference conditioning with behind-the-scenes color stills or period wardrobe/set references to synthesize clean, modern color—not sepia or muddy tints.
* **Unopinionated Color Pipeline:** Inherits the chromaticity and dynamic range of your supplied `color_refs` and preserves unclamped `float32` tensor precision at the node output, allowing seamless integration with ComfyUI’s native `ImageColorSpace` or OpenColorIO/ACES nodes (Rec.709, Rec.2020, Display P3, or scene-linear workflows) without gamut clipping.

### 3. Highlight & Shadow Dynamic Range Recovery (`H3DynamicRangeRelight`)
* Detects blown-out highlights and crushed shadows in the source footage, relaxing local luminance locks inside clipped regions while boosting reference-guided reconstruction.
* Reconstructs missing brow/cheekbone detail under harsh stage lights and lifts crushed blacks into natural tonal roll-off, while preserving unclipped cinematography via mask-aware `LAB` luminance locking.

### 4. AOT VRAM Profiling & Seamless 4K Continuation (`H3ContinuationProfiler`)
* **Built for both 12–16 GB cards and 24 GB+ GPUs:** Ahead-Of-Time (AOT) memory profiling inspects available VRAM and automatically solves the maximum safe temporal chunk size and spatial tile size (with manual overrides for power users).
* Iterates through long-form footage via a streaming cursor and disk-backed latent cache, stitching chunks seamlessly using causal boundary keyframe anchoring, latent overlap cross-fading, and continuum VAE decode halos—allowing up to 4K restoration on modest hardware without boundary popping or OOM crashes.

### 5. User-Extensible LoRA Stacking
* Supports chaining upstream and inline user LoRAs (distilled Turbo step LoRAs, custom character LoRAs, or film-stock LoRAs) with structural tensor key-filtering so checkpoint branch differences never break execution.

---

## Unified Single-Workflow Architecture

`ComfyUI-H3-RefUpscale` ships with **one master workflow** (`workflows/H3_RefUpscale_Master.json`). Rather than maintaining separate graphs for colorization, relighting, or low-VRAM slicing, each capability is encapsulated in a **toggleable subnode** that plugs into the core `H3RefUpscaler` node.

Toggle `enabled` off—or press `Ctrl+B` to Bypass any subnode in ComfyUI—and the pipeline seamlessly skips that stage without breaking connections:

* **`H3RefUpscaler` (`video/MinimaxH3/upscale` — Core Engine):** Executes 24-channel latent upscaling (`LBH-123-AI`), `SOLRICKS` refiner LoRA patching, optional user Turbo/style LoRA stacking, and direct `AUDIO` passthrough.
* **`H3LikenessGuide` (Subnode — Toggleable):** Injects `likeness_refs` or pre-encoded `.safetensors` RefMods with an `enable_pose_routing` toggle to match frontal vs. profile angles per chunk.
* **`H3Colorizer` (Subnode — Toggleable):** Switches between `Color -> Color (Likeness & Relight)` and `B&W -> Reference Colorization` using `color_refs`, mask-aware `LAB` luminance locking, and an optional `ColorMNet` semantic chroma pre-pass toggle.
* **`H3DynamicRangeRelight` (Subnode — Toggleable):** Repairs blown-out highlights and crushed shadows using exposure clipping masks and optional `lighting_refs`.
* **`H3ContinuationProfiler` (Subnode — Auto/Manual Toggle):** Profiles GPU VRAM ahead of time (`auto_profile_vram = True`) to stream arbitrary-length 4K footage on 12–16 GB or 24 GB+ cards via disk-backed cursor slicing, or switches to manual chunk/tile overrides.

---

## Model Ecosystem & Acknowledgements

This project builds directly on the open-source MiniMax H3 and ComfyUI ecosystem:
* **MiniMax H3** (`MiniMaxAI`) — 24-channel video VAE and multi-reference spatiotemporal DiT backbone.
* **`LBH-123-AI/Minimax_h3_latent_Upscaler`** — Learned 2D/3D neural latent-space upscalers with 6-tier sharpness control.
* **`SOLRICKS/MiniMax-H3-Upscaler`** — H3 latent upscale refinement LoRA (`h3_upscale_refiner_int8.safetensors`).
* **`ComfyUI-MiniMaxH3Mod`** — Lightweight pre-encoded `.safetensors` reference adapters.
* **`ColorMNet`** — Optional DINOv2-based semantic video chroma propagation pre-pass.

---

## Contributing & Roadmap

We are currently auditing and implementing the core modules outlined in [`docs/SPEC.md`](docs/SPEC.md):
1. **Phase 1:** Core H3 latent upscale, modular subnode interfaces, and structural LoRA compatibility.
2. **Phase 2:** AOT VRAM profiler, disk-backed cursor continuation, and causal boundary stitching.
3. **Phase 3:** Exposure clipping masks, mask-aware `LAB` luminance harmonization, and colorspace-agnostic `B&W -> Reference Colorization` mode.
4. **Phase 4:** Multi-angle pose routing and benchmark comparison reels.

If you are building in the MiniMax H3 or ComfyUI restoration space and want to collaborate, open an issue or submit a PR against `docs/SPEC.md`.

## License
Code in this repository is licensed under the **Apache-2.0 License**. External model weights remain subject to their respective upstream licenses (MiniMax H3 Community License, Apache-2.0, etc.).