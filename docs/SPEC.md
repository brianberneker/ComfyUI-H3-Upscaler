# Project Specification: `ComfyUI-H3-RefUpscale`

**Reference-Guided Video & Image Restoration, Rec.709 Colorization, Dynamic Range Recovery, and Infinite-Length Continuation for ComfyUI**

### 1. Executive Summary

**`ComfyUI-H3-RefUpscale`** is a ComfyUI custom node pack built natively in **MiniMax H3’s 24-channel latent space**. It solves blind upscaling limitations by combining learned neural latent super-resolution with decoupled multi-reference conditioning and seamless, memory-bounded continuation:

1. **Latent Spatial Super-Resolution:** Uses `LBH-123-AI/Minimax_h3_latent_Upscaler` (`2d_conv_v1` / `3d_conv_v1`) + `SOLRICKS` refiner LoRA (`h3_upscale_refiner_int8.safetensors`) to scale up to 4K without decode/re-encode ghosting.
2. **Likeness & Texture Guidance (`likeness_refs`):** Reconstructs verified facial geometry, pores, instruments, and wardrobe textures from high-res stills or `.safetensors` RefMods.
3. **True Modern Rec.709 Colorization (`color_refs`):** Decouples chrominance synthesis from monochrome luminance drag (with optional isolated `ColorMNet` semantic chroma pre-seeding) to convert B&W archival footage into clean, modern Rec.709 color without sepia/2-strip artifacts.
4. **Highlight & Shadow Recovery (`lighting_refs` + Clipping Masks):** Detects blown-out highlights and crushed blacks, locally boosts reference-guided reconstruction inside clipped zones, and preserves unclipped cinematography via mask-aware `LAB` luminance locking.
5. **AOT VRAM Profiling & Seamless Continuation:** Automatically profiles available GPU memory to size 17-frame-aligned temporal windows and 32px-aligned spatial tiles, streaming long 4K videos via a disk-backed cursor with frozen-keyframe anchoring and continuum VAE decoding.
6. **User LoRA Extensibility:** Supports upstream and inline user LoRAs (Turbo step LoRAs, film stock, custom character LoRAs) via structural tensor key-mapping.

---

### 2. End-to-End Streaming & Restoration Architecture

```
[Source Video / Frame Stream] ──► [AOT VRAM Profiler] ──► Solves (Chunk = 17k+1, Tile = 32m)
        │
        ▼ (Streaming Loop via Frame Cursor + Disk-Backed Latent Cache)
┌───────────────────────────────────────────────────────────────────────────────────┐
│ CHUNK N (with 17/34-frame overlap + Chunk N-1 Boundary Keyframe Anchor)           │
│                                                                                   │
│  1. [Exposure Analyzer] ──► Soft Highlight (>0.90) & Shadow (<0.10) Masks         │
│  2. [Optional ColorMNet Pre-Pass] ──► Semantic Rec.709 Chroma Seed (Unloaded)     │
│  3. [H3 24ch VAE Encode] ──► [LBH-123-AI Latent Upscaler (2D/3D Conv)]            │
│  4. [H3 Refiner DiT (Spatial Tiled + Block Offload)]                              │
│      • Inputs: likeness_refs + color_refs + lighting_refs + Frozen Anchor Frame   │
│      • Patches: User LoRAs + h3_upscale_refiner_int8 LoRA                         │
│      • Mask-Modulated Denoise (Boosts reconstruction inside clipped highlights)   │
│  5. [Latent Overlap Blend + Disk Cache Write]                                     │
│  6. [Continuum Halo H3 VAE Decode] ──► [Mask-Aware LAB Luma Lock] ──► Append Out  │
└───────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
[Seamless 2K/4K Rec.709 Video + Passthrough Audio]

```

---

### 3. Core Sub-Systems & Technical Details

#### A. AOT VRAM Profiler & Continuation Engine (`core/continuation.py`)

* **Ahead-Of-Time Memory Sizing (`auto_profile_vram = True`):**
* Inspects free VRAM via `comfy.model_management.get_free_memory()`, model dtype (`FP16`, `FP8`, `INT8`, `GGUF`), and target output resolution ($W_{out} \times H_{out}$).
* Computes peak activation footprint for H3’s packed spatiotemporal attention (`[B, 24, T_v, H/16, W/16]`) and 24-channel VAE decode.
* Automatically selects the largest safe **17-frame-aligned temporal chunk** (`18`, `35`, `52`, `69`, `86`, `103`, `120`, `137` frames) and **32px-aligned spatial tile size** (`512` to `1536`), scaling down gracefully so even 12 GB cards can render 4K output without OOMs.
* When `auto_profile_vram = False`, honors explicit user overrides (`temporal_chunk_frames` stepped by 17, `tile_size` stepped by 32).


* **Streaming Frame Cursor & Disk Latent Cache:**
* Iterates through long source videos using a sliding cursor (`start_frame`, `end_frame`) rather than loading the entire decoded video into RAM/VRAM.
* Writes intermediate upscaled/refined chunk latents to a temporary disk cache (`.safetensors` / memory-mapped buffer) with resume capability if a long render is interrupted.


* **Three-Stage Seam Elimination:**
1. **Frozen Keyframe Anchor:** Injects the final denoised latent frame of Chunk $N-1$ as the frozen `frame-0` keyframe of Chunk $N$ (`noise_mask = 0.0`), forcing H3’s attention layers to continue exact textures, skin tones, and grain trajectories across the boundary.
2. **17/34-Frame Latent Cross-Fade:** Overlaps adjacent chunks by 1 or 2 H3 cycles (`17` or `34` frames) and blends latents with a raised-cosine curve.
3. **Continuum Decode Halo:** Passes a 4-latent-step context halo from neighboring chunks into the H3 VAE decoder before trimming, eliminating temporal convolution boundary flicker.



#### B. Decoupled Multi-Reference Conditioning

* **`likeness_refs` (`IMAGE` batch or `H3_REFMOD`) + `likeness_strength` (0.0–1.5):** Injects facial identity, pores, and fine object geometry; supports `ref_retention` decay curve over denoising steps.
* **`color_refs` (`IMAGE` batch) + `color_strength` (0.0–1.5):** Guides chrominance (`a*b*`) reconstruction from period color photos without overriding facial structure.
* **`lighting_refs` (`IMAGE`, optional) + `lighting_strength` (0.0–1.5):** Guides specular roll-off and ambient shadow fill from well-exposed reference stills or lighting spheres.

#### C. `B&W -> Rec.709` Colorization & Highlight/Shadow Recovery

* **`restoration_mode` Toggle:**
* `Color -> Color (Likeness & Relight)`: Locks low-frequency source palette while restoring likeness and clipping.
* `B&W -> Rec.709 Colorization`: Eliminates grayscale drag to synthesize clean modern Rec.709 color, with optional isolated `ColorMNet` (`DINOv2` FP16, ~4–6 GB VRAM, immediately unloaded) semantic chroma pre-seeding.


* **Exposure Masking & Mask-Aware `LAB` Lock:**
* Generates feathered masks for blown-out highlights ($Y > 0.90$) and crushed shadows ($Y < 0.10$), boosting local denoising and reference attention inside clipped zones so missing detail is reconstructed rather than sharpened.
* Blends sharpened source `L*` luminance with H3’s reconstructed `L*` via the inverse clipping mask so unclipped lighting remains 100% faithful to the original cinematography.



#### D. User LoRA Extensibility & Strict Stage Unloading

* Accepts upstream `MODEL` inputs (supporting external LoRA loaders) plus an inline `extra_lora` slot with **structural tensor key-mapping** so pruned/distilled H3 checkpoints never fail on audio or output-head key mismatches.
* Enforces strict sequential stage unloading (`ColorMNet` $\rightarrow$ `H3 VAE Encode` $\rightarrow$ `Latent Upscaler` $\rightarrow$ `H3 DiT` $\rightarrow$ `H3 VAE Decode`) so peak VRAM never exceeds a single active stage.

---

### 4. ComfyUI Node Surface

#### Node 1: `H3RefUpscaler` (`video/MinimaxH3/upscale`)

* **Model & LoRA:** `model` (`MODEL`), `vae` (`VAE`), `latent_upscaler` (`COMBO`), `refiner_lora` (`COMBO`), `refiner_strength` (`1.0`), `extra_lora` (`COMBO`, optional), `extra_lora_strength` (`0.8`).
* **Inputs:** `source_images` (`IMAGE`), `likeness_refs` (`IMAGE`, optional), `ref_mods` (`H3_REFMOD`, optional), `color_refs` (`IMAGE`, optional), `lighting_refs` (`IMAGE`, optional), `audio` (`AUDIO`, optional).
* **Restoration Controls:**
* `restoration_mode`: `["Color -> Color (Likeness & Relight)", "B&W -> Rec.709 Colorization"]`
* `use_colormnet_prepass`: `BOOLEAN` (default `False`)
* `likeness_strength` (`0.85`), `color_strength` (`0.85`), `lighting_strength` (`0.50`), `ref_retention` (`0.80`)
* `highlight_recovery` (`0.65`), `shadow_recovery` (`0.50`), `luma_lock_strength` (`0.80`)


* **Upscale & Sampler:** `scale_factor` (`2.0`), `sharpness_tier` (`2`), `denoise` (`0.35`), `steps` (`6`).
* **Continuation & Memory:**
* `auto_profile_vram`: `BOOLEAN` (default `True`)
* `vram_headroom_gb`: `FLOAT` (default `1.5`)
* `temporal_chunk_frames`: `INT` (default `52`, min `18`, step `17` — active when `auto_profile_vram=False`)
* `overlap_frames`: `COMBO` (`[17, 34]`, default `17`)
* `tile_size`: `INT` (default `1024`, step `32` — active when `auto_profile_vram=False`), `tile_overlap` (`128`)
* `disk_cache_dir`: `STRING` (default `""` -> system temp; enables disk-backed streaming & resume)


* **Outputs:** `IMAGE` (restored frames), `MASK` (highlight/shadow recovery mask), `AUDIO` (passthrough).

#### Node 2: `H3RefPoseRouter` (`video/MinimaxH3/upscale`)

* Matches head yaw/pitch per 17-frame-aligned temporal chunk against 3–8 multi-angle stills (`likeness_refs`) so profile vs. frontal shots pull from the matching reference angle.

---

### 5. Repository Structure & 6-Day Build Plan for Neon

```text
ComfyUI-H3-RefUpscale/
├── __init__.py
├── pyproject.toml                     # Comfy Registry publishing manifest
├── requirements.txt                   # safetensors, einops, scikit-image, psutil
├── nodes/
│   ├── h3_ref_upscaler.py             # Core H3RefUpscaler node + streaming execution loop
│   └── h3_pose_router.py              # Per-chunk multi-angle facial pose router
├── core/
│   ├── vram_profiler.py               # AOT memory calculator & 17-frame / 32px grid solver
│   ├── continuation.py                # Cursor loop, disk latent cache, keyframe anchor & continuum decode
│   ├── latent_tiling.py               # 32px-aligned spatial tiling with cosine feathering
│   ├── exposure_masks.py              # Highlight/shadow clipping detection & latent mask boost
│   ├── lab_harmonizer.py              # Mask-aware LAB luminance lock & Rec.709 gamut preservation
│   ├── lora_compat.py                 # Structural key-filtering LoRA applier for H3 checkpoints
│   └── colormnet_bridge.py            # Isolated ColorMNet semantic chroma pre-pass
├── workflows/
│   ├── 01_Color_Likeness_Upscale.json
│   ├── 02_BW_to_Rec709_Colorize_Relight.json
│   └── 03_LongForm_4K_Continuation_12GB.json
└── README.md

```

#### Build Milestones

* **Day 1 — Core Latent Upscale & LoRA Compatibility:** Wire `LBH-123-AI` latent upscalers (`2d_conv_v1`/`3d_conv_v1`), `SOLRICKS` refiner LoRA with structural key-mapping, decoupled `likeness`/`color`/`lighting` reference conditioning, and strict stage unloading.
* **Day 2 — AOT VRAM Profiler & Continuation Engine:** Implement `vram_profiler.py` (solving safe `17k + 1` chunk sizes and 32px tile sizes) and `continuation.py` (streaming cursor, disk latent cache, frozen `frame-0` keyframe anchoring, 17-frame latent overlap blend, and continuum VAE decode halo).
* **Day 3 — Highlight/Shadow Recovery & `LAB` Harmonizer:** Implement `exposure_masks.py` and `lab_harmonizer.py` so blown-out stage spotlights and crushed shadows reconstruct smoothly while unclipped lighting stays locked.
* **Day 4 — `B&W -> Rec.709` Mode & Optional `ColorMNet` Bridge:** Wire `restoration_mode` toggle and isolated `ColorMNet` chroma pre-pass; test on high-contrast vintage B&W performance footage with period stills.
* **Day 5 — `H3RefPoseRouter` & Multi-Angle Testing:** Add per-chunk pose matching for moving performers and verify zero VRAM creep across multi-minute 4K continuation renders.
* **Day 6 — Workflows & Launch Assets:** Package the 3 JSON workflows, record split-screen comparison demos (*Original Degraded B&W* vs. *H3 Reference-Restored Rec.709*), and publish to GitHub, Comfy Registry, Hugging Face, and X.