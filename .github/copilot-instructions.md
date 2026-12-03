# BOOTSTRAP DIRECTIVE FOR NEXT AGENT PASS (DELETE & REPLACE THIS FILE ON COMPLETION)

Before writing or refactoring implementation code, conduct a thorough architectural review of `docs/SPEC.md` and the current repository state. You have full autonomy to propose better algorithms, node topologies, or model integrations where superior methods exist.

## 1. Product Vision & Target Outcomes ("The What")
We are building a **ComfyUI custom node pack** (`ComfyUI-H3-RefUpscale`) for reference-guided video and image restoration built around the MiniMax H3 ecosystem. The tool must deliver four core capabilities cleanly inside standard ComfyUI workflows:

1. **Reference-Guided Super-Resolution:** Upscale degraded video and still images using high-resolution reference stills (or pre-encoded reference adapters) to reconstruct accurate facial likeness, skin/fabric detail, and props without identity drift.
2. **True Modern Rec.709 Colorization:** Support both Color-to-Color restoration and Black-and-White-to-Color restoration, producing crisp, modern Rec.709 color grounded in color reference stills rather than sepia-tinted or washed-out archival artifacts.
3. **Highlight & Shadow Dynamic Range Recovery:** Repair blown-out highlights and crushed shadows (such as harsh stage spotlights on vintage footage) while keeping unclipped lighting faithful to the original cinematography.
4. **Long-Form Continuation on Bounded VRAM:** Profile available GPU memory ahead of time and automatically slice, process, and stitch arbitrary-length footage up to 4K without boundary popping or out-of-memory failures on 12–16 GB cards (while scaling cleanly to 24 GB+ GPUs and allowing manual slice overrides).
5. **User Extensibility:** Allow users to layer their own custom or distilled/Turbo LoRAs alongside the restoration pipeline without checkpoint key-mismatch failures.

## 2. Your Task
1. **Audit & Refine `docs/SPEC.md`:** Evaluate the proposed architecture in `docs/SPEC.md` against current ComfyUI and MiniMax H3 ecosystem capabilities. Challenge weak assumptions, propose stronger methods if warranted, and update `docs/SPEC.md` to reflect the verified design.
2. **Replace This File (`.github/copilot-instructions.md`):** Once `docs/SPEC.md` is finalized, **completely overwrite `.github/copilot-instructions.md`** with concise, permanent repository instructions for future coding agents covering:
   - What the project is and where the source-of-truth spec lives (`docs/SPEC.md`).
   - ComfyUI custom node and Comfy Registry packaging conventions.
   - Core architectural boundaries and invariants you established.
   - Headless linting and unit-testing expectations for CI.