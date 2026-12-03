"""ComfyUI V3 extension definitions built on ``comfy_api.latest``."""

from __future__ import annotations

from typing import Any

from comfy_api.latest import ComfyExtension, io

from .h3_exposure_luma import COLOR_MODES, H3ExposureAndLumaRestore
from .h3_pose_router import H3RefPoseRouter
from .h3_ref_upscaler import MODES, H3RefUpscaler, filenames
from .h3_vram_planner import H3VRAMPlanner

H3RefMods = io.Custom("H3_REF_MODS")


class H3RefUpscalerV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3RefUpscaler",
            display_name="H3 Reference Upscaler",
            category=H3RefUpscaler.CATEGORY,
            description=(
                "Reference-guided MiniMax H3 video and image restoration "
                "orchestrator (runs an explicit bicubic preview without an "
                "attached H3RuntimeAdapter)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Combo.Input(
                    "latent_upscaler",
                    options=filenames("latent_upscale_models"),
                ),
                io.Int.Input(
                    "target_width", default=0, min=0, max=8192, step=32,
                    tooltip="Target output width (connect ComfyUI's ResolutionSelector, or leave 0 to use scale_factor).",
                ),
                io.Int.Input(
                    "target_height", default=0, min=0, max=8192, step=32,
                    tooltip="Target output height (connect ComfyUI's ResolutionSelector, or leave 0 to use scale_factor).",
                ),
                io.Float.Input(
                    "scale_factor", default=2.0, min=1.0, max=4.0,
                    tooltip="Multiplier used when both target_width and target_height are 0.",
                ),
                io.Combo.Input(
                    "refiner_lora",
                    options=filenames("loras", optional=True),
                ),
                io.Float.Input("refiner_strength", default=0.6, min=-2.0, max=2.0),
                io.Combo.Input("restoration_mode", options=MODES),
                io.Boolean.Input("use_colormnet_prepass", default=False),
                io.Float.Input("likeness_strength", default=0.8, min=0.0, max=1.0),
                io.Float.Input("color_strength", default=0.7, min=0.0, max=1.0),
                io.Float.Input("lighting_strength", default=0.5, min=0.0, max=1.0),
                io.Float.Input("ref_retention", default=0.8, min=0.0, max=1.0),
                io.Float.Input("highlight_recovery", default=0.5, min=0.0, max=1.0),
                io.Float.Input("shadow_recovery", default=0.5, min=0.0, max=1.0),
                io.Float.Input("luma_lock_strength", default=1.0, min=0.0, max=1.0),
                io.Combo.Input("sharpness_tier", options=["soft", "balanced", "sharp"]),
                io.Float.Input("denoise", default=0.25, min=0.0, max=1.0),
                io.Int.Input("steps", default=20, min=1, max=100),
                io.Boolean.Input("auto_profile_vram", default=True),
                io.Float.Input("vram_headroom_gb", default=2.0, min=0.0, max=64.0),
                io.Int.Input("temporal_chunk_frames", default=73, min=5, max=141),
                io.Int.Input("overlap_frames", default=1, min=0, max=140),
                io.Int.Input("tile_size", default=1024, min=512, max=1536, step=32),
                io.Int.Input("tile_overlap", default=128, min=0, max=480, step=32),
                io.Image.Input("source_images", optional=True),
                io.Conditioning.Input("positive", optional=True),
                io.Image.Input("likeness_refs", optional=True),
                H3RefMods.Input("ref_mods", optional=True),
                io.Image.Input("color_refs", optional=True),
                io.Image.Input("lighting_refs", optional=True),
                io.Audio.Input("audio", optional=True),
                io.Combo.Input(
                    "extra_lora",
                    options=filenames("loras", optional=True),
                    optional=True,
                ),
                io.Float.Input(
                    "extra_lora_strength", default=0.0, min=-2.0, max=2.0, optional=True,
                ),
                io.String.Input("disk_cache_dir", default="", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Mask.Output(display_name="recovery_mask"),
                io.Audio.Output(display_name="audio"),
            ],
        )

    @classmethod
    def execute(cls, **kwargs: Any) -> io.NodeOutput:
        images, recovery_mask, audio = H3RefUpscaler().upscale(**kwargs)
        return io.NodeOutput(images, recovery_mask, audio)


class H3RefPoseRouterV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3RefPoseRouter",
            display_name="H3 Reference Pose Router",
            category=H3RefPoseRouter.CATEGORY,
            description=(
                "Deterministic luminance-layout reference router aligned to "
                "MiniMax H3 temporal chunk windows."
            ),
            inputs=[
                io.Image.Input("source_images"),
                io.Image.Input("likeness_refs"),
                io.Int.Input("temporal_chunk_frames", default=73, min=5, max=141),
            ],
            outputs=[
                io.Image.Output(display_name="likeness_refs"),
                H3RefMods.Output(display_name="ref_mods"),
            ],
        )

    @classmethod
    def execute(
        cls,
        source_images: Any,
        likeness_refs: Any,
        temporal_chunk_frames: int,
    ) -> io.NodeOutput:
        selected, ref_mods = H3RefPoseRouter().route(
            source_images, likeness_refs, temporal_chunk_frames,
        )
        return io.NodeOutput(selected, ref_mods)


class H3VRAMPlannerV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3VRAMPlanner",
            display_name="H3 VRAM Planner",
            category=H3VRAMPlanner.CATEGORY,
            description=(
                "AOT VRAM planner outputting 17k+5 context window and 32px-aligned "
                "tile sizes for ComfyUI's native MiniMaxH3ContextWindows and tiled VAE."
            ),
            inputs=[
                io.Int.Input("width", default=1920, min=64, max=8192, step=32),
                io.Int.Input("height", default=1088, min=64, max=8192, step=32),
                io.Int.Input("total_frames", default=73, min=1, max=100000),
                io.Boolean.Input("auto_profile_vram", default=True),
                io.Float.Input("vram_headroom_gb", default=2.0, min=0.0, max=64.0),
                io.Int.Input("max_context_frames", default=73, min=22, max=141, step=17),
                io.Int.Input("overlap_frames", default=22, min=5, max=124, step=17),
                io.Int.Input("max_tile_size", default=1024, min=512, max=1536, step=32),
                io.Int.Input("tile_overlap", default=128, min=0, max=480, step=32),
            ],
            outputs=[
                io.Int.Output(display_name="context_length"),
                io.Int.Output(display_name="context_overlap"),
                io.Int.Output(display_name="tile_size"),
                io.Int.Output(display_name="tile_overlap"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, **kwargs: Any) -> io.NodeOutput:
        return io.NodeOutput(*H3VRAMPlanner().plan(**kwargs))


class H3ExposureAndLumaRestoreV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="H3ExposureAndLumaRestore",
            display_name="H3 Exposure & Luma Restore",
            category=H3ExposureAndLumaRestore.CATEGORY,
            description=(
                "Highlight/shadow exposure recovery masks and CIELAB L* luminance "
                "locking outside clipped regions (bypasses clamping when luma_lock_strength=0)."
            ),
            inputs=[
                io.Image.Input("source_images"),
                io.Image.Input("restored_images"),
                io.Combo.Input(
                    "color_mode",
                    options=COLOR_MODES,
                    default=COLOR_MODES[0],
                    tooltip=(
                        "preserve_source_color: keep source color/B&W (no unwanted colorization); "
                        "monochrome_bw: force pure neutral B&W; "
                        "use_restored_color: keep model-generated color (for B&W-to-color or relighting)."
                    ),
                ),
                io.Float.Input("highlight_recovery", default=0.5, min=0.0, max=1.0),
                io.Float.Input("shadow_recovery", default=0.5, min=0.0, max=1.0),
                io.Float.Input("luma_lock_strength", default=0.8, min=0.0, max=1.0),
                io.Int.Input(
                    "detail_preserve_radius", default=15, min=0, max=64,
                    tooltip=(
                        "Radius in pixels for low-frequency luminance locking so upscaled "
                        "high-frequency detail (skin, hair, fabric) is preserved. 0 locks exact pixels."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Mask.Output(display_name="recovery_mask"),
            ],
        )

    @classmethod
    def execute(cls, **kwargs: Any) -> io.NodeOutput:
        images, mask = H3ExposureAndLumaRestore().restore(**kwargs)
        return io.NodeOutput(images, mask)


class H3RefUpscaleExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            H3VRAMPlannerV3,
            H3ExposureAndLumaRestoreV3,
            H3RefPoseRouterV3,
            H3RefUpscalerV3,
        ]


async def comfy_entrypoint() -> H3RefUpscaleExtension:
    return H3RefUpscaleExtension()
