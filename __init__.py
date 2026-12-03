"""ComfyUI-H3-RefUpscale node registration (V3 extension with V1 fallback)."""

from __future__ import annotations

import importlib.util

if (
    importlib.util.find_spec("comfy_api") is not None
    and importlib.util.find_spec("comfy_api.latest") is not None
):
    # ComfyUI checks NODE_CLASS_MAPPINGS before comfy_entrypoint; omit V1
    # mappings when comfy_api.latest is present so ComfyUI loads the V3 API.
    if __package__:
        from .nodes.v3_extension import comfy_entrypoint
    else:
        from nodes.v3_extension import comfy_entrypoint

    __all__ = ["comfy_entrypoint"]
else:
    if __package__:
        from .nodes.h3_exposure_luma import H3ExposureAndLumaRestore
        from .nodes.h3_pose_router import H3RefPoseRouter
        from .nodes.h3_ref_upscaler import H3RefUpscaler
        from .nodes.h3_vram_planner import H3VRAMPlanner
    else:
        from nodes.h3_exposure_luma import H3ExposureAndLumaRestore
        from nodes.h3_pose_router import H3RefPoseRouter
        from nodes.h3_ref_upscaler import H3RefUpscaler
        from nodes.h3_vram_planner import H3VRAMPlanner

    NODE_CLASS_MAPPINGS = {
        "H3VRAMPlanner": H3VRAMPlanner,
        "H3ExposureAndLumaRestore": H3ExposureAndLumaRestore,
        "H3RefPoseRouter": H3RefPoseRouter,
        "H3RefUpscaler": H3RefUpscaler,
    }
    NODE_DISPLAY_NAME_MAPPINGS = {
        "H3VRAMPlanner": "H3 VRAM Planner",
        "H3ExposureAndLumaRestore": "H3 Exposure & Luma Restore",
        "H3RefPoseRouter": "H3 Reference Pose Router",
        "H3RefUpscaler": "H3 Reference Upscaler",
    }

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
