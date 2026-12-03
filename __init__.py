"""ComfyUI-H3-RefUpscale node registration."""

if __package__:
    from .nodes.h3_pose_router import H3RefPoseRouter
    from .nodes.h3_ref_upscaler import H3RefUpscaler
else:
    from nodes.h3_pose_router import H3RefPoseRouter
    from nodes.h3_ref_upscaler import H3RefUpscaler

NODE_CLASS_MAPPINGS = {
    "H3RefUpscaler": H3RefUpscaler,
    "H3RefPoseRouter": H3RefPoseRouter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RefUpscaler": "H3 Reference Upscaler",
    "H3RefPoseRouter": "H3 Reference Pose Router",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
