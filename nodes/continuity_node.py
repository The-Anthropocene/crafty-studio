"""CraftyContinuityVault — Pass-through AV latent checkpoint saver & overlap trimmer."""

from __future__ import annotations

from typing import Any

from ..continuity_vault import get_default_vault, sanitize_id

AUDIO_LATENT_FPS = 40.0


class CraftyContinuityVault:
    """Placed right after sampling (before or alongside VAE decode).

    1. Saves the full AV NestedTensor (or video tensor) checkpoint into
       <data_dir>/continuity/<session_id>/<clip_id>.safetensors + .json
    2. When trim_overlap_for_segment=True on a continuation take, trims the
       causal-aligned leading overlap frames so the decoded segment stitches cleanly.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "continuity_ctx": ("CRAFTY_CONTINUITY_CTX",),
                "save_checkpoint": ("BOOLEAN", {"default": True}),
                "trim_overlap_for_segment": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "clip_id")
    FUNCTION = "execute_node"
    CATEGORY = "Crafty/Showrunner"

    def execute_node(
        self,
        samples: dict[str, Any],
        continuity_ctx: dict[str, Any],
        save_checkpoint: bool = True,
        trim_overlap_for_segment: bool = True,
    ):
        out_samples, clip_id = self.process(
            samples=samples,
            continuity_ctx=continuity_ctx,
            save_checkpoint=save_checkpoint,
            trim_overlap_for_segment=trim_overlap_for_segment,
        )
        return {
            "ui": {"crafty_clip_id": [clip_id] if clip_id else []},
            "result": (out_samples, clip_id),
        }

    def process(
        self,
        samples: dict[str, Any],
        continuity_ctx: dict[str, Any],
        save_checkpoint: bool = True,
        trim_overlap_for_segment: bool = True,
    ):
        ctx = continuity_ctx if isinstance(continuity_ctx, dict) else {}
        session_id = sanitize_id(str(ctx.get("session_id") or "default"), "default")

        lat = samples["samples"]
        is_nested = bool(getattr(lat, "is_nested", False) and hasattr(lat, "tensors") and len(lat.tensors) >= 2)
        if is_nested:
            vid_tensor = lat.tensors[0]
            aud_tensor = lat.tensors[1]
        else:
            vid_tensor = lat
            aud_tensor = None

        clip_id = ""
        if save_checkpoint:
            vault = get_default_vault()
            clip_id, _meta = vault.save_checkpoint(
                session_id=session_id,
                video_latent=vid_tensor,
                audio_latent=aud_tensor,
                metadata={
                    "adapter": ctx.get("adapter", "minimax_h3"),
                    "operation": ctx.get("operation", "new"),
                    "source_clip_id": ctx.get("source_clip_id", ""),
                    "overlap_frames": int(ctx.get("overlap_frames", 0)),
                    "width": int(ctx.get("width", 0)),
                    "height": int(ctx.get("height", 0)),
                    "frame_count": int(ctx.get("frame_count", 0)),
                    "fps": float(ctx.get("fps", 24.0)),
                    "mode": ctx.get("mode", "T2VA"),
                },
            )
            print(f"[CraftyContinuityVault] Saved checkpoint: {session_id}/{clip_id} (video={tuple(vid_tensor.shape)}, audio={tuple(aud_tensor.shape) if aud_tensor is not None else None})")

        out_samples = dict(samples)
        is_continue = str(ctx.get("operation", "")).lower() == "continue"
        latent_trim_t = int(ctx.get("latent_trim_t", 0))
        residual_px = int(ctx.get("residual_pixel_trim_frames", 0))

        if trim_overlap_for_segment and is_continue:
            trimmed_vid = vid_tensor
            trimmed_aud = aud_tensor
            if latent_trim_t > 0 and vid_tensor.ndim == 5 and vid_tensor.shape[2] > latent_trim_t + 2:
                trimmed_vid = vid_tensor[:, :, latent_trim_t:, :, :].contiguous()
                if aud_tensor is not None and aud_tensor.ndim == 4:
                    fps = float(ctx.get("fps", 24.0)) or 24.0
                    trimmed_frames = (latent_trim_t // 5) * 17
                    aud_trim_t = int(round((trimmed_frames / fps) * AUDIO_LATENT_FPS))
                    if 0 < aud_trim_t < aud_tensor.shape[-1]:
                        trimmed_aud = aud_tensor[..., aud_trim_t:].contiguous()
                print(
                    f"[CraftyContinuityVault] Trimmed {latent_trim_t} causal latent tokens "
                    f"({(latent_trim_t // 5) * 17}f); residual pixel trim={residual_px}f."
                )

            if is_nested:
                import comfy.nested_tensor

                out_samples["samples"] = comfy.nested_tensor.NestedTensor((trimmed_vid, trimmed_aud))
            else:
                out_samples["samples"] = trimmed_vid
            out_samples["crafty_trim_frames"] = residual_px

        return (out_samples, clip_id)

    # Backward-compatible alias
    save_and_trim = process
