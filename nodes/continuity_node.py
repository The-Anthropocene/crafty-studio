"""CraftyContinuityVault: Pass-through AV latent checkpoint saver."""

from __future__ import annotations

from typing import Any

from ..continuity_vault import get_default_vault, sanitize_id


def _is_nested(samples: Any) -> bool:
    return bool(getattr(samples, "is_nested", False) and hasattr(samples, "tensors") and len(samples.tensors) >= 2)


def _streams(latent: dict[str, Any]) -> tuple[Any, Any]:
    """The video and the sound of a latent. The sound is None if there is none."""
    samples = latent["samples"]
    return (samples.tensors[0], samples.tensors[1]) if _is_nested(samples) else (samples, None)


class CraftyContinuityVault:
    """Placed right after sampling (before or alongside VAE decode). Saves the full AV NestedTensor (or video tensor) checkpoint
    into <data_dir>/continuity/<session_id>/<clip_id>.safetensors + .json

    The frames that a take shares with the one before it stay in. Crafty Video Combine cuts them off after the decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "continuity_ctx": ("CRAFTY_CONTINUITY_CTX",),
                "save_checkpoint": ("BOOLEAN", {"default": True}),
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
    ):
        clip_id = self.save(samples, continuity_ctx) if save_checkpoint else ""
        return {
            "ui": {"crafty_clip_id": [clip_id] if clip_id else []},
            "result": (samples, clip_id),
        }

    def save(self, samples: dict[str, Any], continuity_ctx: dict[str, Any], draft: Any = None, clip_id: str = "") -> str:
        """Write a take into the vault, over the clip `clip_id` if there is one. Returns its id."""
        ctx = continuity_ctx if isinstance(continuity_ctx, dict) else {}
        session_id = sanitize_id(str(ctx.get("session_id") or "default"), "default")
        vid_tensor, aud_tensor = _streams(samples)
        clip_id, _meta = get_default_vault().save_checkpoint(
            session_id=session_id,
            video_latent=vid_tensor,
            audio_latent=aud_tensor,
            clip_id=clip_id or None,
            draft=draft,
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
        return clip_id

    def saved_draft(self, latent: dict[str, Any], continuity_ctx: dict[str, Any], clip_id: str) -> dict[str, Any]:
        """A take from the vault as it was before its Hi-Res pass, in the place of `latent`, which is what the Director made for it."""
        from comfy.nested_tensor import NestedTensor

        vault, session_id = get_default_vault(), str(continuity_ctx.get("session_id") or "default")
        video, audio, _meta = vault.load_checkpoint(session_id, clip_id)
        draft = vault.load_draft(session_id, clip_id)
        video = draft if draft is not None else video
        wanted, _ = _streams(latent)
        if audio is None or video.shape != wanted.shape:
            raise ValueError(
                f"The saved take {clip_id} has {tuple(video.shape[2:])} latents, and this take is set to {tuple(wanted.shape[2:])}. "
                "Use the length and size it was made with."
            )
        return {**latent, "samples": NestedTensor((video, audio))}
