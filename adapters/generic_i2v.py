"""Generic model-agnostic I2V / T2V fallback adapter (Wan / LTX / future video models)."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from ..continuity_vault import sanitize_id
from .base import BaseModelAdapter, DirectorRequest, DirectorResult
from .minimax_h3 import _load_image_tensor, _resolve_input_file


class GenericI2VAdapter(BaseModelAdapter):
    """Lightweight model-agnostic adapter using standard ComfyUI CLIP & VAE interfaces."""

    name = "generic_i2v"

    def build_conditioning(self, req: DirectorRequest) -> DirectorResult:
        import comfy.model_management

        width = max(64, int(round(req.width / 16)) * 16)
        height = max(64, int(round(req.height / 16)) * 16)
        fps = max(1.0, float(req.fps or 24.0))
        frame_count = max(1, int(round(float(req.duration) * fps)))
        # Standard 4x temporal / 8x spatial video latent shape fallback
        latent_t = max(1, ((frame_count - 1) // 4) + 1)

        tokens = req.clip.tokenize(req.prompt or "")
        positive = req.clip.encode_from_tokens_scheduled(tokens)

        first_img = req.first_frame
        if first_img is None and req.mode.upper() in ("FL2VA", "REF2VA"):
            for ci in req.cast_items or []:
                if ci.get("enabled", True) and ci.get("type", "image") == "image" and ci.get("filename"):
                    p = _resolve_input_file(str(ci["filename"]))
                    if os.path.isfile(p):
                        first_img = _load_image_tensor(p)
                        break

        if first_img is not None and req.vae is not None:
            try:
                encoded = req.vae.encode(first_img[:1])
                if encoded.ndim == 5:
                    # Expand temporal dimension to target latent_t
                    latent_tensor = torch.zeros(
                        (1, encoded.shape[1], latent_t, encoded.shape[3], encoded.shape[4]),
                        dtype=encoded.dtype,
                        device=comfy.model_management.intermediate_device(),
                    )
                    latent_tensor[:, :, :1] = encoded[:, :, :1].to(latent_tensor.device)
                else:
                    latent_tensor = torch.zeros(
                        (1, 16, latent_t, height // 8, width // 8),
                        device=comfy.model_management.intermediate_device(),
                    )
            except Exception:
                latent_tensor = torch.zeros(
                    (1, 16, latent_t, height // 8, width // 8),
                    device=comfy.model_management.intermediate_device(),
                )
        else:
            latent_tensor = torch.zeros(
                (1, 16, latent_t, height // 8, width // 8),
                device=comfy.model_management.intermediate_device(),
            )

        cont = req.continuity or {}
        session_id = sanitize_id(str(cont.get("session_id") or cont.get("session") or "default"), "default")
        continuity_ctx = {
            "adapter": self.name,
            "session_id": session_id,
            "operation": str(cont.get("operation") or "new").lower(),
            "source_clip_id": str(cont.get("source_clip_id") or cont.get("source_id") or ""),
            "save_checkpoint": bool(cont.get("save_checkpoint", True)),
            "overlap_frames": 0,
            "overlap_latent_t": 0,
            "latent_trim_t": 0,
            "residual_pixel_trim_frames": 0,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "latent_t": latent_t,
            "fps": fps,
            "mode": req.mode,
        }

        est = self.estimate_tokens(width, height, req.duration, req.cast_items, req.refmods, 0)
        token_report = (
            f"Generic I2V Report ({width}x{height} · {frame_count}f / {latent_t} lat_t · {req.mode})\n"
            f"  Est. Video Tokens: {est['video_tokens']:,}\n"
            f"  TOTAL:             {est['total_tokens']:,} tok"
        )
        return DirectorResult(
            positive=positive,
            latent={"samples": latent_tensor},
            continuity_ctx=continuity_ctx,
            token_report=token_report,
        )

    def estimate_tokens(
        self,
        width: int,
        height: int,
        duration: float,
        cast_items: list[dict[str, Any]] | None = None,
        refmods: list[dict[str, Any]] | None = None,
        overlap_frames: int = 0,
        ref_image_size: str = "match",
    ) -> dict[str, Any]:
        w = max(64, int(width or 1280))
        h = max(64, int(height or 720))
        frames = max(1, int(round(float(duration or 5.0) * 24.0)))
        lat_t = max(1, ((frames - 1) // 4) + 1)
        video_tokens = lat_t * math.ceil(w / 16) * math.ceil(h / 16)
        return {
            "width": w,
            "height": h,
            "frames": frames,
            "latent_t": lat_t,
            "video_tokens": video_tokens,
            "overlap_tokens": 0,
            "ref_tokens": 0,
            "ref_vae_tokens": 0,
            "ref_vl_tokens": 0,
            "refmod_tokens": 0,
            "audio_text_tokens": 256,
            "total_tokens": video_tokens + 256,
            "total_take1": video_tokens + 256,
            "est_sec_per_step": 0,
            "level": "fast",
            "verdict": "Generic I2V model adapter",
            "per_item_tokens": [0 for _ in (cast_items or [])],
        }
