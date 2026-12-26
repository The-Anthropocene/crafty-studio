"""CraftyRefNormalizer: Pure float32 aspect-preserving reference normalizer for MiniMax H3.

Prepares video clips or high-res photos for H3 REF2VA with:
  - Zero cropping (pure aspect-preserving float32 bicubic antialiased resize, snapped to 32px)
  - Exact H3 causal frame-grid trimming (17k + 5: 56f, 73f, 90f, 124f) with synced audio trim
  - Accurate H3 DiT + Qwen-VL token cost calculation
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F

from ..adapters.minimax_h3 import AUDIO_LATENT_FPS, EncoderView, encoder_size, snap_resolution_32, video_latent_t
from ..adapters.minimax_h3 import FPS as H3_FPS

log = logging.getLogger("CraftyLLMShowrunner")

PRESET_MP = {
    "H3 Video Ref · Fast (0.25 MP ≈ 640×384)": 0.25,
    "H3 Video Ref · HQ (0.50 MP ≈ 928×512)": 0.50,
    "H3 Image Ref · Identity (1.0 MP ≈ 1024px)": 1.00,
    "Custom Megapixels": 0.0,
}

FRAME_GRID_MODES = [
    "Cap 56f (~2.3s Fast)",
    "Cap 73f (~3.0s)",
    "Cap 90f (~3.75s)",
    "Cap 124f (~5.2s)",
    "Snap to H3 Causal Grid (17k + 5)",
    "Keep All Frames",
]


def _target_dims_from_mp(orig_w: int, orig_h: int, target_mp: float, snap: int = 32, downscale_only: bool = True) -> tuple[int, int]:
    w = max(1, int(orig_w))
    h = max(1, int(orig_h))
    mult = max(8, int(snap or 32))
    target_px = max(float(mult * mult), float(target_mp) * 1_000_000.0)
    cur_px = float(w * h)
    scale = math.sqrt(target_px / cur_px)
    if downscale_only:
        scale = min(1.0, scale)
    nw = max(mult, int(round(w * scale / float(mult))) * mult)
    nh = max(mult, int(round(h * scale / float(mult))) * mult)
    return nw, nh


def _snap_causal_frame_count(n_frames: int, mode: str) -> int:
    n = max(1, int(n_frames))
    if n == 1 or mode == "Keep All Frames":
        return n
    cap_map = {
        "Cap 56f (~2.3s Fast)": 56,
        "Cap 73f (~3.0s)": 73,
        "Cap 90f (~3.75s)": 90,
        "Cap 124f (~5.2s)": 124,
    }
    if mode in cap_map:
        n = min(n, cap_map[mode])
    if n <= 5:
        return n
    k = max(0, (n - 5) // 17)
    return 17 * k + 5


class CraftyRefNormalizer:
    """Zero-crop float32 reference normalizer & H3 causal frame-grid trimmer."""

    CATEGORY = "Crafty/Refine"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "INT", "INT")
    RETURN_NAMES = ("images", "audio", "token_report", "width", "height")
    FUNCTION = "normalize"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Float32 video batch or single reference photo."}),
                "preset": (
                    list(PRESET_MP.keys()),
                    {
                        "default": "H3 Video Ref · Fast (0.25 MP ≈ 640×384)",
                        "tooltip": "Target pixel budget (downscale-only, zero crop, snapped to exact 32px multiples).\n• 0.25 MP = fastest H3 video ref (~640×384)\n• 0.50 MP = sharper video ref (~928×512)\n• 1.0 MP = crisp character photo (~1024px, ~1k H3 tokens)",
                    },
                ),
                "custom_megapixels": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.05,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Used only when Preset = Custom Megapixels.",
                    },
                ),
                "snap_multiple": (
                    ["32", "16"],
                    {
                        "default": "32",
                        "tooltip": "Spatial multiple snap. H3 reads multiples of 32 px, so it would resize a 16 px size once more.",
                    },
                ),
                "h3_frame_grid": (
                    FRAME_GRID_MODES,
                    {
                        "default": "Cap 56f (~2.3s Fast)",
                        "tooltip": "Trims video refs cleanly to MiniMax H3's 17k + 5 causal frame grid (automatically ignored for single-frame images). Syncs audio length too!",
                    },
                ),
                "downscale_only": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "ON (recommended): never artificially upscales smaller refs past their native resolution.",
                    },
                ),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Optional audio stream, trimmed to match the exact kept frame count."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.5, "tooltip": "Frame rate used to compute exact synced audio trim length."}),
            },
        }

    def normalize(
        self,
        images: torch.Tensor,
        preset: str = "H3 Video Ref · Fast (0.25 MP ≈ 640×384)",
        custom_megapixels: float = 0.25,
        snap_multiple: str = "32",
        h3_frame_grid: str = "Cap 56f (~2.3s Fast)",
        downscale_only: bool = True,
        audio: dict[str, Any] | None = None,
        fps: float = 24.0,
    ):
        if images is None or images.shape[0] == 0:
            raise ValueError("[CraftyRefNormalizer] Received empty images batch.")

        orig_t, orig_h, orig_w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        keep_t = _snap_causal_frame_count(orig_t, h3_frame_grid)
        cur = images[:keep_t, ..., :3].float()

        mp = PRESET_MP.get(preset, 0.0)
        if mp <= 0.0:
            mp = max(0.05, float(custom_megapixels or 0.25))
        snap = int(snap_multiple or 32)
        nw, nh = _target_dims_from_mp(orig_w, orig_h, mp, snap=snap, downscale_only=bool(downscale_only))

        if (nw, nh) != (orig_w, orig_h):
            bchw = cur.movedim(-1, 1)
            out_chunks = []
            for start in range(0, keep_t, 32):
                sl = bchw[start : start + 32]
                resized = F.interpolate(sl, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
                out_chunks.append(resized.movedim(1, -1).clamp(0.0, 1.0))
            cur = torch.cat(out_chunks, dim=0).contiguous()
        else:
            cur = cur.contiguous()

        out_audio = audio
        eff_fps = max(1.0, float(fps or H3_FPS))
        if isinstance(audio, dict) and audio.get("waveform") is not None and keep_t < orig_t:
            sr = int(audio.get("sample_rate", 44100))
            max_samples = int(round((keep_t / eff_fps) * sr))
            wf = audio["waveform"]
            if max_samples > 0 and wf.shape[-1] > max_samples:
                out_audio = {"waveform": wf[..., :max_samples].contiguous(), "sample_rate": sr}

        # What this reference adds to every step, counted the way the Director does
        h3_w, h3_h = snap_resolution_32(nw, nh)
        lt, looks, sound, long_side, kind = 1, 1, 0, 0, "Image Ref (1f)"
        if keep_t > 1:
            lt = video_latent_t(keep_t)
            looks, long_side = math.ceil(keep_t / 12), EncoderView().clips  # the text encoder sees two small pictures a second
            sound = 2 * round(keep_t / H3_FPS * AUDIO_LATENT_FPS) if out_audio else 0
            kind = f"Video Ref ({keep_t}f / {lt} lat_t)"
        seen_w, seen_h = encoder_size(h3_w, h3_h, long_side)
        vae_tok = lt * (h3_w // 32) * (h3_h // 32) + sound
        vl_tok = looks * (seen_w // 32) * (seen_h // 32)
        tot_tok = vae_tok + vl_tok
        report = (
            f"{kind} · {orig_w}x{orig_h} -> {nw}x{nh} (0% crop · {snap}px snap) | "
            f"H3 Cost: {tot_tok:,} tok (VAE {vae_tok:,} + VL {vl_tok:,})"
        )
        log.info(f"[CraftyRefNormalizer] {report}")
        return (cur, out_audio, report, nw, nh)
