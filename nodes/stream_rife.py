"""Crafty Stream Video Tools:
1. CraftyStreamRIFE: Zero-RAM streaming 4K/5K 48/60fps+ frame interpolation via
   ComfyUI's built-in RIFE 4.26 (FP16) + PyAV 10-bit NVENC + lossless audio mux.
2. CraftyStreamVSRDecode: Zero-RAM streaming RelayVSR Flash VAE decoder. Runs
   RelayVSR's frame-by-frame decode_frame() loop directly into 10-bit HEVC NVENC
   (up to 8K 8192x8192 on RTX 3060+) without allocating a 50+ GB CPU RAM tensor.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..adapters.minimax_h3 import _rgb
from .refine_kernels import few, new_scene, parts_of
from .video_combine import _encoder_options, _forget, _mux_audio_tensor, _next_output_path, hd_colours

try:
    import av
    from av.video.frame import PictureType
except ImportError:  # pragma: no cover - PyAV ships with ComfyUI core
    av = None
    PictureType = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

try:
    import comfy.model_management as model_management
    import comfy.utils
    import folder_paths
except ImportError:  # pragma: no cover - allows standalone unit tests outside ComfyUI
    model_management = None
    comfy = None
    folder_paths = None

# Verified PyAV BT.709 RGB->YUV swscale color tags (prevents HD BT.601/709 shift).
_OUTPUT_COLORS = {
    "color_primaries": 1,  # BT.709
    "color_trc": 1,        # BT.709
    "colorspace": 1,       # BT.709, see hd_colours
    "color_range": 1,      # MPEG / limited
}

_CODEC_CHOICES = [
    "H.265 (HEVC 10-bit NVENC)",
    "H.264 (8-bit NVENC)",
    "AV1 (10-bit NVENC · RTX 40/50)",
]

_MODE_CHOICES = [
    "Target FPS (Exact · e.g. 60fps)",
    "Multiplier (2x / 3x / 4x)",
]

_TILE_CHOICES = [
    "auto",
    "off (full frame)",
    "2x2 tiled (low VRAM / 5K+)",
]


def _resolve_video_path(raw_path: str) -> str:
    p = (raw_path or "").strip().strip('"').strip("'")
    if not p:
        return ""
    if os.path.isfile(p):
        return p
    for base in (folder_paths.get_output_directory(), folder_paths.get_input_directory()):
        cand = os.path.join(base, p)
        if os.path.isfile(cand):
            return cand
    return p


def _pick_encoder(codec_choice: str, width: int = 0, height: int = 0) -> tuple[str, int, str]:
    """Return (ffmpeg_encoder_name, bit_depth, label) with safe fallback.
    H.264 NVENC caps at 4096x4096; auto-upgrades >4K to HEVC NVENC (8192x8192).
    """

    def _can_open(name: str, bits: int) -> bool:
        # FFmpeg lists every encoder it was built with, also those the card or its driver lacks, such as AV1 on an RTX 3060
        try:
            _set_up(av.CodecContext.create(name, "w"), name, width or 1920, height or 1080, Fraction(24), bits, 10).open()
            return True
        except Exception:
            return False

    over_4k = (width > 4096 or height > 4096)
    if codec_choice.startswith("AV1"):
        candidates = [("av1_nvenc", 10), ("hevc_nvenc", 10), ("libx265", 10)]
    elif codec_choice.startswith("H.264") and not over_4k:
        candidates = [("h264_nvenc", 8), ("libx264", 8)]
    else:
        if codec_choice.startswith("H.264") and over_4k:
            print(f"[CraftyStream] {width}x{height} exceeds H.264 NVENC 4K cap; upgrading to 10-bit HEVC NVENC.")
        candidates = [("hevc_nvenc", 10), ("libx265", 10), ("h264_nvenc", 8), ("libx264", 8)]

    for enc, bd in candidates:
        if _can_open(enc, bd):
            return enc, bd, codec_choice
    raise RuntimeError(f"No usable encoder found for {codec_choice}")


def _set_up(ctx: Any, encoder: str, width: int, height: int, rate: Fraction, bit_depth: int, quality: int) -> Any:
    ctx.width, ctx.height, ctx.gop_size = width, height, max(1, math.ceil(float(rate)))
    ctx.framerate, ctx.time_base, ctx.options = rate, 1 / rate, _encoder_options(encoder, quality)
    if encoder.endswith("_nvenc"):
        ctx.pix_fmt = "p010le" if bit_depth == 10 else "nv12"
    else:
        ctx.pix_fmt = "yuv420p10le" if bit_depth == 10 else "yuv420p"
    if encoder in ("hevc_nvenc", "libx265"):
        ctx.codec_tag = "hvc1"  # the only name under which iPhone, Mac and Safari play H.265
    for k, v in _OUTPUT_COLORS.items():
        setattr(ctx, k, v)
    return ctx


@contextlib.contextmanager
def _new_film(path: str, encoder: str, width: int, height: int, fps: float, bit_depth: int, quality: int) -> Iterator[tuple[Any, Any, Fraction]]:
    """An MP4 to write pictures into: container, video stream and frame rate. Cancelled or failed, the half file goes."""
    rate = Fraction(float(fps)).limit_denominator(1_000_000)
    out = av.open(path, mode="w", format="mp4")
    try:
        stream = out.add_stream(encoder, rate=rate)
        _set_up(stream.codec_context, encoder, width, height, rate, bit_depth, quality)
        yield out, stream, rate
        for pkt in stream.encode(None):
            out.mux(pkt)
        out.close()
    except BaseException:
        with contextlib.suppress(Exception):
            out.close()
        _forget(path)
        raise


def _is_second_boundary(index: int, rate: Fraction) -> bool:
    if index == 0:
        return True
    cur = Fraction(index, 1) / rate
    prev = Fraction(index - 1, 1) / rate
    return (cur.numerator // cur.denominator) > (prev.numerator // prev.denominator)


def _encode_rgb_array(
    out_container: av.container.OutputContainer,
    stream,
    rate: Fraction,
    arr: np.ndarray,
    frame_idx: int,
    bit_depth: int,
) -> None:
    fmt = "rgb48le" if bit_depth == 10 else "rgb24"
    vframe = hd_colours(av.VideoFrame.from_ndarray(arr, format=fmt), stream.codec_context.pix_fmt)
    vframe.pts = frame_idx
    vframe.time_base = Fraction(rate.denominator, rate.numerator)
    if _is_second_boundary(frame_idx, rate):
        vframe.pict_type = PictureType.I
    for pkt in stream.encode(vframe):
        out_container.mux(pkt)


# The last touch on a picture that is about to be encoded: [1, H, W, 3] and its number in the film. For CraftyRefineDesk
Finish = Callable[[torch.Tensor, int], torch.Tensor]


def _tensor_to_output_array(t_nchw: torch.Tensor, bit_depth: int) -> np.ndarray:
    """Convert (1, 3, H, W) [0..1] GPU tensor to contiguous HWC uint16 (10-bit) or uint8."""
    hwc = t_nchw[0].clamp_(0.0, 1.0).permute(1, 2, 0)
    if bit_depth == 10:
        return (hwc.float() * 65535.0).round_().to(torch.int32).cpu().numpy().astype(np.uint16)
    return (hwc.float() * 255.0).round_().to(torch.uint8).cpu().numpy()


def _array_to_gpu_tensor(arr: np.ndarray, bit_depth: int, device, dtype, align: int) -> torch.Tensor:
    """Convert HWC uint16/uint8 array -> padded (1, 3, pH, pW) GPU tensor in [0..1]."""
    scale = 1.0 / 65535.0 if bit_depth == 10 else 1.0 / 255.0
    if bit_depth == 10:
        t = torch.from_numpy(arr.astype(np.int32)).to(device=device, dtype=torch.float32).mul_(scale).to(dtype)
    else:
        t = torch.from_numpy(arr).to(device=device, dtype=torch.float32).mul_(scale).to(dtype)
    t = t.permute(2, 0, 1).unsqueeze(0).contiguous()
    if align > 1:
        from comfy.ldm.common_dit import pad_to_patch_size
        t = pad_to_patch_size(t, (align, align), padding_mode="reflect")
    return t


def _read(frame: Any, bit_depth: int) -> np.ndarray:
    """A decoded picture as HWC RGB in the depth of the new film: uint16 for 10 bits, else uint8."""
    arr = _rgb(frame, frame.format.components[0].bits > 8)
    if bit_depth == 10:
        return arr.astype(np.uint16) * 257 if arr.dtype == np.uint8 else arr  # 8 bits read as 16 would lose a step of white
    return arr if arr.dtype == np.uint8 else (arr / np.float32(257)).round().astype(np.uint8)


def _thumbnail(arr: np.ndarray) -> torch.Tensor:
    """HWC uint16/uint8 array -> [3, 32, 32] for new_scene. Every n-th pixel is plenty for that."""
    n = max(1, min(arr.shape[:2]) // 256)
    few = torch.from_numpy(arr[::n, ::n].astype(np.float32) / np.iinfo(arr.dtype).max)
    return F.adaptive_avg_pool2d(few.movedim(-1, 0), 32)


def _infer_single(model, img0: torch.Tensor, img1: torch.Tensor, timestep: float, H: int, W: int, cache: dict | None):
    out = model(img0, img1, timestep=timestep, cache=cache)
    return out[:, :, :H, :W]


def _infer_tiled_2x2(
    model,
    arr0: np.ndarray,
    arr1: np.ndarray,
    bit_depth: int,
    timestep: float,
    device,
    dtype,
    align: int,
    overlap: int = 128,
) -> torch.Tensor:
    """2x2 overlapping cosine-feathered spatial tiling for 5K/8K or low-VRAM GPUs."""
    H, W = arr0.shape[0], arr0.shape[1]
    mid_h, mid_w = H // 2, W // 2
    y_slices = [(0, min(H, mid_h + overlap)), (max(0, mid_h - overlap), H)]
    x_slices = [(0, min(W, mid_w + overlap)), (max(0, mid_w - overlap), W)]

    accum = torch.zeros((1, 3, H, W), device=device, dtype=torch.float32)
    weight = torch.zeros((1, 1, H, W), device=device, dtype=torch.float32)

    for yi, (y0, y1) in enumerate(y_slices):
        th = y1 - y0
        wy = torch.ones((th,), device=device, dtype=torch.float32)
        ramp = min(overlap * 2, th)
        if yi == 0 and y1 < H:
            r = torch.linspace(1.0, 0.0, ramp, device=device)
            wy[-ramp:] = 0.5 * (1.0 - torch.cos(math.pi * r))
        elif yi == 1 and y0 > 0:
            r = torch.linspace(0.0, 1.0, ramp, device=device)
            wy[:ramp] = 0.5 * (1.0 - torch.cos(math.pi * r))

        for xi, (x0, x1) in enumerate(x_slices):
            tw = x1 - x0
            wx = torch.ones((tw,), device=device, dtype=torch.float32)
            ramp_x = min(overlap * 2, tw)
            if xi == 0 and x1 < W:
                r = torch.linspace(1.0, 0.0, ramp_x, device=device)
                wx[-ramp_x:] = 0.5 * (1.0 - torch.cos(math.pi * r))
            elif xi == 1 and x0 > 0:
                r = torch.linspace(0.0, 1.0, ramp_x, device=device)
                wx[:ramp_x] = 0.5 * (1.0 - torch.cos(math.pi * r))

            t0 = _array_to_gpu_tensor(arr0[y0:y1, x0:x1], bit_depth, device, dtype, align)
            t1 = _array_to_gpu_tensor(arr1[y0:y1, x0:x1], bit_depth, device, dtype, align)
            pred = model(t0, t1, timestep=timestep)[:, :, :th, :tw].float()
            w2d = (wy[:, None] * wx[None, :])[None, None, :, :]
            accum[:, :, y0:y1, x0:x1] += pred * w2d
            weight[:, :, y0:y1, x0:x1] += w2d
            del t0, t1, pred

    return accum / weight.clamp_min_(1e-6)


def _needs_ffmpeg(has_audio: bool) -> None:
    if has_audio and not shutil.which("ffmpeg"):
        raise RuntimeError("Crafty needs ffmpeg on PATH to keep the sound. Install FFmpeg and restart ComfyUI.")


def _mux_audio_from_file(video_only: str, src_video: str, final_path: str, seconds: float) -> None:
    """Put the sound of `src_video` under a finished picture of `seconds`, as it is where an MP4 player can read it.

    Not with -shortest: once streams are only copied, a sound that ends early takes the last pictures with it."""
    with av.open(src_video) as src:
        playable = src.streams.audio[0].codec_context.codec.canonical_name in ("aac", "mp3", "ac3", "eac3", "alac")
    detail = ""
    for sound in (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"])[0 if playable else 1:]:
        res = subprocess.run([
            shutil.which("ffmpeg") or "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_only, "-i", src_video,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", *sound,
            "-t", f"{seconds:.6f}", "-movflags", "+faststart",
            final_path,
        ], capture_output=True)
        if res.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
            os.remove(video_only)
            return
        detail = res.stderr.decode(errors="replace")[-300:]
    _forget(final_path)
    raise RuntimeError(f"Could not put the sound back. The picture alone is at {video_only}. {detail}")


class CraftyStreamVSRDecode:
    """Zero-RAM streaming RelayVSR Flash VAE decoder directly to 10-bit NVENC .mp4."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "samples": ("LATENT",),
                "images": ("IMAGE",),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.1}),
                "detail": ("FLOAT", {
                    "default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much generative detail the Flash decoder adds on top of bicubic upscale (0.85 = natural, 1.0 = full).",
                }),
                "codec": (_CODEC_CHOICES, {"default": _CODEC_CHOICES[0]}),
                "quality": ("INT", {
                    "default": 10, "min": 0, "max": 40, "step": 1,
                    "tooltip": "NVENC ConstQP quality. 0 = lossless, 10 = visually lossless (47.6 dB PSNR, recommended).",
                }),
                "filename_prefix": ("STRING", {"default": "Crafty/video/RelayVSR-24fps"}),
                "unload_models_first": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Unload RelayVSR UNET before loading Flash VAE so 4K/5K decode gets maximum VRAM.",
                }),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "stream_decode"
    OUTPUT_NODE = True
    CATEGORY = "Crafty/Video"

    def stream_decode(
        self,
        vae,
        samples: dict,
        images: torch.Tensor,
        frame_rate: float,
        detail: float,
        codec: str,
        quality: int,
        filename_prefix: str,
        unload_models_first: bool,
        audio: dict | None = None,
        finish: Finish | None = None,
    ):
        from comfy.ldm.wan.model_vsr import relay_keyframes

        vae.throw_exception_if_invalid()
        fsm = vae.first_stage_model
        if not hasattr(fsm, "decode_frame") or not hasattr(fsm, "prepare_condition"):
            raise RuntimeError("[CraftyStreamVSRDecode] Connected VAE is not a RelayVSR Flash decoder!")

        samples_in = samples["samples"]
        out_shape = fsm.decode_output_shape(samples_in.shape, images)
        # out_shape = (B, 3, frames, out_h, out_w)
        b, _, frames, out_h, out_w = out_shape
        lq_frames, lq_height, lq_width = images.shape[:3]
        _, _, _, height, width = samples_in.shape
        depth = len(fsm.backbone.blocks)
        keyframes = relay_keyframes(lq_frames)

        has_audio = bool(audio is not None and isinstance(audio, dict) and audio.get("waveform") is not None and audio["waveform"].numel() > 0)
        _needs_ffmpeg(has_audio)
        encoder, bit_depth, _ = _pick_encoder(codec, out_w, out_h)
        final_path, subfolder = _next_output_path(filename_prefix, out_w, out_h, has_audio)
        temp_path = final_path + ".video_only.mp4"

        if unload_models_first:
            model_management.unload_all_models()
            gc.collect()
            model_management.soft_empty_cache()

        device = vae.device
        vae_dtype = vae.vae_dtype
        t0 = time.perf_counter()

        print(
            f"[CraftyStreamVSRDecode] Streaming {lq_frames}f ({lq_width}x{lq_height} -> {out_w}x{out_h} @ {frame_rate:.3g}fps) "
            f"| detail={detail:.2f} | encoder={encoder} ({bit_depth}-bit, qp={quality}) | audio={'yes' if has_audio else 'no'}"
        )

        with model_management.cuda_device_context(device):
            memory_used = vae.memory_used_decode(samples_in.shape, vae_dtype)
            model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

            x = samples_in[:1].to(device=device, dtype=vae_dtype)
            freqs = fsm.grid_rope(0, height, width, device)
            freqs_past = fsm.grid_rope(-1, height, width, device)
            pad_r = width * fsm.latent_stride - lq_width
            pad_b = height * fsm.latent_stride - lq_height

            pbar = comfy.utils.ProgressBar(lq_frames)
            tqdm_bar = tqdm(total=lq_frames, desc=f"Crafty Stream VSR ({out_w}x{out_h})", unit="f")
            written = 0
            # In order and each only once, so that a clip which is still a file can stay there
            source = (frame for part in parts_of(images, few(lq_height, lq_width)) for frame in part.split(1))

            try:
                with torch.inference_mode(), _new_film(
                    temp_path, encoder, out_w, out_h, frame_rate, bit_depth, quality
                ) as (out_container, out_stream, out_rate):
                    start = fsm.prepare_condition(x[:, :, 0], freqs)
                    for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
                        model_management.throw_exception_if_processing_interrupted()
                        end = fsm.prepare_condition(x[:, :, min(window + 1, len(keyframes) - 1)], freqs)
                        condition = list(zip(start, end))
                        history = [None] * depth

                        # Upload 1 LR frame at a time (keeps peak VRAM minimal even at 5K!)
                        for frame_i in range(first, last + 1):
                            model_management.throw_exception_if_processing_interrupted()
                            if window == 0 or frame_i > first:  # else it is the last one of the window before
                                lq = next(source)
                            lr = lq.to(device=device)[..., :3].movedim(-1, 1).mul(2.0).sub_(1.0)
                            if pad_r > 0 or pad_b > 0:
                                lr = F.pad(lr, (0, pad_r, 0, pad_b), mode="replicate")
                            decoded, history = fsm.decode_frame(lr, x.dtype, freqs, freqs_past, condition, history, detail)
                            del lr

                            if window == 0 or frame_i > first:
                                frame_01 = decoded[..., :out_h, :out_w].add_(1.0).div_(2.0).clamp_(0.0, 1.0)
                                if finish is not None:
                                    frame_01 = finish(frame_01.movedim(1, -1), written).movedim(-1, 1)
                                arr = _tensor_to_output_array(frame_01, bit_depth)
                                del frame_01
                                _encode_rgb_array(out_container, out_stream, out_rate, arr, written, bit_depth)
                                written += 1
                                pbar.update(1)
                                tqdm_bar.update(1)
                            del decoded

                        # Release past window condition & history cleanly
                        del condition, history
                        start = end
            finally:
                tqdm_bar.close()
                del x, freqs, freqs_past
                gc.collect()
                model_management.soft_empty_cache()

        audio_muxed = _mux_audio_tensor(temp_path, audio, final_path, video_duration=written / float(frame_rate))
        elapsed = time.perf_counter() - t0
        size_mb = os.path.getsize(final_path) / (1024 * 1024)
        print(
            f"[CraftyStreamVSRDecode] Done: {final_path} | {written}f @ {frame_rate:.3g}fps "
            f"({written / max(elapsed, 1e-3):.1f} fps, {elapsed:.1f}s, {size_mb:.1f} MB, audio={audio_muxed})"
        )

        ui = {
            "gifs": [
                {
                    "filename": os.path.basename(final_path),
                    "subfolder": subfolder,
                    "type": "output",
                    "format": "video/mp4",
                    "width": out_w,
                    "height": out_h,
                    "fps": frame_rate,
                }
            ]
        }
        return {"ui": ui, "result": (final_path,)}


class CraftyStreamRIFE:
    """Stream-based 4K/5K 48/60fps+ RIFE 4.26 interpolator with 10-bit NVENC output."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "interp_model": ("INTERP_MODEL",),
                "mode": (_MODE_CHOICES, {"default": _MODE_CHOICES[0]}),
                "target_fps": ("FLOAT", {
                    "default": 60.0, "min": 12.0, "max": 240.0, "step": 1.0,
                    "tooltip": "Exact target FPS in Target FPS mode (e.g. 60.0 from 24fps uses smooth fractional RIFE 4.26 timesteps, 48.0 = exact 2x).",
                }),
                "multiplier": ("INT", {
                    "default": 2, "min": 2, "max": 8, "step": 1,
                    "tooltip": "Used only in Multiplier mode (2 = 24->48fps, 3 = 24->72fps).",
                }),
                "codec": (_CODEC_CHOICES, {"default": _CODEC_CHOICES[0]}),
                "quality": ("INT", {
                    "default": 10, "min": 0, "max": 40, "step": 1,
                    "tooltip": "NVENC ConstQP quality. 0 = lossless, 10 = visually lossless (47.6 dB PSNR, recommended), 18 = smaller.",
                }),
                "filename_prefix": ("STRING", {"default": "Crafty/video/Enhanced-60fps"}),
                "keep_audio": ("BOOLEAN", {"default": True}),
                "tile_mode": (_TILE_CHOICES, {
                    "default": "auto",
                    "tooltip": "auto runs full-frame up to 4K when VRAM allows, or 2x2 cosine-feathered tiles on 5K+/tight VRAM.",
                }),
                "unload_models_first": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Free RelayVSR/RTX/H3 models from VRAM & RAM before streaming RIFE.",
                }),
            },
            "optional": {
                "video_path": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Primary upstream video path (e.g., from RTX-24fps Save; auto-ignored if upstream is muted).",
                }),
                "vsr_video_path": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Secondary upstream video path (e.g., from CraftyStreamVSRDecode; auto-ignored if muted).",
                }),
                "direct_video_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Optional direct .mp4 path (or filename inside output/ or input/) for Zero-RAM 4K/5K->60fps when upstream stages are OFF.",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "stream_interpolate"
    OUTPUT_NODE = True
    CATEGORY = "Crafty/Video"

    @staticmethod
    def _pick_source(direct_video_path: str, video_path: str, vsr_video_path: str) -> str:
        for cand in (direct_video_path, video_path, vsr_video_path):
            if cand and cand.strip():
                return cand.strip()
        return ""

    @classmethod
    def IS_CHANGED(cls, video_path="", vsr_video_path="", direct_video_path="", **kwargs):
        chosen = cls._pick_source(direct_video_path, video_path, vsr_video_path)
        resolved = _resolve_video_path(chosen)
        if resolved and os.path.isfile(resolved):
            return f"{resolved}:{os.path.getmtime(resolved)}:{kwargs}"
        return float("nan")

    def stream_interpolate(
        self,
        interp_model,
        mode: str,
        target_fps: float,
        multiplier: int,
        codec: str,
        quality: int,
        filename_prefix: str,
        keep_audio: bool,
        tile_mode: str,
        unload_models_first: bool,
        video_path: str = "",
        vsr_video_path: str = "",
        direct_video_path: str = "",
        finish: Finish | None = None,
    ):
        chosen = self._pick_source(direct_video_path, video_path, vsr_video_path)
        src_path = _resolve_video_path(chosen)
        if not src_path or not os.path.isfile(src_path):
            raise FileNotFoundError(
                f"[CraftyStreamRIFE] Video file not found: {chosen!r}. "
                "Enable RelayVSR or RTX, or paste a file path into direct_video_path."
            )

        if unload_models_first:
            model_management.unload_all_models()
            gc.collect()
            model_management.soft_empty_cache()

        in_container = av.open(src_path)
        try:
            if not in_container.streams.video:
                raise RuntimeError(f"[CraftyStreamRIFE] No video stream in {src_path}")
            in_stream = in_container.streams.video[0]
            in_stream.codec_context.thread_type = "AUTO"
            with av.open(src_path) as peek:
                H, W = _rgb(next(peek.decode(video=0))).shape[:2]  # upright, where the stream itself may lie on its side
            src_fps_frac = in_stream.average_rate or in_stream.guessed_rate or in_stream.base_rate or Fraction(24, 1)
            src_fps = float(src_fps_frac)
            if src_fps <= 0.1 or src_fps > 1000.0:
                src_fps = 24.0
            est_src_frames = int(in_stream.frames or 0)
            if est_src_frames <= 0 and in_container.duration is not None:
                est_src_frames = max(2, int(round((in_container.duration / av.time_base) * src_fps)))
            has_audio = bool(keep_audio and in_container.streams.audio and in_container.streams.audio[0].codec_context)
            _needs_ffmpeg(has_audio)

            if mode.startswith("Multiplier"):
                mult = max(2, int(multiplier))
                dst_fps = src_fps * mult
            else:
                dst_fps = float(target_fps)
                if dst_fps < src_fps:
                    dst_fps = src_fps

            ratio = src_fps / dst_fps
            est_out_frames = max(2, int(round(est_src_frames / ratio))) if est_src_frames > 0 else 100

            encoder, bit_depth, _ = _pick_encoder(codec, W, H)
            if encoder != "av1_nvenc" and codec.startswith("AV1"):
                print(f"[CraftyStreamRIFE] AV1 NVENC unavailable on this GPU; falling back to {encoder}.")

            final_path, subfolder = _next_output_path(filename_prefix, W, H, has_audio)
            temp_path = final_path + ".video_only.mp4"

            device = interp_model.load_device
            dtype = interp_model.model_dtype()
            inference_model = interp_model.model
            align = getattr(inference_model, "pad_align", 64)
            full_mem = inference_model.memory_used_forward((1, H, W, 3), dtype)

            use_tiled = False
            if tile_mode.startswith("2x2"):
                use_tiled = True
            elif tile_mode == "auto":
                free_vram = model_management.get_free_memory(device)
                if full_mem > free_vram * 0.78 or (W * H) > (4096 * 2160):
                    use_tiled = True

            load_mem = (full_mem // 3) if use_tiled else full_mem
            model_management.load_models_gpu([interp_model], memory_required=load_mem)

            print(
                f"[CraftyStreamRIFE] Streaming {os.path.basename(src_path)} ({W}x{H} @ {src_fps:.3g}fps) "
                f"-> {dst_fps:.3g}fps | encoder={encoder} ({bit_depth}-bit, qp={quality}) "
                f"| tiled={'2x2' if use_tiled else 'off'} | audio={'copy' if has_audio else 'none'}"
            )

            t0 = time.perf_counter()
            pbar = comfy.utils.ProgressBar(est_out_frames)
            tqdm_bar = tqdm(total=est_out_frames, desc=f"Crafty Stream RIFE ({dst_fps:.0f}fps)", unit="f")

            out_idx = 0
            src_idx = -1
            cuts = 0
            prev_small = None
            prev_arr = None
            prev_gpu = None
            feat_cache: dict = {}

            def write(picture: np.ndarray | torch.Tensor) -> None:
                nonlocal out_idx
                if finish is not None:
                    if isinstance(picture, np.ndarray):
                        picture = _array_to_gpu_tensor(picture, bit_depth, device, torch.float32, 1)
                    picture = finish(picture.movedim(1, -1), out_idx).movedim(-1, 1)
                if isinstance(picture, torch.Tensor):
                    picture = _tensor_to_output_array(picture, bit_depth)
                _encode_rgb_array(out_container, out_stream, out_rate, picture, out_idx, bit_depth)
                out_idx += 1
                pbar.update(1)
                tqdm_bar.update(1)

            try:
                with torch.inference_mode(), _new_film(
                    temp_path, encoder, W, H, dst_fps, bit_depth, quality
                ) as (out_container, out_stream, out_rate):
                    for packet in in_container.demux(in_stream):
                        for frame in packet.decode():
                            model_management.throw_exception_if_processing_interrupted()
                            curr_arr = _read(frame, bit_depth)
                            src_idx += 1
                            curr_small = _thumbnail(curr_arr)
                            cut = prev_small is not None and new_scene(prev_small, curr_small)
                            cuts += cut
                            prev_small = curr_small

                            if src_idx == 0:
                                prev_arr = curr_arr
                                if not use_tiled:
                                    prev_gpu = _array_to_gpu_tensor(curr_arr, bit_depth, device, dtype, align)
                                    feat_cache["img0"] = inference_model.extract_features(prev_gpu)
                                continue

                            pair_i = src_idx - 1
                            curr_gpu = None

                            while True:
                                s = out_idx * ratio
                                if s >= pair_i + 1.0 - 1e-6:
                                    break
                                model_management.throw_exception_if_processing_interrupted()
                                t = max(0.0, min(1.0, s - pair_i))

                                if t > 1.0 - 1e-4:
                                    write(curr_arr)
                                elif t < 1e-4 or cut:  # nothing lies between two scenes, so the old one stays until the cut
                                    write(prev_arr)
                                else:
                                    if use_tiled:
                                        pred = _infer_tiled_2x2(
                                            inference_model, prev_arr, curr_arr, bit_depth, t, device, dtype, align
                                        )
                                    else:
                                        if curr_gpu is None:
                                            curr_gpu = _array_to_gpu_tensor(curr_arr, bit_depth, device, dtype, align)
                                            feat_cache["img1"] = inference_model.extract_features(curr_gpu)
                                        pred = _infer_single(inference_model, prev_gpu, curr_gpu, t, H, W, feat_cache)
                                    write(pred)
                                    del pred

                            prev_arr = curr_arr
                            if not use_tiled:
                                if curr_gpu is None:
                                    curr_gpu = _array_to_gpu_tensor(curr_arr, bit_depth, device, dtype, align)
                                    feat_cache["img1"] = inference_model.extract_features(curr_gpu)
                                prev_gpu = curr_gpu
                                feat_cache["img0"] = feat_cache.pop("img1")

                    # The last picture stays as long as every other one, or the film ends before its sound
                    while prev_arr is not None and out_idx < max(1, round((src_idx + 1) / ratio)):
                        write(prev_arr)
            finally:
                tqdm_bar.close()
                feat_cache.clear()
                prev_gpu = None
                prev_arr = None
                if hasattr(inference_model, "_warp_grids"):
                    inference_model._warp_grids.clear()
                gc.collect()
                model_management.soft_empty_cache()
        finally:
            in_container.close()

        if has_audio:
            _mux_audio_from_file(temp_path, src_path, final_path, out_idx / dst_fps)
        else:
            _mux_audio_tensor(temp_path, None, final_path)
        elapsed = time.perf_counter() - t0
        size_mb = os.path.getsize(final_path) / (1024 * 1024)
        print(
            f"[CraftyStreamRIFE] Done: {final_path} | {out_idx}f @ {dst_fps:.3g}fps "
            f"({out_idx / max(elapsed, 1e-3):.1f} enc-fps, {elapsed:.1f}s, {size_mb:.1f} MB, cuts={cuts}, audio={has_audio})"
        )

        ui = {
            "gifs": [
                {
                    "filename": os.path.basename(final_path),
                    "subfolder": subfolder,
                    "type": "output",
                    "format": "video/mp4",
                    "width": W,
                    "height": H,
                    "fps": dst_fps,
                }
            ]
        }
        return {"ui": ui, "result": (final_path,)}


NODE_CLASS_MAPPINGS = {
    "CraftyStreamVSRDecode": CraftyStreamVSRDecode,
    "CraftyStreamRIFE": CraftyStreamRIFE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CraftyStreamVSRDecode": "⚡ Crafty Stream VSR Decode (Zero-RAM 4K/5K · 10-bit NVENC)",
    "CraftyStreamRIFE": "⚡ Crafty Stream RIFE (4K/5K 48/60fps · Zero-RAM · NVENC)",
}
