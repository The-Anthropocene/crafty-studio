"""Crafty Stream Video Tools:
1. CraftyStreamRIFE: Zero-RAM streaming 4K/5K 48/60fps+ frame interpolation via
   ComfyUI's built-in RIFE 4.26 (FP16) + PyAV 10-bit NVENC + lossless audio mux.
2. CraftyStreamVSRDecode: Zero-RAM streaming RelayVSR Flash VAE decoder — runs
   RelayVSR's frame-by-frame decode_frame() loop directly into 10-bit HEVC NVENC
   (up to 8K 8192x8192 on RTX 3060+) without allocating a 50+ GB CPU RAM tensor.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import time
import wave
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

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
    "colorspace": 6,       # SMPTE 170M (what swscale emits for RGB -> YUV)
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
    avail = av.codecs_available

    def _can_open(name: str) -> bool:
        if name not in avail:
            return False
        try:
            av.Codec(name, "w")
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
        if _can_open(enc):
            return enc, bd, codec_choice
    raise RuntimeError(f"No usable encoder found for {codec_choice}")


def _encoder_options(encoder: str, quality: int) -> dict[str, str]:
    q = int(quality)
    if encoder.endswith("_nvenc"):
        if q <= 0:
            return {"preset": "p5", "tune": "lossless"}
        return {"preset": "p5", "rc": "constqp", "qp": str(q)}
    return {"preset": "medium", "crf": str(q)}


def _open_output_stream(
    out_container: av.container.OutputContainer,
    encoder: str,
    width: int,
    height: int,
    fps: float,
    bit_depth: int,
    quality: int,
):
    rate = Fraction(float(fps)).limit_denominator(1_000_000)
    opts = _encoder_options(encoder, quality)
    stream = out_container.add_stream(encoder, rate=rate, options=opts)
    stream.width = width
    stream.height = height
    stream.codec_context.gop_size = max(1, math.ceil(float(rate)))
    if encoder.endswith("_nvenc"):
        stream.pix_fmt = "p010le" if bit_depth == 10 else "nv12"
    else:
        stream.pix_fmt = "yuv420p10le" if bit_depth == 10 else "yuv420p"
    for k, v in _OUTPUT_COLORS.items():
        setattr(stream.codec_context, k, v)
    return stream, rate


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
    vframe = av.VideoFrame.from_ndarray(arr, format=fmt)
    vframe.pts = frame_idx
    vframe.time_base = Fraction(rate.denominator, rate.numerator)
    if _is_second_boundary(frame_idx, rate):
        vframe.pict_type = PictureType.I
    for pkt in stream.encode(vframe):
        out_container.mux(pkt)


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


def _next_output_path(filename_prefix: str, width: int, height: int, has_audio: bool) -> tuple[str, str]:
    out_dir, base_name, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), width, height
    )
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_audio.mp4" if has_audio else ".mp4"
    final_path = os.path.join(out_dir, f"{base_name}_{counter:05d}{suffix}")
    while os.path.exists(final_path):
        counter += 1
        final_path = os.path.join(out_dir, f"{base_name}_{counter:05d}{suffix}")
    return final_path, subfolder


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


def _mux_audio_from_file(video_only: str, src_video: str, final_path: str, has_audio: bool) -> bool:
    """Losslessly mux original audio + faststart via ffmpeg. Returns True if audio muxed."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        os.replace(video_only, final_path)
        return False

    if has_audio:
        cmd_copy = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_only, "-i", src_video,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-movflags", "+faststart",
            final_path,
        ]
        res = subprocess.run(cmd_copy, capture_output=True)
        if res.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
            os.remove(video_only)
            return True

        cmd_aac = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_only, "-i", src_video,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            final_path,
        ]
        res2 = subprocess.run(cmd_aac, capture_output=True)
        if res2.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
            os.remove(video_only)
            return True

    cmd_fs = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", video_only, "-c:v", "copy", "-movflags", "+faststart", final_path,
    ]
    res3 = subprocess.run(cmd_fs, capture_output=True)
    if res3.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
        os.remove(video_only)
    else:
        os.replace(video_only, final_path)
    return False


def _mux_audio_tensor(video_only: str, audio: dict | None, final_path: str) -> bool:
    """Mux a ComfyUI AUDIO dict {'waveform': (B, C, T), 'sample_rate': int} into final_path."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        os.replace(video_only, final_path)
        return False

    wav_path = None
    try:
        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            wf = audio["waveform"]
            sr = int(audio.get("sample_rate", 44100))
            if wf is not None and wf.numel() > 0:
                if wf.ndim == 3:
                    wf = wf[0]  # (C, T)
                if wf.ndim == 1:
                    wf = wf.unsqueeze(0)
                channels = int(wf.shape[0])
                pcm = (wf.detach().float().cpu().clamp(-1.0, 1.0).T.numpy() * 32767.0).round().astype(np.int16)
                wav_path = final_path + ".audio.wav"
                with wave.open(wav_path, "wb") as w:
                    w.setnchannels(channels)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(pcm.tobytes())

                cmd = [
                    ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", video_only, "-i", wav_path,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart",
                    final_path,
                ]
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
                    os.remove(video_only)
                    return True
    finally:
        if wav_path and os.path.isfile(wav_path):
            os.remove(wav_path)

    cmd_fs = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", video_only, "-c:v", "copy", "-movflags", "+faststart", final_path,
    ]
    res2 = subprocess.run(cmd_fs, capture_output=True)
    if res2.returncode == 0 and os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
        os.remove(video_only)
    else:
        os.replace(video_only, final_path)
    return False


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

            out_container = av.open(temp_path, mode="w", format="mp4")
            out_stream, out_rate = _open_output_stream(
                out_container, encoder, out_w, out_h, frame_rate, bit_depth, quality
            )

            pbar = comfy.utils.ProgressBar(lq_frames)
            tqdm_bar = tqdm(total=lq_frames, desc=f"Crafty Stream VSR ({out_w}x{out_h})", unit="f")
            written = 0

            try:
                with torch.inference_mode():
                    start = fsm.prepare_condition(x[:, :, 0], freqs)
                    for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
                        model_management.throw_exception_if_processing_interrupted()
                        end = fsm.prepare_condition(x[:, :, min(window + 1, len(keyframes) - 1)], freqs)
                        condition = list(zip(start, end))
                        history = [None] * depth

                        # Upload 1 LR frame at a time (keeps peak VRAM minimal even at 5K!)
                        for frame_i in range(first, last + 1):
                            model_management.throw_exception_if_processing_interrupted()
                            lr = images[frame_i:frame_i + 1].to(device=device)[..., :3].movedim(-1, 1).mul_(2.0).sub_(1.0)
                            if pad_r > 0 or pad_b > 0:
                                lr = F.pad(lr, (0, pad_r, 0, pad_b), mode="replicate")
                            decoded, history = fsm.decode_frame(lr, x.dtype, freqs, freqs_past, condition, history, detail)
                            del lr

                            if window == 0 or frame_i > first:
                                frame_01 = decoded[..., :out_h, :out_w].add_(1.0).div_(2.0).clamp_(0.0, 1.0)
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

                    for pkt in out_stream.encode(None):
                        out_container.mux(pkt)
            finally:
                tqdm_bar.close()
                out_container.close()
                del x, freqs, freqs_past
                gc.collect()
                model_management.soft_empty_cache()

        audio_muxed = _mux_audio_tensor(temp_path, audio, final_path)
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
            in_stream.thread_type = "AUTO"
            W = int(in_stream.codec_context.width)
            H = int(in_stream.codec_context.height)
            src_fps_frac = in_stream.average_rate or in_stream.guessed_rate or in_stream.base_rate or Fraction(24, 1)
            src_fps = float(src_fps_frac)
            if src_fps <= 0.1 or src_fps > 1000.0:
                src_fps = 24.0
            est_src_frames = int(in_stream.frames or 0)
            if est_src_frames <= 0 and in_container.duration is not None:
                est_src_frames = max(2, int(round((in_container.duration / av.time_base) * src_fps)))
            has_audio = bool(keep_audio and len(in_container.streams.audio) > 0)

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

            read_fmt = "rgb48le" if bit_depth == 10 else "rgb24"
            print(
                f"[CraftyStreamRIFE] Streaming {os.path.basename(src_path)} ({W}x{H} @ {src_fps:.3g}fps) "
                f"-> {dst_fps:.3g}fps | encoder={encoder} ({bit_depth}-bit, qp={quality}) "
                f"| tiled={'2x2' if use_tiled else 'off'} | audio={'copy' if has_audio else 'none'}"
            )

            t0 = time.perf_counter()
            pbar = comfy.utils.ProgressBar(est_out_frames)
            tqdm_bar = tqdm(total=est_out_frames, desc=f"Crafty Stream RIFE ({dst_fps:.0f}fps)", unit="f")

            out_container = av.open(temp_path, mode="w", format="mp4")
            out_stream, out_rate = _open_output_stream(
                out_container, encoder, W, H, dst_fps, bit_depth, quality
            )

            out_idx = 0
            src_idx = -1
            prev_arr = None
            prev_gpu = None
            feat_cache: dict = {}

            try:
                with torch.inference_mode():
                    for packet in in_container.demux(in_stream):
                        for frame in packet.decode():
                            model_management.throw_exception_if_processing_interrupted()
                            curr_arr = frame.to_ndarray(format=read_fmt)
                            src_idx += 1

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

                                if t < 1e-4:
                                    _encode_rgb_array(out_container, out_stream, out_rate, prev_arr, out_idx, bit_depth)
                                elif t > 1.0 - 1e-4:
                                    _encode_rgb_array(out_container, out_stream, out_rate, curr_arr, out_idx, bit_depth)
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
                                    arr_out = _tensor_to_output_array(pred, bit_depth)
                                    del pred
                                    _encode_rgb_array(out_container, out_stream, out_rate, arr_out, out_idx, bit_depth)

                                out_idx += 1
                                pbar.update(1)
                                tqdm_bar.update(1)

                            prev_arr = curr_arr
                            if not use_tiled:
                                if curr_gpu is None:
                                    curr_gpu = _array_to_gpu_tensor(curr_arr, bit_depth, device, dtype, align)
                                    feat_cache["img1"] = inference_model.extract_features(curr_gpu)
                                prev_gpu = curr_gpu
                                feat_cache["img0"] = feat_cache.pop("img1")

                    if prev_arr is not None:
                        _encode_rgb_array(out_container, out_stream, out_rate, prev_arr, out_idx, bit_depth)
                        out_idx += 1
                        pbar.update(1)
                        tqdm_bar.update(1)

                for pkt in out_stream.encode(None):
                    out_container.mux(pkt)
            finally:
                tqdm_bar.close()
                out_container.close()
                feat_cache.clear()
                prev_gpu = None
                prev_arr = None
                if hasattr(inference_model, "_warp_grids"):
                    inference_model._warp_grids.clear()
                gc.collect()
                model_management.soft_empty_cache()
        finally:
            in_container.close()

        audio_muxed = _mux_audio_from_file(temp_path, src_path, final_path, has_audio)
        elapsed = time.perf_counter() - t0
        size_mb = os.path.getsize(final_path) / (1024 * 1024)
        print(
            f"[CraftyStreamRIFE] Done: {final_path} | {out_idx}f @ {dst_fps:.3g}fps "
            f"({out_idx / max(elapsed, 1e-3):.1f} enc-fps, {elapsed:.1f}s, {size_mb:.1f} MB, audio={audio_muxed})"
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
