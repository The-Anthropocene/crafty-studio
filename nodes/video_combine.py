"""CraftyVideoCombine: Zero-RAM streaming 10-bit NVENC video encoder with audio muxing.

Modeled on CraftyStreamRIFE's proven PyAV 10-bit NVENC streaming pattern, with a clean
ffmpeg rawvideo stdin pipe fallback when PyAV is unavailable.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import math
import os
import re
import shutil
import subprocess
import time
import wave
from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import torch
from PIL import Image

from .frame_stream import each_frame
from .stage_memory import put_everything_away

try:
    from comfy.model_management import InterruptProcessingException
except Exception:  # not inside ComfyUI
    class InterruptProcessingException(Exception):  # type: ignore[no-redef]
        pass

_NOT_THE_ENCODER = (torch.OutOfMemoryError, InterruptProcessingException)  # another encoder would not help with these

_OUTPUT_COLORS = {
    "color_primaries": 1,  # BT.709
    "color_trc": 1,        # BT.709
    "colorspace": 1,       # BT.709, see hd_colours
    "color_range": 1,      # MPEG / limited
}

_CODEC_CHOICES = [
    "H.265 (HEVC 10-bit NVENC)",
    "AV1 (10-bit NVENC)",
    "H.264 (8-bit NVENC)",
    "H.265 (libx265 CPU)",
]


def hd_colours(frame: Any, pix_fmt: str) -> Any:
    """RGB to YUV the way HD video does it. Left alone, FFmpeg takes the formula for SD. Players that read the colour tag
    get that right, and editors that expect HD from an HD file show skin and greens slightly wrong."""
    from av.video.reformatter import ColorRange, Colorspace

    return frame.reformat(format=pix_fmt, dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG)


def _pyav_encoder_candidates(codec_choice: str, width: int, height: int) -> list[tuple[str, int]]:
    import av

    avail = av.codecs_available

    def _can_lookup(name: str) -> bool:
        if name not in avail:
            return False
        try:
            av.Codec(name, "w")
            return True
        except Exception:
            return False

    over_4k = (width > 4096 or height > 4096)
    # NVENC hardware encoders reject tiny dimensions (e.g. <145px or <256px depending on codec/gen)
    too_small_nvenc = (width < 256 or height < 146)
    if codec_choice.startswith("AV1"):
        candidates = [("av1_nvenc", 10), ("hevc_nvenc", 10), ("libx265", 10), ("libx264", 8)]
    elif codec_choice.startswith("H.264") and not over_4k:
        candidates = [("h264_nvenc", 8), ("libx264", 8)]
    elif "libx265" in codec_choice:
        candidates = [("libx265", 10), ("libx264", 8)]
    else:
        candidates = [("hevc_nvenc", 10), ("libx265", 10), ("h264_nvenc", 8), ("libx264", 8)]

    filtered = [
        (enc, bd)
        for enc, bd in candidates
        if _can_lookup(enc) and not (too_small_nvenc and enc.endswith("_nvenc"))
    ]
    if not filtered:
        raise RuntimeError(f"[CraftyVideoCombine] No usable video encoder found for {codec_choice}")
    return filtered


def _pick_pyav_encoder(codec_choice: str, width: int, height: int) -> tuple[str, int]:
    return _pyav_encoder_candidates(codec_choice, width, height)[0]


# AV1 counts to 255 where H.265 counts to 51. Each pair has the same quantiser step at 10 bits. The same number would double the file.
_AV1_QUALITY = ((1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 51), (7, 11, 18, 30, 50, 86, 123, 157, 188, 219, 255))


def _encoder_options(encoder: str, quality: int) -> dict[str, str]:
    q = int(quality)
    if encoder.endswith("_nvenc"):
        if q <= 0:
            return {"preset": "p5", "tune": "lossless"}
        return {"preset": "p5", "rc": "constqp", "qp": str(round(np.interp(q, *_AV1_QUALITY)) if encoder.startswith("av1") else q)}
    return {"preset": "medium", "crf": str(q)}


def _is_second_boundary(index: int, rate: Fraction) -> bool:
    if index == 0:
        return True
    cur = Fraction(index, 1) / rate
    prev = Fraction(index - 1, 1) / rate
    return (cur.numerator // cur.denominator) > (prev.numerator // prev.denominator)


def _next_output_path(filename_prefix: str, width: int, height: int, has_audio: bool) -> tuple[str, str]:
    """Always in ComfyUI's output folder, where the player finds it, and without what Windows refuses in a name.
    The film is rendered by now, so no prefix may fail here."""
    parts = re.split(r"[\\/]+", re.sub(r"^[A-Za-z]:", "", filename_prefix))
    prefix = "/".join(re.sub(r'[<>:"|?*]', "_", part) for part in parts if part.strip(". ")) or "video"
    try:
        import folder_paths

        out_dir, base_name, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, folder_paths.get_output_directory(), width, height
        )
    except Exception:
        out_dir = os.path.abspath("./output")
        base_name = os.path.basename(prefix)
        counter = 1
        subfolder = ""

    os.makedirs(out_dir, exist_ok=True)
    suffix = "_audio.mp4" if has_audio else ".mp4"
    final_path = os.path.join(out_dir, f"{base_name}_{counter:05d}{suffix}")
    while os.path.exists(final_path):
        counter += 1
        final_path = os.path.join(out_dir, f"{base_name}_{counter:05d}{suffix}")
    return final_path, subfolder


def _forget(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)


def _save_png_frame(frame: np.ndarray, dst_path: str) -> None:
    """Saves a frame the way the encoder got it: 16 bits per colour for a 10-bit video, else 8."""
    if frame.dtype == np.uint16:
        frame = (frame / np.float32(257)).round().astype(np.uint8)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    Image.fromarray(frame, mode="RGB").save(dst_path, format="PNG")


def _probe_video_duration_sec(video_path: str) -> float | None:
    try:
        import av

        with av.open(video_path) as c:
            if c.streams.video:
                vs = c.streams.video[0]
                if vs.duration and vs.time_base:
                    return float(vs.duration * vs.time_base)
            if c.duration:
                return float(c.duration) / 1_000_000.0
    except Exception:
        pass
    return None


def _mux_audio_tensor(
    video_only: str,
    audio: dict[str, Any] | None,
    final_path: str,
    trim_audio_sec: float = 0.0,
    video_duration: float | None = None,
    fit: bool = False,
) -> bool:
    """Mux ComfyUI AUDIO dict {'waveform': (B, C, T), 'sample_rate': int} into final_path (AAC 192k).
    With `fit`, sound that is a few milliseconds shorter or longer than the pictures plays that much slower or faster."""
    ffmpeg = shutil.which("ffmpeg")
    needs_audio = bool(isinstance(audio, dict) and audio.get("waveform") is not None
                       and audio["waveform"].numel() > 0)
    if needs_audio and not ffmpeg:
        raise RuntimeError("Crafty needs ffmpeg on PATH to save audio. No silent substitute was published.")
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
                    wf = wf[0]
                if wf.ndim == 1:
                    wf = wf.unsqueeze(0)
                if trim_audio_sec > 0.0:
                    drop_samples = int(round(trim_audio_sec * sr))
                    if 0 < drop_samples < wf.shape[-1]:
                        wf = wf[:, drop_samples:]
                channels = int(wf.shape[0])
                pcm = (wf.detach().float().cpu().clamp(-1.0, 1.0).T.numpy() * 32767.0).round().astype(np.int16)
                wav_path = final_path + ".audio.wav"
                with wave.open(wav_path, "wb") as w:
                    w.setnchannels(channels)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(pcm.tobytes())

                mux_path = final_path + ".muxing.mp4"
                target_dur = float(video_duration) if (video_duration is not None and video_duration > 0) else _probe_video_duration_sec(video_only)
                if target_dur is not None and target_dur > 0:
                    # Exact duration match: pad short tails and trim long tails to exact video duration
                    # without -shortest (which drops the final 1024-sample AAC packet -> -16ms short).
                    af_chain = f"apad=whole_dur={target_dur:.6f},atrim=0:{target_dur:.6f}"
                    seconds = wf.shape[-1] / sr
                    if fit and 1e-4 < abs(target_dur - seconds) < 0.02:
                        af_chain = f"asetrate=1000000,aresample={round(1e6 * target_dur / seconds)},asetrate={sr},{af_chain}"
                    cmd = [
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", video_only, "-i", wav_path,
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-af", af_chain, "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        mux_path,
                    ]
                else:
                    cmd = [
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", video_only, "-i", wav_path,
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", "192k",
                        "-shortest", "-movflags", "+faststart",
                        mux_path,
                    ]
                try:
                    res = subprocess.run(cmd, capture_output=True)
                    if res.returncode or not os.path.isfile(mux_path) or not os.path.getsize(mux_path):
                        detail = res.stderr.decode(errors="replace")[-300:]
                        raise RuntimeError(f"Audio mux failed. Video-only recovery file at {video_only}. {detail}")
                    os.replace(mux_path, final_path)
                    os.remove(video_only)
                    return True
                finally:
                    if os.path.isfile(mux_path):
                        os.remove(mux_path)
    finally:
        if wav_path and os.path.isfile(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass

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


class _Written(NamedTuple):
    encoder: str
    bit_depth: int
    frames: int
    first: np.ndarray
    last: np.ndarray


def _feed(images: torch.Tensor, skip: int, out_w: int, out_h: int, bit_depth: int, write: Callable[[np.ndarray], None]) -> tuple[int, np.ndarray, np.ndarray]:
    """Hand every frame after the first `skip` to an encoder, one at a time. Says how many, and the first and last for the PNGs."""
    try:
        import comfy.utils

        bar = comfy.utils.ProgressBar(int(images.shape[0]))
    except Exception:  # not inside ComfyUI
        bar = None
    seen, ends = 0, {}

    def take(frame: torch.Tensor) -> None:
        nonlocal seen
        seen += 1
        if bar is not None:
            bar.update(1)
        if seen <= skip:
            return
        frame = frame[:out_h, :out_w, :3].detach().float().clamp(0.0, 1.0)
        if bit_depth == 10:
            pixels = (frame * 65535.0).round().to(torch.int32).cpu().numpy().astype(np.uint16)
        else:
            pixels = (frame * 255.0).round().to(torch.uint8).cpu().numpy()
        write(pixels)
        ends.setdefault("first", pixels)
        ends["last"] = pixels

    each_frame(images, take)
    return seen - skip, ends["first"], ends["last"]


def _stream_encode_pyav(
    images: torch.Tensor,
    start_idx: int,
    temp_path: str,
    codec: str,
    quality: int,
    frame_rate: float,
) -> _Written:
    import av
    from av.video.frame import PictureType

    h, w = int(images.shape[1]), int(images.shape[2])
    # Ensure even spatial dimensions for YUV420 / P010LE
    out_w = w - (w % 2)
    out_h = h - (h % 2)
    candidates = _pyav_encoder_candidates(codec, out_w, out_h)
    rate = Fraction(float(frame_rate)).limit_denominator(1_000_000)

    last_exc: Exception | None = None
    for idx_cand, (encoder, bit_depth) in enumerate(candidates):
        out_container = av.open(temp_path, mode="w", format="mp4")
        try:
            stream = out_container.add_stream(encoder, rate=rate, options=_encoder_options(encoder, quality))
            ctx = stream.codec_context  # PyAV is about to drop these names from the stream itself
            ctx.width = out_w
            ctx.height = out_h
            ctx.gop_size = max(1, math.ceil(float(rate)))
            if encoder.endswith("_nvenc"):
                ctx.pix_fmt = "p010le" if bit_depth == 10 else "nv12"
            else:
                ctx.pix_fmt = "yuv420p10le" if bit_depth == 10 else "yuv420p"
            if encoder in ("hevc_nvenc", "libx265"):
                ctx.codec_tag = "hvc1"  # the only name under which iPhone, Mac and Safari play H.265
            for k, v in _OUTPUT_COLORS.items():
                setattr(ctx, k, v)

            fmt = "rgb48le" if bit_depth == 10 else "rgb24"
            number = itertools.count()

            def write(arr: np.ndarray) -> None:
                vframe = hd_colours(av.VideoFrame.from_ndarray(arr, format=fmt), ctx.pix_fmt)
                vframe.pts = next(number)
                vframe.time_base = Fraction(rate.denominator, rate.numerator)
                if _is_second_boundary(vframe.pts, rate):
                    vframe.pict_type = PictureType.I
                for pkt in stream.encode(vframe):
                    out_container.mux(pkt)

            fed = _feed(images, start_idx, out_w, out_h, bit_depth, write)
            for pkt in stream.encode(None):
                out_container.mux(pkt)
            out_container.close()
            out_container = None
            return _Written(encoder, bit_depth, *fed)
        except _NOT_THE_ENCODER:
            with contextlib.suppress(Exception):
                out_container.close()
            _forget(temp_path)
            raise
        except Exception as exc:
            last_exc = exc
            if out_container is not None:
                try:
                    out_container.close()
                except Exception:
                    pass
                out_container = None
            _forget(temp_path)
            if idx_cand + 1 < len(candidates):
                next_enc = candidates[idx_cand + 1][0]
                print(
                    f"[CraftyVideoCombine] PyAV encoder '{encoder}' failed ({exc}); "
                    f"falling back to '{next_enc}'."
                )
                continue
            raise
    raise RuntimeError(f"[CraftyVideoCombine] All PyAV encoders failed: {last_exc}")


def _stream_encode_ffmpeg_pipe(
    images: torch.Tensor,
    start_idx: int,
    temp_path: str,
    codec: str,
    quality: int,
    frame_rate: float,
) -> _Written:
    """Fallback zero-RAM ffmpeg rawvideo pipe if PyAV is unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("[CraftyVideoCombine] Neither PyAV nor ffmpeg is available.")

    h, w = int(images.shape[1]), int(images.shape[2])
    out_w = w - (w % 2)
    out_h = h - (h % 2)

    if codec.startswith("AV1"):
        attempts = [("av1_nvenc", 10), ("hevc_nvenc", 10), ("libx265", 10)]
    elif codec.startswith("H.264"):
        attempts = [("h264_nvenc", 8), ("libx264", 8)]
    elif "libx265" in codec:
        attempts = [("libx265", 10), ("libx264", 8)]
    else:
        attempts = [("hevc_nvenc", 10), ("libx265", 10), ("libx264", 8)]

    last_err = ""
    for enc, bit_depth in attempts:
        pix_in = "rgb48le" if bit_depth == 10 else "rgb24"
        pix_out = ("p010le" if bit_depth == 10 else "nv12") if enc.endswith("_nvenc") else ("yuv420p10le" if bit_depth == 10 else "yuv420p")
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{out_w}x{out_h}", "-r", f"{frame_rate}", "-i", "-",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", enc, "-pix_fmt", pix_out,
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        ]
        if enc.endswith("_nvenc"):
            cmd.extend(["-preset", "p5", "-rc", "constqp", "-qp", str(int(quality))])
        else:
            cmd.extend(["-preset", "medium", "-crf", str(int(quality))])
        cmd.append(temp_path)

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            pipe = proc.stdin
            fed = _feed(images, start_idx, out_w, out_h, bit_depth, lambda arr: pipe.write(arr.tobytes()))
            _, stderr = proc.communicate()
            if proc.returncode == 0 and os.path.isfile(temp_path) and os.path.getsize(temp_path) > 0:
                return _Written(enc, bit_depth, *fed)
            last_err = stderr.decode("utf-8", errors="replace")[:400]
        except _NOT_THE_ENCODER:
            proc.kill()
            proc.wait()
            _forget(temp_path)
            raise
        except Exception as exc:
            last_err = str(exc)
            try:
                proc.kill()
            except Exception:
                pass
    raise RuntimeError(f"[CraftyVideoCombine] All ffmpeg encoders failed: {last_err}")


def _encode(images: torch.Tensor, start_idx: int, temp_path: str, codec: str, quality: int, frame_rate: float) -> _Written:
    def once() -> _Written:
        try:
            return _stream_encode_pyav(images, start_idx, temp_path, codec, quality, frame_rate)
        except ImportError:
            return _stream_encode_ffmpeg_pipe(images, start_idx, temp_path, codec, quality, frame_rate)

    try:
        return once()
    except torch.OutOfMemoryError:
        print("[CraftyVideoCombine] The VAE ran out of VRAM. Unloading all models and starting the decode again.")
    put_everything_away()  # out here, because the error above still holds on to memory
    try:
        return once()
    except torch.OutOfMemoryError as exc:
        if getattr(getattr(getattr(images, "vae", None), "first_stage_model", None), "noncausal", False):
            advice = "The Sol VAE holds the whole clip at once. Load minimax_h3_video_vae_int8_convrot instead, which decodes in parts."
        else:
            advice = "Every other model was already unloaded. Close other programs that use the graphics card, or choose a smaller size."
        raise RuntimeError(f"The VAE ran out of VRAM on {images.shape[0]} frames of {images.shape[2]}x{images.shape[1]}. {advice}") from exc


class CraftyVideoCombine:
    """Zero-RAM streaming 10-bit NVENC video combiner with AAC audio & optional keyframe PNGs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Decoded video frames from Crafty H3 Engine."}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.1, "tooltip": "Output playback FPS. Wired from Showrunner Director by default so generation and saved file FPS stay locked."}),
                "codec": (_CODEC_CHOICES, {"default": _CODEC_CHOICES[0], "tooltip": "Hardware 10-bit NVENC video encoder.\n• AV1 (10-bit NVENC) = needs an RTX 40 or 50, and plays in Chrome, Edge and Firefox\n• H.265 (HEVC 10-bit NVENC) = plays on phones and TVs, and opens in more editors\n• H.264 = widest legacy compatibility (8-bit)"}),
                "quality": ("INT", {"default": 10, "min": 0, "max": 40, "step": 1, "tooltip": "Constant-QP / CRF quality (lower = sharper & larger). Means about the same in every codec.\n• 10 = near-lossless archival master\n• 16–20 = crisp web/sharing size\n• 0 = lossless NVENC"}),
                "filename_prefix": ("STRING", {"default": "Crafty/Showrunner/video", "tooltip": "Subfolder + filename prefix inside ComfyUI/output/ (subfolders auto-create!). %date:yyyy-MM-dd% becomes the date."}),
                "save_first_frame": ("BOOLEAN", {"default": True, "tooltip": "Also save the first clean frame as a PNG alongside the MP4."}),
                "save_last_frame": ("BOOLEAN", {"default": True, "tooltip": "Also save the last frame as a PNG for easy FL2VA / Vision QC handoff."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Decoded audio stream muxed cleanly into the MP4 (AAC 192k)."}),
                "trim_leading_frames": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1, "tooltip": "Manual leading frame trim. Leave at 0 to auto-trim only the residual Continuity overlap frames."}),
                "continuity_ctx": ("CRAFTY_CONTINUITY_CTX", {"tooltip": "Receives residual pixel-trim count from Showrunner Director so stitched Continue takes have zero duplicate frames."}),
                "unload_after_save": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Flush ComfyUI GPU/CPU model caches right after saving to reclaim maximum RAM & VRAM between runs.",
                    },
                ),
                "passthrough_video_path": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional already-streamed 10-bit master path (e.g. from Crafty Refine Zero-RAM RelayVSR/StreamRIFE). Skips re-encoding and previews directly!",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        """Before anything runs. It used to come up when the film was rendered."""
        if "audio" in input_types and not shutil.which("ffmpeg"):
            return "Saving sound needs FFmpeg, and it is not on PATH. Install it and restart ComfyUI, or unplug the audio for a silent film."
        return True

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "combine"
    OUTPUT_NODE = True
    CATEGORY = "Crafty/Showrunner"

    def combine(
        self,
        images: torch.Tensor,
        frame_rate: float,
        codec: str,
        quality: int,
        filename_prefix: str,
        save_first_frame: bool,
        save_last_frame: bool,
        audio: dict[str, Any] | None = None,
        trim_leading_frames: int = 0,
        continuity_ctx: dict[str, Any] | None = None,
        unload_after_save: bool = False,
        passthrough_video_path: str = "",
    ):
        # Fast zero-double-encode passthrough when upstream (e.g. CraftyRefineDesk RelayVSR/StreamRIFE)
        # already streamed a finished 10-bit NVENC master straight to disk.
        pt = str(passthrough_video_path or "").strip()
        if pt and os.path.isfile(pt):
            sub = ""
            out_type = "output"
            try:
                import folder_paths

                out_root = os.path.abspath(folder_paths.get_output_directory())
                pt_abs = os.path.abspath(pt)
                if os.path.commonpath((os.path.normcase(out_root), os.path.normcase(pt_abs))) == os.path.normcase(out_root):
                    rel_dir = os.path.dirname(os.path.relpath(pt_abs, out_root)).replace("\\", "/")
                    sub = "" if rel_dir in ("", ".") else rel_dir
            except Exception:
                pass
            if unload_after_save:
                try:
                    import comfy.model_management as mm

                    mm.unload_all_models()
                    mm.soft_empty_cache()
                except Exception:
                    pass
                gc.collect()
            print(f"[CraftyVideoCombine] Passthrough 10-bit streamed master -> {pt} (0 re-encode)")
            return {
                "ui": {
                    "gifs": [
                        {
                            "filename": os.path.basename(pt),
                            "subfolder": sub,
                            "type": out_type,
                            "format": "video/mp4",
                            "fps": frame_rate,
                        }
                    ]
                },
                "result": (pt,),
            }

        if images is None or images.shape[0] == 0:
            raise ValueError("[CraftyVideoCombine] Received empty images batch.")

        total_frames, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        start_idx, of_a_take = max(0, int(trim_leading_frames)), isinstance(continuity_ctx, dict)
        if start_idx == 0 and of_a_take:
            if str(continuity_ctx.get("operation", "")).lower() == "continue":
                start_idx = max(0, int(continuity_ctx.get("residual_pixel_trim_frames", 0)))
        if start_idx >= total_frames:
            start_idx = 0

        has_audio = bool(
            audio is not None
            and isinstance(audio, dict)
            and audio.get("waveform") is not None
            and audio["waveform"].numel() > 0
        )
        if has_audio and not shutil.which("ffmpeg"):
            raise RuntimeError("Crafty needs ffmpeg on PATH to save audio. Install FFmpeg and restart ComfyUI.")
        final_path, subfolder = _next_output_path(filename_prefix, w, h, has_audio)
        temp_path = final_path + ".video_only.mp4"

        t0 = time.perf_counter()
        encoder, bit_depth, written, first, last = _encode(images, start_idx, temp_path, codec, quality, frame_rate)

        trim_audio_sec = (start_idx / float(frame_rate)) if (start_idx > 0 and frame_rate > 0) else 0.0
        if of_a_take and not trim_leading_frames:
            # H3 makes sound in pieces of 1/40 s, so a take ends up to 8 ms before or after its last picture, and the next one goes
            # on from there. Cut where the pictures are cut, every join would repeat or miss a bit, which clicks.
            trim_audio_sec = round(trim_audio_sec * 40) / 40
        video_dur_sec = (written / float(frame_rate)) if (written > 0 and frame_rate > 0) else None
        audio_muxed = _mux_audio_tensor(
            temp_path, audio, final_path, trim_audio_sec=trim_audio_sec, video_duration=video_dur_sec, fit=of_a_take
        )

        stem = os.path.splitext(final_path)[0]
        if save_first_frame:
            _save_png_frame(first, f"{stem}_first.png")
        if save_last_frame:
            _save_png_frame(last, f"{stem}_last.png")

        elapsed = time.perf_counter() - t0
        size_mb = os.path.getsize(final_path) / (1024 * 1024) if os.path.isfile(final_path) else 0.0
        print(
            f"[CraftyVideoCombine] Saved {final_path} | {written}f @ {frame_rate:.3g}fps "
            f"| {encoder} ({bit_depth}-bit, qp={quality}) | {size_mb:.1f} MB ({elapsed:.1f}s, audio={audio_muxed})"
        )

        if unload_after_save:
            try:
                import comfy.model_management as mm

                mm.unload_all_models()
                mm.soft_empty_cache()
            except Exception as exc:
                print(f"[CraftyVideoCombine] Model cache flush skipped: {exc}")
            gc.collect()
            print("[CraftyVideoCombine] Flushed ComfyUI GPU/CPU model caches (unload_after_save=True).")

        ui = {
            "gifs": [
                {
                    "filename": os.path.basename(final_path),
                    "subfolder": subfolder,
                    "type": "output",
                    "format": "video/mp4",
                    "width": w - (w % 2),
                    "height": h - (h % 2),
                    "fps": frame_rate,
                }
            ]
        }
        return {"ui": ui, "result": (final_path,)}
