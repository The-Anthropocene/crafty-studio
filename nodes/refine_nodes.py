"""Crafty Refine: Unified float32 post-production & finishing nodes.

Consolidates Repair (Flat-Field, De-Rope, FaceRefine), Stabilise (cut-aware Deflicker),
Enhance (RTX 10-bit, RelayVSR 2x Zero-RAM 4K/5K, StreamRIFE 60fps), and Finish
(Exposure, Contrast, Saturation, Luma Unsharp, Filmic Grain) into two clean House-Style nodes:

  1. CraftyMediaLoader: 10-bit-preserving float32 video/audio loader + Continuity Vault
     checkpoint loader + A/B Test Range trim (test 2s before committing a full 4K 60fps pass).
  2. CraftyRefineDesk: Modular 4-stage finishing desk. Every stage starts OFF (0.000s bypass).
     Keeps float32 IMAGE + separate AUDIO until one single final 10-bit NVENC encode (or
     zero-RAM streaming handoff to CraftyVideoCombine when 4K RelayVSR / StreamRIFE runs).

No clip is held in RAM on the way: the loader's IMAGE is still the file, and the desk's is the file plus the steps to do. The work
happens a few frames at a time while Crafty Video Combine saves them.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..continuity_vault import get_default_vault, sanitize_id
from .refine_kernels import (
    FramesInParts,
    apply_finish_float32,
    apply_flat_field_float32,
    deflicker_gains,
    few,
    load_video_range_float32,
    measure_flat_field,
    parts_of,
)
from .stage_memory import put_everything_away
from .video_combine import _forget

log = logging.getLogger("CraftyLLMShowrunner")

_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}

UPSCALER_MODES = [
    "Off (1.0x)",
    "RTX VSR (10-bit)",
    "RTX Denoise (1.0x)",
    "RTX Deblur (1.0x)",
    "RelayVSR 2x (Zero-RAM 4K/5K)",
    "Lanczos",
]

RTX_QUALITY_MODES = [
    "HIGHBITRATE_ULTRA",
    "ULTRA",
    "HIGH",
    "MEDIUM",
    "DENOISE_ULTRA",
    "DENOISE_HIGH",
    "DEBLUR_ULTRA",
    "DEBLUR_HIGH",
]

INTERP_MODES = [
    "Off (Keep FPS)",
    "StreamRIFE 60fps",
    "StreamRIFE 48fps",
    "StreamRIFE 2x",
]

STREAM_CODECS = [
    "H.265 (HEVC 10-bit NVENC)",
    "AV1 (10-bit NVENC)",
    "H.264 (8-bit NVENC)",
]

FLAT_FIELD_MODES = [
    "Guided (Vignette / Overlay)",
    "Fine Weave FFT",
    "Hybrid Mesh (Guided + FFT)",
]


def _resolve_node(class_type: str) -> Any | None:
    try:
        import nodes as comfy_nodes

        return comfy_nodes.NODE_CLASS_MAPPINGS.get(class_type)
    except Exception:
        return None


def _invoke_node(class_type: str, **kwargs) -> Any:
    cls = _resolve_node(class_type)
    if cls is None:
        raise RuntimeError(f"Required ComfyUI node '{class_type}' is not installed.")
    # V3 exposes a classmethod. Older streaming extensions may name their instance
    # method execute too, so checking only for the attribute can drop self.
    if isinstance(inspect.getattr_static(cls, "execute", None), (classmethod, staticmethod)):
        res = cls.execute(**kwargs)
    else:
        inst = cls()
        fn = getattr(inst, getattr(cls, "FUNCTION", "execute"))
        res = fn(**kwargs)
    if isinstance(res, dict) and "result" in res:
        res = res["result"]
    elif hasattr(res, "result"):
        res = res.result
    elif hasattr(res, "args"):
        res = res.args
    return res


def detect_refine_capabilities() -> dict[str, bool]:
    """Inspect ComfyUI's live node registry so the Refine UI only advertises installed backends."""
    has_rtx = _resolve_node("RTXVideoSuperResolution") is not None
    has_relay_cond = _resolve_node("RelayVSRConditioning") is not None
    has_stream_vsr = _resolve_node("CraftyStreamVSRDecode") is not None
    has_stream_rife = (
        _resolve_node("CraftyStreamRIFE") is not None
        and _resolve_node("FrameInterpolationModelLoader") is not None
    )
    has_derope = all(
        _resolve_node(n) is not None
        for n in ("H3JerkOracle", "H3SegmentCrop", "H3TimeSmear", "H3ExactRecover", "H3SegmentSplice")
    )
    has_facerefine = all(
        _resolve_node(n) is not None
        for n in ("H3FaceTrackCrop", "H3InjectVideoLatent", "H3PerFrameDenoise", "H3FaceStitch")
    )
    return {
        "flat_field": True,
        "deflicker": True,
        "finish": True,
        "lanczos": True,
        "rtx_10bit": has_rtx,
        "relayvsr": has_relay_cond and has_stream_vsr,
        "stream_rife": has_stream_rife,
        "derope": has_derope,
        "face_refine": has_facerefine,
    }


def _resolve_video_path(raw: str) -> str:
    p = str(raw or "").strip().strip('"').strip("'")
    if not p:
        return ""
    if os.path.isfile(p):
        return p
    try:
        import folder_paths

        for base in (folder_paths.get_output_directory(), folder_paths.get_input_directory()):
            if not base:
                continue
            cand = os.path.join(base, p)
            if os.path.isfile(cand):
                return cand
    except Exception:
        pass
    return p


def _list_recent_videos(max_items: int = 120) -> list[str]:
    found: list[tuple[float, str]] = []
    try:
        import folder_paths

        roots = [
            ("output", folder_paths.get_output_directory()),
            ("input", folder_paths.get_input_directory()),
        ]
    except Exception:
        roots = []

    for label, root in roots:
        if not root or not os.path.isdir(root):
            continue
        root_p = Path(root)
        for cur_root, subdirs, files in os.walk(root_p):
            rel_dir = os.path.relpath(cur_root, root_p)
            depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
            if depth >= 3:
                subdirs[:] = []
            else:
                subdirs[:] = [d for d in subdirs if not d.startswith(".") and d != "__pycache__"]
            for fn in files:
                if os.path.splitext(fn)[1].lower() in _VIDEO_EXTS:
                    full = os.path.join(cur_root, fn)
                    try:
                        mt = os.path.getmtime(full)
                    except OSError:
                        mt = 0.0
                    rel = os.path.relpath(full, root_p).replace("\\", "/")
                    found.append((mt, rel if label == "output" else full))

    found.sort(key=lambda x: x[0], reverse=True)
    names = [p for _, p in found[:max_items]]
    return names


def _resolve_face_detector() -> str:
    try:
        import folder_paths

        ul = folder_paths.get_filename_list("ultralytics") or []
        for pref in ("bbox/face_yolov8m.pt", "bbox\\face_yolov8m.pt", "face_yolov8m.pt", "face_yolov8n.pt"):
            for cand in ul:
                if cand.replace("\\", "/").endswith(pref.replace("\\", "/")):
                    return cand
        if ul:
            return ul[0]
    except Exception:
        pass
    return "bbox/face_yolov8m.pt"


class _Film:
    """A clip on its way through the desk, with the steps it still has to go through.

    They are done when somebody takes the frames, a few at a time. Only the first frame goes ahead: it shows the size that comes
    out, and a step that cannot work says so here and not while the film is being saved."""

    def __init__(self, images: torch.Tensor):
        self.images = images
        self.steps: list[Callable[[torch.Tensor, int], torch.Tensor]] = []
        self.many = False
        self._first: torch.Tensor | None = None

    @property
    def first(self) -> torch.Tensor:
        if self._first is None:
            self._first = self.images[[0]][..., :3].float()  # a copy, so that it does not keep the clip in RAM
        return self._first

    def then(self, step: Callable[[torch.Tensor, int], torch.Tensor], many: bool = False) -> None:
        """`step` turns a few frames, and the number of the first of them, into new ones. `many` if every call costs extra time."""
        self._first = step(self.first, 0)
        self.steps.append(step)
        self.many |= many

    def frames(self) -> torch.Tensor:
        """The clip as it comes out, as an IMAGE that is not made yet."""
        if not self.steps:
            return self.images
        steps, images, (height, width) = tuple(self.steps), self.images, self.first.shape[1:3]
        size = max(1, min(24, 1024 ** 3 // (12 * height * width))) if self.many else few(height, width)

        def make():
            number = 0
            for part in parts_of(images, size):
                count, part = len(part), part[..., :3].float()
                for step in steps:
                    part = step(part, number)
                yield part
                del part
                number += count

        return FramesInParts.of(int(images.shape[0]), height, width, make)

    def whole(self) -> torch.Tensor:
        """All of it in RAM, for the packs that work on a whole clip."""
        frames = self.frames()
        return frames.whole() if isinstance(frames, FramesInParts) and frames.pictures is None else frames


def _make_room() -> None:
    """Models of another workflow may still fill the graphics card. ComfyUI does not know that we need some of it."""
    try:
        import comfy.model_management as mm

        mm.free_memory(3 * 1024 ** 3, mm.get_torch_device())
    except Exception:  # not inside ComfyUI
        pass


class CraftyMediaLoader:
    """10-bit-preserving float32 video/audio loader + Continuity Vault loader + A/B Test Range Trim."""

    CATEGORY = "Crafty/Refine"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "source_path", "info")
    FUNCTION = "load_media"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "source_mode": (
                    ["Video File (.mp4 / .mkv)", "Continuity Vault Clip (Lossless AV)"],
                    {
                        "default": "Video File (.mp4 / .mkv)",
                        "tooltip": "Load a rendered .mp4/.mkv (preserves 10-bit into float32!) OR pull a lossless AV latent straight from the Continuity Vault.",
                    },
                ),
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Video path or filename inside ComfyUI/output/ or ComfyUI/input/ (use the Pick button on the node).",
                    },
                ),
                "continuity_session": (
                    "STRING",
                    {
                        "default": "default",
                        "tooltip": "Continuity Vault session ID (used only when Source Mode = Continuity Vault Clip).",
                    },
                ),
                "continuity_clip": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Continuity clip ID (leave empty to grab the newest clip in the session).",
                    },
                ),
                "start_seconds": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 3600.0,
                        "step": 0.1,
                        "tooltip": "Start offset in seconds (0.0 = beginning of clip). Pair with Test Length to preview a short 2s slice before refining the full video!",
                    },
                ),
                "duration_seconds": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 600.0,
                        "step": 0.1,
                        "tooltip": "Clip length to load in seconds (0.0 = Full Clip; set 2.0 for a fast A/B range test).",
                    },
                ),
                "force_fps": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 0.5,
                        "tooltip": "0.0 = keep the frame rate of the file (recommended). Set 24 for a clip that becomes a reference for H3: it keeps its speed, because only the frames that are due are used.",
                    },
                ),
            },
            "optional": {
                "video_vae": ("VAE", {"tooltip": "Only required when Source Mode = Continuity Vault Clip."}),
                "audio_vae": ("VAE", {"tooltip": "Optional Audio VAE when Source Mode = Continuity Vault Clip."}),
            },
        }

    @classmethod
    def IS_CHANGED(
        cls,
        source_mode="Video File (.mp4 / .mkv)",
        video_path="",
        continuity_session="default",
        continuity_clip="",
        start_seconds=0.0,
        duration_seconds=0.0,
        force_fps=0.0,
        **kwargs,
    ):
        if source_mode.startswith("Continuity"):
            vault = get_default_vault()
            sid = sanitize_id(continuity_session or "default", "default")
            cid = (continuity_clip or "").strip() or vault.get_latest_clip_id(sid)
            st_p = vault.data_dir / "continuity" / sid / f"{sanitize_id(cid)}.safetensors" if cid else None
            mt = st_p.stat().st_mtime_ns if (st_p and st_p.is_file()) else 0
            return f"vault:{sid}:{cid}:{mt}:{start_seconds}:{duration_seconds}:{force_fps}"
        resolved = _resolve_video_path(video_path)
        mt = os.path.getmtime(resolved) if (resolved and os.path.isfile(resolved)) else 0
        return f"file:{resolved}:{mt}:{start_seconds}:{duration_seconds}:{force_fps}"

    def load_media(
        self,
        source_mode: str = "Video File (.mp4 / .mkv)",
        video_path: str = "",
        continuity_session: str = "default",
        continuity_clip: str = "",
        start_seconds: float = 0.0,
        duration_seconds: float = 0.0,
        force_fps: float = 0.0,
        video_vae: Any = None,
        audio_vae: Any = None,
    ):
        if source_mode.startswith("Continuity"):
            if video_vae is None:
                raise RuntimeError(
                    "[CraftyMediaLoader] Source Mode is 'Continuity Vault Clip', so connect a Video VAE "
                    "(or switch Source Mode back to 'Video File (.mp4 / .mkv)')."
                )
            vault = get_default_vault()
            sid = sanitize_id(continuity_session or "default", "default")
            cid = (continuity_clip or "").strip() or vault.get_latest_clip_id(sid)
            if not cid:
                raise FileNotFoundError(f"[CraftyMediaLoader] No Continuity checkpoints found in session '{sid}'.")
            vid_lat, aud_lat, meta = vault.load_checkpoint(sid, cid, device="cpu")
            own_fps = float(meta.get("fps") or 24.0)
            eff_fps = float(force_fps or 0.0) or own_fps
            images = _invoke_node("VAEDecode", samples={"samples": vid_lat}, vae=video_vae)[0]
            audio = None
            if aud_lat is not None and audio_vae is not None:
                audio = _invoke_node("VAEDecodeAudio", samples={"samples": aud_lat}, vae=audio_vae)[0]

            # A take that goes on from another one begins with the end of that one. Its saved film leaves that out, and so does this
            shared = int(meta.get("overlap_frames") or 0) if str(meta.get("operation")).lower() == "continue" else 0
            total = int(images.shape[0])
            shared = shared if shared < total else 0
            begin = shared + round(max(0.0, float(start_seconds or 0.0)) * own_fps)
            if begin >= total:
                raise ValueError(f"[CraftyMediaLoader] {sid}/{cid} is {(total - shared) / own_fps:.2f} s long, so it has nothing at {start_seconds:.2f} s.")
            seconds = min((total - begin) / own_fps, float(duration_seconds or 0.0) or float("inf"))
            numbers = [min(total - 1, begin + int(i * own_fps / eff_fps + 1e-6)) for i in range(max(1, round(seconds * eff_fps)))]
            if numbers != list(range(total)):
                images = images[numbers]  # copied, so that the rest of the take does not stay in RAM
            if isinstance(audio, dict) and audio.get("waveform") is not None:
                sr = int(audio.get("sample_rate", 44100))
                wf = audio["waveform"][..., round(begin / own_fps * sr):]
                if duration_seconds:
                    wf = wf[..., :round(seconds * sr)]
                audio = {"waveform": wf.clone(), "sample_rate": sr}

            info = (
                f"Vault {sid}/{cid} · {images.shape[2]}x{images.shape[1]} · "
                f"{images.shape[0]}f @ {eff_fps:.3g}fps · float32 · audio={'yes' if audio else 'no'}"
                + (f" · without the {shared} frames of the take before" if shared else "")
            )
            log.info(f"[CraftyMediaLoader] {info}")
            return (images.float(), audio, eff_fps, f"vault://{sid}/{cid}", info)

        resolved = _resolve_video_path(video_path)
        if not resolved or not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"[CraftyMediaLoader] Video file not found: {video_path!r}.\n"
                f"Pick a rendered .mp4 from output/ or input/ using the loader panel."
            )
        images, audio, eff_fps, meta = load_video_range_float32(
            resolved,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            force_fps=force_fps,
        )
        rng_tag = (
            f" [range {start_seconds:.1f}s+{meta['duration_seconds']:.1f}s]"
            if (start_seconds > 0 or duration_seconds > 0)
            else ""
        )
        info = (
            f"{os.path.basename(resolved)}{rng_tag} · {meta['width']}x{meta['height']} · "
            f"{meta['frames']}f @ {eff_fps:.3g}fps · {meta['bit_depth']}-bit→float32 · "
            f"audio={'yes' if meta['has_audio'] else 'CANNOT BE READ' if meta['unread_audio'] else 'no'}"
        )
        log.info(f"[CraftyMediaLoader] {info}")
        return (images, audio, eff_fps, resolved, info)


class CraftyRefineDesk:
    """Unified 4-stage Pure-Crafty Finishing Desk: Repair -> Stabilise -> Enhance -> Finish.

    Every stage starts OFF (0.000s instant bypass).
    Preserves float32 precision end-to-end and switches cleanly to zero-RAM 10-bit streaming
    when 4K/5K RelayVSR 2x or StreamRIFE 60fps is enabled so RAM never spikes.
    """

    CATEGORY = "Crafty/Refine"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "streamed_video_path", "report")
    FUNCTION = "refine"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Float32 video frames from Crafty Media Loader (or direct from Crafty H3 Engine)."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.5, "tooltip": "Input frame rate (wired automatically from Crafty Media Loader or Showrunner Director)."}),
                # ── Stage 1: REPAIR ────────────────────────────────────────
                "enable_flat_field": ("BOOLEAN", {"default": False, "tooltip": "Stage 1 · Repair: Float32 Flat-Field cleanup removes fixed illumination bias, subtle vignette, and sensor-like interference BEFORE tracking/upscaling (0% 8-bit loss)."}),
                "flat_field_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Flat-Field correction blend strength (0.25–0.45 is subtle and natural)."}),
                "flat_field_radius": ("INT", {"default": 48, "min": 16, "max": 160, "step": 8, "tooltip": "Spatial low-pass radius in pixels for illumination estimation (larger = smoother global vignette only)."}),
                "enable_derope": ("BOOLEAN", {"default": False, "tooltip": "Stage 1 · Repair: Targeted H3 De-Rope burst surgery (fixes smeared fast-motion bursts using installed ComfyUI-MAINodes + optional H3 model/clip/vae)."}),
                "derope_start_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1, "tooltip": "Burst range start in seconds (leave both start & end at 0.0 for automatic H3JerkOracle detection)."}),
                "derope_end_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1, "tooltip": "Burst range end in seconds (0.0 = automatic H3JerkOracle burst detection)."}),
                "derope_strength": ("FLOAT", {"default": 0.50, "min": 0.15, "max": 0.85, "step": 0.05, "tooltip": "De-Rope H3 inject strength (0.50 = faithful detail sweet spot = 4 fast steps)."}),
                "derope_prompt": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional scene prompt describing the fast-motion action during De-Rope burst repair."}),
                "enable_face_refine": ("BOOLEAN", {"default": False, "tooltip": "Stage 1 · Repair: Tracked H3 FaceRefine pass (requires comfyui-h3-facerefine + optional face_ref_1 headshot + H3 model/clip/vae)."}),
                "face_denoise": ("FLOAT", {"default": 0.38, "min": 0.15, "max": 0.75, "step": 0.02, "tooltip": "FaceRefine sampling denoise (0.35–0.42 preserves expression while snapping identity sharp)."}),
                "face_crop_size": ("INT", {"default": 768, "min": 384, "max": 1024, "step": 64, "tooltip": "Tracked face crop canvas size (768px recommended for crisp eyes & skin texture)."}),
                "face_prompt": ("STRING", {"default": "close-up cinematic portrait of <Picture 1>, natural skin texture, crisp eyes", "multiline": False, "tooltip": "FaceRefine prompt referencing <Picture 1> (face_ref_1 headshot)."}),
                # ── Stage 2: STABILISE ─────────────────────────────────────
                "enable_deflicker": ("BOOLEAN", {"default": False, "tooltip": "Stage 2 · Stabilise: Cut-aware float32 Temporal Deflicker (smooths micro-exposure/color flicker while resetting cleanly at hard cuts & flashes)."}),
                "deflicker_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Temporal deflicker blend (0.25–0.45 is smooth and artifact-free)."}),
                "deflicker_window": ("INT", {"default": 5, "min": 3, "max": 15, "step": 2, "tooltip": "Rolling median window size in frames (5 or 7 is ideal for 24fps)."}),
                "cut_threshold": ("FLOAT", {"default": 0.22, "min": 0.08, "max": 0.60, "step": 0.02, "tooltip": "Hard scene-cut sensitivity (lower = more sensitive; protects cuts & intentional flashes)."}),
                # ── Stage 3: ENHANCE ───────────────────────────────────────
                "upscaler": (UPSCALER_MODES, {"default": "Off (1.0x)", "tooltip": "Stage 3 · Enhance Upscaler:\n• Off (1.0x) = zero upscale\n• RTX VSR (10-bit) = ultra-fast NVIDIA 10-bit RGB10A2 upscale\n• RTX Denoise / Deblur = native 1.0x 10-bit cleanup\n• RelayVSR 2x = Zero-RAM streamed 4K/5K neural VSR\n• Lanczos = pure float32 sharp resize"}),
                "upscale_factor": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.25, "tooltip": "Scale multiplier for RTX VSR or Lanczos (1.5x turns 1080p into 2880x1620; 2.0x -> 4K). Ignored for RelayVSR (always 2x) and 1.0x Denoise/Deblur."}),
                "rtx_quality": (RTX_QUALITY_MODES, {"default": "HIGHBITRATE_ULTRA", "tooltip": "NVIDIA RTX SDK model preset (HIGHBITRATE_ULTRA preserves clean AI grain; ULTRA for softer sources)."}),
                "rtx_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "RTX effect strength or RelayVSR Flash VAE detail (0.85 = crisp & natural)."}),
                "interp_mode": (INTERP_MODES, {"default": "Off (Keep FPS)", "tooltip": "Stage 3 · Delivery Frame Rate:\n• Off = keep native 24fps\n• StreamRIFE 60fps / 48fps / 2x = Zero-RAM streaming RIFE 4.26 10-bit NVENC!"}),
                "stream_codec": (STREAM_CODECS, {"default": "H.265 (HEVC 10-bit NVENC)", "tooltip": "Codec used when Zero-RAM Streaming Enhance (RelayVSR 2x or StreamRIFE) streams 4K/60fps straight to disk."}),
                "stream_quality": ("INT", {"default": 10, "min": 0, "max": 35, "step": 1, "tooltip": "ConstQP quality for streamed 4K/60fps master (10 = archival visually lossless)."}),
                "stream_prefix": ("STRING", {"default": "Crafty/Refine/master", "tooltip": "Output prefix when Zero-RAM Streaming Enhance writes directly to ComfyUI/output/."}),
                # ── Stage 4: FINISH ────────────────────────────────────────
                "enable_finish": ("BOOLEAN", {"default": False, "tooltip": "Stage 4 · Finish: Float32 Exposure, Contrast, Saturation, Luminance Unsharp, and Filmic Grain (applied dead last!)."}),
                "sharpen": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.5, "step": 0.05, "tooltip": "Luminance-only unsharp mask (crisp edges without chroma noise)."}),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -1.5, "max": 1.5, "step": 0.05, "tooltip": "Exposure lift/drop in EV stops (0.0 = untouched)."}),
                "contrast": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.02, "tooltip": "Contrast around mid-grey (1.0 = untouched)."}),
                "saturation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Rec.709 color saturation (1.0 = untouched)."}),
                "film_grain": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.15, "step": 0.005, "tooltip": "Subtle luminance-weighted filmic grain applied dead last (0.015–0.03 gives organic 35mm texture)."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**50, "tooltip": "Seed for deterministic film grain, De-Rope, FaceRefine, and RelayVSR sampling."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Original audio stream, kept completely separate and sync-locked all the way to final encode."}),
                "h3_model": ("MODEL", {"tooltip": "Optional H3 Diffusion Model, only needed if De-Rope or FaceRefine is turned ON."}),
                "h3_clip": ("CLIP", {"tooltip": "Optional Crafty Text Encoder (+ Plato's Key), only needed if De-Rope or FaceRefine is turned ON."}),
                "h3_video_vae": ("VAE", {"tooltip": "Optional H3 Video VAE (Sol VAE), only needed if De-Rope or FaceRefine is turned ON."}),
                "h3_audio_vae": ("VAE", {"tooltip": "Optional H3 Audio VAE, only needed if De-Rope audio smear is desired."}),
                "face_ref_1": ("IMAGE", {"tooltip": "Optional character headshot for FaceRefine (<Picture 1>)."}),
                "face_ref_2": ("IMAGE", {"tooltip": "Optional second reference angle for FaceRefine (<Picture 2>)."}),
                "relayvsr_model": ("MODEL", {"tooltip": "Optional RelayVSR 2x UNET, only needed when Upscaler = RelayVSR 2x."}),
                "relayvsr_vae": ("VAE", {"tooltip": "Optional RelayVSR Flash VAE, only needed when Upscaler = RelayVSR 2x."}),
                "rife_model": ("INTERP_MODEL", {"tooltip": "Optional RIFE 4.26 model. Without one, rife_v4.26.safetensors is loaded."}),
                "flat_field_mode": (FLAT_FIELD_MODES, {"default": FLAT_FIELD_MODES[0], "tooltip": "Flat-Field algorithm (pure float32 port of flat-field-corrector):\n• Guided = log-space luma/chroma flat-field for static vignette & overlays\n• Fine Weave FFT = off-axis 2D rFFT periodic mesh/weave notch + Sobel detail preserve\n• Hybrid Mesh = both combined"}),
                "flat_field_detail_preserve": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Edge-aware Sobel detail restoration after FFT notching (0.35 recommended)."}),
                "flat_field_preview": ("BOOLEAN", {"default": False, "tooltip": "Capture a few frames and pause this branch for tuning. Other branches may still run."}),
                # Append only. Old workflows use positional widgets.
                "flat_field_notch_width": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 4.0, "step": 0.05, "tooltip": "Wider notches catch uneven weave but can soften real texture."}),
                "flat_field_notch_depth": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Depth × strength sets weave suppression, capped at 1.0."}),
                "flat_field_fine_mesh": ("BOOLEAN", {"default": False, "tooltip": "Search for fine 3–24 px patterns instead of the standard 4–48 px range."}),
                "rtx_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Native RTX denoise before deblur and upscale. Zero skips this pass."}),
                "rtx_deblur": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Native RTX deblur before upscale. Zero skips this pass."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, flat_field_preview=False, **kwargs):
        # Expired captures must be renewable without invalidating the source loader.
        return float("nan") if flat_field_preview else False

    def _run_derope(
        self,
        images: torch.Tensor,
        audio: dict[str, Any] | None,
        fps: float,
        start_s: float,
        end_s: float,
        strength: float,
        prompt: str,
        seed: int,
        h3_model: Any,
        h3_clip: Any,
        h3_video_vae: Any,
        h3_audio_vae: Any,
    ) -> tuple[torch.Tensor, dict[str, Any] | None, str]:
        caps = detect_refine_capabilities()
        if not caps["derope"]:
            raise RuntimeError(
                "[CraftyRefineDesk] De-Rope is ON, but ComfyUI-MAINodes (H3JerkOracle / H3SegmentCrop / H3TimeSmear) "
                "is not installed. Install ComfyUI-MAINodes or turn De-Rope OFF."
            )
        if h3_model is None or h3_clip is None or h3_video_vae is None:
            raise RuntimeError(
                "[CraftyRefineDesk] De-Rope is ON. Connect the optional h3_model, h3_clip, and h3_video_vae "
                "(or turn De-Rope OFF)."
            )

        t_len, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        # Build hold_map either from manual range or H3JerkOracle on encoded video latent
        if float(end_s) > float(start_s) >= 0.0 and _resolve_node("H3ManualHoldMap") is not None:
            f0 = max(0, int(round(start_s * fps)))
            f1 = min(t_len - 1, int(round(end_s * fps)))
            hm_res = _invoke_node(
                "H3ManualHoldMap",
                length=t_len,
                fps=fps,
                ranges=f"{f0}-{f1}",
                hold=4,
                ramp=2,
                bridge=8,
            )
            hold_map = hm_res[0]
            mode_tag = f"manual {f0}-{f1}f"
        else:
            enc_lat = _invoke_node("VAEEncode", pixels=images, vae=h3_video_vae)[0]
            ora_res = _invoke_node(
                "H3JerkOracle",
                samples=enc_lat,
                length=t_len,
                q=0.78,
                d_max=4,
                ramp=True,
                preset="balanced (default)",
                bridge=8,
                profile_mode="value |d3| (default)",
                abstain_below=0.0,
                fps=fps,
            )
            hold_map = ora_res[0]
            mode_tag = "auto H3JerkOracle"

        crop_res = _invoke_node("H3SegmentCrop", images=images, hold_map=hold_map, handle_frames=12, grid_align=False)
        seg_imgs, seg_hm, splice_map = crop_res[0], crop_res[1], crop_res[2]
        smear_res = _invoke_node("H3TimeSmear", images=seg_imgs, dilation=4, hold_map=seg_hm, expand_to_end=True, fps=fps)
        smeared_imgs, hm_used, smear_len = smear_res[0], smear_res[1], int(smear_res[2])

        cond_out = _invoke_node(
            "MiniMaxH3ImageToVideo",
            clip=h3_clip,
            vae=h3_video_vae,
            prompt=prompt or "clean sharp natural motion, crisp focus, no motion smear",
            width=int(smeared_imgs.shape[2]),
            height=int(smeared_imgs.shape[1]),
            length=smear_len,
        )
        positive, base_lat = cond_out[0], cond_out[1]

        patched_m = h3_model
        if _resolve_node("MiniMaxH3SigmaShift") is not None:
            patched_m = _invoke_node("MiniMaxH3SigmaShift", model=patched_m, shift_video=12.0, shift_audio=3.0)[0]
        if _resolve_node("MiniMaxH3HeadGroupQKV") is not None:
            patched_m = _invoke_node(
                "MiniMaxH3HeadGroupQKV",
                model=patched_m,
                tuning="auto",
                head_groups=7,
                block_input="release early",
                chunk_feed_forward=True,
                chunk_tokens=4096,
                verify=False,
                final_layer="chunked norm (bit-exact)",
            )[0]

        if _resolve_node("H3InjectVideoLatent") is not None:
            init_lat = _invoke_node("H3InjectVideoLatent", av_latent=base_lat, images=smeared_imgs, vae=h3_video_vae)[0]
        else:  # H3 always samples picture and sound together, so the picture goes next to the empty sound
            init_lat = _invoke_node(
                "LTXVConcatAVLatent",
                video_latent=_invoke_node("VAEEncode", pixels=smeared_imgs, vae=h3_video_vae)[0],
                audio_latent=_invoke_node("LTXVSeparateAVLatent", av_latent=base_lat)[1],
            )[0]

        sigmas = _invoke_node(
            "BasicScheduler",
            model=patched_m,
            scheduler="simple",
            steps=max(1, round(8 * float(strength))),  # the last part of the 8 steps. BasicScheduler would fit 8 into it
            denoise=float(strength),
        )[0]
        sampler = _invoke_node("KSamplerSelect", sampler_name="euler")[0]
        guider = _invoke_node("BasicGuider", model=patched_m, conditioning=positive)[0]
        noise = _invoke_node("RandomNoise", noise_seed=int(seed))[0]
        sampled = _invoke_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=init_lat,
        )[0]
        if _resolve_node("LTXVSeparateAVLatent") is not None and getattr(sampled["samples"], "is_nested", False):
            sampled = _invoke_node("LTXVSeparateAVLatent", av_latent=sampled)[0]

        fixed_smeared = _invoke_node("VAEDecode", samples=sampled, vae=h3_video_vae)[0]
        recovered = _invoke_node("H3ExactRecover", images=fixed_smeared, hold_map=hm_used)[0]
        spliced = _invoke_node(
            "H3SegmentSplice",
            baseline=images,
            segment=recovered,
            splice_map=splice_map,
            feather_frames=6,
            baseline_audio=audio,
            segment_audio=None,
            fps=fps,
        )
        out_imgs = spliced[0] if isinstance(spliced, (tuple, list)) else spliced
        return out_imgs.float(), audio, f"De-Rope({mode_tag}, str={strength:.2f})"

    def _run_face_refine(
        self,
        images: torch.Tensor,
        fps: float,
        denoise: float,
        crop_size: int,
        prompt: str,
        seed: int,
        h3_model: Any,
        h3_clip: Any,
        h3_video_vae: Any,
        h3_audio_vae: Any,
        face_ref_1: torch.Tensor | None,
        face_ref_2: torch.Tensor | None,
    ) -> tuple[torch.Tensor, str]:
        caps = detect_refine_capabilities()
        if not caps["face_refine"]:
            raise RuntimeError(
                "[CraftyRefineDesk] FaceRefine is ON, but comfyui-h3-facerefine is not installed. "
                "Install comfyui-h3-facerefine or turn FaceRefine OFF."
            )
        if h3_model is None or h3_clip is None or h3_video_vae is None or face_ref_1 is None:
            raise RuntimeError(
                "[CraftyRefineDesk] FaceRefine is ON. Connect the optional h3_model, h3_clip, h3_video_vae, "
                "and face_ref_1 headshot (or turn FaceRefine OFF)."
            )

        det = _resolve_face_detector()
        track_res = _invoke_node(
            "H3FaceTrackCrop",
            images=images,
            detector=det,
            confidence=0.35,
            crop_factor=3.0,
            canvas_width=int(crop_size),
            canvas_height=int(crop_size),
            canvas_mode="auto_capped_768",
            smooth_window=21,
            size_smooth_window=51,
            smooth_method="gaussian",
            size_mode="per_frame",
            select="largest_face",
            identity_reference=face_ref_1,
        )
        crops, transform, cw, ch, fc = track_res[0], track_res[1], int(track_res[4]), int(track_res[5]), int(track_res[6])

        ref_images = {"ref_image_1": face_ref_1}
        if face_ref_2 is not None:
            ref_images["ref_image_2"] = face_ref_2

        ref_out = _invoke_node(
            "MiniMaxH3ReferenceToVideo",
            clip=h3_clip,
            prompt=prompt or "close-up cinematic portrait of <Picture 1>, natural skin texture, crisp eyes",
            width=cw,
            height=ch,
            length=fc,
            ref_image_size="match",
            vae=h3_video_vae,
            audio_vae=h3_audio_vae,
            ref_images=ref_images,
        )
        positive, empty_av = ref_out[0], ref_out[1]
        injected = _invoke_node("H3InjectVideoLatent", av_latent=empty_av, images=crops, vae=h3_video_vae)[0]

        patched_m = h3_model
        if _resolve_node("MiniMaxH3SigmaShift") is not None:
            patched_m = _invoke_node("MiniMaxH3SigmaShift", model=patched_m, shift_video=12.0, shift_audio=3.0)[0]
        if _resolve_node("MiniMaxH3HeadGroupQKV") is not None:
            patched_m = _invoke_node(
                "MiniMaxH3HeadGroupQKV",
                model=patched_m,
                tuning="auto",
                head_groups=7,
                block_input="release early",
                chunk_feed_forward=True,
                chunk_tokens=4096,
                verify=False,
                final_layer="chunked norm (bit-exact)",
            )[0]

        pfd = _invoke_node(
            "H3PerFrameDenoise",
            model=patched_m,
            av_latent=injected,
            transform=transform,
            denoise_multiplier_small_face=1.0,
            denoise_multiplier_large_face=0.35,
            face_px_small=30,
            face_px_large=120,
            gamma=1.0,
            smooth_frames=9,
            scale_mode="absolute_px",
        )
        av_lat_in, patched_m = pfd[0], pfd[2]

        sigmas = _invoke_node("BasicScheduler", model=patched_m, scheduler="simple", steps=8, denoise=float(denoise))[0]
        sampler = _invoke_node("KSamplerSelect", sampler_name="euler")[0]
        guider = _invoke_node("BasicGuider", model=patched_m, conditioning=positive)[0]
        noise = _invoke_node("RandomNoise", noise_seed=int(seed) + 17)[0]
        sampled = _invoke_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=av_lat_in,
        )[0]
        if _resolve_node("LTXVSeparateAVLatent") is not None and getattr(sampled["samples"], "is_nested", False):
            sampled = _invoke_node("LTXVSeparateAVLatent", av_latent=sampled)[0]

        refined_crops = _invoke_node("VAEDecode", samples=sampled, vae=h3_video_vae)[0]
        stitched = _invoke_node(
            "H3FaceStitch",
            base_images=images,
            refined_crops=refined_crops,
            transform=transform,
            paste_region="face_only",
            mask_dilation=24,
            feather=24,
            colour_match=1.0,
            blend=1.0,
            undetected_frames="fade_out",
            feather_scales_with_crop=False,
        )[0]
        return stitched.float(), f"FaceRefine({cw}x{ch}, denoise={denoise:.2f})"

    def _run_rtx(
        self,
        images: torch.Tensor,
        mode: str,
        scale: float,
        quality: str,
        strength: float,
    ) -> tuple[torch.Tensor, str]:
        eff_q = quality
        eff_scale = float(scale)
        if mode == "RTX Denoise (1.0x)":
            eff_q = quality if quality.startswith("DENOISE_") else "DENOISE_ULTRA"
            eff_scale = 1.0
        elif mode == "RTX Deblur (1.0x)":
            eff_q = quality if quality.startswith("DEBLUR_") else "DEBLUR_ULTRA"
            eff_scale = 1.0
        elif quality.startswith(("DENOISE_", "DEBLUR_")):
            # These native-only SDK presets would silently cancel a requested upscale.
            eff_q = "HIGHBITRATE_ULTRA"

        out = _invoke_node(
            "RTXVideoSuperResolution",
            images=images,
            resize_type={"resize_type": "scale by multiplier", "scale": eff_scale},
            quality=eff_q,
            strength=float(strength),
            image_encoding="10-bit RGB (RGB10A2)",
        )[0]
        return out.float(), f"RTX-10bit({eff_q}, {eff_scale:.2f}x, str={strength:.2f})"

    @staticmethod
    def _check_relayvsr(relayvsr_model: Any, relayvsr_vae: Any) -> None:
        if _resolve_node("RelayVSRConditioning") is None:
            raise RuntimeError(
                "[CraftyRefineDesk] RelayVSR 2x selected, but ComfyUI's RelayVSRConditioning node is unavailable."
            )
        if relayvsr_model is None or relayvsr_vae is None:
            raise RuntimeError(
                "[CraftyRefineDesk] In 02, unmute both RelayVSR loaders (Ctrl+M). Connect the x2 model "
                "to relayvsr_model and the matching x2 Flash decoder to relayvsr_vae. RTX scale is unused."
            )
        if _resolve_node("CraftyStreamVSRDecode") is None:
            raise RuntimeError(
                "[CraftyRefineDesk] Built-in CraftyStreamVSRDecode node is unavailable. Restart ComfyUI "
                "or verify PyAV ('av') is installed for streaming RelayVSR 2x."
            )
        diffusion = getattr(getattr(relayvsr_model, "model", None), "diffusion_model", None)
        decoder = getattr(relayvsr_vae, "first_stage_model", None)
        for part in (getattr(diffusion, "lq_proj_in", None), decoder):
            if getattr(part, "upscale_factor", 2) != 2:
                raise ValueError("RelayVSR 2x needs matching x2 model and Flash VAE weights. RTX scale is unused.")

    def _run_relayvsr_stream(
        self,
        images: torch.Tensor,
        audio: dict[str, Any] | None,
        fps: float,
        detail: float,
        codec: str,
        quality: int,
        prefix: str,
        seed: int,
        relayvsr_model: Any,
        relayvsr_vae: Any,
        finish: Callable[[torch.Tensor, int], torch.Tensor] | None,
    ) -> tuple[str, str]:
        conditioner = _resolve_node("RelayVSRConditioning")
        # Older ComfyUI versions accepted only images. Current versions derive stride from model.
        fn = getattr(conditioner, "execute", None) or getattr(conditioner, conditioner.FUNCTION)
        params = inspect.signature(fn).parameters
        takes_model = "model" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        cond_res = _invoke_node("RelayVSRConditioning", images=images, **({"model": relayvsr_model} if takes_model else {}))
        positive, latent = cond_res[0], cond_res[1]
        guider = _invoke_node("BasicGuider", model=relayvsr_model, conditioning=positive)[0]
        noise = _invoke_node("RandomNoise", noise_seed=int(seed))[0]
        sampler = _invoke_node("KSamplerSelect", sampler_name="euler")[0]
        sigmas = _invoke_node("BasicScheduler", model=relayvsr_model, scheduler="simple", steps=1, denoise=1.0)[0]
        sampled = _invoke_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=latent,
        )[0]

        # Map AV1 label cleanly to CraftyStreamVSRDecode's exact choice
        vsr_codec = "AV1 (10-bit NVENC · RTX 40/50)" if codec.startswith("AV1") else codec
        out_path = _invoke_node(
            "CraftyStreamVSRDecode",
            vae=relayvsr_vae,
            samples=sampled,
            images=images,
            frame_rate=float(fps),
            detail=float(detail),
            codec=vsr_codec,
            quality=int(quality),
            filename_prefix=prefix,
            unload_models_first=True,
            audio=audio,
            **({"finish": finish} if finish else {}),
        )[0]
        return str(out_path), f"RelayVSR-2x-Stream(10-bit, detail={detail:.2f})"

    @staticmethod
    def _load_rife() -> Any:
        if _resolve_node("CraftyStreamRIFE") is None:
            raise RuntimeError(
                "[CraftyRefineDesk] Built-in CraftyStreamRIFE node is unavailable. Restart ComfyUI "
                "or set Interp Mode to 'Off (Keep FPS)'."
            )
        if _resolve_node("FrameInterpolationModelLoader") is None:
            raise RuntimeError("[CraftyRefineDesk] FrameInterpolationModelLoader not available; connect rife_model.")
        try:
            return _invoke_node("FrameInterpolationModelLoader", model_name="rife_v4.26.safetensors")[0]
        except Exception as exc:
            raise RuntimeError(
                "[CraftyRefineDesk] StreamRIFE needs rife_v4.26.safetensors in ComfyUI/models/frame_interpolation "
                f"(or a model connected to rife_model): {exc}"
            ) from exc

    def _run_stream_rife(
        self,
        video_path: str,
        fps: float,
        interp_mode: str,
        codec: str,
        quality: int,
        prefix: str,
        rife_model: Any,
        keep_audio: bool,
        finish: Callable[[torch.Tensor, int], torch.Tensor] | None,
    ) -> tuple[str, float, str]:
        rife_codec = "AV1 (10-bit NVENC · RTX 40/50)" if codec.startswith("AV1") else codec
        if interp_mode == "StreamRIFE 60fps":
            r_mode, t_fps, mult = "Target FPS (Exact · e.g. 60fps)", 60.0, 2
        elif interp_mode == "StreamRIFE 48fps":
            r_mode, t_fps, mult = "Target FPS (Exact · e.g. 60fps)", 48.0, 2
        else:
            r_mode, t_fps, mult = "Multiplier (2x / 3x / 4x)", 60.0, 2

        out_path = _invoke_node(
            "CraftyStreamRIFE",
            interp_model=rife_model,
            mode=r_mode,
            target_fps=t_fps,
            multiplier=mult,
            codec=rife_codec,
            quality=int(quality),
            filename_prefix=prefix,
            keep_audio=bool(keep_audio),
            tile_mode="auto",
            unload_models_first=True,
            direct_video_path=video_path,
            **({"finish": finish} if finish else {}),
        )[0]
        # A film that is faster already stays as it is
        return str(out_path), (max(fps, t_fps) if r_mode.startswith("Target") else fps * mult), f"StreamRIFE({interp_mode})"

    def refine(
        self,
        images: torch.Tensor,
        fps: float = 24.0,
        enable_flat_field: bool = False,
        flat_field_strength: float = 0.35,
        flat_field_radius: int = 48,
        enable_derope: bool = False,
        derope_start_s: float = 0.0,
        derope_end_s: float = 0.0,
        derope_strength: float = 0.50,
        derope_prompt: str = "",
        enable_face_refine: bool = False,
        face_denoise: float = 0.38,
        face_crop_size: int = 768,
        face_prompt: str = "",
        enable_deflicker: bool = False,
        deflicker_strength: float = 0.35,
        deflicker_window: int = 5,
        cut_threshold: float = 0.22,
        upscaler: str = "Off (1.0x)",
        upscale_factor: float = 1.5,
        rtx_quality: str = "HIGHBITRATE_ULTRA",
        rtx_strength: float = 0.85,
        interp_mode: str = "Off (Keep FPS)",
        stream_codec: str = "H.265 (HEVC 10-bit NVENC)",
        stream_quality: int = 10,
        stream_prefix: str = "Crafty/Refine/master",
        enable_finish: bool = False,
        sharpen: float = 0.25,
        exposure_ev: float = 0.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        film_grain: float = 0.02,
        seed: int = 42,
        audio: dict[str, Any] | None = None,
        h3_model: Any = None,
        h3_clip: Any = None,
        h3_video_vae: Any = None,
        h3_audio_vae: Any = None,
        face_ref_1: torch.Tensor | None = None,
        face_ref_2: torch.Tensor | None = None,
        relayvsr_model: Any = None,
        relayvsr_vae: Any = None,
        rife_model: Any = None,
        flat_field_mode: str = "Guided (Vignette / Overlay)",
        flat_field_detail_preserve: float = 0.35,
        flat_field_preview: bool = False,
        flat_field_notch_width: float = 1.5,
        flat_field_notch_depth: float = 0.85,
        flat_field_fine_mesh: bool = False,
        rtx_denoise: float = 0.0,
        rtx_deblur: float = 0.0,
    ):
        if images is None or images.shape[0] == 0:
            raise ValueError("[CraftyRefineDesk] Received empty images batch.")

        t0 = time.perf_counter()
        if flat_field_preview:
            from comfy_execution.graph_utils import ExecutionBlocker
            from .refine_tuner import capture

            meta = capture(images, float(fps or 24.0))
            return {"ui": {"crafty_refine_preview": [meta]},
                    "result": (ExecutionBlocker(None),) * len(self.RETURN_TYPES)}

        film = _Film(images)
        out_fps = float(fps or 24.0)
        streamed_path = ""
        steps_ran: list[str] = []
        has_sound = bool(isinstance(audio, dict) and audio.get("waveform") is not None and audio["waveform"].numel() > 0)
        wants_relay = (upscaler == "RelayVSR 2x (Zero-RAM 4K/5K)")
        wants_rife = (interp_mode != "Off (Keep FPS)")

        # What is missing has to be said now and not after half an hour of work
        if (upscaler.startswith("RTX") or rtx_denoise > 0 or rtx_deblur > 0) and _resolve_node("RTXVideoSuperResolution") is None:
            raise RuntimeError(
                "[CraftyRefineDesk] RTX effects require an NVIDIA RTX GPU and RTXVideoSuperResolution. "
                "Set both RTX cleanup strengths to zero and choose Off or Lanczos to bypass RTX."
            )
        if wants_relay:
            self._check_relayvsr(relayvsr_model, relayvsr_vae)
        if wants_rife and rife_model is None:
            rife_model = self._load_rife()

        # ── STAGE 1 · REPAIR (float32, before tracking/upscaling) ───────────
        if enable_flat_field or enable_deflicker or enable_finish or upscaler == "Lanczos":
            _make_room()
        if enable_flat_field and float(flat_field_strength) > 1e-4:
            shot = measure_flat_field(film.frames())
            film.then(lambda part, _first: apply_flat_field_float32(
                part,
                strength=flat_field_strength,
                blur_radius=flat_field_radius,
                mode=flat_field_mode,
                detail_preserve=flat_field_detail_preserve,
                notch_width=flat_field_notch_width,
                notch_depth=flat_field_notch_depth,
                fine_mesh=flat_field_fine_mesh,
                _calibration=shot,
            ))
            repair = f"{flat_field_mode.split(' ')[0]}, str={flat_field_strength:.2f}"
            if not flat_field_mode.startswith("Fine"):
                repair += f", r={flat_field_radius}"
            if not flat_field_mode.startswith("Guided"):
                band = "3-24" if flat_field_fine_mesh else "4-48"
                repair += (f", {band}px, width={flat_field_notch_width:.2f}, "
                           f"depth={flat_field_notch_depth:.2f}, detail={flat_field_detail_preserve:.2f}")
            steps_ran.append(f"FlatField({repair})")

        if enable_derope:
            repaired, audio, tag = self._run_derope(
                film.whole(), audio, out_fps, derope_start_s, derope_end_s, derope_strength,
                derope_prompt, seed, h3_model, h3_clip, h3_video_vae, h3_audio_vae,
            )
            film = _Film(repaired)
            steps_ran.append(tag)

        if enable_face_refine:
            repaired, tag = self._run_face_refine(
                film.whole(), out_fps, face_denoise, face_crop_size, face_prompt, seed,
                h3_model, h3_clip, h3_video_vae, h3_audio_vae, face_ref_1, face_ref_2,
            )
            film = _Film(repaired)
            steps_ran.append(tag)

        if enable_derope or enable_face_refine:
            put_everything_away()  # H3 and its text encoder. The rest needs the card and the RAM for the film

        # ── STAGE 2 · STABILISE (float32, cut-aware) ────────────────────────
        if enable_deflicker and float(deflicker_strength) > 1e-4 and images.shape[0] > 2:
            gains, n_cuts = deflicker_gains(film.frames(), deflicker_strength, deflicker_window, cut_threshold)
            film.then(lambda part, first: (part * gains[first:first + len(part)]).clamp_(0.0, 1.0))
            steps_ran.append(f"Deflicker(str={deflicker_strength:.2f}, win={deflicker_window}, cuts={n_cuts})")

        # ── STAGE 3 · ENHANCE (Upscale) & STAGE 4 · FINISH ──────────────────
        def rtx(mode: str, scale: float, quality: str, strength: float) -> None:
            tags = []

            def effect(part: torch.Tensor, _first: int) -> torch.Tensor:
                part, tag = self._run_rtx(part, mode, scale, quality, strength)
                tags.append(tag)
                return part

            film.then(effect, many=True)  # the effect is loaded anew for every call
            steps_ran.append(tags[0])

        # Each backend receives the previous IMAGE tensor. No video encode between RTX passes.
        # Legacy standalone choices supply their own strength and quality for that step.
        for mode, strength in (("RTX Denoise (1.0x)", rtx_denoise), ("RTX Deblur (1.0x)", rtx_deblur)):
            legacy = upscaler == mode
            if legacy or strength > 0:
                rtx(mode, 1.0, rtx_quality if legacy else "", rtx_strength if legacy else strength)

        look = dict(sharpen=sharpen, exposure_ev=exposure_ev, contrast=contrast,
                    saturation=saturation, film_grain=film_grain, grain_seed=seed)

        def finish(part: torch.Tensor, first: int) -> torch.Tensor:
            return apply_finish_float32(part, first_frame=first, **look)

        # Dead last whatever runs. RelayVSR would take grain for detail, and smoothing mixes the grain of two frames,
        # so that it comes and goes. Both therefore do the finish themselves, on each picture they are about to encode
        finish_there = finish if enable_finish else None
        if wants_relay:
            streamed_path, tag = self._run_relayvsr_stream(
                film.frames(), audio, out_fps, rtx_strength, stream_codec, stream_quality,
                stream_prefix + ("_24fps_tmp" if wants_rife else ""), seed, relayvsr_model, relayvsr_vae,
                None if wants_rife else finish_there,
            )
            steps_ran.append(tag)
        else:
            if upscaler == "RTX VSR (10-bit)":
                rtx(upscaler, upscale_factor, rtx_quality, rtx_strength)
            elif upscaler == "Lanczos" and abs(float(upscale_factor) - 1.0) > 1e-3:
                nw = max(16, int(round(int(images.shape[2]) * float(upscale_factor) / 2.0)) * 2)
                nh = max(16, int(round(int(images.shape[1]) * float(upscale_factor) / 2.0)) * 2)
                film.then(lambda part, _first: F.interpolate(
                    part.movedim(-1, 1), size=(nh, nw), mode="bicubic", align_corners=False, antialias=True,
                ).movedim(1, -1).clamp(0.0, 1.0))
                steps_ran.append(f"BicubicAA({nw}x{nh})")

            if enable_finish and not wants_rife:
                film.then(finish)

        # If StreamRIFE is requested without RelayVSR, encode one lossless/near-lossless 10-bit intermediate
        # and stream through RIFE 4.26 so RAM stays tiny even at 4K 60fps!
        if wants_rife:
            if not streamed_path:
                from .video_combine import CraftyVideoCombine

                tmp_res = CraftyVideoCombine().combine(
                    images=film.frames(),
                    frame_rate=out_fps,
                    codec=stream_codec,
                    quality=min(10, int(stream_quality)),
                    filename_prefix=stream_prefix + "_pre_rife",
                    save_first_frame=False,
                    save_last_frame=False,
                    audio=audio,
                    unload_after_save=True,
                )
                streamed_path = tmp_res["result"][0]
            before = streamed_path
            streamed_path, out_fps, tag = self._run_stream_rife(
                before, out_fps, interp_mode, stream_codec, stream_quality, stream_prefix, rife_model, has_sound, finish_there
            )
            _forget(before)  # only now that the smooth film exists. Until then it is all there is
            steps_ran.append(tag)
        if enable_finish:
            steps_ran.append(
                f"Finish(sh={sharpen:.2f}, ev={exposure_ev:+.2f}, ct={contrast:.2f}, sat={saturation:.2f}, grain={film_grain:.3f})"
            )
        # The film is on disk already: one frame stands in for it, and Crafty Video Combine passes the file on
        out_images = film.first if streamed_path else film.frames()

        elapsed = time.perf_counter() - t0
        chain_str = " -> ".join(steps_ran) if steps_ran else "Bypass (0.000s untouched)"
        report = (
            f"Crafty Refine ({elapsed:.2f}s) | {chain_str} | "
            f"out={out_images.shape[2]}x{out_images.shape[1]} @ {out_fps:.3g}fps"
            + (f" | streamed={os.path.basename(streamed_path)}" if streamed_path
               else " | done frame by frame while Crafty Video Combine saves" if film.steps else " | float32->CraftyVideoCombine")
        )
        log.info(f"[CraftyRefineDesk] {report}")
        return (out_images, audio, out_fps, streamed_path, report)
