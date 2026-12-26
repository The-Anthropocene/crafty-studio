"""Pure-native ComfyUI MiniMax H3 adapter (zero DaSiWa dependency).

Drives ComfyUI's built-in MiniMax H3 nodes directly:
  - MiniMaxH3ReferenceToVideo (REF2VA)
  - MiniMaxH3ImageToVideo (T2VA / FL2VA)
  - Direct minimax_keyframes AV latent anchoring for lossless continuity
  - Optional RefMod .safetensors loading (compatible with ComfyUI-MiniMaxH3Mod)
"""

from __future__ import annotations

import collections
import functools
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from ..continuity_vault import get_default_vault, sanitize_id
from .base import BaseModelAdapter, DirectorRequest, DirectorResult

Image.MAX_IMAGE_PIXELS = None

FPS = 24
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
VALID_OVERLAPS = (5, 22, 39, 56, 73)
BRIDGE_ENDS = 5  # frames a bridge shares with the take before it, and with the one after it
KEPT_ENDING = 22  # frames that a take which keeps its ending has in common with how it was before
SOUND_SECONDS = 15.0  # H3 takes up to 15 seconds of reference. A whole song would only cost tokens.
MOST_PICTURES = 9  # per take, as MiniMax trained it
REFMOD_CLIP = 512  # px on the short side at which the text encoder is shown a clip inside a RefMod


class EncoderView(NamedTuple):
    """How large the text encoder sees references: their long side in px at most, or 0 for as large as H3 reads them.

    What it sees also goes through H3 in every step, next to the reference itself: one token per 32 x 32 px. For a picture
    that is worth it: faces got worse when Plato's Key was shown pictures at 512 px. A clip is there for the movement, so
    512 px is enough, and it costs its size twice a second.
    """
    pictures: int = 0
    clips: int = 512
    pairs: bool = False  # the stock 32B reads the frames of a clip two at a time


def speaks_h3(text_encoder: str) -> bool:
    """H3 was made for Qwen3-VL-32B. It understands every other text encoder only through Plato's Key."""
    name = str(text_encoder or "").lower()
    return "32b" in name or ("qwen3vl" in name and "9b" not in name)


def encoder_view(choice: str, platos_key: bool) -> EncoderView:
    """For a choice in the text encoder node: "auto", "512 px" and so on, or "full size"."""
    px = int(choice.split()[0]) if str(choice or "")[:1].isdigit() else 0
    return EncoderView(px, px if px or choice == "full size" or not platos_key else EncoderView().clips, not platos_key)


def encoder_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    """The size at which the text encoder looks at a reference of `w` x `h`, see EncoderView."""
    scale = min(1.0, long_side / max(w, h)) if long_side else 1.0
    return max(64, round(w * scale / 32) * 32), max(64, round(h * scale / 32) * 32)


def snap_resolution_32(width: int | float, height: int | float) -> tuple[int, int]:
    """Snap width and height to exact 32-pixel multiples (MiniMax H3 patch grid)."""
    w = max(CANVAS_MULTIPLE, int(round(int(width) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    h = max(CANVAS_MULTIPLE, int(round(int(height) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    return w, h


def still_size(width: int, height: int) -> tuple[int, int]:
    """How large a still for a take of this size is: the same shape, with as many pixels as a film in 2K. H3 makes clearly
    weaker stills below 3 megapixels."""
    scale = math.sqrt(2560 * 1440 / (width * height))
    return snap_resolution_32(width * scale, height * scale)


def snap_frame_count(duration_s: float, fps: float = FPS) -> tuple[int, int, int]:
    """Snap duration (seconds) to MiniMax H3's native 24 fps 17k + 5 causal frame grid.
    Returns (frame_count, video_latent_t, audio_latent_t).
    MiniMax H3 is trained natively at 24 fps with a 40 Hz audio latent clock, so non-24
    delivery rates belong in post-processing (Crafty Refine / StreamRIFE) rather than H3 sampling.
    """
    eff_fps = float(FPS)
    raw_f = max(5, int(math.floor(float(duration_s) * eff_fps + 0.5)))
    n_chunks = max(0, round((raw_f - 5) / 17.0))
    frame_count = 17 * n_chunks + 5
    latent_t = 5 * n_chunks + 2
    audio_t = int(round((frame_count / eff_fps) * AUDIO_LATENT_FPS))
    return frame_count, latent_t, audio_t


def snap_overlap_frames(overlap_frames: int) -> int:
    val = int(overlap_frames or 22)
    return min(VALID_OVERLAPS, key=lambda x: abs(x - val))


def video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _blur_latent(z: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """On-manifold spatial/temporal low-pass for RefMod strength blending (matches MiniMaxH3Mod)."""
    if z.dim() == 4:
        b, c, stereo, t = z.shape
        if t <= 1:
            return z
        flat = z.reshape(b * c * stereo, 1, t).float()
        down = F.adaptive_avg_pool1d(flat, max(1, t // factor))
        return F.interpolate(down, size=t, mode="linear", align_corners=False).reshape_as(z).to(z.dtype)
    if z.dim() != 5:
        return z
    t, h, w = z.shape[2], z.shape[3], z.shape[4]
    sh, sw = max(1, h // factor), max(1, w // factor)
    down = F.adaptive_avg_pool3d(z.float(), (t, sh, sw))
    up = F.interpolate(down, size=(t, h, w), mode="trilinear", align_corners=False)
    return up.to(z.dtype)


def get_refmod_search_dirs(input_dir: str | None = None) -> list[str]:
    """Portable discovery of RefMod directories across ComfyUI models/ and env vars."""
    dirs: list[str] = []
    for raw in os.environ.get("CRAFTY_REFMOD_DIRS", "").split(os.pathsep):
        p = raw.strip()
        if p and os.path.isdir(p) and p not in dirs:
            dirs.append(p)
    try:
        import folder_paths

        for key in ("refmods", "h3_refmods"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    if p and os.path.isdir(p) and p not in dirs:
                        dirs.append(p)
            except Exception:
                pass
        models_dir = getattr(folder_paths, "models_dir", "")
        if models_dir:
            for sub in ("h3_refmods", "refmods", "minimax_h3_refmods", "mods", "audio_refmods"):
                cand = os.path.join(models_dir, sub)
                if os.path.isdir(cand) and cand not in dirs:
                    dirs.append(cand)
    except Exception:
        pass
    if input_dir:
        parent = Path(input_dir).resolve().parent
        for sub in ("h3_refmods", "refmods", "minimax_h3_refmods", "mods"):
            cand = str(parent / "models" / sub)
            if os.path.isdir(cand) and cand not in dirs:
                dirs.append(cand)
    return dirs


def list_available_refmods_detailed(input_dir: str | None = None) -> list[dict[str, Any]]:
    """Scan all RefMod search directories for .safetensors RefMod files, sorted newest-modified first."""
    import time as _time

    by_name: dict[str, float] = {}
    skip = {"graph_presets", ".git", "__pycache__"}
    for d in get_refmod_search_dirs(input_dir):
        for root, subdirs, files in os.walk(d):
            subdirs[:] = sorted(s for s in subdirs if s not in skip)
            for fn in files:
                if fn.endswith(".safetensors"):
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, d).replace("\\", "/")[:-len(".safetensors")]
                    try:
                        mt = float(os.path.getmtime(full))
                    except OSError:
                        mt = 0.0
                    if rel not in by_name or mt > by_name[rel]:
                        by_name[rel] = mt

    ordered = sorted(by_name.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    out: list[dict[str, Any]] = []
    for name, mt in ordered:
        date_str = _time.strftime("%b %d", _time.localtime(mt)) if mt > 0 else ""
        out.append({"name": name, "mtime": mt, "date": date_str})
    return out


def list_available_refmods(input_dir: str | None = None) -> list[str]:
    """Scan all RefMod search directories for valid .safetensors RefMod files (newest modified first)."""
    return [it["name"] for it in list_available_refmods_detailed(input_dir)]


def find_refmod_file(name: str, input_dir: str | None = None) -> str | None:
    clean = str(name or "").replace("\\", "/").strip()
    if not clean or clean in ("None", "(none)") or ".." in clean.split("/"):
        return None
    if clean.endswith(".safetensors"):
        clean = clean[:-len(".safetensors")]
    for d in get_refmod_search_dirs(input_dir):
        cand = os.path.join(d, clean + ".safetensors")
        root_real = os.path.realpath(d)
        cand_real = os.path.realpath(cand)
        try:
            if os.path.commonpath((root_real, cand_real)) != root_real:
                continue
        except ValueError:
            continue
        if os.path.isfile(cand):
            return cand
    return None


def read_refmod_header_meta(safetensors_path: str) -> dict[str, Any]:
    """Read refmod_meta from safetensors header or sidecar .json without loading weights."""
    try:
        from safetensors import safe_open

        with safe_open(safetensors_path, framework="pt") as sf:
            meta = sf.metadata() or {}
            for key in ("refmod_meta", "audio_refmod_meta"):
                if key in meta:
                    return json.loads(meta[key])
    except Exception:
        pass
    jpath = safetensors_path[:-len(".safetensors")] + ".json"
    if os.path.isfile(jpath):
        try:
            with open(jpath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _resize_bhwc_short_edge(frames: torch.Tensor, max_short_edge: int = 512) -> torch.Tensor:
    """Downscale [B, H, W, C] tensor on CPU so min(H, W) <= max_short_edge (28/32-friendly, never upscales)."""
    if frames is None or frames.ndim != 4 or max_short_edge <= 0:
        return frames
    _, h, w, _ = frames.shape
    short = min(int(h), int(w))
    if short <= max_short_edge:
        return frames
    scale = float(max_short_edge) / float(short)
    nh = max(32, int(round(h * scale / 16.0)) * 16)
    nw = max(32, int(round(w * scale / 16.0)) * 16)
    x = frames[..., :3].float().permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1).contiguous()


def _safe_vae_decode_for_vl(vae: Any, z: torch.Tensor, max_frames: int = 4, max_short_edge: int = 512) -> torch.Tensor | None:
    """Decode a RefMod latent safely for Qwen-VL preview without spiking GPU VRAM.

    - Uses vae.decode_tiled() whenever a latent is multi-frame (lt > 1) or spatially large (> 1024px)
      so stacked/video RefMods never blow up a 16 GB GPU.
    - Immediately moves the sampled preview frames (at most `max_frames`) to CPU and downscales to
      `<= max_short_edge` (512px) so Qwen-VL vision tokens stay feather-light while the DiT still
      receives the full untouched RefMod latent `z`.
    """
    if vae is None or z is None or z.ndim != 5:
        return None
    _, _, lt, lh, lw = z.shape
    # For very long stacked/video RefMods (lt > 12), decode up to 4 evenly-spaced single/short slices
    # instead of decoding 80+ full-res frames just to take 4 preview frames for Qwen-VL.
    use_tiled = hasattr(vae, "decode_tiled") and (lt > 1 or (lh * 16 > 1024) or (lw * 16 > 1024))
    with torch.inference_mode():
        if lt > 12:
            pick_t = sorted({0, lt // 3, (2 * lt) // 3, lt - 1})[:max_frames]
            frames_out = []
            for ti in pick_t:
                sl = z[:, :, ti : ti + 1]
                dec = vae.decode_tiled(sl, tile_x=512, tile_y=512, overlap=64) if hasattr(vae, "decode_tiled") else vae.decode(sl)
                if dec.ndim == 5:
                    dec = dec[0]
                if dec.ndim == 4 and dec.shape[0] >= 1:
                    frames_out.append(_resize_bhwc_short_edge(dec[:1].cpu(), max_short_edge))
                del dec
            if not frames_out:
                return None
            return torch.cat(frames_out, dim=0).contiguous()

        if use_tiled:
            dec = vae.decode_tiled(z, tile_x=512, tile_y=512, overlap=64, tile_t=8, overlap_t=2)
        else:
            dec = vae.decode(z)
        if dec.ndim == 5:
            dec = dec[0]
        if dec.ndim != 4 or dec.shape[0] < 1:
            return None
        if dec.shape[0] == 1 or lt == 1:
            out = _resize_bhwc_short_edge(dec[:1].cpu(), max_short_edge)
        else:
            step = max(1, FPS // 2)
            idx_list = list(range(0, int(dec.shape[0]), step))
            if len(idx_list) > max_frames:
                # Evenly sample up to max_frames across the RefMod
                stride = (len(idx_list) - 1) / float(max(1, max_frames - 1))
                idx_list = [idx_list[int(round(i * stride))] for i in range(max_frames)]
            out = _resize_bhwc_short_edge(dec[idx_list].cpu(), max_short_edge)
        del dec
        return out


def refmod_lengths(meta: dict[str, Any], latent_t: int) -> list[int]:
    """How many latent frames each reference inside a RefMod takes.

    The RefMod maker glues several photos together along time, and writes down how long every part was
    ("1x44x58 +1x44x58"). So they can be told apart again.
    """
    lengths = [int(n) for n in re.findall(r"(\d+)x\d+x\d+", str(meta.get("source_shape") or ""))]
    if str(meta.get("source") or "").startswith("merge"):  # several made into one
        return [latent_t]
    if set(lengths) == {1} or (not lengths and meta.get("source") == "image"):
        return [1] * latent_t  # only photos. To fit a budget, some may have been left out or repeated.
    for most in range(max(lengths, default=0), 0, -1):  # a compressed RefMod has longer clips cut to a length it does not write down
        if sum(min(n, most) for n in lengths) == latent_t:
            return [min(n, most) for n in lengths]
    return [latent_t]


def probe_refmod_tokens(
    name: str, input_dir: str | None = None, strength: float = 1.0, sees: EncoderView = EncoderView()
) -> tuple[int, int]:
    """What a RefMod costs per step, read from its header: (tokens of H3, tokens of the text encoder)."""
    path = find_refmod_file(name, input_dir)
    if not path:
        return 1024, 1024
    try:
        from safetensors import safe_open

        meta = read_refmod_header_meta(path)
        members = {m.get("tensor_key") or f"ref_{i}": m for i, m in enumerate(meta.get("members") or [])}
        dit_sum = vl_sum = 0
        with safe_open(path, framework="pt") as sf:
            for k in sf.keys():
                sh = [int(n) for n in sf.get_slice(k).get_shape()]
                if len(sh) == 5 and sh[1] == 24:
                    _, _, lt, lh, lw = sh
                    lengths = refmod_lengths(members.get(k, meta), lt)
                    for n in lengths:
                        size = strength if n == 1 else 1.0  # photos get smaller with less strength
                        dit_sum += round(size * n * max(1, lh // 2) * max(1, lw // 2))
                        shown = math.sqrt(size) if n == 1 else min(1.0, REFMOD_CLIP / (16 * min(lh, lw)))
                        pw, ph = encoder_size(round(lw * 16 * shown), round(lh * 16 * shown), sees.pictures if n == 1 else sees.clips)
                        pictures = 1 if n == 1 else min(4, math.ceil(max(5, ((n - 2) // 5) * 17 + 5) / 12))
                        vl_sum += pictures * (pw // 32) * (ph // 32)
                elif len(sh) == 4 and sh[1] == 32:
                    dit_sum += sh[-1] * 2
        if dit_sum > 0 or vl_sum > 0:
            return dit_sum, vl_sum
    except Exception:
        pass
    return 1024, 1024


def _resolve_input_file(filename: str) -> str:
    raw = (filename or "").strip()
    if not raw:
        return ""
    if os.path.isfile(raw):
        return raw
    try:
        import folder_paths

        folders = [folder_paths.get_input_directory(), folder_paths.get_output_directory()]
        if raw.endswith(" [output]"):  # how ComfyUI itself writes a file in its output folder
            raw, folders = raw.removesuffix(" [output]"), folders[1:]
        for base in folders:
            cand = os.path.join(base, raw)
            if os.path.isfile(cand):
                return cand
    except Exception:
        pass
    return raw


def compute_effective_ref_dims(
    orig_w: int,
    orig_h: int,
    cap_short_edge: int = 0,
    canvas_w: int = 1376,
    canvas_h: int = 768,
    ref_image_size: str = "match",
) -> tuple[int, int]:
    """Exact aspect-preserving, zero-crop dimensions that MiniMaxH3ReferenceToVideo encodes.
    Mirrors _load_image_tensor (optional per-ref cap_short_edge, 16px snap) followed by
    ComfyUI's MiniMaxH3ReferenceToVideo ref_image_size scaling ('match' canvas area vs 'max' 2048px, 32px snap).
    """
    w = max(1, int(orig_w))
    h = max(1, int(orig_h))
    cap = int(cap_short_edge or 0)
    if cap > 0:
        short = min(w, h)
        if short > cap:
            sc = float(cap) / float(short)
            w = max(32, int(round(w * sc / 16.0)) * 16)
            h = max(32, int(round(h * sc / 16.0)) * 16)

    cw, ch = snap_resolution_32(canvas_w or 1376, canvas_h or 768)
    mode = str(ref_image_size or "match").lower()
    if mode == "match":
        scale = min(1.0, math.sqrt((cw * ch) / float(max(1, w * h))))
    else:
        scale = min(1.0, 2048.0 / float(max(1, min(w, h))))
    tw = max(CANVAS_MULTIPLE, int(round(w * scale / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, int(round(h * scale / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    return tw, th


def _load_image_tensor(path: str, max_short_edge: int = 0) -> torch.Tensor:
    """Load an image file into ComfyUI [1, H, W, 3] float32 [0..1] tensor with optional Lanczos cap."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max_short_edge > 0:
            w, h = im.size
            short = min(w, h)
            if short > max_short_edge:
                scale = float(max_short_edge) / float(short)
                nw = max(32, int(round(w * scale / 16.0)) * 16)
                nh = max(32, int(round(h * scale / 16.0)) * 16)
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _video_ref_size(
    w: int, h: int, adapt_canvas: Callable[[int, int], tuple[int, int]] | None = None, cap_short_edge: int = 0
) -> tuple[int, int]:
    """The size at which H3 reads a reference video. `adapt_canvas` is ComfyUI's own rule, looked up if not given.
    H3 leaves a clip that is smaller than its canvas alone, so with a cap it reads the smaller one."""
    try:
        if adapt_canvas is None:
            from comfy_extras.nodes_minimax_h3 import adapt_canvas
    except Exception:  # not inside ComfyUI, so say about the area of a take
        scale = math.sqrt(1376 * 768 / (w * h))
        cw, ch = snap_resolution_32(w * scale, h * scale)
    else:
        cw, ch = adapt_canvas(w, h)
    if w * h < cw * ch:
        cw, ch = snap_resolution_32(w, h)
    if 0 < cap_short_edge < min(cw, ch):
        scale = cap_short_edge / min(cw, ch)
        cw, ch = snap_resolution_32(cw * scale, ch * scale)
    return cw, ch


def _video_fit(h3: Any, cap_short_edge: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
    """How to bring one picture [H, W, 3] of a reference video to the size at which H3 reads it.
    It uses ComfyUI's own rule and resize, so H3 sees the same pixels as with the clip at its full size."""
    canvas, resize = getattr(h3, "adapt_canvas", None), getattr(h3, "_resize", None)

    def fit(picture: torch.Tensor) -> torch.Tensor:
        h, w = picture.shape[:2]
        try:
            cw, ch = _video_ref_size(w, h, canvas, cap_short_edge)
            if (cw, ch) == snap_resolution_32(w, h) or _video_ref_size(cw, ch, canvas) != (cw, ch):  # H3 must not resize it once more
                return picture
            small = resize(picture[None], cw, ch, "disabled")[0]
        except Exception:  # ComfyUI has changed these helpers. H3 then does it itself, which only takes more RAM.
            return picture
        return small if tuple(small.shape) == (ch, cw, 3) else picture

    return fit if canvas and resize else lambda picture: picture


def _rgb(frame: Any, ten_bits: bool = False) -> np.ndarray:
    """One picture of a video as RGB [H, W, 3], turned if it has to be: a phone films upright by saying so.

    Without a colour tag FFmpeg takes the formula for SD, also for HD, and reds and greens come out up to 9% wrong. Many files
    have no tag, or only one in the container, as ProRes files do."""
    hd: dict[str, Any] = {}
    if int(getattr(frame, "colorspace", 0)) == 2 and not frame.format.is_rgb and (frame.width >= 1280 or frame.height > 576):
        from av.video.reformatter import Colorspace

        hd = {"src_colorspace": Colorspace.ITU709}
    pixels = frame.to_ndarray(format="rgb48le" if ten_bits else "rgb24", **hd)
    turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
    return np.ascontiguousarray(np.rot90(pixels, turns)) if turns else pixels


def _upright(frame: Any, ten_bits: bool = False) -> torch.Tensor:
    """One picture of a video as [H, W, 3] float32."""
    return torch.from_numpy(_rgb(frame, ten_bits).astype(np.float32) / (65535.0 if ten_bits else 255.0))


def _load_video_and_audio(
    path: str, max_frames: int = 362, fit: Callable[[torch.Tensor], torch.Tensor] = lambda picture: picture
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Load a reference video file into ([T, H, W, 3] float32, optional AUDIO dict) via PyAV.
    `fit` gets each picture as it is read. Six seconds of 1080p would need 8 GB of RAM if it were done at the end.

    H3 takes every picture for 1/24 of a second. A phone films 30 or 60 a second, so of those only the ones that are
    due are used, or the reference would play in slow motion. The sound ends where the pictures end."""
    import av

    clip: torch.Tensor | None = None
    count = 0
    start: float | None = None
    audio_dict: dict[str, Any] | None = None
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in reference file: {path}")
        vstream = container.streams.video[0]
        vstream.codec_context.thread_type = "AUTO"
        for frame in container.decode(video=0):
            now = getattr(frame, "time", None)
            start = now if start is None else start
            due = count if now is None else int((now - start) * FPS + 0.5)
            if due < count:
                continue
            picture = fit(_upright(frame))
            upto = min(due + 1, max_frames)  # a clip with fewer pictures a second shows each one longer
            if clip is None:  # room for as much as the file says there is
                clip = torch.empty((max(upto, min(max_frames, int(float(container.duration or 0) / 1e6 * FPS) + 2)), *picture.shape))
            elif upto > len(clip):  # there is more than it says
                clip = torch.cat((clip, torch.empty((min(max_frames, upto + 2 * FPS) - len(clip), *picture.shape))))
            clip[count:upto] = picture
            count = upto
            if count >= max_frames:
                break
        if container.streams.audio:
            audio_dict = _decode_audio_from_container(container, count / FPS)
    if clip is None:
        raise ValueError(f"Reference video had 0 decodable frames: {path}")
    return clip[:count], audio_dict


def _decode_audio_from_container(container, seconds: float = SOUND_SECONDS) -> dict[str, Any] | None:
    """Extract the first `seconds` as a float32 stereo/mono waveform [1, C, L] from an open PyAV container."""
    try:
        astream = container.streams.audio[0]
        sr = int(astream.codec_context.sample_rate or 32000)
        wanted, got = round(seconds * sr), 0
        chunks: list[np.ndarray] = []
        container.seek(0)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            channels = int(getattr(frame.layout, "nb_channels", 0) or len(getattr(frame.layout, "channels", ())) or 1)
            if arr.shape[0] == 1 and channels > 1:
                arr = arr.reshape(-1, channels).T
            if arr.dtype == np.uint8:  # old AVI and WAV files: silence is 128 here
                arr = arr.astype(np.float32) / 128 - 1
            elif np.issubdtype(arr.dtype, np.integer):
                max_val = float(np.iinfo(arr.dtype).max)
                arr = arr.astype(np.float32) / max(max_val, 1.0)
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
            got += arr.shape[-1]
            if got >= wanted:
                break
        if not chunks:
            return None
        wf = np.concatenate(chunks, axis=-1)[..., :wanted]
        return {"waveform": torch.from_numpy(wf).unsqueeze(0).contiguous(), "sample_rate": sr}
    except Exception:
        return None


def _load_audio_file(path: str) -> dict[str, Any]:
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {path}")
        audio = _decode_audio_from_container(container)
        if audio is None:
            raise ValueError(f"Failed to decode audio from {path}")
        return audio


# ── Which reference is which number ─────────────────────────────────────────

_TAG = re.compile(r"<\s*(picture|image|video|audio|refmod)(?:\s+(\d+)(?:\s*-\s*(\d+))?)?\s*(?::([^<>\n]*))?>", re.IGNORECASE)


@functools.lru_cache(maxsize=256)
def _contents_of_file(path: str, _changed: int) -> tuple[dict[str, int], list[int]]:
    photos, others = _open_refmod(path)
    smallest = min(([16 * z.shape[-1], 16 * z.shape[-2]] for z in photos), key=math.prod, default=[])
    return {"picture": len(photos), "video": sum(z.ndim == 5 for z in others), "audio": sum(z.ndim == 4 for z in others)}, smallest


def refmod_contents(name: str) -> dict[str, int] | None:
    """How many pictures, videos and sounds H3 finds inside a RefMod, or None when it cannot be opened."""
    path = find_refmod_file(name)
    try:
        return dict(_contents_of_file(path, os.stat(path).st_mtime_ns)[0]) if path else None
    except Exception as exc:
        print(f"[CraftyShowrunner/H3] RefMod '{name}' cannot be opened: {exc}")
        return None


def refmod_photo_size(name: str) -> list[int]:
    """[width, height] of the smallest photo inside a RefMod, or [] without one. Compressed ones are a few hundred pixels."""
    path = find_refmod_file(name)
    try:
        return _contents_of_file(path, os.stat(path).st_mtime_ns)[1] if path else []
    except Exception:  # refmod_contents has said so
        return []


def number_references(cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, range]]]:
    """These references with the numbers that a prompt uses for them, such as {"picture": range(3, 6)} for <Picture 3-5>.

    The cast counts first, then what is inside the RefMods: to H3 a photo in there is a picture like any other, and it
    takes one of the nine places. A scene remembers what was `inside`, so its numbers hold when a file has gone.
    """
    last = {"picture": 0, "video": 0, "audio": 0}
    out = []
    for ref, inside in [
        *((c, {c["type"] if c.get("type") in ("video", "audio") else "picture": 1}) for c in cast),
        *((r, r.get("inside") or refmod_contents(str(r.get("name") or "")) or {}) for r in refmods),
    ]:
        numbers = {}
        for kind in last:
            if inside.get(kind):
                numbers[kind] = range(last[kind] + 1, last[kind] + 1 + int(inside[kind]))
                last[kind] = numbers[kind][-1]
        out.append((ref, numbers))
    return out


def write_tag(kind: str, numbers: Any, label: str | None = None) -> str:
    """<Picture 3>, or <Picture 3-5> for several in a row."""
    runs: list[list[int]] = []
    for n in sorted(set(numbers)):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return ", ".join(
        f"<{kind.title()} {run[0]}{f'-{run[-1]}' if len(run) > 1 else ''}{'' if label is None else f':{label}'}>" for run in runs
    )


def change_tags(
    text: str, change: Callable[[str, list[int], str | None], str | None], refmod: Callable[[str, int], str | None] = lambda name, n: None
) -> str:
    """Rewrite the tags in a text. `change` gets the kind, the numbers and the label of each <Picture 2>, <Picture 3-5>
    or <Video 1:the storm>. `refmod` gets the name and the number of a <RefMod 1:Name>, which is how older scenes and
    prompts call one. What they give back goes in its place, and None leaves the tag as it is."""

    def one(tag: re.Match) -> str:
        kind, first, last, label = tag[1].lower().replace("image", "picture"), tag[2], tag[3], tag[4]
        if kind == "refmod":
            new = refmod((label or "").strip(), int(first or 0))
        elif first or (kind != "picture" and label is None):  # a bare <Video> is the first one. <Audio: waves on rocks> describes a sound.
            start = int(first or 1)
            new = change(kind, list(range(start, min(max(start, int(last or 0)), start + 99) + 1)), label)
        else:
            new = None
        return tag[0] if new is None else new

    return _TAG.sub(one, text)


def _refmod_for_tag(called: str, number: int, refmods: list[dict[str, Any]]) -> int | None:
    """Which of the switched-on RefMods (from 0) a <RefMod N:name> tag means, or None.

    The name decides, because the numbers moved when another RefMod was switched off. The number only settles it when
    several share the name, or when no RefMod has it any more.
    """

    def plain(text: Any) -> str:
        return str(text or "").strip().replace("\\", "/").lower()

    def is_called(rm: dict[str, Any]) -> bool:
        name = plain(rm.get("name"))
        return plain(called) in {name, os.path.splitext(name.rsplit("/", 1)[-1])[0], plain(rm.get("label"))} - {""}

    switched_on = [rm for rm in refmods if rm.get("enabled", True) and rm.get("name")]
    named = [i for i, rm in enumerate(switched_on) if is_called(rm)]
    if named:
        return number - 1 if number - 1 in named else named[0]
    if any(is_called(rm) for rm in refmods):
        return None  # it is switched off
    return number - 1 if 1 <= number <= len(switched_on) else None


def name_refmods_by_number(text: str, cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> str:
    """Turn the <RefMod 1:Name> of older scenes into the numbers of what is inside it: <Picture 3-5>."""
    if not re.search(r"<\s*refmod", text, re.IGNORECASE):
        return text
    cast = [c for c in cast if c.get("enabled", True) and c.get("filename")]
    numbered = number_references(cast, [r for r in refmods if r.get("enabled", True) and r.get("name")])[len(cast):]

    def native(name: str, number: int) -> str | None:
        i = _refmod_for_tag(name, number, refmods)
        return None if i is None else " and ".join(write_tag(kind, span) for kind, span in numbered[i][1].items()) or None

    return change_tags(text, lambda *_: None, native)


def tidy_tags(prompt: str, cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> str:
    """Write every tag in one way: <image 1> and <Picture 1:Keeper> become <Picture 1>, and a <RefMod 1:Name> becomes the
    numbers of what is inside it, or its plain name when there is nothing to show of it."""
    prompt = name_refmods_by_number(prompt or "", cast, refmods)
    return change_tags(prompt, lambda kind, numbers, _label: write_tag(kind, numbers), lambda name, _n: name or "the reference")


def filter_and_remap_refs_for_prompt(
    prompt: str,
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Keep only the references that a prompt mentions, and number those from 1 again.

    A prompt that mentions none of them gets them all, so a quick prompt never loses its cast.
    Returns (prompt, cast, RefMods, what was done).
    """
    cast = [c for c in cast_items or [] if c.get("enabled", True) and c.get("filename")]
    mods = [r for r in refmods or [] if r.get("enabled", True) and r.get("name")]
    prompt = tidy_tags(prompt, cast, refmods or [])
    mentioned: set[tuple[str, int]] = set()
    change_tags(prompt, lambda kind, numbers, _label: mentioned.update((kind, n) for n in numbers))

    numbered = number_references(cast, mods)
    kept = [i for i, (_, numbers) in enumerate(numbered) if any((kind, n) in mentioned for kind, span in numbers.items() for n in span)]
    if not kept or len(kept) == len(numbered):
        return prompt, cast, mods, ""
    kept_cast, kept_mods = [cast[i] for i in kept if i < len(cast)], [mods[i - len(cast)] for i in kept if i >= len(cast)]
    moved = {
        (kind, old): new
        for i, (_, numbers) in zip(kept, number_references(kept_cast, kept_mods)) for kind in numbers
        for old, new in zip(numbered[i][1][kind], numbers[kind])
    }
    prompt = change_tags(prompt, lambda kind, numbers, _label: write_tag(kind, [moved.get((kind, n), n) for n in numbers]))
    return prompt, kept_cast, kept_mods, (
        f"Sending the {len(kept)} of {len(numbered)} references that the prompt mentions "
        f"({len(kept_cast)}/{len(cast)} from the cast, {len(kept_mods)}/{len(mods)} RefMods)."
    )


def _as_h3_counts(prompt: str, refs: list[tuple[dict[str, Any], dict[str, range]]], native: dict[tuple[str, int], int]) -> str:
    """The prompt with the numbers that H3 has for `refs`. Its own count differs: the sound of a clip is an <Audio> to it,
    and it knows nothing of a file that is missing. What H3 is not shown is called by its name."""
    names = {
        (kind, n): str(ref.get("label") or "") or Path(str(ref.get("filename") or ref.get("name") or "")).stem
        for ref, numbers in refs for kind, span in numbers.items() for n in span
    }

    def change(kind: str, numbers: list[int], _label: str | None) -> str | None:
        tags = [f"<{kind.title()} {n}>" for n in sorted({native[kind, n] for n in numbers if (kind, n) in native})]
        if tags:
            return " and ".join(filter(None, [", ".join(tags[:-1]), tags[-1]]))
        return next((names[kind, n] for n in numbers if (kind, n) in names), None)

    return change_tags(prompt, change)


def _begins_with(prompt: str, picture: int) -> str:
    """Tell H3 in the words of its own guide that a reference picture is where the video starts."""
    line, head = f"<Picture {picture}> is the first frame of [Shot 1].", "subject_definitions:"
    return prompt.replace(head, f"{head}\n{line}", 1) if head in prompt else f"{line}\n\n{prompt}"


def _looks_like(prompt: str, picture: int) -> str:
    """Tell H3 what to take from the first frame of the chain, and what not. In its own guide a picture that only shows how things
    look has no line for itself: it is where a subject comes from."""
    n = max(map(int, re.findall(r"<Subject (\d+)>", prompt)), default=0) + 1
    shots = ", ".join(dict.fromkeys(re.findall(r"\[Shot \d+\]", prompt))) or "[Shot 1]"
    told = prompt
    for section, line in (
        ("subject_definitions", f"<Subject {n}> is the look of the people, the light and the colors in <Picture {picture}>: the same faces, hair and clothes in the same light."),
        ("retention_analysis", f"<Subject {n}> (appears in {shots}): fully_preserved - the faces, hair, clothes, light and colors are kept as in <Picture {picture}>. The pose, the framing and the camera are new."),
    ):
        told, found = re.subn(rf"(?s)({section}:.*?)(?=\s*\n[a-z_]+:|\s*\Z)", lambda m: f"{m[1]}\n{line}", told, count=1)
        if not found:  # not in the form of the guide
            return f"Keep the faces, hair, clothes, light and colors of <Picture {picture}>, but not its pose, framing or camera.\n\n{prompt}"
    return told


def _frames_to_use(item: dict[str, Any], frame_count: int) -> int:
    """How much of a reference video H3 gets: as much as the take is long, or less if you say so."""
    seconds = float(item.get("max_seconds") or 0)
    return min(frame_count, snap_frame_count(seconds)[0]) if seconds > 0 else frame_count


def _load_cast(cast: list[dict[str, Any]], frame_count: int, h3: Any) -> tuple[dict[Any, Any], ...]:
    """Open the cast for H3 (`h3` is ComfyUI's module) as (pictures, videos, sounds of those videos, sounds, and the number
    that H3 has for each, such as {("audio", 1): 2}).
    H3 reads at most 9 pictures, 3 videos and 3 sounds per take. Anything past that is left out."""
    native: dict[tuple[str, int], int] = {}
    asked = {"picture": 0, "video": 0, "audio": 0}
    pictures: dict[str, Any] = {}
    videos: dict[str, Any] = {}
    video_sounds: dict[str, Any] = {}
    sounds: dict[str, Any] = {}
    for ci in cast:
        kind = ci["type"] if ci.get("type") in ("video", "audio") else "picture"
        asked[kind] += 1
        path = _resolve_input_file(str(ci["filename"]))
        if not os.path.isfile(path):
            print(f"[CraftyShowrunner/H3] Reference file missing, skipping: {ci['filename']}")
            continue
        refs, most = {"video": (videos, 3), "audio": (sounds, 3), "picture": (pictures, MOST_PICTURES)}[kind]
        n = len(refs) + 1
        if n > most:
            print(f"[CraftyShowrunner/H3] H3 reads at most {most} references of type '{kind}' per take, leaving out: {ci['filename']}")
            continue
        native[kind, asked[kind]] = n
        if kind == "video":
            videos[f"ref_video_{n}"], sound = _load_video_and_audio(
                path, max_frames=_frames_to_use(ci, frame_count), fit=_video_fit(h3, int(ci.get("cap_short_edge") or 0))
            )
            if sound is not None:
                video_sounds[f"ref_video_audio_{n}"] = sound
        elif kind == "audio":
            sounds[f"ref_audio_{n}"] = _load_audio_file(path)
        else:
            pictures[f"ref_image_{n}"] = _load_image_tensor(path, max_short_edge=int(ci.get("cap_short_edge") or 0))
    # H3 counts the sounds of the clips before the others
    return pictures, videos, video_sounds, sounds, {key: n + len(video_sounds) * (key[0] == "audio") for key, n in native.items()}


def _open_refmod(path: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """A RefMod file as (its photos, its clips and sounds)."""
    from safetensors.torch import load_file

    meta, tensors = read_refmod_header_meta(path), load_file(path, device="cpu")
    if meta.get("kind") == "bundle" and isinstance(meta.get("members"), list):
        parts = [(m, tensors.get(m.get("tensor_key") or f"ref_{i}")) for i, m in enumerate(meta["members"])]
    else:
        parts = [(meta, t) for t in ([tensors["latent"]] if "latent" in tensors else tensors.values())]
    photos: list[torch.Tensor] = []
    others: list[torch.Tensor] = []
    for info, z in parts:
        if z is None:
            continue
        if z.ndim == 4 and z.shape[1] == 32:
            others.append(z.clone())
        elif z.ndim == 5 and z.shape[1] == 24:
            for one in z.split(refmod_lengths(info, int(z.shape[2])), dim=2):
                if one.shape[2] > 1:
                    others.append(one.clone())
                elif not any(torch.equal(one, seen) for seen in photos):
                    photos.append(one.clone())
    return photos, others


def _load_refmods(refmods: list[dict[str, Any]], vae: Any, h3: Any, pictures_left: int) -> list[dict[str, Any]]:
    """The references inside the RefMods: {"slot": which RefMod, "kind", "block": what H3 reads, "item": what the text
    encoder is shown}. `h3` is ComfyUI's module.

    Photos go in one by one, as pictures. Glued together, the way the RefMod maker saves them, H3 takes them for a clip
    that ends where the new video starts. So it went on from the last photo, and read the others as movement.
    """
    opened = []
    for slot, rm in enumerate(refmods, 1):
        name, strength = str(rm.get("name") or "").strip(), max(0.0, min(1.0, float(rm.get("strength", 1.0))))
        if strength <= 0.0 or name in ("", "None", "(none)"):
            continue
        path = find_refmod_file(name)
        if path:
            opened.append((slot, name, strength, *_open_refmod(path)))
        else:
            print(f"[CraftyShowrunner/H3] RefMod '{name}' not found in models/refmods or models/h3_refmods; skipping.")

    # When there are more photos than H3 reads, every RefMod gets its turn, first photos first
    sent = [0] * len(opened)
    while pictures_left > 0 and any(n < len(mod[3]) for n, mod in zip(sent, opened)):
        for i, mod in enumerate(opened):
            if pictures_left > 0 and sent[i] < len(mod[3]):
                sent[i] += 1
                pictures_left -= 1

    def look(z: torch.Tensor, short_edge: int) -> torch.Tensor | None:
        if vae is None or min(z.shape[-2:]) < 8:
            return None
        try:
            return _safe_vae_decode_for_vl(vae, z, max_frames=4, max_short_edge=short_edge)
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[CraftyShowrunner/H3] The text encoder cannot be shown a RefMod ({exc}). H3 still reads it.")
            return None

    parts: list[dict[str, Any]] = []
    for (slot, name, strength, photos, others), count in zip(opened, sent):
        tokens = 0
        for z in photos[:count]:
            picture = look(z, 0)
            if strength < 1.0 and picture is not None:
                # Less strength is a smaller picture: fewer tokens to look at, and still sharp. Blurring it, as the
                # RefMod pack does, costs just as much and shows H3 a blurry person.
                side = math.sqrt(strength)
                w, h = (max(64, round(n * side / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for n in (picture.shape[2], picture.shape[1]))
                picture = h3._resize(picture, w, h, "disabled")
                z = vae.encode(picture)
            elif strength < 1.0:
                z = strength * z + (1.0 - strength) * _blur_latent(z)
            lh, lw = int(z.shape[3]), int(z.shape[4])
            tokens += (lh // 2) * (lw // 2)
            parts.append({
                "slot": slot, "kind": "image",
                "block": {"kind": "image", "latent_h": lh, "latent_w": lw, "latent": z, "refmod": True},
                "item": None if picture is None else {"type": "image", "data": picture.cpu()},
            })
        for z in others:
            if strength < 1.0:
                z = strength * z + (1.0 - strength) * _blur_latent(z)
            if z.ndim == 4:
                lt = int(z.shape[-1])
                tokens += 2 * lt
                block, item = {"kind": "audio", "ref_audio_t": lt, "audio_latent": z, "refmod": True}, {"type": "audio"}
            else:
                lt, lh, lw = (int(n) for n in z.shape[2:])
                tokens += lt * (lh // 2) * (lw // 2)
                block = {
                    "kind": "video", "latent_t": lt, "latent_h": lh, "latent_w": lw, "latent": z,
                    "ref_audio_t": 0, "audio_latent": None, "refmod": True,
                }
                frames = look(z, REFMOD_CLIP)
                item = None if frames is None else {"type": "video", "data": frames, "timestamps": [i / 2.0 for i in range(len(frames))]}
            parts.append({"slot": slot, "kind": block["kind"], "block": block, "item": item})
        inside = [f"{count} of {len(photos)} photos"] if photos else []
        inside += [f"{len(others)} clips or sounds"] if others else []
        print(f"[CraftyShowrunner/H3] RefMod '{name}': {', '.join(inside)}, {tokens:,} tokens.")
    return parts


def _end_of_saved_take(
    session_id: str, clip_id: str, frames: int, size: tuple[int, int]
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """The last `frames` frames of a take in the vault, their sound, and the same frames after its Hi-Res pass if it had one."""
    vault, t = get_default_vault(), video_latent_t(frames)
    video, audio, _meta = vault.load_checkpoint(session_id, clip_id, device="cpu")
    if video.ndim != 5 or video.shape[2] < t:
        return None, None, None
    refined = None
    # After a Hi-Res pass the vault holds the take twice. Go on from the size that is made first, and keep the large one
    # for the Hi-Res pass of the next take. If both are the same size, go on from what is in the film.
    draft = vault.load_draft(session_id, clip_id)
    if draft is not None and tuple(draft.shape[-2:]) == size != tuple(video.shape[-2:]):
        refined, video = video[:, :, -t:].contiguous(), draft
    if audio is None or audio.ndim != 4 or not audio.shape[-1]:
        return video[:, :, -t:].contiguous(), None, refined
    sound = min(int(round(frames / FPS * AUDIO_LATENT_FPS)), audio.shape[-1])
    return video[:, :, -t:].contiguous(), audio[..., -sound:].contiguous(), refined


def _fit_canvas(pictures: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """[T, H, W, 3] pictures at exactly this size. What does not fit is cut off at the sides."""
    import comfy.utils

    if tuple(pictures.shape[1:3]) == (height, width):
        return pictures
    return comfy.utils.common_upscale(pictures[..., :3].movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)


def _piece_of_video(
    path: str, frames: int, width: int = 0, height: int = 0, from_start: bool = False, sound_s: float = 0.0
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """The last pictures of a video file, or the first, 24 for each second as H3 counts them, and the sound there: as long as
    the pictures, or `sound_s` seconds. Without a size the pictures stay as large as they are.

    Fewer than `frames` when the clip is that short. Only that part of the file is read, one picture at a time."""
    import av

    last: collections.deque = collections.deque(maxlen=None if from_start else frames)
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError("it has no pictures")
        container.streams.video[0].codec_context.thread_type = "AUTO"
        start = float(container.duration or 0) / 1e6 - frames / FPS - 1
        if start > 1 and not from_start:
            container.seek(int(start * 1e6))
        for count, frame in enumerate(container.decode(video=0)):
            due = count if frame.time is None else int(frame.time * FPS + 0.1)
            if last and due <= last[-1][0]:
                continue  # more than 24 a second
            picture = _upright(frame)
            if width and height:
                picture = _fit_canvas(picture[None], width, height)[0]
            for missing in range(max(last[-1][0] + 1, due - frames), due) if last else ():
                last.append((missing, last[-1][1]))  # fewer than 24 a second: each one shows for longer
            last.append((due, picture))
            if from_start and len(last) >= frames:
                break
        if not last:
            raise ValueError("it has no pictures")
        pictures, sound = [picture for _due, picture in last][:frames], None
        if container.streams.audio:
            long = sound_s or len(pictures) / FPS
            until = long if from_start else (last[-1][0] + 1) / FPS
            sound = _decode_audio_from_container(container, until)
            if sound is not None:
                rate, waveform = sound["sample_rate"], sound["waveform"]
                waveform = F.pad(waveform, (0, max(0, round(until * rate) - waveform.shape[-1])))  # silent where it is over already
                sound = {"sample_rate": rate, "waveform": waveform[..., max(0, round((until - long) * rate)):]}
    return torch.stack(pictures), sound


def _first_frame(file: str, width: int, height: int) -> torch.Tensor | None:
    """A picture, or the first frame of a video, at this size. None if it cannot be read."""
    path = _resolve_input_file(file)
    try:
        try:
            return _fit_canvas(_load_image_tensor(path, 2160), width, height)
        except UnidentifiedImageError:  # a video
            return _piece_of_video(path, 1, width, height, from_start=True)[0]
    except (OSError, ValueError) as exc:
        print(f"[CraftyShowrunner/H3] {os.path.basename(path)} cannot be read ({exc}), so this take goes without the first frame of its chain.")
        return None


def _end_of_bridge(file: str, last: bool, frame_count: int, width: int, height: int, vae: Any, audio_vae: Any, h3: Any) -> dict[str, Any]:
    """What a bridge starts with, or with `last` what it ends with: 5 frames of the take there and their sound.

    From one still picture H3 cannot tell how anything moves. From five frames it can, so the movement goes on through the
    join. They also start and end on H3's own chunks of frames, so that they can be held in place."""
    name = os.path.basename(file.removesuffix(" [output]"))
    try:
        pictures, sound = _piece_of_video(_resolve_input_file(file), BRIDGE_ENDS, from_start=last, sound_s=1.0)
    except (OSError, ValueError) as exc:
        raise ValueError(f"There can be no bridge, because {name} cannot be read ({exc}).") from exc
    if len(pictures) < BRIDGE_ENDS:
        raise ValueError(f"{name} is too short for a bridge.")
    small = _fit_canvas(pictures, width, height)
    tall, wide = pictures.shape[1:3]
    end: dict[str, Any] = {"pictures": small, "latent": vae.encode(small), "refined": None, "sound": None}
    if tall > height and tall % CANVAS_MULTIPLE == wide % CANVAS_MULTIPLE == 0:  # the take had a Hi-Res pass, so this join gets one too
        end["refined"] = vae.encode(pictures)
    if sound is not None and audio_vae is not None:
        # H3 hears 40 pieces of sound a second. Cut so that they fall where the bridge has them, and let the encoder hear a
        # whole second instead of only the few that are needed.
        rate, seconds = sound["sample_rate"], sound["waveform"].shape[-1] / sound["sample_rate"]
        starts = (frame_count - BRIDGE_ENDS) / FPS * AUDIO_LATENT_FPS
        first = 0 if last else int((seconds - BRIDGE_ENDS / FPS) * AUDIO_LATENT_FPS)
        many = round(frame_count / FPS * AUDIO_LATENT_FPS) - math.ceil(starts) if last else int(BRIDGE_ENDS / FPS * AUDIO_LATENT_FPS)
        skip = (math.ceil(starts) - starts) / AUDIO_LATENT_FPS if last else seconds - BRIDGE_ENDS / FPS - first / AUDIO_LATENT_FPS
        heard, _ = h3._encode_ref_audio(audio_vae, {**sound, "waveform": sound["waveform"][..., round(skip * rate):]})
        end["sound"] = heard[..., first:first + many]
    return end


def _hold_in_place(
    latent: dict[str, Any], video_tail: torch.Tensor, audio_tail: torch.Tensor | None, at_end: bool = False
) -> dict[str, Any]:
    """Start the take with the end of the last one, marked as finished, so that H3 only makes what comes after it. Or end it
    with the start of the next one.

    As guide frames, the same pictures go in twice: once as the guide, and once as frames that H3 makes and that are cut
    off again. In place they cost nothing extra, and the join is exact: H3 goes on from the real frames, not from its
    own copy of them. ComfyUI gives finished frames the same time step as guide frames, so H3 reads them the same way.
    """
    import comfy.nested_tensor

    streams = [t.clone() for t in latent["samples"].tensors]
    masks = [m.clone() for m in latent["noise_mask"].tensors] if "noise_mask" in latent else [torch.ones_like(t) for t in streams]
    for stream, mask, finished, time in zip(streams, masks, (video_tail, audio_tail), (2, 3)):  # 1: still to be made
        if finished is not None:
            n = min(finished.shape[time], stream.shape[time])
            start = stream.shape[time] - n if at_end else 0
            stream.narrow(time, start, n).copy_(finished.narrow(time, finished.shape[time] - n if at_end else 0, n))
            mask.narrow(time, start, n).zero_()
    nested = comfy.nested_tensor.NestedTensor
    return {**latent, "samples": nested(tuple(streams)), "noise_mask": nested(tuple(masks))}


def _can_hold_in_place(latent: dict[str, Any]) -> bool:
    """Whether this ComfyUI can leave finished frames of an H3 take alone."""
    try:
        import comfy.model_base

        return hasattr(comfy.model_base.MiniMaxH3, "denoise_mask_conds") and len(latent["samples"].tensors) == 2
    except Exception:
        return False


def count_tokens(positive: Any, latent: dict[str, Any]) -> dict[str, int]:
    """What H3 really has to read in every step, counted from the finished conditioning."""
    cond, info = positive[0]
    video, audio = latent["samples"].tensors
    seen = int((info["minimax_token_tags"] == 0).sum()) if info.get("minimax_token_tags") is not None else 0
    count = {
        "video": video.shape[2] * (video.shape[3] // 2) * (video.shape[4] // 2), "sound": 2 * audio.shape[-1],
        "prompt": cond.shape[1] - seen, "encoder": seen, "references": 0, "refmods": 0, "overlap": 0,
    }
    for block in info.get("minimax_refs") or []:
        size = 2 * int(block.get("ref_audio_t") or 0)
        if block.get("latent") is not None:
            size += block["latent"].shape[2] * (block["latent_h"] // 2) * (block["latent_w"] // 2)
        count["refmods" if block.get("refmod") else "references"] += size
    for guide in info.get("minimax_keyframes") or []:
        if guide.get("latent") is not None:
            count["overlap"] += guide["latent"].shape[2] * (video.shape[3] // 2) * (video.shape[4] // 2)
        if guide.get("audio_latent") is not None:
            count["overlap"] += 2 * guide["audio_latent"].shape[-1]
    return count


def token_load(total: int) -> dict[str, Any]:
    """How heavy a render of this many tokens is."""
    # A part grows with the tokens, and attention with their square. With Spark-Attn on a 5060 Ti (W6A8) that gives the steps
    # measured there: about 60 s at 82,000 tokens and 73 s at 91,000. Small takes are slower than the square alone would say.
    est_sec_per_step = float(max(4, round(3.7e-4 * total + 4.6e-9 * total ** 2)))
    if total < 55000:
        level, verdict = "fast", f"FAST (~{int(est_sec_per_step)}s/step est)"
    elif total < 80000:
        level, verdict = "moderate", f"MODERATE (~{int(est_sec_per_step)}s/step est)"
    elif total < 105000:
        level, verdict = "heavy", f"HEAVY (~{int(est_sec_per_step)}s/step est · Trim refs/RefMods)"
    else:
        level, verdict = "danger", f"OVERLOAD (~{int(est_sec_per_step)}s/step est · Cap/trim refs!)"
    return {"est_sec_per_step": est_sec_per_step, "level": level, "verdict": verdict}


class MiniMaxH3Adapter(BaseModelAdapter):
    """Native ComfyUI MiniMax H3 adapter (T2VA / REF2VA / FL2VA + RefMods + Continuity Vault)."""

    name = "minimax_h3"

    def build_conditioning(self, req: DirectorRequest) -> DirectorResult:
        import comfy_extras.nodes_minimax_h3 as h3
        import node_helpers

        width, height = snap_resolution_32(int(req.width), int(req.height))
        req_fps = float(req.fps or FPS)
        if abs(req_fps - float(FPS)) > 0.01:
            print(
                f"[CraftyShowrunner/H3] MiniMax H3 is natively {FPS}.0 FPS (requested {req_fps:.2f} FPS); "
                f"locking H3 generation & output FPS to {FPS}.0 to keep audio and motion in sync. "
                f"Use Crafty Refine / StreamRIFE for 30/60 FPS delivery."
            )
        stills = int(req.extra.get("stills") or 0)  # so many pictures to choose an opening from, instead of a video
        # A still is one moment, so the first second of a reference clip is enough for it.
        frame_count, lat_t, _aud_t = snap_frame_count(min(1.0, req.duration) if stills else req.duration, FPS)
        opening: torch.Tensor | None = None  # the picture that the take starts with
        if req.extra.get("opening"):
            path = _resolve_input_file(str(req.extra["opening"]))
            if not os.path.isfile(path):
                raise ValueError(f"The opening picture {os.path.basename(path.removesuffix(' [output]'))} is gone. Choose another one for this take.")
            opening = _load_image_tensor(path, 2160)

        raw_enabled_cast = [c for c in (req.cast_items or []) if c.get("enabled", True) and c.get("filename")]
        raw_enabled_refmods = [r for r in (req.refmods or []) if r.get("enabled", True) and r.get("name")]
        use_smart_filter = bool((req.extra or {}).get("smart_ref_filter", True))
        if use_smart_filter and (raw_enabled_cast or raw_enabled_refmods):
            prompt_clean, enabled_cast, enabled_refmods, filter_msg = filter_and_remap_refs_for_prompt(
                req.prompt, raw_enabled_cast, req.refmods or []
            )
            if filter_msg:
                print(f"[CraftyShowrunner/H3] {filter_msg}")
        else:
            prompt_clean = tidy_tags(req.prompt, raw_enabled_cast, req.refmods or [])
            enabled_cast = raw_enabled_cast
            enabled_refmods = raw_enabled_refmods

        cast_pictures = sum(str(c.get("type", "image")).lower() not in ("video", "audio") for c in enabled_cast)
        opening_shown = opening is not None and cast_pictures < MOST_PICTURES
        refmod_parts = _load_refmods(enabled_refmods, req.vae, h3, MOST_PICTURES - cast_pictures - opening_shown)
        refmod_blocks = [part["block"] for part in refmod_parts]
        # The first frame of the chain that this take goes on with, if there is a place left for one more picture
        chain_picture: torch.Tensor | None = None
        if req.extra.get("chain_picture") and cast_pictures + sum(part["kind"] == "image" for part in refmod_parts) < MOST_PICTURES:
            chain_picture = _first_frame(str(req.extra["chain_picture"]), width, height)
        numbered = number_references(enabled_cast, enabled_refmods)
        numbered_refmods = numbered[len(enabled_cast):]
        prompt_alone = _as_h3_counts(prompt_clean, numbered_refmods, {})  # for when H3 gets no cast. It is not shown any RefMod then.

        # Effective mode resolution: auto-use REF2VA if refs or RefMods are present unless FL2VA explicitly requested
        eff_mode = (req.mode or "T2VA").upper()
        if eff_mode == "T2VA" and (enabled_cast or refmod_blocks or chain_picture is not None):
            eff_mode = "REF2VA"
        if opening is not None and not (enabled_cast or refmod_blocks):
            eff_mode = "FL2VA"

        bridge = req.extra.get("bridge") if eff_mode == "FL2VA" else None
        ends: list[dict[str, Any]] = []
        if bridge:
            ends = [
                _end_of_bridge(str(bridge[side]), side == "to", frame_count, width, height, req.vae, req.audio_vae, h3) for side in ("from", "to")
            ]
            out = h3.MiniMaxH3ImageToVideo.execute(
                clip=req.clip, vae=req.vae, prompt=prompt_alone, width=width, height=height, length=frame_count,
                first_frame=ends[0]["pictures"][:1], last_frame=ends[1]["pictures"][-1:],
            )
            positive, latent = out[0], out[1]
            # Those two stills are in the 5 frames at each end as well, so H3 does not have to read them twice.
            guides = []
            if not _can_hold_in_place(latent):
                guides = [
                    {"resolved_frame_index": at, "latent": end["latent"], **({"audio_latent": end["sound"]} if end["sound"] is not None else {})}
                    for at, end in zip((0, frame_count - BRIDGE_ENDS), ends)
                ]
            positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": guides})
            for end in ends if not guides else ():
                latent = _hold_in_place(latent, end["latent"], end["sound"], at_end=end is ends[1])
            print(f"[CraftyShowrunner/H3] A bridge of {frame_count - 2 * BRIDGE_ENDS} new frames between {bridge['from']} and {bridge['to']}.")

        elif eff_mode == "FL2VA":
            first_img = req.first_frame
            last_img = req.last_frame
            if first_img is None and req.extra.get("first_frame_file"):
                p = _resolve_input_file(str(req.extra["first_frame_file"]))
                if os.path.isfile(p):
                    first_img = _load_image_tensor(p)
            if last_img is None and req.extra.get("last_frame_file"):
                p = _resolve_input_file(str(req.extra["last_frame_file"]))
                if os.path.isfile(p):
                    last_img = _load_image_tensor(p)
            if opening is not None:
                first_img = _fit_canvas(opening, width, height)
                if "0.00" not in prompt_alone:  # H3's own words for it
                    prompt_alone = f"For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n{prompt_alone}"
            out = h3.MiniMaxH3ImageToVideo.execute(
                clip=req.clip,
                vae=req.vae,
                prompt=prompt_alone,
                width=width,
                height=height,
                length=frame_count,
                first_frame=first_img,
                last_frame=last_img,
            )
            positive, latent = out[0], out[1]
            if refmod_blocks:
                existing = list(positive[0][1].get("minimax_refs", []))
                positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": existing + refmod_blocks})

        elif eff_mode == "REF2VA" and (enabled_cast or refmod_blocks or chain_picture is not None):
            ref_images, ref_videos, ref_video_audios, ref_audios, native = _load_cast(enabled_cast, frame_count, h3)

            # Single-pass REF2VA: resize cast refs ONCE using ref_image_size ('match' vs 'max'),
            # encode all VAE ref blocks, free VAE cache, then run Qwen-VL CLIP ONCE with the same
            # pictures as H3 gets them (never double-encode and never feed raw 4K!).
            if opening is None and chain_picture is None and not any(part["item"] for part in refmod_parts):
                out = h3.MiniMaxH3ReferenceToVideo.execute(
                    clip=req.clip,
                    prompt=_as_h3_counts(prompt_clean, numbered, native),
                    width=width,
                    height=height,
                    length=frame_count,
                    ref_image_size=req.ref_image_size if req.ref_image_size in ("match", "max") else "match",
                    vae=req.vae,
                    audio_vae=req.audio_vae,
                    ref_images=ref_images or None,
                    ref_videos=ref_videos or None,
                    ref_video_audios=ref_video_audios or None,
                    ref_audios=ref_audios or None,
                )
                positive, latent = out[0], out[1]
                if refmod_blocks:
                    existing = list(positive[0][1].get("minimax_refs", []))
                    positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": existing + refmod_blocks})
            else:
                import comfy.model_management as mm

                latent, eff_frame_count = h3._empty_av_latent(width, height, frame_count)
                eff_ref_size = req.ref_image_size if req.ref_image_size in ("match", "max") else "match"
                combined_vl_items: list[dict[str, Any]] = []
                native_ref_blocks: list[dict[str, Any]] = []

                def add_refmods(kind: str) -> None:
                    for slot, (_, numbers) in enumerate(numbered_refmods, 1):
                        shown = []
                        for part in refmod_parts:
                            if part["slot"] == slot and part["kind"] == kind:
                                native_ref_blocks.append(part["block"])
                                if part["item"]:
                                    combined_vl_items.append(part["item"])
                                    shown.append(sum(item["type"] == kind for item in combined_vl_items))
                        word = "picture" if kind == "image" else kind
                        # A photo that did not fit is still the same person as the last one that did
                        native.update({(word, n): shown[min(i, len(shown) - 1)] for i, n in enumerate(numbers.get(word, ())) if shown})

                for img in ref_images.values():
                    if img is None:
                        continue
                    ih, iw = int(img.shape[1]), int(img.shape[2])
                    if eff_ref_size == "match":
                        sc = min(1.0, math.sqrt((width * height) / float(max(1, iw * ih))))
                    else:
                        sc = min(1.0, float(h3.REF_IMAGE_SHORT_EDGE) / float(max(1, min(iw, ih))))
                    tw = max(CANVAS_MULTIPLE, round(iw * sc / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    th = max(CANVAS_MULTIPLE, round(ih * sc / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    resized = h3._resize(img[:1], tw, th, "disabled")
                    combined_vl_items.append({"type": "image", "data": resized.cpu()})
                    if req.vae is not None:
                        z = req.vae.encode(resized)
                        native_ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})
                add_refmods("image")

                guides, starts_with, looks_like = [], 0, 0
                if opening is not None:
                    # Pinned to the first frame, and shown as the last picture, so that the text can speak of it.
                    first = _fit_canvas(opening, width, height)
                    guides = [{"resolved_frame_index": 0, "latent": req.vae.encode(first)}]
                    if opening_shown:
                        combined_vl_items.append({"type": "image", "data": first.cpu()})
                        native_ref_blocks.append({"kind": "image", "latent_h": height // 16, "latent_w": width // 16, "latent": guides[0]["latent"]})
                        starts_with = sum(item["type"] == "image" for item in combined_vl_items)
                if chain_picture is not None:  # like a picture of the cast, but after all others, so that their numbers stay
                    combined_vl_items.append({"type": "image", "data": chain_picture.cpu()})
                    native_ref_blocks.append({"kind": "image", "latent_h": height // 16, "latent_w": width // 16, "latent": req.vae.encode(chain_picture)})
                    looks_like = sum(item["type"] == "image" for item in combined_vl_items)

                for vname, video_frames in ref_videos.items():
                    if video_frames is None:
                        continue
                    soundtrack = ref_video_audios.get("ref_video_audio_" + vname.rsplit("_", 1)[-1])
                    vh, vw = int(video_frames.shape[1]), int(video_frames.shape[2])
                    cw, ch = _video_ref_size(vw, vh, h3.adapt_canvas)
                    frames = video_frames if (vw, vh) == (cw, ch) else h3._resize(video_frames, cw, ch, "disabled")
                    if frames.shape[0] > eff_frame_count:
                        frames = frames[:eff_frame_count]
                    nf = int(frames.shape[0])
                    if nf < 5:
                        raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                    while nf % 17 != 5:
                        nf -= 1
                    frames = frames[:nf]
                    if soundtrack is not None:
                        combined_vl_items.append({"type": "audio"})
                    sample_idx = list(range(0, frames.shape[0], FPS // 2))
                    combined_vl_items.append({
                        "type": "video",
                        "data": frames[sample_idx].cpu(),
                        "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                    })
                    if req.vae is not None:
                        z = req.vae.encode(frames)
                        aud_lat, ref_aud_t = (None, 0)
                        if soundtrack is not None and req.audio_vae is not None:
                            aud_lat, ref_aud_t = h3._encode_ref_audio(req.audio_vae, soundtrack)
                        native_ref_blocks.append({
                            "kind": "video_audio" if ref_aud_t else "video",
                            "latent_t": z.shape[2],
                            "latent_h": ch // 16,
                            "latent_w": cw // 16,
                            "ref_audio_t": ref_aud_t,
                            "latent": z,
                            "audio_latent": aud_lat,
                        })
                add_refmods("video")

                for aud in ref_audios.values():
                    if aud is None:
                        continue
                    combined_vl_items.append({"type": "audio"})
                    if req.audio_vae is not None:
                        aud_lat, ref_aud_t = h3._encode_ref_audio(req.audio_vae, aud)
                        native_ref_blocks.append({"kind": "audio", "ref_audio_t": ref_aud_t, "audio_latent": aud_lat})

                add_refmods("audio")

                # Free the clips and the VAE working buffers before loading the 9B/32B Qwen-VL text encoder!
                ref_videos = video_frames = frames = None
                mm.soft_empty_cache()

                text = _as_h3_counts(prompt_clean, numbered, native)
                text = _begins_with(text, starts_with) if starts_with else _looks_like(text, looks_like) if looks_like else text
                tokens = req.clip.tokenize(text, minimax_ref_items=combined_vl_items)
                positive = req.clip.encode_from_tokens_scheduled(tokens)
                if native_ref_blocks:
                    positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": native_ref_blocks})
                if guides:
                    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": guides})
        else:
            # Pure T2VA via native MiniMaxH3ImageToVideo
            out = h3.MiniMaxH3ImageToVideo.execute(
                clip=req.clip,
                vae=req.vae,
                prompt=prompt_alone,
                width=width,
                height=height,
                length=frame_count,
            )
            positive, latent = out[0], out[1]

        # Continuity anchoring: slice tail of previous take's AV latent & anchor at frame_idx=0
        cont = req.continuity or {}
        session_id = sanitize_id(str(cont.get("session_id") or cont.get("session") or "default"), "default")
        operation = str(cont.get("operation") or "new").lower()
        source_clip_id = str(cont.get("source_clip_id") or cont.get("source_id") or "").strip()
        ending_clip_id = str(cont.get("ending_clip_id") or "").strip()  # end on the last frames of this saved take
        at_end = video_latent_t(KEPT_ENDING) if ending_clip_id else 0
        overlap_frames = snap_overlap_frames(int(cont.get("overlap_frames") or 22))
        while overlap_frames > 5 and video_latent_t(overlap_frames) > lat_t - at_end - 5:  # a short take must not be all overlap
            overlap_frames = VALID_OVERLAPS[VALID_OVERLAPS.index(overlap_frames) - 1]
        applied_overlap = 0
        in_place = str(cont.get("anchor") or "in_place") != "guide" and _can_hold_in_place(latent)
        refined_tail: torch.Tensor | None = None
        refined_ending: torch.Tensor | None = None

        if operation == "continue":
            size, source = (height // 16, width // 16), f"{session_id}/{source_clip_id}"
            tail_vid = tail_aud = None
            if source_clip_id:
                try:
                    tail_vid, tail_aud, refined_tail = _end_of_saved_take(session_id, source_clip_id, overlap_frames, size)
                    if tail_vid is None:
                        print(f"[CraftyShowrunner/H3] {source} is shorter than the overlap of {overlap_frames} frames.")
                except FileNotFoundError:
                    print(f"[CraftyShowrunner/H3] {source} is no longer in the continuity vault.")
            pictures = sound = None
            if tail_vid is None and cont.get("source_video") and req.vae is not None:  # a clip of the user's own, or the vault was emptied
                source = os.path.basename(str(cont["source_video"]).removesuffix(" [output]"))
                try:
                    pictures, sound = _piece_of_video(_resolve_input_file(str(cont["source_video"])), overlap_frames, width, height)
                except (OSError, ValueError) as exc:
                    print(f"[CraftyShowrunner/H3] {source} cannot be read ({exc}).")
            elif tail_vid is not None and tuple(tail_vid.shape[-2:]) != size and req.vae is not None:  # the canvas has changed since
                with torch.inference_mode():
                    pictures = req.vae.decode(tail_vid)
                pictures = _fit_canvas(pictures[0] if pictures.ndim == 5 else pictures, width, height)
            if pictures is not None:
                overlap_frames = max((o for o in VALID_OVERLAPS if o <= min(overlap_frames, len(pictures))), default=0)
                tail_vid = req.vae.encode(pictures[-overlap_frames:]) if overlap_frames else None
                if tail_vid is not None and sound is not None and req.audio_vae is not None:
                    tail_aud, _ = h3._encode_ref_audio(req.audio_vae, sound)
                    tail_aud = tail_aud[..., -int(round(overlap_frames / FPS * AUDIO_LATENT_FPS)):]

            if tail_vid is None or tuple(tail_vid.shape[-2:]) != size:
                print("[CraftyShowrunner/H3] There is nothing to go on from, so this take starts fresh.")
            elif in_place:
                latent = _hold_in_place(latent, tail_vid, tail_aud)
                applied_overlap = overlap_frames
                print(f"[CraftyShowrunner/H3] Going on from {source}: its last {overlap_frames} frames are held in place, at no extra tokens.")
            else:
                # The same as MiniMaxH3AddGuide at frame 0, without decoding and encoding the frames once more.
                guide: dict[str, Any] = {"resolved_frame_index": 0, "latent": tail_vid}
                if tail_aud is not None:
                    guide["audio_latent"] = tail_aud
                keyframes = [*positive[0][1].get("minimax_keyframes", []), guide]
                positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
                applied_overlap = overlap_frames
                print(f"[CraftyShowrunner/H3] Going on from {source}: its last {overlap_frames} frames are guide frames.")
        at_start = video_latent_t(applied_overlap) if applied_overlap and in_place else 0  # latent frames held there

        if ending_clip_id:
            # The next take was made from exactly these frames and their sound. The last 22 frames of a clip of any length begin
            # with a chunk of their own, so they also fit when the take is longer or shorter than it was.
            try:
                ending, sound, refined_ending = _end_of_saved_take(session_id, ending_clip_id, KEPT_ENDING, (height // 16, width // 16))
            except FileNotFoundError:
                ending = None
            if ending is None or tuple(ending.shape[-2:]) != (height // 16, width // 16) or not _can_hold_in_place(latent):
                raise ValueError("This take cannot keep its ending: the saved frames are gone, have another size, or this ComfyUI is too old for it.")
            latent = _hold_in_place(latent, ending, sound, at_end=True)
            print(f"[CraftyShowrunner/H3] Ending as {session_id}/{ending_clip_id} does: its last {KEPT_ENDING} frames are held in place.")

        draft_clip_id = str(cont.get("draft_clip_id") or "").strip()  # finish this saved take instead of making a new draft
        if draft_clip_id:  # it starts with as much of the take before it as it did when it was made
            applied_overlap = int(get_default_vault().about(session_id, draft_clip_id).get("overlap_frames") or 0)

        if stills:
            import comfy.nested_tensor

            video, sound = latent["samples"].tensors
            across, down = still_size(width, height)
            latent = {"samples": comfy.nested_tensor.NestedTensor((
                video.new_zeros((1, video.shape[1], 1, down // 16, across // 16)), sound.new_zeros((*sound.shape[:-1], 2)),
            ))}

        lines = [f"MiniMax H3 Token Report ({width}x{height} · {frame_count}f / {lat_t} lat_t · {eff_mode})"]
        try:
            count = count_tokens(positive, latent)
        except Exception:  # not the conditioning we know, so say about how much it is
            est = self.estimate_tokens(
                width=width, height=height, duration=req.duration, cast_items=enabled_cast, refmods=enabled_refmods,
                overlap_frames=applied_overlap, ref_image_size=req.ref_image_size,
            )
            count = {
                "video": est["video_tokens"], "references": est["ref_vae_tokens"], "encoder": est["ref_vl_tokens"],
                "refmods": est["refmod_tokens"], "overlap": est["overlap_tokens"], "sound and prompt": est["audio_text_tokens"],
            }
        total = sum(count.values())
        lines += [f"  {name.capitalize() + ':':<18}{tokens:>7,} tok" for name, tokens in count.items() if tokens]
        lines.append(f"  {'TOTAL:':<18}{total:>7,} tok, {token_load(total)['verdict']}")
        token_report = "\n".join(lines)

        eff_fps = float(FPS)
        continuity_ctx = {
            "adapter": self.name,
            "session_id": session_id,
            "operation": "continue" if applied_overlap > 0 else "new",
            "source_clip_id": source_clip_id if applied_overlap > 0 else "",
            "draft_clip_id": draft_clip_id,
            "new_clip": bool(cont.get("new_clip")),  # save it as another clip once it is finished, and keep this one
            "save_checkpoint": bool(cont.get("save_checkpoint", True)),
            "overlap_frames": applied_overlap,
            # Latent frames held in place at the start and at the end, and the same frames at the size after the Hi-Res pass
            "held": ((video_latent_t(BRIDGE_ENDS),) * 2 if "noise_mask" in latent else (0, 0)) if ends else (at_start, at_end),
            "refined": tuple(end["refined"] for end in ends) if ends else (refined_tail, refined_ending),
            "opening": opening,
            "stills": stills,
            # Crafty Video Combine cuts off the shared frames, after the decode and not in the latent: the decoders look at what
            # comes before a new frame, and the sound of 22 frames does not end on a whole latent.
            "residual_pixel_trim_frames": applied_overlap,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "latent_t": lat_t,
            "fps": eff_fps,
            "mode": eff_mode,
        }

        return DirectorResult(
            positive=positive,
            latent=latent,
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
        sees: EncoderView = EncoderView(),
    ) -> dict[str, Any]:
        """What H3 has to read in every step. `overlap_frames` are the ones that go in as guide frames: held in place,
        an overlap costs nothing. `sees` is how large the text encoder gets to see the references."""
        w, h = snap_resolution_32(int(width or 1376), int(height or 768))
        frames, lat_t, aud_t = snap_frame_count(duration or 6.0)
        grid = (w // 32) * (h // 32)
        ov = int(overlap_frames or 0)
        overlap_tokens = video_latent_t(ov) * grid + 2 * round(ov / FPS * AUDIO_LATENT_FPS) if ov >= 5 else 0
        text_tokens = 350

        details = [
            ref_tokens(ci, frames, w, h, ref_image_size, sees) if ci.get("enabled", True) else dict(_NO_TOKENS)
            for ci in cast_items or []
        ]
        per_refmod = [
            sum(probe_refmod_tokens(str(rm["name"]), None, float(rm.get("strength", 1.0)), sees))
            if rm.get("enabled", True) and rm.get("name") else 0
            for rm in refmods or []
        ]
        ref_vae_tokens, ref_vl_tokens = (sum(d[key] for d in details) for key in ("vae_tokens", "vl_tokens"))
        total_take1 = lat_t * grid + ref_vae_tokens + ref_vl_tokens + sum(per_refmod) + 2 * aud_t + text_tokens
        total = total_take1 + overlap_tokens
        return {
            "width": w,
            "height": h,
            "frames": frames,
            "latent_t": lat_t,
            "ref_image_size": ref_image_size,
            "video_tokens": lat_t * grid,
            "overlap_tokens": overlap_tokens,
            "ref_tokens": ref_vae_tokens + ref_vl_tokens,
            "ref_vae_tokens": ref_vae_tokens,
            "ref_vl_tokens": ref_vl_tokens,
            "refmod_tokens": sum(per_refmod),
            "audio_text_tokens": 2 * aud_t + text_tokens,
            "total_tokens": total,
            "total_take1": total_take1,
            **token_load(total),
            "per_item_tokens": [d["h3_tokens"] for d in details],
            "per_item_details": details,
            "per_refmod_tokens": per_refmod,
            "refmods_inside": [rm.get("name") and refmod_contents(str(rm["name"])) for rm in refmods or []],
            "refmods_size": [refmod_photo_size(str(rm.get("name") or "")) for rm in refmods or []],
        }


_NO_TOKENS = {"orig_w": 0, "orig_h": 0, "eff_w": 0, "eff_h": 0, "vae_tokens": 0, "vl_tokens": 0, "h3_tokens": 0}


@functools.lru_cache(maxsize=512)
def _media_facts(path: str, _changed: int, kind: str) -> tuple[int, int, float, bool]:
    """(width, height, seconds, has sound) of a file. Asked for again and again while you edit, so it is remembered."""
    if kind == "image":
        with Image.open(path) as im:
            turned = im.getexif().get(0x0112, 1) >= 5
            return (*(im.size[::-1] if turned else im.size), 0.0, False)
    import av

    with av.open(path) as container:
        w = h = 0
        if kind == "video" and container.streams.video:
            first = next(container.decode(video=0))
            w, h = first.width, first.height
            if round((getattr(first, "rotation", 0) or 0) / 90) % 2:
                w, h = h, w
        return w, h, float(container.duration or 0) / 1e6, bool(container.streams.audio)


def media_facts(path: str | Path, kind: str) -> tuple[int, int, float, bool]:
    """(width, height, seconds, has sound) of a file, or zeros when it cannot be read."""
    try:
        return _media_facts(str(path), os.stat(path).st_mtime_ns, kind)
    except Exception:
        return 0, 0, 0.0, False


def ref_tokens(
    item: dict[str, Any], frame_count: int = 362, canvas_w: int = 1376, canvas_h: int = 768, ref_image_size: str = "match",
    sees: EncoderView = EncoderView(),
) -> dict[str, int]:
    """What one reference costs per step, and the size at which H3 reads it. Mirrors _load_cast."""
    kind = str(item.get("type") or "image").lower()
    path = item.get("abs_path") or _resolve_input_file(str(item.get("filename") or ""))
    w, h, seconds, sound = media_facts(path, kind) if path and os.path.isfile(path) else (0, 0, 0.0, False)
    w, h = w or int(item.get("width") or 0), h or int(item.get("height") or 0)
    cap = int(item.get("cap_short_edge") or 0)
    if kind == "audio":
        tokens = 2 * round(min(seconds, SOUND_SECONDS) * AUDIO_LATENT_FPS) if seconds else int(item.get("h3_tokens") or 0)
        return {**_NO_TOKENS, "vae_tokens": tokens, "h3_tokens": tokens}
    if not (w and h) or (kind == "video" and not seconds):
        return {**_NO_TOKENS, "orig_w": w, "orig_h": h, "eff_w": w, "eff_h": h}
    if kind == "video":
        ew, eh = _video_ref_size(w, h, cap_short_edge=cap)
        read = max(5, min(round(seconds * FPS), _frames_to_use(item, frame_count)))
        read -= (read - 5) % 17
        looks = math.ceil(read / 12)  # the encoder sees two pictures a second
        looks, long_side = math.ceil(looks / 2) if sees.pairs else looks, sees.clips
        vae_tokens = video_latent_t(read) * (ew // 32) * (eh // 32) + (2 * round(read / FPS * AUDIO_LATENT_FPS) if sound else 0)
    else:
        ew, eh = compute_effective_ref_dims(w, h, cap, canvas_w, canvas_h, ref_image_size)
        looks, long_side, vae_tokens = 1, sees.pictures, (ew // 32) * (eh // 32)
    sw, sh = encoder_size(ew, eh, long_side)
    vl_tokens = looks * (sw // 32) * (sh // 32)
    return {
        "orig_w": w, "orig_h": h, "eff_w": ew, "eff_h": eh, "seconds": round(seconds, 2),
        "vae_tokens": vae_tokens, "vl_tokens": vl_tokens, "h3_tokens": vae_tokens + vl_tokens,
    }
