"""Pure-native ComfyUI MiniMax H3 adapter (zero DaSiWa dependency).

Drives ComfyUI's built-in MiniMax H3 nodes directly:
  - MiniMaxH3ReferenceToVideo (REF2VA)
  - MiniMaxH3ImageToVideo (T2VA / FL2VA)
  - MiniMaxH3AddGuide (pixel fallback for mismatched-res continuity)
  - Direct minimax_keyframes AV latent anchoring for lossless continuity
  - Optional RefMod .safetensors loading (compatible with ComfyUI-MiniMaxH3Mod)
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from ..continuity_vault import get_default_vault, sanitize_id
from .base import BaseModelAdapter, DirectorRequest, DirectorResult

Image.MAX_IMAGE_PIXELS = None

FPS = 24
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
VALID_OVERLAPS = (5, 22, 39, 56, 73)


def snap_resolution_32(width: int | float, height: int | float) -> tuple[int, int]:
    """Snap width and height to exact 32-pixel multiples (MiniMax H3 patch grid)."""
    w = max(CANVAS_MULTIPLE, int(round(int(width) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    h = max(CANVAS_MULTIPLE, int(round(int(height) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
    return w, h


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


def list_available_refmods(input_dir: str | None = None) -> list[str]:
    """Scan all RefMod search directories for valid .safetensors RefMod files."""
    names: set[str] = set()
    skip = {"graph_presets", ".git", "__pycache__"}
    for d in get_refmod_search_dirs(input_dir):
        for root, subdirs, files in os.walk(d):
            subdirs[:] = sorted(s for s in subdirs if s not in skip)
            for fn in sorted(files):
                if fn.endswith(".safetensors"):
                    rel = os.path.relpath(os.path.join(root, fn), d).replace("\\", "/")
                    names.add(rel[:-len(".safetensors")])
    return sorted(names)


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


def probe_refmod_tokens(name: str, input_dir: str | None = None) -> tuple[int, int]:
    """Inspect a RefMod .safetensors header and return (dit_tokens, vl_tokens)."""
    path = find_refmod_file(name, input_dir)
    if not path:
        return 1024, 1024
    try:
        from safetensors import safe_open

        dit_sum = 0
        vl_sum = 0
        with safe_open(path, framework="pt") as sf:
            for k in sf.keys():
                sh = sf.get_slice(k).get_shape()
                if len(sh) == 5 and sh[1] == 24:
                    _, _, lt, lh, lw = sh
                    dit_sum += int(lt) * max(1, int(lh) // 2) * max(1, int(lw) // 2)
                    pw, ph = int(lw) * 16, int(lh) * 16
                    q_per_f = math.ceil(pw / 28) * math.ceil(ph / 28)
                    if lt > 1:
                        approx_f = max(5, ((int(lt) - 2) // 5) * 17 + 5)
                        n_qf = max(1, math.ceil(approx_f / 12.0))
                    else:
                        n_qf = 1
                    vl_sum += n_qf * q_per_f
                elif len(sh) == 4 and sh[1] == 32:
                    dit_sum += int(sh[-1]) * 2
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

        for base in (folder_paths.get_input_directory(), folder_paths.get_output_directory()):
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


def _load_video_and_audio(path: str, max_frames: int = 362) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Load a reference video file into ([T, H, W, 3] float32, optional AUDIO dict) via PyAV."""
    import av

    frames_np: list[np.ndarray] = []
    audio_dict: dict[str, Any] | None = None
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in reference file: {path}")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        for frame in container.decode(video=0):
            frames_np.append(frame.to_ndarray(format="rgb24"))
            if len(frames_np) >= max_frames:
                break
        if container.streams.audio:
            audio_dict = _decode_audio_from_container(container)
    if not frames_np:
        raise ValueError(f"Reference video had 0 decodable frames: {path}")
    arr = np.stack(frames_np, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).contiguous(), audio_dict


def _decode_audio_from_container(container) -> dict[str, Any] | None:
    """Extract float32 stereo/mono waveform [1, C, L] from an open PyAV container."""
    try:
        astream = container.streams.audio[0]
        sr = int(astream.rate or 32000)
        chunks: list[np.ndarray] = []
        container.seek(0)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            elif arr.shape[0] > arr.shape[1] and arr.shape[1] <= 8:
                arr = arr.T
            if np.issubdtype(arr.dtype, np.integer):
                max_val = float(np.iinfo(arr.dtype).max)
                arr = arr.astype(np.float32) / max(max_val, 1.0)
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
        if not chunks:
            return None
        wf = np.concatenate(chunks, axis=-1)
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


def normalize_h3_prompt(prompt: str, refmods: list[dict[str, Any]]) -> str:
    """Normalize <Image N> -> <Picture N> (native H3 tokenizer syntax) and <RefMod:Name> -> <RefMod N:Name>."""
    out = re.sub(r"<\s*image\s+(\d+)\s*>", r"<Picture \1>", prompt or "", flags=re.IGNORECASE)
    if refmods:
        name_to_slot: dict[str, int] = {}
        slot_num = 0
        for rm in refmods:
            if not rm.get("enabled", True) or not rm.get("name"):
                continue
            slot_num += 1
            slot = int(rm.get("slot") or slot_num)
            raw_name = str(rm["name"]).strip()
            name_to_slot[raw_name.lower()] = slot
            base_name = os.path.splitext(os.path.basename(raw_name))[0].lower()
            name_to_slot[base_name] = slot
            if rm.get("label"):
                name_to_slot[str(rm["label"]).strip().lower()] = slot

        def _fix_rm(match: re.Match) -> str:
            rname = match.group(1).strip()
            slot = name_to_slot.get(rname.lower())
            if slot is not None:
                return f"<RefMod {slot}:{rname}>"
            return match.group(0)

        out = re.sub(r"<\s*refmod\s*:\s*([^>]+?)\s*>", _fix_rm, out, flags=re.IGNORECASE)
    return out


def _load_refmod_blocks_and_vl(
    refmods: list[dict[str, Any]],
    vae: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], int]:
    """Load enabled RefMod .safetensors into native minimax_refs blocks + optional Qwen-VL items.
    Returns (ref_blocks, vl_ref_items, prompt_hints, refmod_token_total).
    """
    from safetensors.torch import load_file

    blocks: list[dict[str, Any]] = []
    vl_items: list[dict[str, Any]] = []
    hints: list[str] = []
    token_total = 0

    for rm in refmods or []:
        if not rm.get("enabled", True):
            continue
        name = str(rm.get("name") or "").strip()
        if not name or name in ("None", "(none)"):
            continue
        strength = max(0.0, min(1.0, float(rm.get("strength", 1.0))))
        if strength <= 0.0:
            continue
        path = find_refmod_file(name)
        if not path:
            print(f"[CraftyShowrunner/H3] RefMod '{name}' not found in models/refmods or models/h3_refmods; skipping.")
            continue

        meta = read_refmod_header_meta(path)
        tensors = load_file(path, device="cpu")
        kind = str(meta.get("kind") or "image")

        # Handle standalone RefMod or multi-member bundle cleanly
        member_specs: list[tuple[str, torch.Tensor, dict[str, Any]]] = []
        if kind == "bundle" and isinstance(meta.get("members"), list):
            for idx, mmeta in enumerate(meta["members"]):
                tkey = mmeta.get("tensor_key") or f"member_{idx}"
                if tkey in tensors:
                    member_specs.append((str(mmeta.get("kind", "image")), tensors[tkey].clone(), mmeta))
        elif "latent" in tensors:
            member_specs.append((kind, tensors["latent"].clone(), meta))
        else:
            for k, t in tensors.items():
                mkind = "audio" if (t.ndim == 4 and t.shape[1] == 32) else ("video" if (t.ndim == 5 and t.shape[2] > 1) else "image")
                member_specs.append((mkind, t.clone(), meta))

        for mkind, z, mmeta in member_specs:
            if strength < 1.0:
                z = strength * z + (1.0 - strength) * _blur_latent(z)

            desc = str(mmeta.get("description") or "").strip()
            ctype = str(mmeta.get("concept_type") or "generic").strip()
            if desc:
                hints.append(f"{ctype}: {desc}")

            if mkind == "audio" or (z.ndim == 4 and z.shape[1] == 32):
                lt = int(z.shape[-1])
                blocks.append({"kind": "audio", "ref_audio_t": lt, "audio_latent": z, "refmod": True})
                vl_items.append({"type": "audio"})
                token_total += 2 * lt
            elif z.ndim == 5 and z.shape[1] == 24:
                lt, lh, lw = int(z.shape[2]), int(z.shape[3]), int(z.shape[4])
                eff_kind = "video" if lt > 1 else "image"
                blk: dict[str, Any] = {
                    "kind": eff_kind,
                    "latent_h": lh,
                    "latent_w": lw,
                    "latent": z,
                    "refmod": True,
                }
                if eff_kind == "video":
                    blk["latent_t"] = lt
                    blk["ref_audio_t"] = 0
                    blk["audio_latent"] = None
                blocks.append(blk)
                dit_tok = lt * max(1, lh // 2) * max(1, lw // 2)
                token_total += dit_tok

                # Also feed decoded representative frame(s) into Qwen-VL tokens when VAE is available & spatial dims are large enough
                if vae is not None and lh >= 8 and lw >= 8:
                    try:
                        with torch.inference_mode():
                            # Decode first latent frame (or short clip) cleanly for Qwen-VL vision conditioning
                            sample_z = z[:, :, :1] if eff_kind == "image" else z
                            decoded = vae.decode(sample_z)
                            if decoded.ndim == 5:
                                decoded = decoded[0]
                            if decoded.ndim == 4:
                                if eff_kind == "image" or decoded.shape[0] == 1:
                                    vl_items.append({"type": "image", "data": decoded[:1].cpu()})
                                    token_total += math.ceil(decoded.shape[2] / 28) * math.ceil(decoded.shape[1] / 28)
                                else:
                                    step = max(1, FPS // 2)
                                    idx_list = list(range(0, decoded.shape[0], step))
                                    q_frames = decoded[idx_list].cpu()
                                    vl_items.append({
                                        "type": "video",
                                        "data": q_frames,
                                        "timestamps": [i / 2.0 for i in range(len(idx_list))],
                                    })
                                    token_total += len(idx_list) * math.ceil(q_frames.shape[2] / 28) * math.ceil(q_frames.shape[1] / 28)
                    except Exception as exc:
                        print(f"[CraftyShowrunner/H3] RefMod '{name}' Qwen-VL decode skipped ({exc}); DiT latent still injected.")

    return blocks, vl_items, hints, token_total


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
        frame_count, lat_t, _aud_t = snap_frame_count(req.duration, FPS)

        prompt_clean = normalize_h3_prompt(req.prompt, req.refmods)
        enabled_cast = [c for c in (req.cast_items or []) if c.get("enabled", True) and c.get("filename")]
        enabled_refmods = [r for r in (req.refmods or []) if r.get("enabled", True) and r.get("name")]

        # Load RefMods up front so we can pass their Qwen-VL items + DiT ref blocks cleanly
        refmod_blocks, refmod_vl_items, refmod_hints, _rm_toks = _load_refmod_blocks_and_vl(
            enabled_refmods, vae=req.vae
        )

        # Effective mode resolution: auto-use REF2VA if refs or RefMods are present unless FL2VA explicitly requested
        eff_mode = (req.mode or "T2VA").upper()
        if eff_mode == "T2VA" and (enabled_cast or refmod_blocks):
            eff_mode = "REF2VA"

        if eff_mode == "FL2VA":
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
            out = h3.MiniMaxH3ImageToVideo.execute(
                clip=req.clip,
                vae=req.vae,
                prompt=prompt_clean,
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

        elif eff_mode == "REF2VA" and (enabled_cast or refmod_blocks):
            ref_images: dict[str, torch.Tensor] = {}
            ref_videos: dict[str, torch.Tensor] = {}
            ref_video_audios: dict[str, dict[str, Any]] = {}
            ref_audios: dict[str, dict[str, Any]] = {}

            img_idx = 0
            vid_idx = 0
            aud_idx = 0
            for ci in enabled_cast:
                fpath = _resolve_input_file(str(ci["filename"]))
                if not os.path.isfile(fpath):
                    print(f"[CraftyShowrunner/H3] Reference file missing, skipping: {ci['filename']}")
                    continue
                ctype = str(ci.get("type", "image")).lower()
                if ctype == "video" and vid_idx < 3:
                    vid_idx += 1
                    vframes, vaudio = _load_video_and_audio(fpath, max_frames=frame_count)
                    ref_videos[f"ref_video_{vid_idx}"] = vframes
                    if vaudio is not None:
                        ref_video_audios[f"ref_video_audio_{vid_idx}"] = vaudio
                elif ctype == "audio" and aud_idx < 3:
                    aud_idx += 1
                    ref_audios[f"ref_audio_{aud_idx}"] = _load_audio_file(fpath)
                elif img_idx < 9:
                    img_idx += 1
                    cap_px = int(ci.get("cap_short_edge") or 0)
                    ref_images[f"ref_image_{img_idx}"] = _load_image_tensor(fpath, max_short_edge=cap_px)

            # Call native MiniMaxH3ReferenceToVideo when no RefMod VL items need merging,
            # or merge RefMod VL items cleanly into the tokenizer presentation + ref_blocks.
            if not refmod_vl_items:
                out = h3.MiniMaxH3ReferenceToVideo.execute(
                    clip=req.clip,
                    prompt=prompt_clean,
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
                # Run native MiniMaxH3ReferenceToVideo first to get its exact VAE-encoded ref_blocks + AV latent,
                # then also include decoded RefMod frames in Qwen-VL tokenization + minimax_refs!
                out = h3.MiniMaxH3ReferenceToVideo.execute(
                    clip=req.clip,
                    prompt=prompt_clean,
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
                native_ref_blocks = list(positive[0][1].get("minimax_refs", []))

                # Rebuild Qwen-VL items (cast refs + RefMod decoded frames) so Qwen-VL attends to both
                combined_vl_items: list[dict[str, Any]] = []
                for img in ref_images.values():
                    combined_vl_items.append({"type": "image", "data": img[:1]})
                for vname, vframes in ref_videos.items():
                    st_key = "ref_video_audio_" + vname.rsplit("_", 1)[-1]
                    if st_key in ref_video_audios:
                        combined_vl_items.append({"type": "audio"})
                    sample_idx = list(range(0, vframes.shape[0], FPS // 2))
                    combined_vl_items.append({
                        "type": "video",
                        "data": vframes[sample_idx],
                        "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                    })
                for _aud in ref_audios.values():
                    combined_vl_items.append({"type": "audio"})
                combined_vl_items.extend(refmod_vl_items)

                tokens = req.clip.tokenize(prompt_clean, minimax_ref_items=combined_vl_items)
                positive = req.clip.encode_from_tokens_scheduled(tokens)
                all_blocks = native_ref_blocks + refmod_blocks
                if all_blocks:
                    positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": all_blocks})
        else:
            # Pure T2VA via native MiniMaxH3ImageToVideo
            out = h3.MiniMaxH3ImageToVideo.execute(
                clip=req.clip,
                vae=req.vae,
                prompt=prompt_clean,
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
        overlap_frames = snap_overlap_frames(int(cont.get("overlap_frames") or 22))
        applied_overlap = 0

        if operation == "continue" and source_clip_id:
            vault = get_default_vault()
            try:
                prev_vid, prev_aud, _prev_meta = vault.load_checkpoint(session_id, source_clip_id, device="cpu")
                ov_lat_t = video_latent_t(overlap_frames)
                if prev_vid.ndim == 5 and prev_vid.shape[2] >= ov_lat_t:
                    tail_vid = prev_vid[:, :, -ov_lat_t:, :, :].contiguous()
                    target_h_lat, target_w_lat = height // 16, width // 16
                    ov_aud_t = int(round((overlap_frames / float(FPS)) * AUDIO_LATENT_FPS))
                    tail_aud = None
                    if prev_aud is not None and prev_aud.ndim == 4 and prev_aud.shape[-1] > 0:
                        take_aud_t = min(ov_aud_t, int(prev_aud.shape[-1]))
                        tail_aud = prev_aud[..., -take_aud_t:].contiguous()

                    if tail_vid.shape[3] == target_h_lat and tail_vid.shape[4] == target_w_lat:
                        # Direct lossless latent anchoring at frame_idx=0 (exact same schema as MiniMaxH3AddGuide)
                        kf: dict[str, Any] = {"resolved_frame_index": 0, "latent": tail_vid}
                        if tail_aud is not None:
                            kf["audio_latent"] = tail_aud
                        keyframes = list(positive[0][1].get("minimax_keyframes", []))
                        keyframes.append(kf)
                        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
                        applied_overlap = overlap_frames
                        print(
                            f"[CraftyShowrunner/H3] Continuity anchored directly in latent space: "
                            f"session={session_id} source={source_clip_id} overlap={overlap_frames}f ({ov_lat_t} lat_t)"
                        )
                    elif req.vae is not None:
                        # Spatial resolution changed between takes -> decode & anchor via native MiniMaxH3AddGuide
                        with torch.inference_mode():
                            decoded_tail = req.vae.decode(tail_vid)
                            if decoded_tail.ndim == 5:
                                decoded_tail = decoded_tail[0]
                        guide_out = h3.MiniMaxH3AddGuide.execute(
                            positive=positive,
                            latent=latent,
                            frame_idx=0,
                            vae=req.vae,
                            audio_vae=None,
                            image=decoded_tail,
                            audio=None,
                        )
                        positive = guide_out[0]
                        if tail_aud is not None:
                            kfs = list(positive[0][1].get("minimax_keyframes", []))
                            if kfs:
                                kfs[-1]["audio_latent"] = tail_aud
                                positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": kfs})
                        applied_overlap = overlap_frames
                        print(
                            f"[CraftyShowrunner/H3] Continuity anchored via MiniMaxH3AddGuide (res adapted): "
                            f"session={session_id} source={source_clip_id} overlap={overlap_frames}f"
                        )
                else:
                    print(
                        f"[CraftyShowrunner/H3] Checkpoint {session_id}/{source_clip_id} shorter than "
                        f"overlap ({ov_lat_t} lat_t); running without continuity anchor."
                    )
            except FileNotFoundError:
                print(f"[CraftyShowrunner/H3] Continuity checkpoint {session_id}/{source_clip_id} not found; starting fresh.")

        # Compute exact token budget report
        est = self.estimate_tokens(
            width=width,
            height=height,
            duration=req.duration,
            cast_items=enabled_cast,
            refmods=enabled_refmods,
            overlap_frames=applied_overlap,
            ref_image_size=req.ref_image_size,
        )
        token_report = (
            f"MiniMax H3 Token Report ({width}x{height} · {frame_count}f / {lat_t} lat_t · {eff_mode})\n"
            f"  Video:     {est['video_tokens']:,} tok\n"
            f"  Overlap:   {est['overlap_tokens']:,} tok ({applied_overlap}f)\n"
            f"  Ref VAE:   {est['ref_vae_tokens']:,} tok\n"
            f"  Qwen-VL:   {est['ref_vl_tokens']:,} tok\n"
            f"  RefMods:   {est['refmod_tokens']:,} tok ({len(enabled_refmods)} active)\n"
            f"  Audio+Txt: {est['audio_text_tokens']:,} tok\n"
            f"  TOTAL:     {est['total_tokens']:,} tok — {est['verdict']}"
        )

        # Compute causal-safe latent trim & residual pixel trim for CraftyContinuityVault / CraftyVideoCombine
        ov_lat = video_latent_t(applied_overlap) if applied_overlap >= 5 else 0
        latent_trim_t = (ov_lat // 5) * 5
        trimmed_by_latent_frames = (latent_trim_t // 5) * 17
        residual_pixel_trim = max(0, applied_overlap - trimmed_by_latent_frames)

        eff_fps = float(FPS)
        continuity_ctx = {
            "adapter": self.name,
            "session_id": session_id,
            "operation": "continue" if applied_overlap > 0 else "new",
            "source_clip_id": source_clip_id if applied_overlap > 0 else "",
            "save_checkpoint": bool(cont.get("save_checkpoint", True)),
            "overlap_frames": applied_overlap,
            "overlap_latent_t": ov_lat,
            "latent_trim_t": latent_trim_t,
            "residual_pixel_trim_frames": residual_pixel_trim,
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
    ) -> dict[str, Any]:
        w, h = snap_resolution_32(int(width or 1376), int(height or 768))
        frames, lat_t, _aud_t = snap_frame_count(duration or 6.0)
        video_tokens = lat_t * math.ceil(w / 32) * math.ceil(h / 32)

        ov = int(overlap_frames or 0)
        ov_lat_t = video_latent_t(ov) if ov >= 5 else 0
        overlap_tokens = ov_lat_t * math.ceil(w / 32) * math.ceil(h / 32)

        audio_tokens = int(round((frames + ov) * float(AUDIO_LATENT_FPS) / float(FPS)))
        text_tokens = 350

        ref_vae_tokens = 0
        ref_vl_tokens = 0
        per_item: list[int] = []
        per_item_details: list[dict[str, Any]] = []
        for ci in cast_items or []:
            if not ci.get("enabled", True):
                per_item.append(0)
                per_item_details.append({"orig_w": 0, "orig_h": 0, "eff_w": 0, "eff_h": 0, "h3_tokens": 0})
                continue
            ctype = str(ci.get("type", "image")).lower()
            fpath = ci.get("abs_path") or _resolve_input_file(str(ci.get("filename") or ""))
            if fpath and os.path.isfile(fpath):
                if ctype == "video":
                    meta = probe_media_tokens(fpath, is_video=True)
                    ref_vae_tokens += meta["vae_tokens"]
                    ref_vl_tokens += meta["vl_tokens"]
                    per_item.append(meta["h3_tokens"])
                    per_item_details.append({
                        "orig_w": meta["width"],
                        "orig_h": meta["height"],
                        "eff_w": meta["width"],
                        "eff_h": meta["height"],
                        "vae_tokens": meta["vae_tokens"],
                        "vl_tokens": meta["vl_tokens"],
                        "h3_tokens": meta["h3_tokens"],
                    })
                elif ctype == "audio":
                    tok = int(ci.get("h3_tokens") or 0)
                    ref_vae_tokens += tok
                    per_item.append(tok)
                    per_item_details.append({"orig_w": 0, "orig_h": 0, "eff_w": 0, "eff_h": 0, "h3_tokens": tok})
                else:
                    meta = probe_media_tokens(fpath, is_video=False)
                    ow, oh = int(meta["width"]), int(meta["height"])
                    ew, eh = compute_effective_ref_dims(
                        ow, oh,
                        cap_short_edge=int(ci.get("cap_short_edge") or 0),
                        canvas_w=w,
                        canvas_h=h,
                        ref_image_size=ref_image_size,
                    )
                    vae_t = math.ceil(ew / 32) * math.ceil(eh / 32)
                    vl_t = math.ceil(ew / 28) * math.ceil(eh / 28)
                    tot_i = vae_t + vl_t
                    ref_vae_tokens += vae_t
                    ref_vl_tokens += vl_t
                    per_item.append(tot_i)
                    per_item_details.append({
                        "orig_w": ow,
                        "orig_h": oh,
                        "eff_w": ew,
                        "eff_h": eh,
                        "vae_tokens": vae_t,
                        "vl_tokens": vl_t,
                        "h3_tokens": tot_i,
                    })
            else:
                ow, oh = int(ci.get("width") or 0), int(ci.get("height") or 0)
                if ctype == "image" and ow > 0 and oh > 0:
                    ew, eh = compute_effective_ref_dims(
                        ow, oh,
                        cap_short_edge=int(ci.get("cap_short_edge") or 0),
                        canvas_w=w,
                        canvas_h=h,
                        ref_image_size=ref_image_size,
                    )
                    vae_t = math.ceil(ew / 32) * math.ceil(eh / 32)
                    vl_t = math.ceil(ew / 28) * math.ceil(eh / 28)
                    tot_i = vae_t + vl_t
                    ref_vae_tokens += vae_t
                    ref_vl_tokens += vl_t
                    per_item.append(tot_i)
                    per_item_details.append({
                        "orig_w": ow,
                        "orig_h": oh,
                        "eff_w": ew,
                        "eff_h": eh,
                        "vae_tokens": vae_t,
                        "vl_tokens": vl_t,
                        "h3_tokens": tot_i,
                    })
                else:
                    tok = int(ci.get("h3_tokens") or 0)
                    ref_vae_tokens += tok
                    per_item.append(tok)
                    per_item_details.append({"orig_w": ow, "orig_h": oh, "eff_w": ow, "eff_h": oh, "h3_tokens": tok})
        ref_tokens = ref_vae_tokens + ref_vl_tokens

        refmod_tokens = 0
        for rm in refmods or []:
            if rm.get("enabled", True) and rm.get("name"):
                dit_t, vl_t = probe_refmod_tokens(str(rm["name"]))
                refmod_tokens += dit_t + vl_t

        total_take1 = video_tokens + ref_tokens + refmod_tokens + audio_tokens + text_tokens
        total_cont = total_take1 + overlap_tokens
        total = total_cont if ov > 0 else total_take1

        # Quadratic self-attention throughput calibration (baseline: 91,215 tok ~ 143s/step on 16GB class GPU)
        est_sec_per_step = round(max(8.0, 143.0 * ((total / 91215.0) ** 2)), 0)
        if total < 55000:
            level, verdict = "fast", f"FAST (~{int(est_sec_per_step)}s/step est)"
        elif total < 80000:
            level, verdict = "moderate", f"MODERATE (~{int(est_sec_per_step)}s/step est)"
        elif total < 105000:
            level, verdict = "heavy", f"HEAVY (~{int(est_sec_per_step)}s/step est · Trim refs/RefMods)"
        else:
            level, verdict = "danger", f"OVERLOAD (~{int(est_sec_per_step)}s/step est · Cap/trim refs!)"

        return {
            "width": w,
            "height": h,
            "frames": frames,
            "latent_t": lat_t,
            "ref_image_size": ref_image_size,
            "video_tokens": video_tokens,
            "overlap_tokens": overlap_tokens,
            "ref_tokens": ref_tokens,
            "ref_vae_tokens": ref_vae_tokens,
            "ref_vl_tokens": ref_vl_tokens,
            "refmod_tokens": refmod_tokens,
            "audio_text_tokens": audio_tokens + text_tokens,
            "total_tokens": total,
            "total_take1": total_take1,
            "est_sec_per_step": est_sec_per_step,
            "level": level,
            "verdict": verdict,
            "per_item_tokens": per_item,
            "per_item_details": per_item_details,
        }


def probe_media_tokens(path: str | Path, is_video: bool = False) -> dict[str, Any]:
    """Return width, height, frames, vae_tokens, vl_tokens, h3_tokens for an image or video."""
    p = Path(path)
    if not p.is_file():
        return {"width": 0, "height": 0, "frames": 1, "h3_tokens": 0, "vae_tokens": 0, "vl_tokens": 0}
    if is_video:
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            try:
                out = subprocess.check_output(
                    [
                        ffprobe, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
                        "-show_entries", "format=duration", "-of", "json", str(p),
                    ],
                    stderr=subprocess.DEVNULL,
                ).decode("utf-8", errors="replace")
                info = json.loads(out)
                st = (info.get("streams") or [{}])[0]
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                nf = int(st.get("nb_frames") or 0)
                if nf <= 0:
                    dur = float((info.get("format") or {}).get("duration") or 0)
                    nf = max(1, int(round(dur * float(FPS))))
                lt = video_latent_t(max(5, nf)) if nf > 1 else 1
                vae_tok = lt * math.ceil(w / 32) * math.ceil(h / 32) if (w and h) else 0
                vl_frames = max(1, int(math.ceil(nf / 12.0)))
                vl_tok = vl_frames * math.ceil(w / 28) * math.ceil(h / 28) if (w and h) else 0
                return {"width": w, "height": h, "frames": nf, "vae_tokens": vae_tok, "vl_tokens": vl_tok, "h3_tokens": vae_tok + vl_tok}
            except Exception:
                pass
        return {"width": 0, "height": 0, "frames": 1, "h3_tokens": 0, "vae_tokens": 0, "vl_tokens": 0}

    try:
        with Image.open(p) as im:
            w, h = im.size
        eff_w, eff_h = w, h
        short = min(w, h)
        if short > 2048:
            scale = 2048.0 / short
            eff_w = int(round(w * scale))
            eff_h = int(round(h * scale))
        vae_tok = math.ceil(eff_w / 32) * math.ceil(eff_h / 32)
        vl_tok = math.ceil(eff_w / 28) * math.ceil(eff_h / 28)
        return {"width": w, "height": h, "frames": 1, "vae_tokens": vae_tok, "vl_tokens": vl_tok, "h3_tokens": vae_tok + vl_tok}
    except Exception:
        return {"width": 0, "height": 0, "frames": 1, "h3_tokens": 0, "vae_tokens": 0, "vl_tokens": 0}
