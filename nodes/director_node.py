"""CraftyShowrunnerDirector: Pure-Crafty interactive Director node."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from ..adapters import DirectorRequest, get_adapter, list_adapters
from ..adapters.minimax_h3 import _resolve_input_file, find_refmod_file
from ..continuity_vault import get_default_vault, get_session_dir, sanitize_id


def _parse_state_json(raw: str) -> dict[str, Any]:
    if not raw or not str(raw).strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception as exc:
        print(f"[CraftyShowrunnerDirector] Invalid state_json ({exc}); falling back to empty state.")
        return {}


class CraftyShowrunnerDirector:
    """Large-format interactive Showrunner Director canvas node.

    Delegates conditioning & latent construction to a pluggable model adapter
    (MiniMax H3 native by default, or generic I2V for other video models).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Text encoder from Crafty Text Encoder (+ Plato's Key)."}),
                "vae": ("VAE", {"tooltip": "Video VAE used to encode reference images/videos and build the initial latent."}),
                "model_adapter": (list_adapters(), {"default": "minimax_h3", "tooltip": "Target video model adapter. Keep 'minimax_h3' for MiniMax H3; 'generic_i2v' for Wan/LTX/other models."}),
                "mode": (["T2VA", "REF2VA", "FL2VA"], {"default": "REF2VA", "tooltip": "Generation mode.\n• T2VA = pure text-to-video+audio (auto-upgrades to REF2VA if refs/RefMods are attached)\n• REF2VA = cast images, videos, and RefMods\n• FL2VA = First/Last frame anchored clip"}),
                "width": ("INT", {"default": 1376, "min": 32, "max": 8192, "step": 32, "tooltip": "Canvas width in pixels (auto-snapped to exact 32px MiniMax H3 patch multiples)."}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32, "tooltip": "Canvas height in pixels (auto-snapped to exact 32px MiniMax H3 patch multiples)."}),
                "duration": ("FLOAT", {"default": 6.0, "min": 0.2, "max": 60.0, "step": 0.1, "tooltip": "Clip length in seconds (auto-snapped to H3's 17k + 5 causal frame grid). 5–8s is the sweet spot for speed + coherence."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": "Clip frame rate (MiniMax H3 is trained natively at 24.0 FPS for best motion & lip-sync). Output wire feeds Save Video directly so playback stays locked."}),
                "ref_image_size": (["match", "max"], {"default": "match", "tooltip": "How reference images are scaled before encoding.\n• match = scales refs to canvas resolution (faster, lighter tokens)\n• max = keeps refs up to 2048px (sharper identity detail, higher token cost)"}),
                "prompt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": True, "tooltip": "Scene / take prompt. Mention references by their tags: <Picture 1>, <Video 1>, <Audio 1>. The photos inside a RefMod are pictures too and count on after the cast, for example <Picture 3-5>."}),
                "state_json": ("STRING", {"multiline": True, "default": "{}"}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "Audio VAE for synchronized audio generation and Continuity audio anchoring."}),
                "first_frame": ("IMAGE", {"tooltip": "Optional image tensor input for FL2VA start-frame anchoring."}),
                "last_frame": ("IMAGE", {"tooltip": "Optional image tensor input for FL2VA end-frame anchoring."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "CRAFTY_CONTINUITY_CTX", "STRING", "FLOAT")
    RETURN_NAMES = ("positive", "latent", "continuity_ctx", "token_report", "fps")
    FUNCTION = "direct"
    CATEGORY = "Crafty/Showrunner"

    @classmethod
    def IS_CHANGED(
        cls,
        model_adapter="minimax_h3",
        mode="REF2VA",
        width=1376,
        height=768,
        duration=6.0,
        fps=24.0,
        ref_image_size="match",
        prompt="",
        state_json="{}",
        **kwargs,
    ):
        state = _parse_state_json(state_json)
        h = hashlib.sha256()
        h.update(f"{model_adapter}|{mode}|{width}|{height}|{duration}|{fps}|{ref_image_size}|{prompt}|{state_json}".encode("utf-8", errors="replace"))

        cast_items = state.get("cast_items") if isinstance(state.get("cast_items"), list) else state.get("refs") or []
        for ci in cast_items:
            if isinstance(ci, dict) and ci.get("enabled", True) and ci.get("filename"):
                p = _resolve_input_file(str(ci["filename"]))
                if os.path.isfile(p):
                    st = os.stat(p)
                    h.update(f"|ref:{p}:{st.st_mtime_ns}:{st.st_size}".encode("utf-8", errors="replace"))

        for rm in state.get("refmods") or []:
            if isinstance(rm, dict) and rm.get("enabled", True) and rm.get("name"):
                p = find_refmod_file(str(rm["name"]))
                if p and os.path.isfile(p):
                    st = os.stat(p)
                    h.update(f"|rm:{p}:{st.st_mtime_ns}:{st.st_size}".encode("utf-8", errors="replace"))

        cont = state.get("continuity") if isinstance(state.get("continuity"), dict) else {}
        session = get_session_dir(str(cont.get("session_id") or cont.get("session") or "default"), get_default_vault().data_dir)
        used = [cont.get("draft_clip_id"), cont.get("ending_clip_id")]
        if str(cont.get("operation", "")).lower() == "continue":
            used.append(cont.get("source_clip_id") or cont.get("source_id"))
            if cont.get("source_video"):
                used.append(_resolve_input_file(str(cont["source_video"])))
        if isinstance(state.get("bridge"), dict):
            used += [_resolve_input_file(str(video)) for video in state["bridge"].values()]
        used += [_resolve_input_file(str(state[key])) for key in ("opening", "chain_picture") if state.get(key)]
        for name in filter(None, used):
            path = name if os.path.isfile(name) else session / f"{sanitize_id(str(name), '')}.safetensors"
            if os.path.isfile(path):
                st = os.stat(path)
                h.update(f"|cont:{path}:{st.st_mtime_ns}:{st.st_size}".encode("utf-8", errors="replace"))

        return h.hexdigest()

    def direct(
        self,
        clip,
        vae,
        model_adapter: str,
        mode: str,
        width: int,
        height: int,
        duration: float,
        fps: float,
        ref_image_size: str,
        prompt: str,
        state_json: str,
        audio_vae=None,
        first_frame=None,
        last_frame=None,
    ):
        state = _parse_state_json(state_json)
        cast_items = state.get("cast_items")
        if not isinstance(cast_items, list):
            cast_items = state.get("refs") if isinstance(state.get("refs"), list) else []
        refmods = state.get("refmods") if isinstance(state.get("refmods"), list) else []
        continuity = state.get("continuity") if isinstance(state.get("continuity"), dict) else {}

        extra: dict[str, Any] = {
            "smart_ref_filter": bool(state.get("smart_ref_filter", True)),
        }
        if state.get("first_frame"):
            extra["first_frame_file"] = state["first_frame"]
        if state.get("last_frame"):
            extra["last_frame_file"] = state["last_frame"]
        if isinstance(state.get("bridge"), dict):  # {"from": video, "to": video}
            extra["bridge"] = state["bridge"]
        extra["opening"] = state.get("opening") or ""  # a picture that the take starts with, next to the cast
        extra["chain_picture"] = state.get("chain_picture") or ""  # a picture or video that starts with the first frame of the chain
        extra["stills"] = state.get("stills") or 0

        eff_fps = max(1.0, float(fps or 24.0))
        req = DirectorRequest(
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            mode=mode,
            width=int(width),
            height=int(height),
            duration=float(duration),
            fps=eff_fps,
            ref_image_size=ref_image_size,
            prompt=prompt,
            cast_items=cast_items,
            refmods=refmods,
            continuity=continuity,
            first_frame=first_frame,
            last_frame=last_frame,
            extra=extra,
        )
        adapter = get_adapter(model_adapter)
        res = adapter.build_conditioning(req)
        out_fps = float((res.continuity_ctx or {}).get("fps", eff_fps) or eff_fps)
        print(f"[CraftyShowrunnerDirector] {res.token_report}")
        return (res.positive, res.latent, res.continuity_ctx, res.token_report, out_fps)
