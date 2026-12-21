"""CraftyTextEncoderLoader — Unified Text Encoder + optional Plato's Key Vision Patch.

Lets users pick their Text Encoder (e.g. Qwen3.5-9B Heretic or stock Qwen3-VL-32B) and
toggle Plato's Key + Vision Projection in a single clean node, with loud, actionable
error messages whenever a dependency or model file is missing or misconfigured.
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("CraftyLLMShowrunner")

PLATOS_KEY_DEFAULT = "minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors"
PLATOS_KEY_URL = (
    "https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/main/"
    "qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors"
)
QWEN9B_DEFAULT = "qwen3.5_9b_ultra_uncensored_heretic_int8_convrot.safetensors"
QWEN9B_URL = (
    "https://huggingface.co/mdevoz/qwen3.5_9b_ultra_uncensored_heretic_int8_convrot/"
    "resolve/main/qwen3.5_9b_ultra_uncensored_heretic_int8_convrot.safetensors"
)


def _list_text_encoders() -> list[str]:
    try:
        import folder_paths
        files = list(folder_paths.get_filename_list("text_encoders") or [])
        if files:
            return files
    except Exception:
        pass
    return [QWEN9B_DEFAULT]


def _list_clip_projections() -> list[str]:
    found: list[str] = []
    try:
        import folder_paths
        for folder_key in ("clip_projections", "loras"):
            try:
                for f in folder_paths.get_filename_list(folder_key) or []:
                    if f not in found and (folder_key == "clip_projections" or "pk" in f.lower() or "plato" in f.lower()):
                        found.append(f)
            except Exception:
                pass
    except Exception:
        pass
    if PLATOS_KEY_DEFAULT not in found:
        found.append(PLATOS_KEY_DEFAULT)
    return ["None"] + found


def _looks_like_32b_qwen(name: str) -> bool:
    low = (name or "").lower()
    return ("32b" in low) or ("qwen3vl" in low and "9b" not in low)


def _looks_like_9b_qwen(name: str) -> bool:
    low = (name or "").lower()
    return ("9b" in low) or ("qwen3.5" in low)


class CraftyTextEncoderLoader:
    """Unified Text Encoder + Plato's Key loader with loud diagnostics & auto-guard."""

    CATEGORY = "Crafty/Showrunner"
    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "status_info")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        encoders = _list_text_encoders()
        pk_files = _list_clip_projections()
        default_enc = QWEN9B_DEFAULT if QWEN9B_DEFAULT in encoders else encoders[0]
        default_pk = PLATOS_KEY_DEFAULT if PLATOS_KEY_DEFAULT in pk_files else pk_files[0]
        return {
            "required": {
                "clip_name": (encoders, {"default": default_enc, "tooltip": "Text encoder from ComfyUI/models/text_encoders/. Use Qwen3.5-9B Heretic (+ Plato's Key ON) for 12-16 GB cards, or stock Qwen3-VL-32B (+ Plato's Key OFF) for high-VRAM/NVFP4 setups."}),
                "clip_type": (["minimax", "ltxv", "wan", "flux", "sd3", "qwen_image"], {"default": "minimax", "tooltip": "Target diffusion model CLIP type. Keep 'minimax' for MiniMax H3 / P-H3."}),
                "enable_platos_key": ("BOOLEAN", {"default": True, "tooltip": "ON when using Qwen3.5-9B with MiniMax H3. Turn OFF when using stock Qwen3-VL-32B (32B already speaks native H3!)."}),
                "platos_key_file": (pk_files, {"default": default_pk, "tooltip": "Plato's Key projection file in ComfyUI/models/clip_projections/."}),
                "enable_vision_key": ("BOOLEAN", {"default": True, "tooltip": "Patch the Vision projection too (required for REF2VA image/video references with Qwen3.5-9B). Turn OFF only for pure text-only T2VA or stock Qwen3-VL-32B."}),
                "key_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Plato's Key adapter strength (1.0 recommended)."}),
                "device": (["default", "cpu"], {"default": "default", "tooltip": "Keep 'default' with --enable-dynamic-vram."}),
            }
        }

    def load(
        self,
        clip_name: str,
        clip_type: str = "minimax",
        enable_platos_key: bool = True,
        platos_key_file: str = PLATOS_KEY_DEFAULT,
        enable_vision_key: bool = True,
        key_strength: float = 1.0,
        device: str = "default",
    ) -> tuple[Any, str]:
        import folder_paths
        import nodes as comfy_nodes

        # 1. Verify text encoder file exists loudly before loading
        full_clip_path = folder_paths.get_full_path("text_encoders", clip_name)
        if not full_clip_path or not os.path.isfile(full_clip_path):
            raise FileNotFoundError(
                f"[Crafty Text Encoder] Missing text encoder '{clip_name}'!\n"
                f"Expected in: ComfyUI/models/text_encoders/{clip_name}\n"
                f"Download recommended Qwen3.5-9B Heretic INT8 ConvRot:\n  {QWEN9B_URL}"
            )

        # 2. Load base CLIP via ComfyUI's native CLIPLoader
        clip_loader_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("CLIPLoader")
        if clip_loader_cls is None:
            raise RuntimeError("[Crafty Text Encoder] ComfyUI core CLIPLoader node is unavailable.")
        loader = clip_loader_cls()
        fn = getattr(loader, getattr(clip_loader_cls, "FUNCTION", "load_clip"))
        try:
            res = fn(clip_name=clip_name, type=clip_type, device=device)
        except TypeError:
            res = fn(clip_name, clip_type, device)
        clip = res[0] if isinstance(res, (tuple, list)) else res

        # 3. Smart misconfiguration guardrails
        if clip_type == "minimax" and _looks_like_32b_qwen(clip_name) and enable_platos_key:
            msg = (
                f"Stock 32B Qwen3-VL detected ({clip_name}) — auto-skipped Plato's Key "
                f"(turn enable_platos_key OFF to silence this notice)."
            )
            log.warning(f"[Crafty Text Encoder] {msg}")
            return (clip, msg)

        if clip_type == "minimax" and _looks_like_9b_qwen(clip_name) and not enable_platos_key:
            msg = (
                f"WARNING: Running Qwen3.5-9B ({clip_name}) for MiniMax H3 WITHOUT Plato's Key! "
                f"Prompt & reference alignment will degrade sharply — turn enable_platos_key ON."
            )
            log.warning(f"[Crafty Text Encoder] {msg}")
            return (clip, msg)

        if not enable_platos_key or not platos_key_file or platos_key_file == "None":
            return (clip, f"Loaded {clip_name} (Plato's Key OFF)")

        # 4. Verify Plato's Key file + node pack loudly
        pk_path = None
        try:
            pk_path = folder_paths.get_full_path("clip_projections", platos_key_file)
        except Exception:
            pk_path = None
        if not pk_path or not os.path.isfile(pk_path):
            raise FileNotFoundError(
                f"[Crafty Text Encoder] Plato's Key is ON, but '{platos_key_file}' was NOT found!\n"
                f"Place it in: ComfyUI/models/clip_projections/{platos_key_file}\n"
                f"Download from Hugging Face:\n  {PLATOS_KEY_URL}\n"
                f"(Or set enable_platos_key=False if using stock Qwen3-VL-32B.)"
            )

        pk_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("PlatosKeyPatchCLIP")
        if pk_cls is None:
            raise RuntimeError(
                "[Crafty Text Encoder] Plato's Key is ON, but 'PlatosKeyPatchCLIP' (comfyui-h3-text-encoders) is NOT installed!\n"
                "Install 'comfyui-h3-text-encoders' into ComfyUI/custom_nodes/ and restart ComfyUI.\n"
                "(Or switch to stock Qwen3-VL-32B and set enable_platos_key=False.)"
            )

        # Call PlatosKeyPatchCLIP cleanly (supports both V3 execute() and V1 FUNCTION signatures)
        kwargs: dict[str, Any] = {
            "clip": clip,
            "key_file": platos_key_file,
            "strength": float(key_strength),
            "apply_to_pooled": False,
            "inject_token0_sink": True,
            "text_lora_strength": float(key_strength),
            "vision_lora_strength": float(key_strength) if enable_vision_key else 0.0,
        }
        if hasattr(pk_cls, "execute"):
            patched = pk_cls.execute(**kwargs)
        else:
            pk_node = pk_cls()
            pk_fn = getattr(pk_node, getattr(pk_cls, "FUNCTION", "patch"))
            patched = pk_fn(**kwargs)
        out_clip = patched[0] if isinstance(patched, (tuple, list)) else getattr(patched, "result", (patched,))[0]
        vis_tag = "Vision Key ON" if enable_vision_key else "Vision Key OFF"
        status = f"Loaded {clip_name} + Plato's Key ({platos_key_file}, {vis_tag}, str={key_strength:.2f})"
        log.info(f"[Crafty Text Encoder] {status}")
        return (out_clip, status)
