"""CraftyTextEncoderLoader: Unified Text Encoder + optional Plato's Key Vision Patch.

Lets users pick their Text Encoder (e.g. Qwen3.5-9B Heretic or stock Qwen3-VL-32B) and
toggle Plato's Key + Vision Projection in a single clean node, with loud, actionable
error messages whenever a dependency or model file is missing or misconfigured.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Any, Callable

import torch

from ..adapters.minimax_h3 import EncoderView, encoder_size, encoder_view, speaks_h3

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


def _get_clip_projection_dirs() -> list[str]:
    """Discover all clip_projections / platos_key folders across ComfyUI default & extra_model_paths / Desktop shared models."""
    dirs: list[str] = []

    def _add(p: str | None) -> None:
        if not p:
            return
        ap = os.path.abspath(str(p))
        if ap not in dirs:
            dirs.append(ap)

    try:
        import folder_paths

        # Ensure "clip_projections" is registered even if Crafty loads before comfyui-h3-text-encoders
        default_dir = os.path.join(folder_paths.models_dir, "clip_projections")
        if "clip_projections" not in getattr(folder_paths, "folder_names_and_paths", {}):
            try:
                folder_paths.add_model_folder_path("clip_projections", default_dir, is_default=True)
            except Exception:
                pass

        try:
            for p in folder_paths.get_folder_paths("clip_projections") or []:
                _add(p)
        except Exception:
            pass

        # Mirror comfyui-h3-text-encoders: also check sibling clip_projections/ & platos_key/
        # next to every registered text_encoders / diffusion_models / checkpoints / loras / vae dir
        # (critical for ComfyUI Desktop shared models and extra_model_paths.yaml setups!).
        for cat in ("text_encoders", "clip", "diffusion_models", "checkpoints", "loras", "vae"):
            try:
                for p in folder_paths.get_folder_paths(cat) or []:
                    parent = os.path.dirname(os.path.abspath(p))
                    _add(os.path.join(parent, "clip_projections"))
                    _add(os.path.join(parent, "platos_key"))
            except Exception:
                pass

        _add(os.path.join(folder_paths.models_dir, "clip_projections"))
        _add(os.path.join(folder_paths.models_dir, "platos_key"))

        # Check comfyui-h3-text-encoders' bundled keys/ directory if installed
        base_path = getattr(folder_paths, "base_path", "")
        if base_path:
            _add(os.path.join(base_path, "custom_nodes", "comfyui-h3-text-encoders", "keys"))
            _add(os.path.join(base_path, "custom_nodes", "ComfyUI-H3TextEncoders", "keys"))
    except Exception:
        pass

    # Also check sibling custom_nodes/comfyui-h3-text-encoders/keys relative to this pack
    try:
        custom_nodes_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _add(os.path.join(custom_nodes_dir, "comfyui-h3-text-encoders", "keys"))
        _add(os.path.join(custom_nodes_dir, "ComfyUI-H3TextEncoders", "keys"))
    except Exception:
        pass

    return dirs


def _list_clip_projections() -> list[str]:
    found: list[str] = []
    exts = (".safetensors", ".pt", ".pth", ".bin")
    for d in _get_clip_projection_dirs():
        if not os.path.isdir(d):
            continue
        try:
            for root, _subdirs, files in os.walk(d):
                for fn in sorted(files):
                    if fn.lower().endswith(exts) and "token0_sink" not in fn.lower():
                        rel = os.path.relpath(os.path.join(root, fn), d).replace("\\", "/")
                        if rel not in found:
                            found.append(rel)
        except OSError:
            pass
    try:
        import folder_paths
        for folder_key in ("clip_projections", "loras"):
            try:
                for f in folder_paths.get_filename_list(folder_key) or []:
                    norm = str(f).replace("\\", "/")
                    if norm not in found and (folder_key == "clip_projections" or "pk" in norm.lower() or "plato" in norm.lower()):
                        found.append(norm)
            except Exception:
                pass
    except Exception:
        pass
    if PLATOS_KEY_DEFAULT not in found:
        found.append(PLATOS_KEY_DEFAULT)
    return ["None"] + found


def _find_clip_projection_file(filename: str) -> tuple[str | None, list[str]]:
    """Locate a Plato's Key file across all clip_projections / platos_key / extra_model_paths dirs.
    Returns (resolved_abs_path_or_None, searched_dirs).
    """
    clean = str(filename or "").replace("\\", "/").strip()
    if not clean or clean == "None":
        return None, []

    searched: list[str] = []

    # 1. Standard folder_paths lookup first
    try:
        import folder_paths
        for key in ("clip_projections", "loras"):
            try:
                p = folder_paths.get_full_path(key, clean)
                if p and os.path.isfile(p):
                    return os.path.abspath(p), searched
            except Exception:
                pass
    except Exception:
        pass

    # 2. Direct & nested search across all discovered clip_projections / platos_key / keys dirs
    base_name = os.path.basename(clean).lower()
    for d in _get_clip_projection_dirs():
        searched.append(d)
        if not os.path.isdir(d):
            continue
        cand = os.path.join(d, *clean.split("/"))
        if os.path.isfile(cand):
            return os.path.abspath(cand), searched
        # Also match by basename in case user placed it in a subfolder (e.g. clip_projections/qwen3.5/...)
        try:
            for root, _subdirs, files in os.walk(d):
                for fn in files:
                    if fn.lower() == base_name:
                        return os.path.abspath(os.path.join(root, fn)), searched
        except OSError:
            pass

    return None, searched


def _looks_like_9b_qwen(name: str) -> bool:
    low = (name or "").lower()
    return ("9b" in low) or ("qwen3.5" in low)


def _only_the_layers_it_reads(clip: Any) -> int:
    """Stop Plato's Key from filling the RAM. Returns how many hidden layers are still kept, or 0 if nothing was changed.

    The key asks the text encoder for all its hidden layers (33 on Qwen3.5-9B). ComfyUI stacks them and moves the stack
    to RAM in one piece. That is 0.54 MB per token, so 6 GB for one reference video, and then the key reads 6 layers of
    it. ComfyUI can also return just those 6, so ask for them, and give the key their new numbers. Same result.
    """
    cells = {id(c): c for name in ("encode_from_tokens_scheduled", "encode_from_tokens")
             for c in getattr(getattr(clip, name, None), "__closure__", None) or ()}
    encoders = [m for m in clip.cond_stage_model.modules() if hasattr(m, "options_default") and hasattr(m, "num_layers")]
    for cell in cells.values():
        try:
            key = cell.cell_contents
        except ValueError:  # not filled in
            continue
        info = getattr(key, "metadata", None)
        if isinstance(info, dict) and info.get("donor_layers") and len(encoders) == 1:
            break
    else:
        return 0
    encoder = encoders[0]
    count = int(encoder.num_layers) + 1  # the input of every layer, and the output of the last one
    wanted = [i if i >= 0 else i + count for i in map(int, json.loads(info["donor_layers"]))]
    if not all(0 <= i < count - 1 for i in wanted):  # ComfyUI only normalizes the last one when it returns them all
        return 0
    kept = sorted(set(wanted))
    renumbered = copy.copy(key)
    renumbered.metadata = {**info, "donor_layers": json.dumps([kept.index(i) for i in wanted])}
    cell.cell_contents = renumbered

    def lean(encode: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            before, forward = encoder.__dict__.get("forward"), encoder.forward

            def forward_kept(tokens: Any) -> Any:
                if encoder.layer != "all":
                    return forward(tokens)
                encoder.layer = kept
                try:
                    return forward(tokens)
                finally:
                    encoder.layer = "all"

            encoder.forward = forward_kept  # only while this clip encodes: other clips share the same encoder
            try:
                return encode(*args, **kwargs)
            finally:
                if before is None:
                    del encoder.forward
                else:
                    encoder.forward = before
        return run

    clip.encode_from_tokens_scheduled = lean(clip.encode_from_tokens_scheduled)
    clip.encode_from_tokens = lean(clip.encode_from_tokens)
    return len(kept)


def _limit_references(clip: Any, sees: EncoderView) -> Any:
    """Show the text encoder pictures and clips no larger than `sees` says. H3 itself gets them at full size, from the VAE."""
    if not (sees.pictures or sees.clips) or not hasattr(clip, "tokenize"):
        return clip
    import comfy.utils

    def small(pictures: torch.Tensor, long_side: int = sees.pictures) -> torch.Tensor:
        h, w = pictures.shape[1:3]
        size = encoder_size(w, h, long_side)
        if size == (w, h):
            return pictures
        return comfy.utils.common_upscale(pictures[..., :3].movedim(-1, 1), *size, "lanczos", "disabled").movedim(1, -1)

    tokenize = clip.tokenize

    def run(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("minimax_ref_items"):
            kwargs["minimax_ref_items"] = [
                {**item, "data": small(item["data"], sees.clips if item.get("type") == "video" else sees.pictures)}
                if torch.is_tensor(item.get("data")) else item for item in kwargs["minimax_ref_items"]
            ]
        if kwargs.get("images"):
            kwargs["images"] = [small(im) if torch.is_tensor(im) and im.ndim == 4 else im for im in kwargs["images"]]
        return tokenize(*args, **kwargs)

    clip.tokenize = run
    return clip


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
            },
            "optional": {
                "reference_size": (["auto", "512 px", "768 px", "1024 px", "full size"], {"default": "auto", "tooltip": "How large this encoder sees your references. H3 itself always gets them at full size.\n• auto = pictures as large as H3 reads them, which faces need. Clips at 512 px with Plato's Key, and at full size with the 32B\n• Smaller saves a token per 32 x 32 px in every step. A picture at 1376 x 768 costs 1,032 tokens, and 144 at 512 px."}),
            },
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
        reference_size: str = "auto",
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
        if clip_type == "minimax" and speaks_h3(clip_name) and enable_platos_key:
            msg = (
                f"Stock 32B Qwen3-VL detected ({clip_name}), so Plato's Key was skipped "
                f"(turn enable_platos_key OFF to silence this notice)."
            )
            log.warning(f"[Crafty Text Encoder] {msg}")
            return (_limit_references(clip, encoder_view(reference_size, False)), msg)

        if clip_type == "minimax" and _looks_like_9b_qwen(clip_name) and not enable_platos_key:
            msg = (
                f"WARNING: Running Qwen3.5-9B ({clip_name}) for MiniMax H3 WITHOUT Plato's Key! "
                f"Prompt & reference alignment will degrade sharply. Turn enable_platos_key ON."
            )
            log.warning(f"[Crafty Text Encoder] {msg}")
            return (_limit_references(clip, encoder_view(reference_size, False)), msg)

        if not enable_platos_key or not platos_key_file or platos_key_file == "None":
            return (_limit_references(clip, encoder_view(reference_size, False)), f"Loaded {clip_name} (Plato's Key OFF)")

        # 4. Verify Plato's Key node pack & file loudly (check node pack first so error is crystal-clear)
        pk_cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("PlatosKeyPatchCLIP")
        if pk_cls is None:
            raise RuntimeError(
                "[Crafty Text Encoder] Plato's Key is ON, but 'PlatosKeyPatchCLIP' (comfyui-h3-text-encoders) is NOT installed!\n"
                "Install 'ComfyUI-H3-Text-Encoders' (https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) "
                "into ComfyUI/custom_nodes/ and restart ComfyUI.\n"
                "(Or switch to stock Qwen3-VL-32B and set enable_platos_key=False.)"
            )

        pk_path, searched_dirs = _find_clip_projection_file(platos_key_file)
        if not pk_path or not os.path.isfile(pk_path):
            existing_dirs = [d for d in searched_dirs if os.path.isdir(d)] or searched_dirs[:4]
            dirs_txt = "\n  ".join(existing_dirs) if existing_dirs else "ComfyUI/models/clip_projections/"
            raise FileNotFoundError(
                f"[Crafty Text Encoder] Plato's Key is ON, but '{platos_key_file}' was NOT found!\n"
                f"Searched:\n  {dirs_txt}\n"
                f"Place it in ComfyUI/models/clip_projections/{os.path.basename(platos_key_file)}\n"
                f"Download from Hugging Face:\n  {PLATOS_KEY_URL}\n"
                f"(Or set enable_platos_key=False if using stock Qwen3-VL-32B.)"
            )

        # Register the resolved parent folder into folder_paths["clip_projections"] so PlatosKeyPatchCLIP
        # is guaranteed to locate the exact same file even under extra_model_paths / ComfyUI Desktop.
        try:
            pk_parent = os.path.dirname(pk_path)
            if pk_parent and os.path.isdir(pk_parent):
                folder_paths.add_model_folder_path("clip_projections", pk_parent)
        except Exception:
            pass
        pk_key_arg = os.path.basename(pk_path)

        # Call PlatosKeyPatchCLIP cleanly (supports both V3 execute() and V1 FUNCTION signatures)
        kwargs: dict[str, Any] = {
            "clip": clip,
            "key_file": pk_key_arg,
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
        try:
            kept = _only_the_layers_it_reads(out_clip)
        except Exception as exc:  # another version of the key pack. It still works, it only needs more RAM.
            log.warning(f"[Crafty Text Encoder] Plato's Key keeps every hidden layer in RAM ({exc}).")
        else:
            if kept:
                log.info(f"[Crafty Text Encoder] Keeping the {kept} hidden layers that Plato's Key reads, not all of them.")
        _limit_references(out_clip, encoder_view(reference_size, True))
        vis_tag = "Vision Key ON" if enable_vision_key else "Vision Key OFF"
        status = f"Loaded {clip_name} + Plato's Key ({platos_key_file}, {vis_tag}, str={key_strength:.2f})"
        log.info(f"[Crafty Text Encoder] {status}")
        return (out_clip, status)
