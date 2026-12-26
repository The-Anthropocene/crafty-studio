"""CraftyLoraStacker: Lightweight 6-slot native ComfyUI LoRA stacker (zero overhead on empty slots)."""

from __future__ import annotations

from typing import Any


def _list_loras() -> list[str]:
    try:
        import folder_paths

        return ["None"] + list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ["None"]


def _load_lora(lora_path: str) -> dict[str, Any]:
    """Nothing is kept here: the last two files used to stay in RAM for good, and the Hi-Res one alone has 2.4 GB."""
    import comfy.utils

    return comfy.utils.load_torch_file(lora_path, safe_load=True)


def _lora_has_clip_keys(lora_sd: dict[str, Any], clip: Any) -> bool:
    """Return True only if lora_sd actually matches at least one key in clip's text encoder.
    Prevents calling clip.clone() inside load_lora_for_models for pure-UNET LoRAs (which would
    strip instance-level wrappers such as Plato's Key on Qwen3.5-9B!)."""
    if clip is None or not lora_sd:
        return False
    try:
        import comfy.lora
        import comfy.lora_convert

        clip_keys = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, {})
        if not clip_keys:
            return False
        converted = comfy.lora_convert.convert_lora(lora_sd)
        # This only asks. It would write "lora key not loaded" for every weight of the model as well
        matched = comfy.lora.load_lora(converted, clip_keys, log_missing=False)
        return bool(matched)
    except Exception:
        return False


def _patches(model: Any, clip: Any) -> int:
    return sum(len(p) for part in (model, getattr(clip, "patcher", None)) for p in (getattr(part, "patches", None) or {}).values())


class CraftyLoraStacker:
    """Clean 6-slot LoRA stacker using ComfyUI's native comfy.sd.load_lora_for_models."""

    SLOTS = 6

    @classmethod
    def INPUT_TYPES(cls):
        loras = _list_loras()
        required: dict[str, Any] = {
            "model": ("MODEL",),
        }
        for i in range(1, cls.SLOTS + 1):
            required[f"lora_{i}"] = (loras, {"default": "None"})
            required[f"strength_{i}"] = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})
            required[f"enabled_{i}"] = ("BOOLEAN", {"default": True})
        return {
            "required": required,
            "optional": {
                "clip": ("CLIP",),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply_loras"
    CATEGORY = "Crafty/Showrunner"

    def apply_loras(self, model, clip=None, **kwargs):
        import comfy.sd
        import folder_paths

        cur_model = model
        cur_clip = clip
        applied = []

        for i in range(1, self.SLOTS + 1):
            enabled = bool(kwargs.get(f"enabled_{i}", True))
            name = str(kwargs.get(f"lora_{i}", "None") or "None")
            strength = float(kwargs.get(f"strength_{i}", 1.0))
            if not enabled or name in ("None", "(none)", "") or abs(strength) < 1e-6:
                continue
            lora_path = folder_paths.get_full_path_or_raise("loras", name)
            lora_sd = _load_lora(lora_path)
            before = _patches(cur_model, cur_clip)
            if cur_clip is not None and _lora_has_clip_keys(lora_sd, cur_clip):
                # Preserve any instance-level overrides (e.g. Plato's Key) across clip.clone()
                inst_overrides = {
                    k: v for k, v in getattr(cur_clip, "__dict__", {}).items()
                    if callable(v)
                }
                cur_model, cur_clip = comfy.sd.load_lora_for_models(cur_model, cur_clip, lora_sd, strength, strength)
                for k, v in inst_overrides.items():
                    setattr(cur_clip, k, v)
            else:
                # UNET-only LoRA: pass clip=None so Plato's Key & TE wrappers stay 100% intact!
                cur_model, _ = comfy.sd.load_lora_for_models(cur_model, None, lora_sd, strength, 0.0)
            if _patches(cur_model, cur_clip) == before:
                print(f"[CraftyLoraStacker] Nothing in {name} fits this model, so it changes nothing. Was it made for another one?")
                continue
            applied.append(f"{name}@{strength:.2f}")

        if applied:
            print(f"[CraftyLoraStacker] Applied: {', '.join(applied)}")
        return (cur_model, cur_clip)
