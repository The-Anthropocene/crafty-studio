"""CraftyHiResRegen: Optional pure-Crafty latent Hi-Res / detail-polish second pass.

Self-contained native ComfyUI implementation:
- When enabled=False (default), returns (samples,) immediately in 0.000s with zero overhead.
- When enabled=True, spatially upscales ONLY the video latent tensor (preserving NestedTensor
  audio latents completely untouched), rounds latent H/W to even patch dims, and runs ComfyUI's
  native BasicScheduler + BasicGuider + SamplerCustomAdvanced.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
import torch.nn.functional as F

_FALLBACK_SCHEDULERS = [
    "simple",
    "sgm_uniform",
    "karras",
    "exponential",
    "ddim_uniform",
    "beta",
    "normal",
    "linear_quadratic",
    "kl_optimal",
    "beta57",
    "bong_tangent",
]


def _scheduler_choices() -> list[str]:
    """ComfyUI's list, with beta57. Our notes recommend that one for lcm, and it only came with packs like RES4LYF."""
    try:
        from comfy import samplers

        if "beta57" not in samplers.SCHEDULER_HANDLERS:
            samplers.SCHEDULER_HANDLERS["beta57"] = samplers.SchedulerHandler(partial(samplers.beta_scheduler, alpha=0.5, beta=0.7))
            samplers.SCHEDULER_NAMES.append("beta57")
        return list(samplers.SCHEDULER_NAMES)
    except Exception:  # not inside ComfyUI
        return list(_FALLBACK_SCHEDULERS)


def _even_latent_dim(size: int, scale_factor: float) -> int:
    return max(2, int(round((float(size) * float(scale_factor)) / 2.0)) * 2)


def _upscale_spatial_latent(tensor: torch.Tensor, scale_factor: float) -> torch.Tensor:
    """Spatially upscale a 4D (B,C,H,W) or 5D (B,C,T,H,W) video latent via non-ringing bilinear interpolation."""
    if abs(float(scale_factor) - 1.0) < 1e-4:
        return tensor

    orig_dtype = tensor.dtype
    if tensor.ndim == 5:
        b, c, t, h, w = tensor.shape
        new_h = _even_latent_dim(h, scale_factor)
        new_w = _even_latent_dim(w, scale_factor)
        if new_h == h and new_w == w:
            return tensor
        x4 = tensor.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
        up4 = F.interpolate(x4, size=(new_h, new_w), mode="bilinear", align_corners=False)
        return up4.to(orig_dtype).reshape(b, t, c, new_h, new_w).permute(0, 2, 1, 3, 4).contiguous()

    if tensor.ndim == 4:
        _, _, h, w = tensor.shape
        new_h = _even_latent_dim(h, scale_factor)
        new_w = _even_latent_dim(w, scale_factor)
        if new_h == h and new_w == w:
            return tensor
        up = F.interpolate(tensor.float(), size=(new_h, new_w), mode="bilinear", align_corners=False)
        return up.to(orig_dtype).contiguous()

    return tensor


def _unwrap_first(res: Any) -> Any:
    if isinstance(res, (tuple, list)):
        return res[0]
    if hasattr(res, "result"):
        inner = res.result
        return inner[0] if isinstance(inner, (tuple, list)) else inner
    if hasattr(res, "args"):
        args = res.args
        return args[0] if isinstance(args, (tuple, list)) else args
    return res


def _resolve_comfy_node(node_name: str):
    try:
        import nodes as comfy_nodes

        cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(node_name)
        if cls is not None:
            return cls
    except Exception:
        pass
    try:
        import comfy_extras.nodes_custom_sampler as ncs

        cls = getattr(ncs, node_name, None)
        if cls is not None:
            return cls
    except Exception:
        pass
    raise RuntimeError(f"[CraftyHiResRegen] Required ComfyUI native node '{node_name}' is unavailable.")


def _invoke_comfy_node(node_name: str, **kwargs) -> Any:
    cls = _resolve_comfy_node(node_name)
    if hasattr(cls, "execute"):
        res = cls.execute(**kwargs)
    else:
        inst = cls()
        fn = getattr(inst, getattr(cls, "FUNCTION", "execute"))
        res = fn(**kwargs)
    return _unwrap_first(res)


class CraftyHiResRegen:
    """Optional pure-Crafty latent Hi-Res Regen pass (0.000s passthrough when disabled)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        schedulers = _scheduler_choices()
        default_sched = "simple" if "simple" in schedulers else schedulers[0]
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "samples": ("LATENT",),
                "noise": ("NOISE",),
                "sampler": ("SAMPLER",),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When OFF (default), passes samples straight through in 0.000s with zero overhead.",
                    },
                ),
                "target_quality": (
                    ["Original (1.0x)", "1080p", "2K", "Custom Scale"],
                    {
                        "default": "1080p",
                        "tooltip": "Target resolution preset for Hi-Res Regen: Original (1.0x detail polish), 1080p (short-edge 1088px), 2K (short-edge 1440px), or Custom Scale.",
                    },
                ),
                "scale_factor": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 1.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Used only when target_quality is set to 'Custom Scale'.",
                    },
                ),
                "steps": ("INT", {"default": 2, "min": 1, "max": 12, "step": 1}),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05}),
                "scheduler": (schedulers, {"default": default_sched}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "regen"
    CATEGORY = "Crafty/Showrunner"

    def regen(
        self,
        model: Any,
        positive: Any,
        samples: dict[str, Any],
        noise: Any,
        sampler: Any,
        enabled: bool = False,
        target_quality: str = "1080p",
        scale_factor: float = 1.5,
        steps: int = 2,
        denoise: float = 0.35,
        scheduler: str = "simple",
    ) -> tuple[dict[str, Any]]:
        if not enabled:
            return (samples,)

        lat = samples["samples"]
        is_nested = bool(getattr(lat, "is_nested", False) and hasattr(lat, "tensors") and len(lat.tensors) >= 2)
        vid_ref = lat.tensors[0] if is_nested else lat
        short_px = min(int(vid_ref.shape[-2]), int(vid_ref.shape[-1])) * 16 if getattr(vid_ref, "ndim", 0) >= 4 else 768
        if target_quality == "Original (1.0x)":
            scale = 1.0
        elif target_quality == "1080p":
            scale = max(1.0, min(2.0, 1088.0 / max(256.0, float(short_px))))
        elif target_quality == "2K":
            scale = max(1.0, min(2.0, 1440.0 / max(256.0, float(short_px))))
        else:
            scale = max(1.0, min(2.0, float(scale_factor)))

        if is_nested:
            vid_lat = lat.tensors[0]
            aud_lat = lat.tensors[1]
            up_vid = _upscale_spatial_latent(vid_lat, scale)
            import comfy.nested_tensor

            up_lat = comfy.nested_tensor.NestedTensor((up_vid, aud_lat))
            src_shape = tuple(vid_lat.shape)
            dst_shape = tuple(up_vid.shape)
        else:
            up_lat = _upscale_spatial_latent(lat, scale)
            src_shape = tuple(lat.shape)
            dst_shape = tuple(up_lat.shape)

        out_latent = dict(samples)
        out_latent["samples"] = up_lat

        # Keep optional noise_mask spatially aligned if present
        if "noise_mask" in out_latent and out_latent["noise_mask"] is not None:
            mask = out_latent["noise_mask"]
            if getattr(mask, "is_nested", False) and hasattr(mask, "tensors") and len(mask.tensors) >= 2:
                import comfy.nested_tensor

                up_m0 = _upscale_spatial_latent(mask.tensors[0], scale)
                out_latent["noise_mask"] = comfy.nested_tensor.NestedTensor((up_m0, mask.tensors[1]))
            elif isinstance(mask, torch.Tensor) and mask.ndim in (4, 5):
                out_latent["noise_mask"] = _upscale_spatial_latent(mask, scale)

        print(
            f"[CraftyHiResRegen] Running Hi-Res Regen pass: {src_shape} -> {dst_shape} "
            f"(scale={scale:.2f}x, steps={int(steps)}, denoise={float(denoise):.2f}, scheduler={scheduler})"
        )

        sigmas = _invoke_comfy_node(
            "BasicScheduler",
            model=model,
            scheduler=str(scheduler),
            steps=int(steps),
            denoise=float(denoise),
        )
        guider = _invoke_comfy_node(
            "BasicGuider",
            model=model,
            conditioning=positive,
        )
        refined = _invoke_comfy_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=sigmas,
            latent_image=out_latent,
        )
        return (refined,)
