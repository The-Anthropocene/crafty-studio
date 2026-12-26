"""CraftyH3SamplerEngine: Unified, self-contained MiniMax H3 Sampling, Pure Clean Finish,
Open-H3-Regenerate-2K Hi-Res Regen, Attention/VRAM Chunking, Continuity Vault, and AV Decode node.

Encapsulates all internal ComfyUI plumbing (ComfyKitchen Attention, HeadGroupQKV auto/manual
chunking, Sigma Shift, Spark-Attn per-pass routing, Context Windows for long clips, Pass 1A ->
Pass 1B Pure Clean Finish, optional Pass 2 Open-H3-Regenerate-2K with its exact unshifted Euler
schedule, Continuity Vault checkpointing controlled from the Director, and AV VAE Decode) behind
one compact, customizable panel with zero spaghetti wires or hidden subgraphs on the canvas.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.nn.functional as F

from ..adapters.minimax_h3 import _fit_canvas, count_tokens
from .continuity_node import CraftyContinuityVault
from .frame_stream import FramesToDecode
from .h3_pieces import MODES, SMALLEST_START, _Noise, in_tiles, plan, resized_noise, sample_windows, small_start
from .hires_regen import _invoke_comfy_node, _resolve_comfy_node, _scheduler_choices
from .live_preview_node import propagate_live_preview
from .lora_stacker import _list_loras, _load_lora
from .stage_memory import evict_text_encoders_from_ram, memory_line, nothing_left_behind, put_everything_away, without_ram_copies

log = logging.getLogger("CraftyLLMShowrunner")

_FALLBACK_SAMPLERS = [
    "euler", "euler_ancestral", "heun", "dpm_2", "dpmpp_2m", "dpmpp_sde",
    "lcm", "uni_pc", "res_multistep", "deis",
]
_ADD_NOISE = ("lcm", "ancestral", "sde", "ddpm", "seeds", "sa_solver")  # in the name of every sampler that adds new noise as it goes

# Open-H3-Regenerate-2K (NVlabs/Sana open_h3/sigmas.py) unshifted Euler schedules
_OH3_SIGMAS_3 = (0.909375, 0.8571428571428571, 0.6666666666666666, 0.0)
_OH3_SIGMAS_2 = (0.7, 0.49411764705882355, 0.0)
# Its IC version keeps the draft in view as a reference video, and has three steps of its own (Open-H3-Regenerate-2K/IC)
_OH3_SIGMAS_IC = (0.834942, 0.696852, 0.468753, 0.0)
_OH3_TARGETS = {"1080p": (1920, 1088), "2K": (2560, 1440)}

SPARK_HIRES_TOKENS = 75_000  # tokens at once. The pieces of a Hi-Res pass stay below this, so they are read exactly
SPARK_HIRES_STEP1_TOKENS = 110_000  # above this (e.g. 2K Hi-Res Regen), dense step 1 takes 15-20 min on 16 GB; run Spark from step 1

DEFAULT_REGEN_LORA = "open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors"
DEFAULT_REGEN_LORA_URL = (
    "https://huggingface.co/darksidewalker/MiniMaxH3/resolve/main/"
    "lora/open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors"
)


def _oh3_start_sigmas(start: float) -> tuple[float, float, float]:
    """Two unshifted Euler steps from `start` on the official Open-H3-Regenerate-2K two-step shape."""
    s = float(start)
    return (s, s * (_OH3_SIGMAS_2[1] / _OH3_SIGMAS_2[0]), 0.0)


def _is_ic_refiner(lora_name: str) -> bool:
    return "regenerate_2k_ic" in str(lora_name or "").lower().replace("-", "_")


def _is_diffusers_lora(state_dict: dict[str, Any]) -> bool:
    return any(k.startswith("transformer.") or k.startswith("transformer_blocks.") for k in state_dict)


def _sampler_choices() -> list[str]:
    try:
        import comfy.samplers
        names = list(getattr(comfy.samplers, "SAMPLER_NAMES", []) or [])
        if names:
            return names
    except Exception:
        pass
    return list(_FALLBACK_SAMPLERS)


def _regen_lora_choices() -> tuple[list[str], str]:
    """Return LoRA list with DEFAULT_REGEN_LORA always selectable so workflows auto-fill cleanly."""
    loras = list(_list_loras())
    if DEFAULT_REGEN_LORA in loras:
        return loras, DEFAULT_REGEN_LORA
    installed = list(loras)
    loras.append(DEFAULT_REGEN_LORA)
    for name in installed:
        low = name.lower()
        if "open_h3_regenerate" in low and ("comfy" in low or "native" in low):
            return loras, name
    return loras, DEFAULT_REGEN_LORA


_OPTIONAL_PACK_HINTS = {
    "MiniMaxH3HeadGroupQKV": "Optional pack 'ComfyUI-H3-HeadGroupQKV' is not installed. Using standard attention chunking (install it for lower peak VRAM on 12-16 GB GPUs).",
    "MiniMaxH3ContextWindows": "Optional node 'MiniMaxH3ContextWindows' is not installed. Running without sliding context windows.",
    "BlockSparseAttention": "Optional node 'BlockSparseAttention' (Spark-Attn) is not available in this ComfyUI build. Running dense attention.",
    "ModelAttentionBackend": "Optional node 'ModelAttentionBackend' is not available in this ComfyUI build. Using the default attention backend.",
}


def _try_invoke_optional(node_name: str, **kwargs) -> Any | None:
    if not _try_resolve_exists(node_name):
        hint = _OPTIONAL_PACK_HINTS.get(
            node_name,
            f"Optional node '{node_name}' is not installed. Continuing with the standard ComfyUI path.",
        )
        log.info(f"[CraftyH3SamplerEngine] {hint}")
        return None
    try:
        return _invoke_comfy_node(node_name, **kwargs)
    except Exception as exc:
        log.warning(f"[CraftyH3SamplerEngine] Optional node '{node_name}' skipped: {exc}")
        return None


def _patch_model_stack(
    model: Any,
    video_shift: float,
    audio_shift: float,
    use_spark: bool,
    spark_keep: float,
    spark_start: float,
    apply_shift: bool = True,
    attention_backend: str = "comfy kitchen attention",
    headgroup_tuning: str = "auto",
    head_groups: int = 7,
    block_input: str = "release early",
    chunk_feed_forward: bool = True,
    chunk_tokens: int = 4096,
    final_layer: str = "chunked norm (bit-exact)",
    use_context_windows: bool = False,
    context_length: int = 124,
    context_overlap: int = 39,
    sinks: str = "exact_kv_and_rows",
) -> Any:
    m = model

    # 1. ModelAttentionBackend (ComfyKitchen INT8 attention or stock PyTorch attention)
    if attention_backend in ("comfy kitchen attention", "pytorch attention"):
        res_ck = _try_invoke_optional("ModelAttentionBackend", model=m, attention=str(attention_backend))
        if res_ck is not None:
            m = res_ck

    # 2. MiniMaxH3HeadGroupQKV (auto or manual VRAM activation chunking)
    if headgroup_tuning in ("auto", "manual"):
        res_hg = _try_invoke_optional(
            "MiniMaxH3HeadGroupQKV",
            model=m,
            head_groups=max(1, min(56, int(head_groups))),
            block_input=str(block_input),
            chunk_feed_forward=bool(chunk_feed_forward),
            chunk_tokens=max(256, int(chunk_tokens)),
            verify=False,
            final_layer=str(final_layer),
            tuning=str(headgroup_tuning),
        )
        if res_hg is not None:
            m = res_hg

    # 3. MiniMaxH3SigmaShift (exact kwargs: shift_video / shift_audio, Pass 1 only!)
    if apply_shift:
        res_sh = _try_invoke_optional(
            "MiniMaxH3SigmaShift",
            model=m,
            shift_video=float(video_shift),
            shift_audio=float(audio_shift),
        )
        if res_sh is not None:
            m = res_sh

    # 4. BlockSparseAttention (Spark-Attn). `sinks` says what stays 100% exact, see _spark_sinks.
    if use_spark:
        res_sp = _try_invoke_optional(
            "BlockSparseAttention",
            model=m,
            selection={"selection": "spark-attn", "keep_percent": float(spark_keep)},
            start_percent=float(spark_start),
            end_percent=1.0,
            dense_blocks="",
            min_tokens=12288,
            extra_tokens=256,
            sink_conditioning=sinks,
            verbose=False,
        )
        if res_sp is not None:
            m = res_sp

    # 5. Optional MiniMaxH3ContextWindows (for very long clips)
    if use_context_windows:
        clen = max(22, int(context_length))
        # Snap to 17*n + 5
        clen = max(22, int(round((clen - 5) / 17.0)) * 17 + 5)
        cov = max(5, min(clen - 17, int(context_overlap)))
        cov = max(5, int(round((cov - 5) / 17.0)) * 17 + 5)
        res_cw = _try_invoke_optional(
            "MiniMaxH3ContextWindows",
            model=m,
            context_length=clen,
            context_overlap=cov,
            fuse_method="pyramid",
            freenoise=True,
            split_conds_to_windows=False,
            sequential_steps=0,
            carry_frames=5,
        )
        if res_cw is not None:
            m = res_cw

    return m


def _spark_sinks(positive: Any, latent: dict[str, Any]) -> str:
    """What Spark-Attn has to read exactly: the text, the sound and all references, or only the text and the sound.

    Exact references are best for a few pictures, and there they cost little. But everything exact is read by every
    token and reads every token itself. With a reference video as large as the take, that is most of the work, and
    Spark-Attn saves about an eighth of the time. Sparse references bring that back to more than half.
    """
    try:
        info, video = positive[0][1], latent["samples"].tensors[0]
        grid = (video.shape[3] // 2) * (video.shape[4] // 2)
        extra = sum(
            b["latent"].shape[2] * (b["latent_h"] // 2) * (b["latent_w"] // 2)
            for b in info.get("minimax_refs") or [] if b.get("latent") is not None
        ) + sum(k["latent"].shape[2] * grid for k in info.get("minimax_keyframes") or [] if k.get("latent") is not None)
        if extra > video.shape[2] * grid / 4:
            log.info(f"[CraftyH3SamplerEngine] {extra:,} tokens of references: Spark-Attn treats them like the video, and keeps text and sound exact.")
            return "text_and_audio"
    except Exception:  # not a conditioning we know
        pass
    return "exact_kv_and_rows"


def _put_back_held(latent: dict[str, Any], clean: dict[str, Any]) -> dict[str, Any]:
    """`latent` with the held frames of `clean`. After a run that stopped halfway they carry noise like all others, and in a
    saved draft they are from before the Hi-Res pass of the take that they belong to."""
    if clean.get("noise_mask") is None:
        return latent
    import comfy.nested_tensor

    parts = [
        torch.where(mask.to(x.device) < 0.5, done.to(x), x)
        for x, done, mask in zip(latent["samples"].tensors, clean["samples"].tensors, clean["noise_mask"].tensors)
    ]
    return {**latent, "samples": comfy.nested_tensor.NestedTensor(tuple(parts))}


def _for_hires(positive: Any, h: int, w: int, draft: torch.Tensor | None = None, first: torch.Tensor | None = None) -> Any:
    """What the Hi-Res pass reads besides the prompt: the pictures of the cast, and guide frames at its own size. `first` is
    the opening picture of the take in that size.

    Not the reference clips and sounds. The movement is in the draft already, NVIDIA trained this refiner without any
    reference, and one clip can double the work. The IC refiner reads the `draft` itself instead, and nothing else.
    """
    info = positive[0][1]
    refs, guides = info.get("minimax_refs") or [], info.get("minimax_keyframes") or []
    changes: dict[str, Any] = {}
    if draft is not None:
        t, dh, dw = (int(n) for n in draft.shape[2:])
        changes["minimax_refs"] = [{
            "kind": "video", "latent_t": t, "latent_h": dh, "latent_w": dw, "latent": draft, "ref_audio_t": 0, "audio_latent": None,
        }]
    elif any(r.get("kind") != "image" for r in refs):
        changes["minimax_refs"] = [r for r in refs if r.get("kind") == "image"]
    if any(g.get("latent") is not None and tuple(g["latent"].shape[-2:]) != (h, w) for g in guides):
        changes["minimax_keyframes"] = [
            {**g, "latent": first if first is not None and not g["resolved_frame_index"] else _resize_video_latent_if_needed(g["latent"], h, w)}
            if g.get("latent") is not None else g for g in guides
        ]
    if not changes:
        return positive
    import node_helpers

    return node_helpers.conditioning_set_values(positive, changes)


def _spark_after_first_step(model: Any, sigmas: tuple[float, ...], fallback: float) -> float:
    """The start percent at which Spark-Attn takes over from the second step on. NVIDIA runs this refiner that way: its
    first step settles where everything is, and the start percent of a full schedule never falls inside two or three steps."""
    try:
        to_sigma = model.get_model_object("model_sampling").percent_to_sigma
        low, high, between = 0.0, 1.0, (sigmas[0] + sigmas[1]) / 2
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if float(to_sigma(middle)) > between else (low, middle)
        return high
    except Exception:  # not a model that we know
        return fallback


def _compute_regen_target_latent_hw(vid_tensor: torch.Tensor, target_quality: str) -> tuple[int, int]:
    """Compute target latent (H, W) for Open-H3-Regenerate-2K. Original returns exact draft dims."""
    cur_h = int(vid_tensor.shape[-2])
    cur_w = int(vid_tensor.shape[-1])
    if target_quality in ("Original", "Original (1.0x)"):
        return cur_h, cur_w
    px_w, px_h = cur_w * 16, cur_h * 16
    if target_quality in _OH3_TARGETS:
        long_side, short_side = _OH3_TARGETS[target_quality]
        portrait = px_h > px_w
        aspect = max(px_w, px_h) / max(1, min(px_w, px_h))
        if abs(aspect / (long_side / short_side) - 1.0) <= 0.05:
            out_w, out_h = (short_side, long_side) if portrait else (long_side, short_side)
        else:
            sc = short_side / max(1, min(px_w, px_h))
            out_w = max(32, int(round(px_w * sc / 32.0)) * 32)
            out_h = max(32, int(round(px_h * sc / 32.0)) * 32)
        return max(2, out_h // 16), max(2, out_w // 16)
    return cur_h, cur_w


def _pick_learned_h3_upscaler(names: list[str]) -> str | None:
    """Choose the best installed MiniMax H3 learned latent upscaler (supports both bf16 and fp16).
    Prefers 2d_conv_v1 (sharpness tier 1, fast & faithful on 1080p/2K), then 3d_conv_v1, then any H3 upscaler.
    """
    if not names:
        return None
    ranked = [n for n in names if "ltx" not in n.lower()]
    if not ranked:
        return None
    for needle in ("2d_conv_v1", "3d_conv_v1", "h3_latent_upscaler", "minimax_h3"):
        for n in ranked:
            base = n.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if needle in base:
                return n
    return None


def _resize_video_latent_if_needed(vid_tensor: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Only resizes the video latent when target_h/target_w differs from draft.
    - Original returns immediately with zero upscaler load.
    - For 1080p/2K, runs the native MiniMax H3 learned latent upscaler (2d_conv_v1 or 3d_conv_v1,
      bf16 or fp16) via nodes/h3_latent_upscale.py with exact LATENTS_MEAN/STD normalization.
    - If no learned H3 upscaler is installed, falls back to non-ringing BILINEAR interpolation
      (NEVER bicubic: bicubic negative lobes cause ±16px ringing/ghost halos on 24-ch H3 latents!).
    """
    cur_h, cur_w = int(vid_tensor.shape[-2]), int(vid_tensor.shape[-1])
    if target_h == cur_h and target_w == cur_w:
        return vid_tensor

    if vid_tensor.ndim == 5 and int(vid_tensor.shape[1]) == 24 and target_h >= cur_h and target_w >= cur_w:
        try:
            from .h3_latent_upscale import H3LatentUpscaler, upscale_model_names

            chosen = _pick_learned_h3_upscaler(upscale_model_names())
            if chosen:
                try:
                    import comfy.model_management as mm
                    dev = mm.get_torch_device()
                except Exception:
                    dev = vid_tensor.device if vid_tensor.device.type != "cpu" else (
                        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
                    )
                with H3LatentUpscaler(chosen, dev, precision="auto", sharpness=1) as up:
                    log.info(
                        f"[CraftyH3SamplerEngine] Learned H3 latent upscale: {chosen} "
                        f"({cur_w * 16}x{cur_h * 16} -> {target_w * 16}x{target_h * 16})"
                    )
                    return up.upscale(vid_tensor, target_h, target_w)
            else:
                log.warning(
                    f"[CraftyH3SamplerEngine] No MiniMax H3 learned latent upscaler found in models/latent_upscale_models/ "
                    f"(expected minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors or 3d_conv_v1); "
                    f"falling back to bilinear interpolation ({cur_w * 16}x{cur_h * 16} -> {target_w * 16}x{target_h * 16})."
                )
        except Exception as exc:
            log.warning(
                f"[CraftyH3SamplerEngine] Learned H3 latent upscaler failed ({exc}); "
                f"falling back to bilinear interpolation."
            )

    orig_dtype = vid_tensor.dtype
    if vid_tensor.ndim == 5:
        b, c, t, h, w = vid_tensor.shape
        x4 = vid_tensor.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
        up4 = F.interpolate(x4, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return up4.to(orig_dtype).reshape(b, t, c, target_h, target_w).permute(0, 2, 1, 3, 4).contiguous()
    if vid_tensor.ndim == 4:
        return F.interpolate(vid_tensor.float(), size=(target_h, target_w), mode="bilinear", align_corners=False).to(orig_dtype)
    return vid_tensor


def _small_size(latent: dict[str, Any], steps: int, sampler_name: str, denoise: float, context_windows: bool) -> tuple[int, int] | None:
    """The size of Small First Steps in latents. Or None, and a line in the log that says why this take goes without them."""
    video = latent["samples"].tensors[0] if getattr(latent["samples"], "is_nested", False) else None
    h, w = small_start(*video.shape[-2:]) if video is not None else (0, 0)
    why_not = (
        f"{sampler_name} adds new noise in every step" if any(name in sampler_name.lower() for name in _ADD_NOISE)
        else "Denoise is below 1" if denoise < 1
        else "Context Windows are on" if context_windows
        else "the latent has no sound" if video is None
        else f"{w * 16}x{h * 16} is too small to start with" if min(h, w) < SMALLEST_START
        else "there are too few steps" if steps < 1
        else ""
    )
    if why_not:
        log.warning(f"[CraftyH3SamplerEngine] Small First Steps are off for this take: {why_not}.")
        return None
    log.info(f"[CraftyH3SamplerEngine] Small First Steps: {steps} at {w * 16}x{h * 16}, then full size.")
    return h, w


def _first_steps_small(
    model: Any, positive: Any, latent: dict[str, Any], noise: Any, sampler: Any, sigmas: torch.Tensor, size: tuple[int, int],
) -> tuple[Any, dict[str, Any]]:
    """Runs the steps of `sigmas` at `size`. Returns the noise and the latent that the next step starts from, at full size.

    The first steps settle who stands where and how things move. After half of all steps at shift 12 the picture is still
    92% noise. So plain interpolation is enough: what an upscaler adds would drown in it, and H3 can stay on the card.
    Both sizes share one noise. With two, the author of ComfyUI-Sol-Sampler saw ghosts and wrong references.
    """
    from comfy.nested_tensor import NestedTensor

    def resized(x: torch.Tensor, h: int, w: int, mode: str) -> torch.Tensor:
        return F.interpolate(x.float(), size=(x.shape[2], h, w), mode=mode)

    video, sound = latent["samples"].tensors[:2]
    fine, sound_noise = noise.generate_noise(latent).tensors[:2]
    coarse = resized_noise(fine, *size)
    small = {**latent, "samples": NestedTensor((resized(video, *size, "area"), sound))}
    if latent.get("noise_mask") is not None:
        mask, sound_mask = latent["noise_mask"].tensors[:2]
        small["noise_mask"] = NestedTensor((resized(mask, *size, "nearest"), sound_mask))
    guides = positive[0][1].get("minimax_keyframes")
    if guides:
        import node_helpers

        guides = [{**g, "latent": resized(g["latent"], *size, "area")} if g.get("latent") is not None else g for g in guides]
        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": guides})

    done = _resolve_comfy_node("SamplerCustomAdvanced").execute(
        noise=_Noise(noise.seed, NestedTensor((coarse, sound_noise))), guider=_invoke_comfy_node("BasicGuider", model=model, conditioning=positive),
        sampler=sampler, sigmas=sigmas, latent_image=small,
    )
    now, clean = (out["samples"].tensors for out in getattr(done, "result", done))  # with its noise, and as H3 sees it without
    picture, left = clean[0].to(fine), float(sigmas[-1])
    moved = (now[0].to(fine) - picture) * (1 - left) / left - coarse  # the steps have changed the noise a little, too
    going_on = {**latent, "samples": NestedTensor((resized(picture, *video.shape[-2:], "trilinear"), now[1].to(fine)))}
    # The sound has only one size and still carries its noise. It gets no new one, and just goes on
    noise = _Noise(noise.seed, NestedTensor((fine + resized_noise(moved, *video.shape[-2:]), torch.zeros_like(sound_noise))))
    return noise, _put_back_held(going_on, latent)


class CraftyH3SamplerEngine:
    """Unified H3 Engine: Main Pass + Pure Clean Finish + Open-H3-Regenerate-2K + Advanced Chunking + AV Decode."""

    CATEGORY = "Crafty/Showrunner"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "clip_id")
    FUNCTION = "run_engine"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        samplers = _sampler_choices()
        schedulers = _scheduler_choices()
        loras, def_regen_lora = _regen_lora_choices()
        def_sampler = "euler" if "euler" in samplers else samplers[0]
        def_sched = "simple" if "simple" in schedulers else schedulers[0]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Main Pass 1 diffusion model (after LoRA Stacker & Live Step Preview)."}),
                "positive": ("CONDITIONING", {"tooltip": "Positive H3 conditioning from Crafty Showrunner Director."}),
                "latent": ("LATENT", {"tooltip": "Initial packed video+audio latent from Crafty Showrunner Director."}),
                "video_vae": ("VAE", {"tooltip": "MiniMax H3 Video VAE (Sol INT8 ConvRot or FP16) used to decode video frames."}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 Audio VAE (FP32) used to decode synchronized audio."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "forceInput": True, "tooltip": "Sampling seed from Crafty Seed Control."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 60, "step": 1, "tooltip": "Total Pass 1 steps.\n• 8 steps = TriPRISM / LightX2V Turbo-Fusion 8-step sweet spot\n• 5–6 steps = SenseNova / LCM Turbo\n• 25–30 steps = non-turbo base models without a Turbo LoRA"}),
                "sampler_name": (samplers, {"default": def_sampler, "tooltip": "Sampling algorithm for Pass 1.\n• euler = best for TriPRISM & LightX2V Turbo-Fusion\n• lcm = best for SenseNova / fast 4–6 step LCM recipes\n• res_multistep = smooth motion for non-turbo base runs"}),
                "scheduler": (schedulers, {"default": def_sched, "tooltip": "Noise schedule for Pass 1.\n• simple = recommended default for TriPRISM & Turbo-Fusion\n• beta57 = recommended pair for lcm / SenseNova"}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Pass 1 denoise strength. Keep at 1.0 for fresh generation and Continuity takes."}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 30.0, "step": 0.5, "tooltip": "MiniMax H3 video flow shift.\n• 12.0 = official sweet spot for Turbo-Fusion & TriPRISM (crisp motion + structure)\n• Lower (7–9) = softer motion; higher (14–16) = stiffer layout lock"}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 15.0, "step": 0.5, "tooltip": "MiniMax H3 audio flow shift.\n• 3.0 = official recommendation for natural voice & ambient sync (up to 6.0 for punchier foley)"}),
                "spark_mode": (["Auto", "Pass 1 Only", "Both Passes", "Pass 2 (Regen) Only", "Off"], {"default": "Auto", "tooltip": "Spark-Attn reads the most important part of a long video exactly and the rest as summaries. Prompt and sound always stay exact.\n• Auto = on in Pass 1. The pieces of the Hi-Res pass are small enough to read exactly. With Hi-Res Pieces off it goes on there too, from the second step\n• Pass 1 Only = the Hi-Res pass stays exact whatever its size\n• Both Passes = also in the Hi-Res pass. About a quarter faster there, and a little softer\n• Off = exact everywhere, and the slowest"}),
                "spark_keep_percent": ("FLOAT", {"default": 25.0, "min": 5.0, "max": 95.0, "step": 1.0, "tooltip": "How much Spark-Attn reads exactly.\n• 25% = the default. Its authors measured 8-step H3 Turbo at 20%: twice as fast, and close to exact\n• 35–50% = closer still, if you see shimmer.\nStraight faint lines every 128 px on skin are not from here but from the Sol VAE."}),
                "spark_start_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "When Spark-Attn starts in Pass 1. 0.2 keeps the first 2 of 8 steps exact, as its authors do: that is where framing and people are settled. In the Hi-Res pass the first step is exact too, up to 110,000 tokens at once."}),
                "pure_clean_finish": ("BOOLEAN", {"default": False, "tooltip": "Opt-in: splits Pass 1 so the final N steps run on the Clean Base model (0 LoRAs).\n• Best with euler + simple on a baked-turbo checkpoint + style LoRAs.\n• Keep OFF if you run a Turbo LoRA in the stacker or use lcm (auto-skipped on lcm)."}),
                "pure_finish_steps": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1, "tooltip": "How many of the last steps run without your LoRAs. It is more than it sounds: at shift 12 the last 2 of 8 steps go from 80% noise to none, so faces and textures form there.\n• 2 = tames a style LoRA that looks burnt\n• 1 = lighter. For a character LoRA use 1, or leave Pure Clean Finish off."}),
                "enable_hires_regen": ("BOOLEAN", {"default": False, "tooltip": "Enable Pass 2 Open-H3-Regenerate-2K (exact unshifted 2-step Euler schedule with your Regen LoRA).\n• 0.000s instant bypass when OFF.\n• Original audio passes through completely untouched."}),
                "regen_target": (["Original", "1080p", "2K"], {"default": "Original", "tooltip": "Output target for Open-H3-Regenerate-2K.\n• Original = pure Regen at draft resolution (zero latent upscaling!)\n• 1080p / 2K = resizes video latent to 1920x1088 / 2560x1440 before Regen."}),
                "regen_clean_finish": ("BOOLEAN", {"default": True, "tooltip": "ON (recommended): runs Open-H3-Regenerate-2K on the Clean Base model (0 Pass-1 LoRAs) + Regen LoRA only.\nOFF: keeps Pass-1 LoRAs active during Regen."}),
                "regen_refiner_lora": (loras, {"default": def_regen_lora, "tooltip": "The refiner, in ComfyUI/models/loras/. Native H3 keys, not Diffusers.\n• open_h3_regenerate_2k_… = the default\n• …regenerate_2k_ic_… = NVIDIA's newer one, made to hold faces, lip sync and lettering. It reads your draft as a reference, so it takes longer. Use strength 1.0. Experimental here.\nA Turbo LoRA is not a refiner."}),
                "regen_lora_strength": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Strength of the refiner LoRA.\n• 0.50 = for a checkpoint with a Turbo built in. This LoRA brings a second Turbo and a sharpener, and both at full strength look harsh\n• 1.00 = for a plain checkpoint, and for the IC refiner"}),
                "regen_refine_start": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 0.9094, "step": 0.01, "tooltip": "How much noise goes back on the draft before it is refined.\n• 0.55 = stays close to the draft, 2 steps\n• 0.70 = NVIDIA's own 2 steps: more new detail, try it for 2K\n• 0.9094 = NVIDIA's 3 steps: the finest texture, and the most freedom to change things\n• 0.0 = the end of the 3-step schedule, see Refine Strength\nThe IC refiner always runs its own 3 steps."}),
                "regen_refine_strength": ("FLOAT", {"default": 0.42, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Fallback 3-step schedule tail denoise (only used when Refine Start = 0.0; ignored when Refine Start > 0). Set 0.0 with Refine Start = 0.0 to skip diffusion."}),
                "attention_backend": (["comfy kitchen attention", "pytorch attention"], {"default": "comfy kitchen attention", "tooltip": "Dense attention kernel.\n• comfy kitchen attention = fast quantized INT8 attention (recommended for RTX 30/40/50)\n• pytorch attention = stock PyTorch SDPA"}),
                "headgroup_tuning": (["auto", "manual", "off"], {"default": "auto", "tooltip": "MiniMaxH3HeadGroupQKV activation VRAM chunking.\n• auto = automatically picks fastest head groups & chunk size that fit your GPU VRAM\n• manual = uses the Head Groups, Block Input, Chunk Tokens, and Final Layer dials below\n• off = disables HeadGroupQKV patching"}),
                "head_groups": ("INT", {"default": 7, "min": 1, "max": 56, "step": 1, "tooltip": "Manual HeadGroupQKV head groups (divisors of 56: 2, 4, 7, 8, 14, 28, 56). Lower = faster, higher = less VRAM. Used when Tuning = manual."}),
                "block_input": (["release early", "recompute (lowest VRAM)", "keep (stock)"], {"default": "release early", "tooltip": "Manual HeadGroupQKV attention input handling. Used when Tuning = manual."}),
                "chunk_feed_forward": ("BOOLEAN", {"default": True, "tooltip": "Run block feed-forward MLP per token chunk to save peak VRAM. Used when Tuning = manual."}),
                "chunk_tokens": ("INT", {"default": 4096, "min": 256, "max": 262144, "step": 256, "tooltip": "Token rows per chunk for HeadGroupQKV (~0.38 GB at 4096). Used when Tuning = manual."}),
                "final_layer": (["chunked norm (bit-exact)", "chunked norm + head (lowest VRAM)", "stock"], {"default": "chunked norm (bit-exact)", "tooltip": "Output layer chunking mode after the last DiT block. Used when Tuning = manual."}),
                "context_windows": (["Off", "Auto (>10s)", "On"], {"default": "Off", "tooltip": "MiniMaxH3ContextWindows sliding temporal windows for very long clips.\n• Off = full-clip attention (best for <=10s)\n• Auto (>10s) = automatically engages on clips longer than ~10 seconds\n• On = always active using Context Length & Overlap below"}),
                "context_length": ("INT", {"default": 124, "min": 22, "max": 16384, "step": 17, "tooltip": "Context window length in video frames (17*n + 5; e.g. 124f = ~5.2s, 141f = ~5.9s)."}),
                "context_overlap": ("INT", {"default": 39, "min": 5, "max": 1024, "step": 17, "tooltip": "Overlap between adjacent context windows in frames (17*n + 5; e.g. 22f or 39f)."}),
            },
            "optional": {
                "clean_model": ("MODEL", {"tooltip": "Connect directly from Diffusion Model loader (before LoRAs) to power Pure Clean Finish & Regen Clean Finish."}),
                "continuity_ctx": ("CRAFTY_CONTINUITY_CTX", {"tooltip": "Continuity context from Crafty Showrunner Director (carries Session ID, Save Take toggle, and overlap trim info)."}),
                "evict_te_from_ram": ("BOOLEAN", {"default": True, "tooltip": "Drop the text encoder from RAM before sampling starts: 18 GB for Qwen3-VL-32B, 9 GB for Qwen3.5-9B. The next prompt reads it from disk again, in a few seconds.\nTurn it off only on a PC with 64 GB of RAM or more."}),
                "regen_pieces": (MODES, {"default": MODES[0], "tooltip": "How the Hi-Res pass is cut, so that no piece is bigger than the draft was. In one go, 8 s in 2K are 205,000 tokens. The model does not fit next to that, and Windows starts paging.\n• Auto = 1080p in one picture, 2K in 4 tiles that are blended in every step. Long clips run in windows that start on the last 22 finished frames\n• Whole picture = never cuts the picture, only the time. Try it when a face sits right in the middle in 2K\n• Off = everything at once. For 24 GB of VRAM and more"}),
                "small_first_steps": ("INT", {"default": 0, "min": 0, "max": 59, "step": 1, "tooltip": "How many of the first steps of Pass 1 run small: at 864x480 for 1376x768. They only settle who stands where and how things move. Faces and textures come later, at full size.\n• 0 = off\n• 4 of 8 = about 40% less time for the draft. That is calculated, not measured\n• More than half = faces and textures get soft\nCompare with 0 before you use it for small faces in a wide shot, dark scenes or fast action. It stays off by itself with lcm and other samplers that add noise, with Denoise below 1, with Context Windows, and when the short side is under about 600 px."}),
            },
        }

    def run_engine(
        self,
        model: Any,
        positive: Any,
        latent: dict[str, Any],
        video_vae: Any,
        audio_vae: Any,
        seed: int,
        steps: int = 8,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        denoise: float = 1.0,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        spark_mode: str = "Auto",
        spark_keep_percent: float = 25.0,
        spark_start_percent: float = 0.2,
        pure_clean_finish: bool = False,
        pure_finish_steps: int = 2,
        enable_hires_regen: bool = False,
        regen_target: str = "Original",
        regen_clean_finish: bool = True,
        regen_refiner_lora: str = DEFAULT_REGEN_LORA,
        regen_lora_strength: float = 0.50,
        regen_refine_start: float = 0.55,
        regen_refine_strength: float = 0.42,
        attention_backend: str = "comfy kitchen attention",
        headgroup_tuning: str = "auto",
        head_groups: int = 7,
        block_input: str = "release early",
        chunk_feed_forward: bool = True,
        chunk_tokens: int = 4096,
        final_layer: str = "chunked norm (bit-exact)",
        context_windows: str = "Off",
        context_length: int = 124,
        context_overlap: int = 39,
        clean_model: Any = None,
        continuity_ctx: dict[str, Any] | None = None,
        evict_te_from_ram: bool = True,
        regen_pieces: str = MODES[0],
        small_first_steps: int = 0,
    ):
        put_everything_away()  # the text encoder, and the VAEs that read the references
        if evict_te_from_ram:
            evict_text_encoders_from_ram()

        # Determine whether Context Windows should engage
        use_ctx_win = False
        if context_windows == "On":
            use_ctx_win = True
        elif context_windows == "Auto (>10s)":
            lat_s = latent.get("samples")
            vid_t = lat_s.tensors[0] if (getattr(lat_s, "is_nested", False) and hasattr(lat_s, "tensors")) else lat_s
            if isinstance(vid_t, torch.Tensor) and vid_t.ndim == 5 and int(vid_t.shape[2]) > 72:
                use_ctx_win = True

        stack = dict(
            attention_backend=attention_backend,
            headgroup_tuning=headgroup_tuning,
            head_groups=head_groups,
            block_input=block_input,
            chunk_feed_forward=chunk_feed_forward,
            chunk_tokens=chunk_tokens,
            final_layer=final_layer,
            use_context_windows=use_ctx_win,
            context_length=context_length,
            context_overlap=context_overlap,
        )
        ctx = continuity_ctx or {}
        vault = CraftyContinuityVault() if continuity_ctx is not None else None
        save_take = bool(ctx.get("save_checkpoint", True))
        clip_id = str(ctx.get("draft_clip_id") or "")
        draft: torch.Tensor | None = None  # the video before the Hi-Res pass, to do that pass again, or for the next take to go on from

        if ctx.get("stills"):
            pictures = self._stills(
                int(ctx["stills"]), model, positive, latent, int(seed), stack, video_vae, steps=int(steps), sampler_name=str(sampler_name),
                scheduler=str(scheduler), denoise=float(denoise), shifts=(float(video_shift), float(audio_shift)),
            )
            return {"ui": {}, "result": (pictures, {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}, "")}

        # Each stage is a method of its own: what it loaded is gone when it returns.
        with nothing_left_behind(), without_ram_copies():
            if clip_id and vault is not None:
                cur_lat = _put_back_held(vault.saved_draft(latent, ctx, clip_id), latent)
                save_take = save_take and bool(enable_hires_regen)  # nothing new to save otherwise
            else:
                memory_line("Before the draft")
                cur_lat = self._draft(
                    model, clean_model, positive, latent, int(seed), stack, steps=int(steps), sampler_name=str(sampler_name),
                    scheduler=str(scheduler), denoise=float(denoise), shifts=(float(video_shift), float(audio_shift)),
                    spark=spark_mode in ("Auto", "Both Passes", "Pass 1 Only"), spark_keep=float(spark_keep_percent),
                    spark_start=float(spark_start_percent), finish_steps=int(pure_finish_steps) if pure_clean_finish else 0,
                    small_steps=int(small_first_steps),
                )
            put_everything_away()
            if enable_hires_regen:
                if vault is not None and save_take and not clip_id:
                    clip_id = vault.save(cur_lat, ctx)
                    log.info(f"[CraftyH3SamplerEngine] The draft is saved as {clip_id}. Stopping the Hi-Res pass loses nothing.")
                memory_line("Before the Hi-Res pass")
                cur_lat, draft = self._hires(
                    model, clean_model if clean_model is not None else model, positive, latent, cur_lat, int(seed) + 1, stack, ctx,
                    target=str(regen_target), pieces=str(regen_pieces), clean=bool(regen_clean_finish), lora=str(regen_refiner_lora or ""),
                    lora_strength=float(regen_lora_strength), start=float(regen_refine_start), strength=float(regen_refine_strength),
                    shifts=(float(video_shift), float(audio_shift)), spark_mode=str(spark_mode), spark_keep=float(spark_keep_percent),
                    spark_start=float(spark_start_percent), video_vae=video_vae,
                )
                put_everything_away()
        memory_line("Before the decode")

        # ── Continuity Vault (controlled from Director's Save Take toggle) + AV Decode ──
        if vault is not None and save_take:
            clip_id = vault.save(cur_lat, ctx, draft, "" if ctx.get("new_clip") else clip_id)

        cur_lat.pop("noise_mask", None)
        sep_cls = _resolve_comfy_node("LTXVSeparateAVLatent")
        if hasattr(sep_cls, "execute"):
            sep_res = sep_cls.execute(av_latent=cur_lat)
        else:
            sep_inst = sep_cls()
            sep_res = getattr(sep_inst, getattr(sep_cls, "FUNCTION", "separate"))(av_latent=cur_lat)
        if hasattr(sep_res, "result"):
            sep_res = sep_res.result
        elif hasattr(sep_res, "args"):
            sep_res = sep_res.args
        vid_lat, aud_lat = sep_res[0], sep_res[1]

        # Not with ComfyUI's node: it turns a take with one loud moment down as a whole, and then the level jumps where takes meet
        rate = getattr(audio_vae, "audio_sample_rate_output", audio_vae.audio_sample_rate)
        audio = {"waveform": audio_vae.decode(aud_lat["samples"]).movedim(-1, 1), "sample_rate": rate}
        images = FramesToDecode.of(vid_lat["samples"], video_vae, lambda: _decode_all(vid_lat, video_vae))
        return {
            "ui": {"crafty_clip_id": [clip_id] if clip_id else []},
            "result": (images, audio, clip_id),
        }

    def _stills(
        self, count: int, model: Any, positive: Any, latent: dict[str, Any], seed: int, stack: dict[str, Any], video_vae: Any, *,
        steps: int, sampler_name: str, scheduler: str, denoise: float, shifts: tuple[float, float],
    ) -> torch.Tensor:
        """Single pictures to choose from, each with the next seed. One has only a few thousand tokens, so the model is loaded
        once for all of them, reads everything exactly, and does not change places with the one for the clean finish."""
        made = []
        with nothing_left_behind(), without_ram_copies():
            memory_line(f"Before {count} stills")
            m = _patch_model_stack(model, *shifts, False, 1.0, 0.0, apply_shift=True, **{**stack, "use_context_windows": False})
            sigmas = _invoke_comfy_node("BasicScheduler", model=m, scheduler=scheduler, steps=max(1, steps), denoise=denoise)
            sampler = _invoke_comfy_node("KSamplerSelect", sampler_name=sampler_name)
            for i in range(count):
                seen = propagate_live_preview(model, m, pass_label=f"Still {i + 1} of {count}", step_offset=i * steps, total_override=count * steps)
                out = _invoke_comfy_node(
                    "SamplerCustomAdvanced", noise=_invoke_comfy_node("RandomNoise", noise_seed=seed + i),
                    guider=_invoke_comfy_node("BasicGuider", model=seen, conditioning=positive), sampler=sampler, sigmas=sigmas, latent_image=latent,
                )
                made.append(out["samples"].tensors[0].cpu())
            put_everything_away()
        return torch.cat([_decode_all({"samples": still}, video_vae) for still in made])

    def _draft(
        self, model: Any, clean_model: Any, positive: Any, latent: dict[str, Any], seed: int, stack: dict[str, Any], *, steps: int,
        sampler_name: str, scheduler: str, denoise: float, shifts: tuple[float, float], spark: bool, spark_keep: float, spark_start: float,
        finish_steps: int, small_steps: int,
    ) -> dict[str, Any]:
        """Pass 1. Its first `small_steps` steps can run small, and its last `finish_steps` steps on the model without LoRAs."""
        patch = {**stack, "sinks": _spark_sinks(positive, latent)}
        p1_lora_model = _patch_model_stack(model, *shifts, spark, spark_keep, spark_start, apply_shift=True, **patch)

        noise = _invoke_comfy_node("RandomNoise", noise_seed=seed)
        sampler = _invoke_comfy_node("KSamplerSelect", sampler_name=sampler_name)
        full_sigmas = _invoke_comfy_node(
            "BasicScheduler",
            model=p1_lora_model,
            scheduler=scheduler,
            steps=max(1, steps),
            denoise=denoise,
        )

        is_stochastic_lcm = sampler_name.lower() == "lcm"
        if finish_steps and is_stochastic_lcm:
            log.warning(
                "[CraftyH3SamplerEngine] Pure Clean Finish skipped for sampler='lcm' "
                "(splitting stochastic LCM across DisableNoise causes ghosting/shimmer)."
            )
        do_split = (
            finish_steps > 0
            and not is_stochastic_lcm
            and clean_model is not None
            and steps > finish_steps
            and isinstance(full_sigmas, torch.Tensor)
            and full_sigmas.numel() > finish_steps + 1
        )
        done, start = 0, latent
        if small_steps > 0:
            count = min(small_steps, full_sigmas.numel() - 2 - finish_steps)
            size = _small_size(latent, count, sampler_name, denoise, stack["use_context_windows"])
            if size:
                p1_small = propagate_live_preview(model, p1_lora_model, pass_label="Pass 1", step_offset=0, total_override=steps)
                noise, start = _first_steps_small(p1_small, positive, latent, noise, sampler, full_sigmas[: count + 1], size)
                done = count

        if not do_split:
            p1_single = propagate_live_preview(model, p1_lora_model, pass_label="Pass 1", step_offset=done, total_override=steps)
            return _invoke_comfy_node(
                "SamplerCustomAdvanced",
                noise=noise,
                guider=_invoke_comfy_node("BasicGuider", model=p1_single, conditioning=positive),
                sampler=sampler,
                sigmas=full_sigmas[done:],
                latent_image=start,
            )

        split_idx = steps - finish_steps
        p1a_model = propagate_live_preview(model, p1_lora_model, pass_label="Pass 1", step_offset=done, total_override=steps)
        mid_lat = _invoke_comfy_node(
            "SamplerCustomAdvanced",
            noise=noise,
            guider=_invoke_comfy_node("BasicGuider", model=p1a_model, conditioning=positive),
            sampler=sampler,
            sigmas=full_sigmas[done : split_idx + 1],
            latent_image=start,
        )
        p1_clean_model = _patch_model_stack(clean_model, *shifts, spark, spark_keep, spark_start, apply_shift=True, **patch)
        p1_clean_model = propagate_live_preview(model, p1_clean_model, pass_label="Pure Clean Finish", step_offset=split_idx, total_override=steps)
        return _invoke_comfy_node(
            "SamplerCustomAdvanced",
            noise=_invoke_comfy_node("DisableNoise") if _try_resolve_exists("DisableNoise") else noise,
            guider=_invoke_comfy_node("BasicGuider", model=p1_clean_model, conditioning=positive),
            sampler=sampler,
            sigmas=full_sigmas[split_idx:],
            latent_image=_put_back_held(mid_lat, latent),
        )

    def _hires(
        self, model: Any, clean_model: Any, positive: Any, first_latent: dict[str, Any], cur_lat: dict[str, Any], seed: int,
        stack: dict[str, Any], ctx: dict[str, Any], *, target: str, pieces: str, clean: bool, lora: str, lora_strength: float, start: float,
        strength: float, shifts: tuple[float, float], spark_mode: str, spark_keep: float, spark_start: float, video_vae: Any = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        """Pass 2: Open-H3-Regenerate-2K with its own unshifted Euler schedule. Returns the refined latent, and the video before."""
        import comfy.nested_tensor
        import comfy.sd
        import folder_paths

        lat_obj = cur_lat["samples"]
        is_nested = bool(getattr(lat_obj, "is_nested", False) and hasattr(lat_obj, "tensors") and len(lat_obj.tensors) >= 2)
        vid_in = lat_obj.tensors[0] if is_nested else lat_obj
        orig_aud = lat_obj.tensors[1].clone() if is_nested else None
        tgt_h, tgt_w = _compute_regen_target_latent_hw(vid_in, target)
        vid_up = _resize_video_latent_if_needed(vid_in, tgt_h, tgt_w)
        at_start, at_end = ctx.get("held") or (0, 0)  # latent frames of the takes beside this one, which stay as they are
        larger = (tgt_h, tgt_w) != tuple(vid_in.shape[-2:])
        if larger:
            # Those takes at this size, so that the join is exact here too. Frames that were only enlarged need the pass like the rest.
            at_start, at_end = (
                n if n and finished is not None and tuple(finished.shape[2:]) == (n, tgt_h, tgt_w) else 0
                for n, finished in zip((at_start, at_end), ctx.get("refined") or (None, None))
            )
            if at_start or at_end:
                vid_up = vid_up.clone()
                if at_start:
                    vid_up[:, :, :at_start] = ctx["refined"][0].to(vid_up)
                if at_end:
                    vid_up[:, :, -at_end:] = ctx["refined"][1].to(vid_up)

        up_lat = dict(cur_lat)
        if is_nested:
            up_lat["samples"] = comfy.nested_tensor.NestedTensor((vid_up, *lat_obj.tensors[1:]))
            # Freeze audio stream completely during Pass 2 video refinement (matches DaSiWa / Open-H3-Regenerate-2K)
            vid_mask = torch.ones_like(vid_up)
            vid_mask[:, :, :at_start] = 0
            vid_mask[:, :, vid_mask.shape[2] - at_end:] = 0
            aud_masks = tuple(torch.zeros_like(t) for t in lat_obj.tensors[1:])
            up_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((vid_mask, *aud_masks))
        else:
            up_lat["samples"] = vid_up

        ic = _is_ic_refiner(lora) and lora_strength > 1e-4
        if ic:
            sigma_vals = _OH3_SIGMAS_IC
        elif 0.0 < start < _OH3_SIGMAS_3[0]:
            sigma_vals = _oh3_start_sigmas(start)
        elif start <= 0.0:
            if strength <= 0.0:
                sigma_vals = ()
            elif strength < 1.0:
                try:
                    from comfy_extras.nodes_custom_sampler import SplitSigmasDenoise
                    split_res = SplitSigmasDenoise.execute(torch.tensor(_OH3_SIGMAS_3, dtype=torch.float64), strength)
                    sigma_vals = tuple(float(x) for x in split_res[1].tolist())
                except Exception:
                    sigma_vals = _OH3_SIGMAS_3
            else:
                sigma_vals = _OH3_SIGMAS_3
        else:
            sigma_vals = _OH3_SIGMAS_3

        if len(sigma_vals) < 2:
            up_lat.pop("noise_mask", None)
            return up_lat, vid_in if larger else None  # nothing was done to it

        first = None  # the picture that the take starts with, as sharp as this pass can use it
        if larger and ctx.get("opening") is not None:
            first = video_vae.encode(_fit_canvas(ctx["opening"], tgt_w * 16, tgt_h * 16))
            put_everything_away()

        p2_base = clean_model if clean else model
        if lora not in ("None", "(none)", "") and lora_strength > 1e-4:
            lp = folder_paths.get_full_path("loras", lora)
            if not lp or not os.path.isfile(lp):
                raise FileNotFoundError(
                    f"[Crafty H3 Engine] Hi-Res Regen is ON, but Regen LoRA '{lora}' was NOT found!\n"
                    f"Place it in: ComfyUI/models/loras/{lora}\n"
                    f"Download (2.35 GB):\n  {DEFAULT_REGEN_LORA_URL}\n"
                    f"(Or set Regen LoRA to 'None' / turn Hi-Res Regen OFF.)"
                )
            lsd = _load_lora(lp)
            if _is_diffusers_lora(lsd):
                raise ValueError(
                    f"[Crafty H3 Engine] Regen LoRA '{lora}' has Diffusers keys! "
                    f"Use the native ComfyUI H3 conversion ({DEFAULT_REGEN_LORA})."
                )
            p2_base, _ = comfy.sd.load_lora_for_models(p2_base, None, lsd, lora_strength, 0.0)
            del lsd

        if ic and lora_strength < 0.95:
            log.warning(f"[CraftyH3SamplerEngine] The IC refiner was trained at strength 1.0, and this pass uses {lora_strength:.2f}.")
        p2_positive = _for_hires(positive, tgt_h, tgt_w, vid_in if ic else None, first)

        t = int(vid_up.shape[2])
        try:
            count = count_tokens(p2_positive, up_lat)
            from_draft = count["references"] if ic else 0
            cut = plan(
                pieces if is_nested else "Off", t, tgt_h, tgt_w, sum(count_tokens(positive, first_latent).values()),
                other_tokens=sum(count.values()) - count["video"] - from_draft, draft_per_frame=from_draft // t,
            )
        except Exception:  # not a conditioning that we know
            cut = plan("Off", t, tgt_h, tgt_w, 0)
        in_pieces = len(cut.tiles) > 1 or len(cut.windows) > 1

        use_spark = spark_mode in ("Both Passes", "Pass 2 (Regen) Only") or (spark_mode == "Auto" and cut.tokens > SPARK_HIRES_TOKENS)
        if use_spark and cut.tokens > SPARK_HIRES_STEP1_TOKENS:
            from_step = 0.0
            log.info(
                f"[CraftyH3SamplerEngine] Hi-Res pass is {cut.tokens:,} tokens at once (>{SPARK_HIRES_STEP1_TOKENS:,}): "
                f"engaging Spark-Attn from Step 1 to avoid multi-minute dense attention stall."
            )
        else:
            from_step = _spark_after_first_step(p2_base, sigma_vals, spark_start)
        # Unshifted model stack (apply_shift=False: Open-H3-Regenerate-2K sigmas are already unshifted!)
        p2_model = _patch_model_stack(
            p2_base, *shifts, use_spark, spark_keep, from_step, apply_shift=False,
            **{**stack, "sinks": _spark_sinks(p2_positive, up_lat), "use_context_windows": stack["use_context_windows"] and not in_pieces},
        )
        p2_model = in_tiles(p2_model, cut.tiles)
        log.info(
            f"[CraftyH3SamplerEngine] Open-H3-Regenerate-2K{'-IC' if ic else ''}: target={target} ({tgt_w * 16}x{tgt_h * 16}) as {cut}. "
            f"clean_finish={clean}, spark={use_spark}, lora={lora}@{lora_strength:.2f}, "
            f"unshifted euler sigmas={[round(x, 4) for x in sigma_vals]}"
        )
        sigmas, n = torch.tensor(sigma_vals, dtype=torch.float32), len(sigma_vals) - 1
        sampler = _invoke_comfy_node("KSamplerSelect", sampler_name="euler")

        def sample(number: int, conditioning: Any, noise: Any, part: dict[str, Any]) -> dict[str, Any]:
            seen = propagate_live_preview(
                model, p2_model, pass_label="Hi-Res Regen" + (f" part {number + 1} of {len(cut.windows)}" if len(cut.windows) > 1 else ""),
                step_offset=number * n, total_override=n * len(cut.windows), forwards=len(cut.tiles),
            )
            return _invoke_comfy_node(
                "SamplerCustomAdvanced", noise=noise, guider=_invoke_comfy_node("BasicGuider", model=seen, conditioning=conditioning),
                sampler=sampler, sigmas=sigmas, latent_image=part,
            )

        out = dict(sample_windows(cut.windows, up_lat, p2_positive, _invoke_comfy_node("RandomNoise", noise_seed=seed), sample))
        # Restore original untouched Pass-1 audio latent & drop temporary Pass-2 noise_mask
        out.pop("noise_mask", None)
        if is_nested and orig_aud is not None:
            out_s = out.get("samples")
            if getattr(out_s, "is_nested", False) and hasattr(out_s, "tensors") and len(out_s.tensors) >= 2:
                out["samples"] = comfy.nested_tensor.NestedTensor((out_s.tensors[0], orig_aud.to(device=out_s.tensors[1].device, dtype=out_s.tensors[1].dtype)))
        return out, vid_in


def _decode_all(vid_lat: dict[str, Any], video_vae: Any) -> torch.Tensor:
    """The whole clip as one IMAGE, for nodes that need it like that."""
    # Try clean VAEDecode first (fast + single output buffer, avoids VAEDecodeTiled's 2x 14 GB CPU blend buffer
    # on 2K videos). Only fall back to coarse VAEDecodeTiled (1280px / 64f -> ~12 tiles instead of 168!) on OOM.
    try:
        return _invoke_comfy_node("VAEDecode", samples=vid_lat, vae=video_vae)
    except torch.OutOfMemoryError:
        log.warning(
            "[CraftyH3SamplerEngine] VAEDecode hit VRAM OOM. Retrying automatically with "
            "VAEDecodeTiled (1280px / 64f tiles)."
        )
    put_everything_away()
    return _invoke_comfy_node(
        "VAEDecodeTiled",
        samples=vid_lat,
        vae=video_vae,
        tile_size=1280,
        overlap=64,
        temporal_size=64,
        temporal_overlap=8,
    )


def _try_resolve_exists(node_name: str) -> bool:
    try:
        _resolve_comfy_node(node_name)
        return True
    except Exception:
        return False
