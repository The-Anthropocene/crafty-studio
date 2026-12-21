"""CraftyH3SamplerEngine — Unified, self-contained MiniMax H3 Sampling, Pure Clean Finish,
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

from .continuity_node import CraftyContinuityVault
from .hires_regen import _invoke_comfy_node, _resolve_comfy_node, _scheduler_choices
from .live_preview_node import propagate_live_preview
from .lora_stacker import _list_loras, _load_lora_cached

log = logging.getLogger("CraftyLLMShowrunner")

_FALLBACK_SAMPLERS = [
    "euler", "euler_ancestral", "heun", "dpm_2", "dpmpp_2m", "dpmpp_sde",
    "lcm", "uni_pc", "res_multistep", "deis",
]

# Open-H3-Regenerate-2K (NVlabs/Sana open_h3/sigmas.py) unshifted Euler schedules
_OH3_SIGMAS_3 = (0.909375, 0.8571428571428571, 0.6666666666666666, 0.0)
_OH3_SIGMAS_2 = (0.7, 0.49411764705882355, 0.0)
_OH3_TARGETS = {"1080p": (1920, 1088), "2K": (2560, 1440)}

DEFAULT_REGEN_LORA = "open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors"
DEFAULT_REGEN_LORA_URL = (
    "https://huggingface.co/darksidewalker/MiniMaxH3/resolve/main/"
    "lora/open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors"
)


def _oh3_start_sigmas(start: float) -> tuple[float, float, float]:
    """Two unshifted Euler steps from `start` on the official Open-H3-Regenerate-2K two-step shape."""
    s = float(start)
    return (s, s * (_OH3_SIGMAS_2[1] / _OH3_SIGMAS_2[0]), 0.0)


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


def _try_invoke_optional(node_name: str, **kwargs) -> Any | None:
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

    # 3. MiniMaxH3SigmaShift (exact kwargs: shift_video / shift_audio — Pass 1 only!)
    if apply_shift:
        res_sh = _try_invoke_optional(
            "MiniMaxH3SigmaShift",
            model=m,
            shift_video=float(video_shift),
            shift_audio=float(audio_shift),
        )
        if res_sh is not None:
            m = res_sh

    # 4. BlockSparseAttention (Spark-Attn with exact_kv_and_rows sink conditioning — keeps text, audio & visual refs 100% exact!)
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
            sink_conditioning="exact_kv_and_rows",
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
                "spark_mode": (["Pass 1 Only", "Both Passes", "Pass 2 (Regen) Only", "Off"], {"default": "Pass 1 Only", "tooltip": "Block-Sparse Attention (Spark-Attn) with text_and_audio sink protection.\n• Pass 1 Only (default) = keeps Pass 1 fast while Pass 2 Hi-Res Regen runs 100% dense (prevents horizontal scanline shimmer)\n• Both Passes = sparse on Pass 1 and Pass 2 using your Keep %\n• Off = 100% dense for max-fidelity hero shots."}),
                "spark_keep_percent": ("FLOAT", {"default": 25.0, "min": 5.0, "max": 95.0, "step": 1.0, "tooltip": "Percentage of attention blocks kept dense when Spark-Attn is active.\n• 25% = great speed/quality balance on Pass 1\n• Raise to 35–50% at 1024p or turn Spark-Attn Off if you see any horizontal shimmer."}),
                "spark_start_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "When Spark-Attn kicks in (0.2 keeps Step 1 100% dense so global framing & identity lock cleanly)."}),
                "pure_clean_finish": ("BOOLEAN", {"default": False, "tooltip": "Opt-in: splits Pass 1 so the final N steps run on the Clean Base model (0 LoRAs).\n• Best with euler + simple on a baked-turbo checkpoint + style LoRAs.\n• Keep OFF if you run a Turbo LoRA in the stacker or use lcm (auto-skipped on lcm)."}),
                "pure_finish_steps": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1, "tooltip": "How many final Pass 1 steps run on the Clean Base model when Pure Clean Finish is ON (2 steps out of 8 is the sweet spot)."}),
                "enable_hires_regen": ("BOOLEAN", {"default": False, "tooltip": "Enable Pass 2 Open-H3-Regenerate-2K (exact unshifted 2-step Euler schedule with your Regen LoRA).\n• 0.000s instant bypass when OFF.\n• Original audio passes through completely untouched."}),
                "regen_target": (["Original", "1080p", "2K"], {"default": "Original", "tooltip": "Output target for Open-H3-Regenerate-2K.\n• Original = pure Regen at draft resolution (zero latent upscaling!)\n• 1080p / 2K = resizes video latent to 1920x1088 / 2560x1440 before Regen."}),
                "regen_clean_finish": ("BOOLEAN", {"default": True, "tooltip": "ON (recommended): runs Open-H3-Regenerate-2K on the Clean Base model (0 Pass-1 LoRAs) + Regen LoRA only.\nOFF: keeps Pass-1 LoRAs active during Regen."}),
                "regen_refiner_lora": (loras, {"default": def_regen_lora, "tooltip": "Open-H3-Regenerate-2K native ComfyUI LoRA in ComfyUI/models/loras/ (default: open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors). Must be native H3 keys (not Diffusers)."}),
                "regen_lora_strength": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Open-H3-Regenerate-2K LoRA strength.\n• 0.50 = Golden sweet spot (crisp skin/fabric detail without harsh sharpening)\n• 1.00 = official upstream full strength"}),
                "regen_refine_start": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 0.9094, "step": 0.01, "tooltip": "Open-H3-Regenerate-2K starting noise (runs 2 unshifted Euler steps on the official 2-step shape).\n• 0.55 = Golden default (locks draft composition tightly)\n• 0.60–0.70 = stronger micro-detail (0.70 = exact official 2-step schedule)\n• 0.0 = uses the 3-step schedule tail controlled by Regen Tail Denoise\n• 0.9094 = full 3-step schedule"}),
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
        spark_mode: str = "Pass 1 Only",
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
    ):
        use_spark_p1 = spark_mode in ("Both Passes", "Pass 1 Only")
        use_spark_p2 = spark_mode in ("Both Passes", "Pass 2 (Regen) Only")

        # Determine whether Context Windows should engage
        use_ctx_win = False
        if context_windows == "On":
            use_ctx_win = True
        elif context_windows == "Auto (>10s)":
            lat_s = latent.get("samples")
            vid_t = lat_s.tensors[0] if (getattr(lat_s, "is_nested", False) and hasattr(lat_s, "tensors")) else lat_s
            if isinstance(vid_t, torch.Tensor) and vid_t.ndim == 5 and int(vid_t.shape[2]) > 72:
                use_ctx_win = True

        adv_kwargs = dict(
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

        base_clean = clean_model if clean_model is not None else model
        p1_lora_model = _patch_model_stack(
            model, video_shift, audio_shift, use_spark_p1, spark_keep_percent, spark_start_percent,
            apply_shift=True, **adv_kwargs,
        )

        noise = _invoke_comfy_node("RandomNoise", noise_seed=int(seed))
        sampler = _invoke_comfy_node("KSamplerSelect", sampler_name=str(sampler_name))
        full_sigmas = _invoke_comfy_node(
            "BasicScheduler",
            model=p1_lora_model,
            scheduler=str(scheduler),
            steps=max(1, int(steps)),
            denoise=float(denoise),
        )

        # ── Pass 1A (+ optional Pass 1B Pure Clean Finish) ───────────────────
        is_stochastic_lcm = str(sampler_name or "").lower() == "lcm"
        if bool(pure_clean_finish) and is_stochastic_lcm:
            log.warning(
                "[CraftyH3SamplerEngine] Pure Clean Finish skipped for sampler='lcm' "
                "(splitting stochastic LCM across DisableNoise causes ghosting/shimmer)."
            )
        do_split = (
            bool(pure_clean_finish)
            and not is_stochastic_lcm
            and clean_model is not None
            and int(pure_finish_steps) > 0
            and int(steps) > int(pure_finish_steps)
            and isinstance(full_sigmas, torch.Tensor)
            and full_sigmas.numel() > int(pure_finish_steps) + 1
        )
        if do_split:
            split_idx = int(steps) - int(pure_finish_steps)
            sigmas_1a = full_sigmas[: split_idx + 1]
            sigmas_1b = full_sigmas[split_idx:]

            p1a_model = propagate_live_preview(model, p1_lora_model, pass_label="Pass 1", step_offset=0, total_override=int(steps))
            guider_1a = _invoke_comfy_node("BasicGuider", model=p1a_model, conditioning=positive)
            mid_lat = _invoke_comfy_node(
                "SamplerCustomAdvanced",
                noise=noise,
                guider=guider_1a,
                sampler=sampler,
                sigmas=sigmas_1a,
                latent_image=latent,
            )

            p1_clean_model = _patch_model_stack(
                base_clean, video_shift, audio_shift, use_spark_p1, spark_keep_percent, spark_start_percent,
                apply_shift=True, **adv_kwargs,
            )
            p1_clean_model = propagate_live_preview(
                model, p1_clean_model, pass_label="Pure Clean Finish", step_offset=split_idx, total_override=int(steps)
            )
            guider_1b = _invoke_comfy_node("BasicGuider", model=p1_clean_model, conditioning=positive)
            zero_noise = _invoke_comfy_node("DisableNoise") if _try_resolve_exists("DisableNoise") else noise
            cur_lat = _invoke_comfy_node(
                "SamplerCustomAdvanced",
                noise=zero_noise,
                guider=guider_1b,
                sampler=sampler,
                sigmas=sigmas_1b,
                latent_image=mid_lat,
            )
        else:
            p1_single = propagate_live_preview(model, p1_lora_model, pass_label="Pass 1", step_offset=0, total_override=int(steps))
            guider_1 = _invoke_comfy_node("BasicGuider", model=p1_single, conditioning=positive)
            cur_lat = _invoke_comfy_node(
                "SamplerCustomAdvanced",
                noise=noise,
                guider=guider_1,
                sampler=sampler,
                sigmas=full_sigmas,
                latent_image=latent,
            )

        # ── Pass 2: True Open-H3-Regenerate-2K (unshifted Euler schedule) ────
        if enable_hires_regen:
            import comfy.model_management as mm
            import comfy.nested_tensor
            import comfy.sd
            import folder_paths

            mm.soft_empty_cache()

            lat_obj = cur_lat["samples"]
            is_nested = bool(getattr(lat_obj, "is_nested", False) and hasattr(lat_obj, "tensors") and len(lat_obj.tensors) >= 2)
            vid_in = lat_obj.tensors[0] if is_nested else lat_obj
            orig_aud = lat_obj.tensors[1].clone() if is_nested else None
            tgt_h, tgt_w = _compute_regen_target_latent_hw(vid_in, regen_target)
            vid_up = _resize_video_latent_if_needed(vid_in, tgt_h, tgt_w)

            up_lat = dict(cur_lat)
            if is_nested:
                up_lat["samples"] = comfy.nested_tensor.NestedTensor((vid_up, *lat_obj.tensors[1:]))
                # Freeze audio stream completely during Pass 2 video refinement (matches DaSiWa / Open-H3-Regenerate-2K)
                vid_mask = torch.ones_like(vid_up)
                aud_masks = tuple(torch.zeros_like(t) for t in lat_obj.tensors[1:])
                up_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((vid_mask, *aud_masks))
            else:
                up_lat["samples"] = vid_up

            r_start = float(regen_refine_start)
            r_denoise = float(regen_refine_strength)
            if 0.0 < r_start < _OH3_SIGMAS_3[0]:
                sigma_vals = _oh3_start_sigmas(r_start)
            elif r_start <= 0.0:
                if r_denoise <= 0.0:
                    sigma_vals = ()
                elif r_denoise < 1.0:
                    try:
                        from comfy_extras.nodes_custom_sampler import SplitSigmasDenoise
                        split_res = SplitSigmasDenoise.execute(torch.tensor(_OH3_SIGMAS_3, dtype=torch.float64), r_denoise)
                        sigma_vals = tuple(float(x) for x in split_res[1].tolist())
                    except Exception:
                        sigma_vals = _OH3_SIGMAS_3
                else:
                    sigma_vals = _OH3_SIGMAS_3
            else:
                sigma_vals = _OH3_SIGMAS_3

            if len(sigma_vals) >= 2:
                p2_base = base_clean if bool(regen_clean_finish) else model
                if regen_refiner_lora and regen_refiner_lora not in ("None", "(none)", "") and float(regen_lora_strength) > 1e-4:
                    lp = folder_paths.get_full_path("loras", regen_refiner_lora)
                    if not lp or not os.path.isfile(lp):
                        raise FileNotFoundError(
                            f"[Crafty H3 Engine] Hi-Res Regen is ON, but Regen LoRA '{regen_refiner_lora}' was NOT found!\n"
                            f"Place it in: ComfyUI/models/loras/{regen_refiner_lora}\n"
                            f"Download (2.35 GB):\n  {DEFAULT_REGEN_LORA_URL}\n"
                            f"(Or set Regen LoRA to 'None' / turn Hi-Res Regen OFF.)"
                        )
                    lsd = _load_lora_cached(lp)
                    if _is_diffusers_lora(lsd):
                        raise ValueError(
                            f"[Crafty H3 Engine] Regen LoRA '{regen_refiner_lora}' has Diffusers keys! "
                            f"Use the native ComfyUI H3 conversion ({DEFAULT_REGEN_LORA})."
                        )
                    p2_base, _ = comfy.sd.load_lora_for_models(p2_base, None, lsd, float(regen_lora_strength), 0.0)

                # Unshifted model stack (apply_shift=False — Open-H3-Regenerate-2K sigmas are already unshifted!)
                # Respect user's exact spark_keep_percent & spark_start_percent if Pass 2 Spark is explicitly enabled
                # (never secretly crush Pass 2 down to 15% from step 0, which causes horizontal scanline shimmer!)
                p2_model = _patch_model_stack(
                    p2_base,
                    video_shift,
                    audio_shift,
                    use_spark_p2,
                    float(spark_keep_percent),
                    float(spark_start_percent),
                    apply_shift=False,
                    **adv_kwargs,
                )
                p2_model = propagate_live_preview(
                    model, p2_model, pass_label="Hi-Res Regen", step_offset=0, total_override=len(sigma_vals) - 1
                )
                p2_sigmas = torch.tensor(sigma_vals, dtype=torch.float32)
                p2_sampler = _invoke_comfy_node("KSamplerSelect", sampler_name="euler")
                p2_guider = _invoke_comfy_node("BasicGuider", model=p2_model, conditioning=positive)
                p2_noise = _invoke_comfy_node("RandomNoise", noise_seed=int(seed) + 1)
                log.info(
                    f"[CraftyH3SamplerEngine] Open-H3-Regenerate-2K: target={regen_target} ({tgt_w*16}x{tgt_h*16}), "
                    f"clean_finish={regen_clean_finish}, spark={use_spark_p2}, lora={regen_refiner_lora}@{regen_lora_strength:.2f}, "
                    f"unshifted euler sigmas={[round(x, 4) for x in sigma_vals]}"
                )
                cur_lat = _invoke_comfy_node(
                    "SamplerCustomAdvanced",
                    noise=p2_noise,
                    guider=p2_guider,
                    sampler=p2_sampler,
                    sigmas=p2_sigmas,
                    latent_image=up_lat,
                )
                # Restore original untouched Pass-1 audio latent & drop temporary Pass-2 noise_mask
                cur_lat = dict(cur_lat)
                cur_lat.pop("noise_mask", None)
                if is_nested and orig_aud is not None:
                    out_s = cur_lat.get("samples")
                    if getattr(out_s, "is_nested", False) and hasattr(out_s, "tensors") and len(out_s.tensors) >= 2:
                        cur_lat["samples"] = comfy.nested_tensor.NestedTensor((out_s.tensors[0], orig_aud.to(device=out_s.tensors[1].device, dtype=out_s.tensors[1].dtype)))
            else:
                up_lat.pop("noise_mask", None)
                cur_lat = up_lat

        # ── Continuity Vault (controlled from Director's Save Take toggle) + AV Decode ──
        clip_id = ""
        if continuity_ctx is not None:
            save_cp = bool(continuity_ctx.get("save_checkpoint", True))
            vault = CraftyContinuityVault()
            cur_lat, clip_id = vault.process(
                samples=cur_lat,
                continuity_ctx=continuity_ctx,
                save_checkpoint=save_cp,
                trim_overlap_for_segment=True,
            )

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

        images = _invoke_comfy_node("VAEDecode", samples=vid_lat, vae=video_vae)
        audio = _invoke_comfy_node("VAEDecodeAudio", samples=aud_lat, vae=audio_vae)
        return {
            "ui": {"crafty_clip_id": [clip_id] if clip_id else []},
            "result": (images, audio, clip_id),
        }


def _try_resolve_exists(node_name: str) -> bool:
    try:
        _resolve_comfy_node(node_name)
        return True
    except Exception:
        return False
