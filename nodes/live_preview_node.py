"""CraftyLivePreview: Self-contained live step preview node (TAEH3 / TAESD / Latent2RGB).

Removes any dependency on third-party preview packs while adding:
  - Fast TAEH3 (taeh3.safetensors) multi-frame video decoding via ComfyUI's native VAE loader
  - Background-threaded looping MP4 (PyAV) or animated WebP / JPEG encoding (zero GPU stall)
  - Optional real-time audio muxing + spectrogram strip when audio_vae is connected
  - Live per-step Video Noise-ogram telemetry (delta + sigma + step timing)
  - Emits `crafty_live_preview` WebSocket events directly to the node's DOM panel & Showrunner Studio
"""

from __future__ import annotations

import base64
import io as pyio
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("CraftyLLMShowrunner")

DEFAULT_TAEH3 = "taeh3.safetensors"
DEFAULT_TAEH3_URL = (
    "https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/vae_approx/taeh3.safetensors"
)
PREVIEW_WRAPPER_KEY = "crafty_live_preview"

_TINY_VAE_CACHE: OrderedDict[tuple[str, int, int], Any] = OrderedDict()
_TINY_VAE_CACHE_MAX = 2


def _list_vae_approx() -> list[str]:
    found: list[str] = []
    try:
        import folder_paths
        found = list(folder_paths.get_filename_list("vae_approx") or [])
    except Exception:
        pass
    if DEFAULT_TAEH3 not in found:
        found.append(DEFAULT_TAEH3)
    return ["auto (Latent2RGB)"] + found


class _FlatTAEDecoder:
    """Self-contained decoder for flat TAESD-style checkpoints (e.g. taeh3.safetensors with
    numeric module keys '1.weight', '10.conv.0.weight', etc.) using ComfyUI core primitives."""

    def __init__(self, sd: dict[str, torch.Tensor]):
        import torch.nn as nn
        import comfy.model_management
        from comfy.taesd.taesd import Block, Clamp, conv

        work_sd = {k: v for k, v in sd.items() if not k.startswith("exit.")}
        first = next(iter(work_sd))
        if not first.split(".")[0].isdigit():
            prefix = first.split(".")[0] + "."
            work_sd = {k[len(prefix):]: v for k, v in work_sd.items() if k.startswith(prefix)}

        by_idx: dict[int, dict[str, torch.Tensor]] = {}
        for k, v in work_sd.items():
            head, _, rest = k.partition(".")
            if not head.isdigit():
                raise ValueError(f"Unexpected flat TAE key: {k}")
            by_idx.setdefault(int(head), {})[rest] = v

        mods: list[nn.Module] = []
        for i in range(max(by_idx) + 1):
            entry = by_idx.get(i)
            if entry is None:
                mods.append(Clamp() if i == 0 else nn.ReLU() if i == 2 else nn.Upsample(scale_factor=2))
            elif "conv.0.weight" in entry:
                w = entry["conv.0.weight"]
                if "pool.0.weight" in entry:
                    mods.append(Block(w.shape[1], w.shape[0], use_midblock_gn=True))
                else:
                    mods.append(Block(w.shape[1], w.shape[0]))
            elif "weight" in entry:
                w = entry["weight"]
                mods.append(conv(w.shape[1], w.shape[0], bias="bias" in entry))
            else:
                raise ValueError(f"Unrecognized flat TAE layer {i}: {sorted(entry)}")

        self.device = comfy.model_management.vae_device()
        self.dtype = comfy.model_management.vae_dtype(self.device, [torch.float16, torch.bfloat16])
        self.net = nn.Sequential(*mods)
        self.net.load_state_dict(work_sd)
        self.net = self.net.eval().to(device=self.device, dtype=self.dtype)

    def pictures(self, x: torch.Tensor) -> Iterator[np.ndarray]:
        """Decode (B, C, T, H, W) or (B, C, H, W) into one uint8 [H_out, W_out, 3] picture after the other.

        A whole clip at full size and as float32 is 13 MB per picture. Three copies of that for a 10 s take
        filled 2.6 GB of RAM on every step, while the diffusion model needs that RAM itself."""
        for latent in (x[0].movedim(1, 0) if x.ndim == 5 else x[:1]):
            with torch.inference_mode():
                out = self.net(latent.unsqueeze(0).to(device=self.device, dtype=self.dtype))[0].movedim(0, -1)
                picture = _to_uint8(out)
            yield picture


def _to_uint8(picture: torch.Tensor) -> np.ndarray:
    return (picture[..., :3].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()


def _load_tiny_vae_cached(name: str) -> Any | None:
    if not name or name.startswith("auto"):
        return None
    try:
        import folder_paths
        import comfy.utils
        from comfy.sd import VAE

        path = folder_paths.get_full_path("vae_approx", name)
        if not path or not os.path.isfile(path):
            log.warning(f"[CraftyLivePreview] Tiny VAE '{name}' not found in models/vae_approx/; falling back to Latent2RGB.")
            return None
        st = os.stat(path)
        key = (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size)
        if key in _TINY_VAE_CACHE:
            _TINY_VAE_CACHE.move_to_end(key)
            return _TINY_VAE_CACHE[key]

        sd = comfy.utils.load_torch_file(path)
        if "decoder.22.bias" in sd:
            vae: Any = VAE(sd)
            if hasattr(vae, "first_stage_model") and hasattr(vae.first_stage_model, "show_progress_bar"):
                vae.first_stage_model.show_progress_bar = False
        else:
            vae = _FlatTAEDecoder(sd)

        _TINY_VAE_CACHE[key] = vae
        while len(_TINY_VAE_CACHE) > _TINY_VAE_CACHE_MAX:
            _TINY_VAE_CACHE.popitem(last=False)
        log.info(f"[CraftyLivePreview] Loaded Tiny VAE '{name}' ({type(vae).__name__})")
        return vae
    except Exception as exc:
        log.warning(f"[CraftyLivePreview] Could not load Tiny VAE '{name}' ({exc}); using Latent2RGB fallback.")
        return None


def _resize_pil_max(img: Image.Image, max_res: int) -> Image.Image:
    if max_res <= 0:
        return img
    w, h = img.size
    m = max(w, h)
    if m <= max_res:
        return img
    sc = float(max_res) / float(m)
    nw = max(2, int(round(w * sc / 2.0)) * 2)
    nh = max(2, int(round(h * sc / 2.0)) * 2)
    return img.resize((nw, nh), Image.Resampling.BILINEAR)


def _decode_video_frames(
    vid_x0: torch.Tensor,
    tiny_vae: Any | None,
    latent_format: Any | None,
    max_frames: int,
    max_res: int,
) -> list[Image.Image]:
    """Decode a 4D (B,C,H,W) or 5D (B,C,T,H,W) video x0 latent into RGB PIL frames."""
    x = vid_x0[:1].detach()
    frames_pil: list[Image.Image] = []
    shrink = 16 * max(x.shape[-2:]) // max_res if max_res > 0 and tiny_vae is not None else 1
    if shrink > 1:  # a 2K picture would be decoded in full, only to be shown at 1024 px
        x = torch.nn.functional.avg_pool3d(x.float(), (1, shrink, shrink), ceil_mode=True).to(x) if x.ndim == 5 else torch.nn.functional.avg_pool2d(x.float(), shrink, ceil_mode=True).to(x)

    if x.ndim == 5:
        t_lat = int(x.shape[2])
        if max_frames <= 1:
            x = x[:, :, :1]
        elif t_lat > 1:
            # Cap latent temporal steps modestly so preview decode stays snappy
            max_lat_t = max(1, min(t_lat, int(round(max_frames / 3.4)) + 1))
            if max_lat_t < t_lat:
                idx = torch.linspace(0, t_lat - 1, max_lat_t).round().long().unique()
                x = x[:, :, idx]

    if tiny_vae is not None:
        try:
            if isinstance(tiny_vae, _FlatTAEDecoder):
                pictures = tiny_vae.pictures(x)
            else:
                with torch.inference_mode():
                    dec = tiny_vae.decode(x)  # ComfyUI VAE.decode returns [T, H, W, C] in [0..1]
                if dec.ndim == 5:
                    dec = dec[0]
                n = dec.shape[0]
                pick = np.linspace(0, n - 1, max_frames).round().astype(int) if 0 < max_frames < n else range(n)
                pictures = (_to_uint8(dec[i]) for i in pick)
            decoded = [_resize_pil_max(Image.fromarray(p, mode="RGB"), max_res) for p in pictures]
            if decoded:
                return decoded
        except Exception as exc:
            log.debug(f"[CraftyLivePreview] Tiny VAE decode fallback: {exc}")

    # Fast Latent2RGB fallback
    factors = getattr(latent_format, "latent_rgb_factors", None) if latent_format is not None else None
    bias = getattr(latent_format, "latent_rgb_factors_bias", None) if latent_format is not None else None
    if factors is not None:
        ft = torch.tensor(factors, device=x.device, dtype=x.dtype).transpose(0, 1)
        bt = torch.tensor(bias, device=x.device, dtype=x.dtype) if bias is not None else None
        if x.ndim == 5:
            t_len = int(x.shape[2])
            pick = [0] if max_frames <= 1 else list(range(t_len))
            for ti in pick:
                sl = x[0, :, ti]
                rgb = torch.nn.functional.linear(sl.movedim(0, -1), ft, bias=bt)
                u8 = (((rgb + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).to(device="cpu", dtype=torch.uint8).numpy()
                frames_pil.append(_resize_pil_max(Image.fromarray(u8, mode="RGB"), max_res))
        else:
            sl = x[0]
            rgb = torch.nn.functional.linear(sl.movedim(0, -1), ft, bias=bt)
            u8 = (((rgb + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).to(device="cpu", dtype=torch.uint8).numpy()
            frames_pil.append(_resize_pil_max(Image.fromarray(u8, mode="RGB"), max_res))
        if frames_pil:
            return frames_pil

    # Last-resort 3-channel visualization
    sl = x[0, :3, 0] if x.ndim == 5 else x[0, :3]
    u8 = (((sl.movedim(0, -1).float() + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).to(device="cpu", dtype=torch.uint8).numpy()
    return [_resize_pil_max(Image.fromarray(u8, mode="RGB"), max_res)]


def _encode_preview_media(
    frames: list[Image.Image],
    fps: float,
    jpeg_quality: int,
    audio_waveform: np.ndarray | None = None,
    audio_sr: int = 44100,
) -> tuple[str, str, int, int]:
    """Encode PIL frames into (base64_str, mime, w, h). Uses PyAV H.264 MP4 for multi-frame video,
    falling back to animated WebP or JPEG cleanly."""
    w, h = frames[0].size
    if len(frames) == 1:
        buf = pyio.BytesIO()
        frames[0].save(buf, format="JPEG", quality=int(jpeg_quality))
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg", w, h

    # Ensure even dims for MP4
    ew, eh = max(2, w - (w % 2)), max(2, h - (h % 2))
    try:
        import av
        from fractions import Fraction

        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(tmp_fd)
        try:
            rate = Fraction(max(1.0, float(fps))).limit_denominator(1000)
            container = av.open(tmp_path, mode="w", format="mp4")
            try:
                crf = max(18, min(36, int(round(38 - (jpeg_quality / 100.0) * 18))))
                vstream = container.add_stream("libx264", rate=rate, options={"preset": "ultrafast", "tune": "zerolatency", "crf": str(crf)})
                ctx = vstream.codec_context  # PyAV is about to drop these names from the stream itself
                ctx.width, ctx.height, ctx.pix_fmt = ew, eh, "yuv420p"

                astream = None
                if audio_waveform is not None and audio_waveform.size > 0:
                    try:
                        layout = "stereo" if (audio_waveform.ndim == 2 and audio_waveform.shape[0] >= 2) else "mono"
                        astream = container.add_stream("aac", rate=int(audio_sr), layout=layout)
                    except Exception:
                        astream = None

                for fr in frames:
                    if fr.size != (ew, eh):
                        fr = fr.resize((ew, eh), Image.Resampling.BILINEAR)
                    vf = av.VideoFrame.from_ndarray(np.asarray(fr, dtype=np.uint8), format="rgb24")
                    for pkt in vstream.encode(vf):
                        container.mux(pkt)
                for pkt in vstream.encode(None):
                    container.mux(pkt)

                if astream is not None and audio_waveform is not None:
                    wf = audio_waveform
                    if wf.ndim == 1:
                        wf = wf[None, :]
                    if wf.shape[0] > 2:
                        wf = wf[:2]
                    pcm = np.clip(wf, -1.0, 1.0)
                    pcm_i16 = (pcm * 32767.0).round().astype(np.int16)
                    layout = "stereo" if pcm_i16.shape[0] == 2 else "mono"
                    # PyAV expects packed (1, N*ch) for s16
                    packed = pcm_i16.T.reshape(1, -1)
                    af = av.AudioFrame.from_ndarray(packed, format="s16", layout=layout)
                    af.sample_rate = int(audio_sr)
                    for pkt in astream.encode(af):
                        container.mux(pkt)
                    for pkt in astream.encode(None):
                        container.mux(pkt)
            finally:
                container.close()

            data = open(tmp_path, "rb").read()
            if data:
                return base64.b64encode(data).decode("ascii"), "video/mp4", ew, eh
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    except Exception as exc:
        log.debug(f"[CraftyLivePreview] PyAV MP4 encode fallback to WebP: {exc}")

    # Animated WebP fallback
    buf = pyio.BytesIO()
    dur_ms = max(20, int(round(1000.0 / max(1.0, float(fps)))))
    frames[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=dur_ms,
        loop=0,
        quality=int(jpeg_quality),
    )
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/webp", w, h


def _make_audio_spectrogram_b64(waveform: np.ndarray, width: int = 320, height: int = 44) -> str | None:
    """Render a compact dark-theme cyan/violet spectrogram PNG strip (base64) for the preview node."""
    try:
        mono = waveform.mean(axis=0) if waveform.ndim == 2 else waveform
        if mono.size < 256:
            return None
        n_fft = 256
        hop = max(1, (mono.size - n_fft) // max(1, width))
        cols = min(width, max(1, (mono.size - n_fft) // hop))
        win = np.hanning(n_fft).astype(np.float32)
        spec = np.zeros((n_fft // 2 + 1, cols), dtype=np.float32)
        for c in range(cols):
            start = c * hop
            seg = mono[start : start + n_fft].astype(np.float32) * win
            spec[:, c] = np.log1p(np.abs(np.fft.rfft(seg)))
        mx = float(spec.max())
        if mx > 1e-6:
            spec /= mx
        spec = np.flipud(spec)
        # Cyan/indigo palette matching Crafty house style
        r = np.clip(spec * 110 + (spec ** 2) * 140, 0, 255).astype(np.uint8)
        g = np.clip(spec * 185 + (spec ** 2) * 55, 0, 255).astype(np.uint8)
        b = np.clip(18 + spec * 235, 0, 255).astype(np.uint8)
        rgb = np.stack([r, g, b], axis=-1)
        im = Image.fromarray(rgb, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
        buf = pyio.BytesIO()
        im.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _suppressed_preview_image(self, preview_format, x0):
    return None


def _find_dit_blocks(model_patcher: Any) -> list[Any]:
    """Locate the sequential DiT transformer blocks (e.g. MiniMax H3's 50 blocks) for live within-step progress."""
    try:
        base = getattr(model_patcher, "model", None)
        dm = getattr(base, "diffusion_model", None) or base
        if dm is None:
            return []
        for attr in ("blocks", "transformer_blocks", "double_blocks", "layers"):
            blks = getattr(dm, attr, None)
            if blks is not None and hasattr(blks, "__len__") and len(blks) >= 4:
                return list(blks)
    except Exception:
        pass
    return []


class _CraftyPreviewWrapper:
    def __init__(
        self,
        node_id: str,
        max_resolution: int,
        jpeg_quality: int,
        suppress_default: bool,
        preview_frames: int,
        preview_fps: int,
        tiny_vae_name: str,
        audio_vae: Any = None,
        pass_label: str = "",
        step_offset: int = 0,
        total_override: int | None = None,
        forwards: int = 1,
    ):
        self.node_id = str(node_id)
        self.max_resolution = int(max_resolution)
        self.jpeg_quality = int(jpeg_quality)
        self.suppress_default = bool(suppress_default)
        self.preview_frames = int(preview_frames)
        self.preview_fps = int(preview_fps)
        self.tiny_vae_name = str(tiny_vae_name or "auto (Latent2RGB)")
        self.audio_vae = audio_vae
        self.pass_label = str(pass_label or "")
        self.step_offset = int(step_offset or 0)
        self.total_override = int(total_override) if total_override is not None else None
        self.forwards = max(1, int(forwards))  # how often the model runs per step: once per tile in the Hi-Res pass

    def clone_for_pass(self, pass_label: str = "", step_offset: int = 0, total_override: int | None = None, forwards: int = 1) -> "_CraftyPreviewWrapper":
        return _CraftyPreviewWrapper(
            node_id=self.node_id,
            max_resolution=self.max_resolution,
            jpeg_quality=self.jpeg_quality,
            suppress_default=self.suppress_default,
            preview_frames=self.preview_frames,
            preview_fps=self.preview_fps,
            tiny_vae_name=self.tiny_vae_name,
            audio_vae=self.audio_vae,
            pass_label=pass_label,
            step_offset=step_offset,
            total_override=total_override,
            forwards=forwards,
        )

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None, latent_shapes=None):
        import latent_preview
        from server import PromptServer

        tiny_vae = _load_tiny_vae_cached(self.tiny_vae_name)
        latent_format = None
        dit_blocks: list[Any] = []
        try:
            guider_or_m = getattr(executor, "class_obj", None)
            inner_m = getattr(guider_or_m, "model", None) or getattr(guider_or_m, "model_patcher", None)
            if inner_m is not None:
                latent_format = getattr(getattr(inner_m, "model", inner_m), "latent_format", None)
                dit_blocks = _find_dit_blocks(inner_m)
            del guider_or_m, inner_m
        except Exception:
            pass

        sigmas_list = [float(s) for s in sigmas.detach().cpu().tolist()] if isinstance(sigmas, torch.Tensor) else None
        inferred_total = self.total_override if self.total_override is not None else max(1, (len(sigmas_list) - 1) if sigmas_list else 1)
        state: dict[str, Any] = {
            "prev_x0": None,
            "last_time": time.perf_counter(),
            "step_times": [],
            "lock": threading.Lock(),
            "active_step": 1 + self.step_offset,
            "block_step_start": time.perf_counter(),
            "last_block_emit": 0.0,
            "forward": -1,
        }
        pool = ThreadPoolExecutor(max_workers=1)
        node_id = self.node_id
        max_res = self.max_resolution
        jpeg_q = self.jpeg_quality
        max_f = self.preview_frames
        fps_cfg = self.preview_fps
        aud_vae = self.audio_vae

        # Attach lightweight within-step block progress hooks (e.g. 50 MiniMax H3 blocks -> 2% granularity)
        block_handles: list[Any] = []
        n_forward = len(dit_blocks)
        n_blocks = n_forward * self.forwards
        if n_forward >= 4:
            pass_lbl_hook = self.pass_label

            def _make_block_hook(b_idx: int):
                def _hook(_mod, _inp, _out):
                    now_b = time.perf_counter()
                    if b_idx == 0:
                        state["forward"] = (state["forward"] + 1) % self.forwards
                        if state["forward"] == 0:
                            state["block_step_start"] = now_b
                    done_b = max(0, state["forward"]) * n_forward + b_idx + 1
                    is_edge = (done_b == 1 or done_b == n_blocks)
                    if not is_edge and (now_b - state["last_block_emit"]) < 0.30:
                        return
                    state["last_block_emit"] = now_b
                    elapsed_s = max(0.0, now_b - state["block_step_start"])
                    eta_s = (elapsed_s / float(done_b)) * float(n_blocks - done_b) if done_b >= 2 else None
                    try:
                        PromptServer.instance.send_sync(
                            "crafty_step_progress",
                            {
                                "node_id": node_id,
                                "pass_label": pass_lbl_hook,
                                "step": state["active_step"],
                                "total": inferred_total,
                                "block": done_b,
                                "total_blocks": n_blocks,
                                "pct": round(100.0 * done_b / float(n_blocks)),
                                "elapsed_s": round(elapsed_s, 1),
                                "eta_s": round(eta_s, 1) if eta_s is not None else None,
                            },
                        )
                    except Exception:
                        pass
                return _hook

            for _bi, _blk in enumerate(dit_blocks):
                try:
                    block_handles.append(_blk.register_forward_hook(_make_block_hook(_bi)))
                except Exception:
                    pass

        def new_callback(step, x0, x, total_steps):
            now = time.perf_counter()
            step_ms = (now - state["last_time"]) * 1000.0
            state["last_time"] = now
            state["step_times"].append(step_ms)
            avg_ms = sum(state["step_times"]) / len(state["step_times"])

            try:
                vid_x0 = x0
                aud_x0 = None
                if getattr(x0, "is_nested", False) and hasattr(x0, "tensors") and len(x0.tensors) >= 2:
                    vid_x0 = x0.tensors[0]
                    aud_x0 = x0.tensors[1]
                elif latent_shapes and len(latent_shapes) > 1:
                    import comfy.utils
                    unpacked = comfy.utils.unpack_latents(x0, latent_shapes)
                    if unpacked:
                        vid_x0 = unpacked[0]
                        aud_x0 = unpacked[1] if len(unpacked) >= 2 else None

                # Video Noise-ogram delta (mean abs diff from previous step x0)
                delta_val = None
                cur_fp = vid_x0[:1].detach().float()
                if state["prev_x0"] is not None and state["prev_x0"].shape == cur_fp.shape:
                    delta_val = float((cur_fp - state["prev_x0"]).abs().mean().item())
                state["prev_x0"] = cur_fp

                sigma_val = None
                if sigmas_list and 0 <= step < len(sigmas_list):
                    sigma_val = sigmas_list[step]

                dec_vid_in = vid_x0
                if (
                    tiny_vae is not None
                    and latent_format is not None
                    and hasattr(latent_format, "process_out")
                    and abs(float(getattr(latent_format, "scale_factor", 1.0) or 1.0) - 1.0) > 1e-6
                ):
                    try:
                        dec_vid_in = latent_format.process_out(vid_x0)
                    except Exception:
                        dec_vid_in = vid_x0

                frames = _decode_video_frames(dec_vid_in, tiny_vae, latent_format, max_f, max_res)

                aud_np = None
                aud_sr = 32000
                if aud_vae is not None and aud_x0 is not None and max_f > 1:
                    try:
                        with torch.inference_mode():
                            dec_a = aud_vae.decode(aud_x0[:1])
                        if isinstance(dec_a, torch.Tensor) and dec_a.numel() > 0:
                            # ComfyUI's VAE.decode returns [B, L, C] for audio (see comfy_extras/nodes_audio.py)
                            a_t = dec_a.detach().float()
                            if a_t.ndim == 3:
                                a_t = a_t[0]
                            if a_t.ndim == 2 and a_t.shape[0] > a_t.shape[1] and a_t.shape[1] <= 8:
                                a_t = a_t.transpose(0, 1)  # -> [C, L]
                            elif a_t.ndim == 1:
                                a_t = a_t.unsqueeze(0)
                            # Same gentle RMS guard as VAEDecodeAudio so quiet/loud intermediate steps render cleanly
                            std_v = float(torch.std(a_t).item()) * 5.0
                            if std_v > 1.0:
                                a_t = a_t / std_v
                            aud_np = a_t.contiguous().cpu().numpy()
                            aud_sr = int(
                                getattr(
                                    aud_vae,
                                    "audio_sample_rate_output",
                                    getattr(aud_vae, "audio_sample_rate", getattr(aud_vae, "output_sample_rate", 32000)),
                                )
                                or 32000
                            )
                    except Exception as exc:
                        log.debug(f"[CraftyLivePreview] Audio preview decode skipped: {exc}")
                        aud_np = None

                sent_step = int(step) + 1 + self.step_offset
                state["active_step"] = sent_step + 1
                state["block_step_start"] = time.perf_counter()
                state["forward"] = -1
                tot = self.total_override if self.total_override is not None else int(total_steps)
                pass_lbl = self.pass_label

                def _encode_and_push():
                    try:
                        # Often one picture stands for one latent frame, and that is 3.4 frames of the film
                        film_frames = 3.4 * vid_x0.shape[2] if vid_x0.ndim == 5 else 1
                        eff_fps = float(fps_cfg) * min(1.0, len(frames) / film_frames)
                        if aud_np is not None and len(frames) > 1:
                            a_len = aud_np.shape[-1] if aud_np.ndim >= 1 else 0
                            dur_s = a_len / float(max(1, aud_sr))
                            if dur_s > 0.1:
                                eff_fps = max(1.0, min(60.0, len(frames) / dur_s))
                        b64, mime, w_, h_ = _encode_preview_media(frames, eff_fps, jpeg_q, aud_np, aud_sr)
                        spec_b64 = _make_audio_spectrogram_b64(aud_np) if aud_np is not None else None
                        payload = {
                            "node_id": node_id,
                            "image": b64,
                            "mime": mime,
                            "w": w_,
                            "h": h_,
                            "step": sent_step,
                            "total": tot,
                            "pass_label": pass_lbl,
                            "sigma": sigma_val,
                            "delta": delta_val,
                            "step_ms": step_ms,
                            "avg_step_ms": avg_ms,
                            "fps": eff_fps if mime in ("video/mp4", "image/webp") else None,
                            "audio": aud_np is not None,
                            "audio_spec": spec_b64,
                        }
                        # Broadcast (sid=None) so batched runs, refreshed tabs, and Showrunner Studio all receive live frames
                        PromptServer.instance.send_sync("crafty_live_preview", payload)
                        if int(step) == 0:
                            log.info(
                                f"[CraftyLivePreview] Streaming {pass_lbl or 'Pass 1'} step {sent_step}/{tot} "
                                f"-> node {node_id} ({w_}x{h_}, {len(frames)}f, {mime}, audio={aud_np is not None})"
                            )
                    except Exception as e:
                        log.warning(f"[CraftyLivePreview] encode/push error: {e}")

                pool.submit(_encode_and_push)
            except Exception as exc:
                log.warning(f"[CraftyLivePreview] Step preview failed: {exc}")

            if callback is not None:
                callback(step, x0, x, total_steps)

        prev_methods = []
        if self.suppress_default:
            targets = [latent_preview.LatentPreviewer]
            stack = list(latent_preview.LatentPreviewer.__subclasses__())
            while stack:
                cls = stack.pop()
                targets.append(cls)
                stack.extend(cls.__subclasses__())
            for cls in targets:
                if "decode_latent_to_preview_image" in cls.__dict__:
                    prev_methods.append((cls, cls.__dict__["decode_latent_to_preview_image"]))
                    cls.decode_latent_to_preview_image = _suppressed_preview_image
        try:
            state["last_time"] = time.perf_counter()
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, new_callback, disable_pbar, seed, latent_shapes=latent_shapes)
        finally:
            for _bh in block_handles:
                try:
                    _bh.remove()
                except Exception:
                    pass
            block_handles.clear()
            pool.shutdown(wait=True, cancel_futures=False)
            state["prev_x0"] = None
            for cls, prev in prev_methods:
                cls.decode_latent_to_preview_image = prev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class CraftyLivePreview:
    """Native Pure-Crafty live TAEH3 looping video + audio preview node (zero KJNodes dependency)."""

    CATEGORY = "Crafty/Showrunner"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "attach_preview"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        tiny_vaes = _list_vae_approx()
        def_tae = DEFAULT_TAEH3 if DEFAULT_TAEH3 in tiny_vaes else tiny_vaes[0]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Model stream to attach live TAEH3 step previews onto."}),
                "tiny_vae": (tiny_vaes, {"default": def_tae, "tooltip": "Tiny preview VAE in ComfyUI/models/vae_approx/ (taeh3.safetensors gives instant true-color H3 looping video previews; auto falls back to Latent2RGB)."}),
                "max_resolution": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 64, "tooltip": "Maximum preview edge in pixels (1024 is crisp & lightweight; 0 = native size)."}),
                "preview_frames": ("INT", {"default": 445, "min": 1, "max": 1024, "step": 1, "tooltip": "Max frames decoded per step for looping MP4 preview (1 = single still frame; >1 = animated looping clip)."}),
                "preview_fps": ("INT", {"default": 24, "min": 1, "max": 60, "step": 1, "tooltip": "Frame rate of the film. The preview shows fewer pictures, each a bit longer, so it plays at the speed of the film."}),
                "jpeg_quality": ("INT", {"default": 80, "min": 30, "max": 100, "step": 1, "tooltip": "Preview compression quality (80 = crisp & fast transport)."}),
                "suppress_default_preview": ("BOOLEAN", {"default": True, "tooltip": "Hide ComfyUI's tiny built-in sampler thumbnail so only this big Live Preview window updates."}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "Optional Audio VAE. Muxes real-time audio into the looping preview and renders a live audio spectrogram."}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "dynprompt": "DYNPROMPT",
            },
        }

    def attach_preview(
        self,
        model: Any,
        tiny_vae: str = DEFAULT_TAEH3,
        max_resolution: int = 1024,
        preview_frames: int = 445,
        preview_fps: int = 24,
        jpeg_quality: int = 80,
        suppress_default_preview: bool = True,
        audio_vae: Any = None,
        unique_id: str = "",
        dynprompt: Any = None,
    ):
        import comfy.patcher_extension

        display_id = str(unique_id or "0")
        if dynprompt is not None and hasattr(dynprompt, "get_display_node_id") and unique_id:
            try:
                resolved = dynprompt.get_display_node_id(unique_id)
                if resolved is not None:
                    display_id = str(resolved)
            except Exception:
                pass

        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            PREVIEW_WRAPPER_KEY,
            _CraftyPreviewWrapper(
                node_id=display_id,
                max_resolution=max_resolution,
                jpeg_quality=jpeg_quality,
                suppress_default=suppress_default_preview,
                preview_frames=preview_frames,
                preview_fps=preview_fps,
                tiny_vae_name=tiny_vae,
                audio_vae=audio_vae,
            ),
        )
        return (m,)


def propagate_live_preview(
    src_model: Any,
    dst_model: Any,
    pass_label: str = "",
    step_offset: int = 0,
    total_override: int | None = None,
    forwards: int = 1,
) -> Any:
    """Copy CraftyLivePreview wrapper from src_model onto dst_model with updated pass label & step offset,
    so Pure Clean Finish (steps 7-8/8) and Pass 2 Hi-Res Regen stream seamlessly into the same preview window!"""
    try:
        import comfy.patcher_extension

        wrappers = src_model.get_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, PREVIEW_WRAPPER_KEY)
        if not wrappers:
            return dst_model
        base_w = wrappers[-1]
        if not hasattr(base_w, "clone_for_pass"):
            return dst_model
        out = dst_model.clone()
        out.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, PREVIEW_WRAPPER_KEY)
        out.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            PREVIEW_WRAPPER_KEY,
            base_w.clone_for_pass(pass_label=pass_label, step_offset=step_offset, total_override=total_override, forwards=forwards),
        )
        return out
    except Exception as exc:
        log.debug(f"[CraftyLivePreview] propagate_live_preview skipped: {exc}")
        return dst_model
