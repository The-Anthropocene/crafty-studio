"""Pure float32 PyTorch video refinement kernels & 10-bit-preserving PyAV media I/O.

Every kernel operates strictly in float32 [T, H, W, 3] (range [0.0, 1.0]) so 10-bit
masters never suffer 8-bit quantization banding between stages.

One second in 2K is a gigabyte of float32. So nothing here holds a clip: the loader hands out an IMAGE that is still a video file
(FramesInParts), what a kernel must know about the whole shot is measured in one pass over it, and the work itself is done on a few
frames at a time, on the graphics card if there is one.

Stage order matches standard DI finishing pipelines:
  1. Repair    -> apply_flat_field_float32 (removes fixed illumination/vignette/banding before tracking)
  2. Stabilise -> apply_temporal_deflicker_float32 (cut-aware luminance/chroma rolling stabilizer)
  3. Finish    -> apply_finish_float32 (exposure, contrast, saturation, luminance unsharp, filmic grain last)
"""

from __future__ import annotations

import bisect
import logging
import math
import os
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
import torch.nn.functional as F

from ..adapters.minimax_h3 import _decode_audio_from_container, _upright
from .frame_stream import FramesToDecode

log = logging.getLogger("CraftyLLMShowrunner")

_LUMA_W = (0.2126, 0.7152, 0.0722)  # Rec.709 luminance weights


def _stop_if_cancelled() -> None:
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except Exception:  # not inside ComfyUI
        return
    throw_exception_if_processing_interrupted()


class FramesInParts(FramesToDecode):
    """An IMAGE [frames, height, width, 3] that is made while somebody takes it, a few frames at a time.

    parts_of() and Crafty Video Combine take it that way. Any other node gets a normal IMAGE, all of it in RAM."""

    make: Callable[[], Iterable[torch.Tensor]]

    @staticmethod
    def of(frames: int, height: int, width: int, make: Callable[[], Iterable[torch.Tensor]]) -> torch.Tensor:
        """`make` starts from the beginning each time it is called."""
        self = torch.empty((frames, height, width, 3), device="meta").as_subclass(FramesInParts)
        self.make, self.pictures = make, None
        return self

    def parts(self) -> Iterator[torch.Tensor]:
        for part in self.make():
            _stop_if_cancelled()
            yield part
            del part  # or it stays in RAM while the next one is made. The same goes for every `del` below

    def stream(self, take: Callable[[torch.Tensor], None]) -> None:
        for part in self.parts():
            for frame in part:
                take(frame)
            del part, frame

    def whole(self) -> torch.Tensor:
        clip, at = torch.empty(self.shape), 0
        for part in with_progress(self.parts(), self.shape[0]):
            clip[at:at + len(part)] = part
            at += len(part)
            del part
        return clip

    def pick(self, numbers: list[int]) -> torch.Tensor:
        """Only these frames. Nothing after the last one is made."""
        found, at = {}, 0
        for part in self.parts():
            found.update({n: part[n - at].to("cpu", copy=True) for n in numbers if at <= n < at + len(part)})
            at += len(part)
            if at > max(numbers):
                break
        return torch.stack([found[n] for n in numbers])

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        # RelayVSR's conditioning asks for every 15th frame like this, and for no other
        if getattr(func, "__name__", "") == "__getitem__" and type(args[1]) is list and args[0].pictures is None:
            return args[0].pick(args[1])
        return super().__torch_function__(func, types, args, kwargs)


def parts_of(images: torch.Tensor, size: int) -> Iterator[torch.Tensor]:
    """The frames of an IMAGE in order, `size` at a time. What is not made yet is never held in RAM as a whole."""
    if not isinstance(images, FramesInParts) or images.pictures is not None:
        yield from (images[i:i + size] for i in range(0, images.shape[0], size))
        return
    held: list[torch.Tensor] = []
    left = images.shape[0]
    for part in images.parts():
        held.extend(part)
        left -= len(part)
        del part
        while len(held) >= size or (held and not left):
            some = torch.stack(held[:size])
            del held[:size]
            yield some
            del some


def with_progress(parts: Iterable[torch.Tensor], frames: int) -> Iterator[torch.Tensor]:
    try:
        import comfy.utils

        bar = comfy.utils.ProgressBar(frames)
    except Exception:  # not inside ComfyUI
        bar = None
    for part in parts:
        count = len(part)
        yield part
        del part
        if bar is not None:
            bar.update(count)


def few(height: int, width: int) -> int:
    """How many frames of this size to work on at once: 200 MB of them, plus what the work itself needs."""
    return max(1, min(24, 16 * 1024 ** 2 // (height * width)))


def _on_card(part: torch.Tensor) -> torch.Tensor:
    """A few frames as float32 RGB where the work is fast. Stays where it is outside ComfyUI, and on any card but NVIDIA's."""
    device = part.device
    try:
        import comfy.model_management as mm

        if device.type == "cpu" and mm.get_torch_device().type == "cuda":
            device = mm.get_torch_device()
    except Exception:  # not inside ComfyUI
        pass
    return part[..., :3].to(device=device, dtype=torch.float32)


def _in_parts(images: torch.Tensor, work: Callable[[torch.Tensor, int], torch.Tensor]) -> torch.Tensor:
    """`work` on a few frames at a time, given as RGB and the number of the first. The result is where `images` is."""
    size = few(images.shape[1], images.shape[2])
    out = images.clone().float() if images.shape[-1] > 3 else torch.empty(images.shape, device=images.device, dtype=torch.float32)
    for first in range(0, images.shape[0], size):
        out[first:first + size, ..., :3] = work(_on_card(images[first:first + size]), first)
    return out


def _gaussian_kernel_1d(radius: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    r = max(1, int(radius))
    s = max(0.5, float(sigma))
    coords = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / s) ** 2)
    return k / k.sum().clamp_min(1e-8)


def _separable_blur_bchw(x: torch.Tensor, radius: int, sigma: float | None = None) -> torch.Tensor:
    """Fast separable Gaussian blur on [B, C, H, W] float32 with reflect padding."""
    r = max(1, int(radius))
    sig = float(sigma) if sigma is not None else max(1.0, r * 0.45)
    c = int(x.shape[1])
    k1 = _gaussian_kernel_1d(r, sig, x.device, x.dtype)
    kh = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    pad_h = min(r, max(0, int(x.shape[3]) - 1))
    pad_w = min(r, max(0, int(x.shape[2]) - 1))
    if pad_h < r or pad_w < r:
        x_p = F.pad(x, (r, r, r, r), mode="replicate")
    else:
        x_p = F.pad(x, (r, r, r, r), mode="reflect")
    out = F.conv2d(x_p, kh, groups=c)
    out = F.conv2d(out, kv, groups=c)
    return out


def _detect_offaxis_fft_peaks_torch(
    mean_luma_hw: torch.Tensor,
    period_min_px: float = 4.0,
    period_max_px: float = 48.0,
    peak_ratio_threshold: float = 8.0,
    axis_guard_bins: int = 3,
    fft_pad_px: int = 32,
    fft_highpass_sigma: float = 12.0,
    notch_radius_scale: float = 1.5,
) -> tuple[list[dict[str, float]], tuple[int, int]]:
    """Pure-PyTorch float32 port of flat-field-corrector's off-axis 2D rFFT periodic weave detector."""
    h, w = int(mean_luma_hw.shape[0]), int(mean_luma_hw.shape[1])
    pad = min(int(fft_pad_px), max(0, min(h, w) - 1))
    gray = mean_luma_hw.float().unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    if pad > 0:
        gray = F.pad(gray, (pad, pad, pad, pad), mode="reflect")
    hp_h, hp_w = int(gray.shape[-2]), int(gray.shape[-1])
    if hp_h < 16 or hp_w < 16:
        return [], (hp_h, hp_w)

    if fft_highpass_sigma > 0.0:
        r = max(2, min(min(hp_h, hp_w) // 6, int(round(fft_highpass_sigma * 2.5))))
        hp = gray - _separable_blur_bchw(gray, radius=r, sigma=fft_highpass_sigma)
    else:
        hp = gray - gray.mean()

    hp2d = hp[0, 0]
    win_y = torch.hann_window(hp_h, device=hp2d.device, dtype=torch.float32)
    win_x = torch.hann_window(hp_w, device=hp2d.device, dtype=torch.float32)
    spec = torch.fft.rfft2(hp2d * (win_y[:, None] * win_x[None, :]))
    power = (spec.real * spec.real + spec.imag * spec.imag).float()
    wf = int(power.shape[1])

    fy = torch.fft.fftfreq(hp_h, device=power.device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(hp_w, device=power.device, dtype=torch.float32)
    freq_mag = torch.hypot(fy[:, None], fx[None, :])
    f_min = 1.0 / float(max(period_min_px + 1.0, period_max_px))
    f_max = 1.0 / float(max(2.0, period_min_px))
    valid = (freq_mag >= f_min) & (freq_mag <= f_max)

    by_idx = torch.arange(hp_h, device=power.device, dtype=torch.int64)
    signed_by = torch.where(by_idx <= hp_h // 2, by_idx, by_idx - hp_h)[:, None]
    bx_idx = torch.arange(wf, device=power.device, dtype=torch.int64)[None, :]
    guard = int(axis_guard_bins)
    if guard > 0:
        valid = valid & (signed_by.abs() > guard) & (bx_idx > guard)
    else:
        valid = valid & ~((signed_by == 0) & (bx_idx == 0))
    if not bool(valid.any()):
        return [], (hp_h, hp_w)

    r_outer = min(8, max(3, min(hp_h, wf) // 6))
    r_inner = min(2, r_outer - 1)
    k_outer = 2 * r_outer + 1
    k_inner = 2 * r_inner + 1

    p4 = power.unsqueeze(0).unsqueeze(0)
    outer_mean = F.avg_pool2d(F.pad(p4, (r_outer, r_outer, r_outer, r_outer), mode="reflect"), k_outer, stride=1)[0, 0]
    inner_mean = F.avg_pool2d(F.pad(p4, (r_inner, r_inner, r_inner, r_inner), mode="reflect"), k_inner, stride=1)[0, 0]
    area_o, area_i = float(k_outer * k_outer), float(k_inner * k_inner)
    ring_mean = ((outer_mean * area_o - inner_mean * area_i) / max(1.0, area_o - area_i)).clamp_min(0.0)

    global_floor = float(power[valid].median().item()) * 0.25
    # Scaled from [0..255] abs_floor to [0..1] float32 units ((0.05/255) * H * W / 8)^2
    abs_floor = ((0.05 / 255.0) * float(hp_h) * float(hp_w) / 8.0) ** 2
    bg = torch.maximum(ring_mean, torch.tensor(max(global_floor, abs_floor), device=power.device)) + 1e-12
    ratio = power / bg

    local_max = F.max_pool2d(F.pad(p4, (3, 3, 3, 3), mode="replicate"), 7, stride=1)[0, 0]
    cand = valid & (ratio >= float(peak_ratio_threshold)) & (power >= local_max) & (power > 0.0)
    ys, xs = torch.nonzero(cand, as_tuple=True)
    if ys.numel() == 0:
        return [], (hp_h, hp_w)

    scores = ratio[ys, xs]
    order = torch.argsort(scores, descending=True)
    sigma_bins = max(0.75, 1.5 * float(notch_radius_scale))
    min_sep_sq = max(4.0, 2.0 * sigma_bins) ** 2

    peaks: list[dict[str, float]] = []
    for i in order.tolist():
        by, bx = int(ys[i].item()), int(xs[i].item())
        too_close = False
        for ex in peaks:
            dy = ((by - ex["bin_y"] + hp_h / 2.0) % hp_h) - hp_h / 2.0
            dx = float(bx) - ex["bin_x"]
            if (dy * dy + dx * dx) < min_sep_sq:
                too_close = True
                break
        if too_close:
            continue
        peaks.append({"bin_y": float(by), "bin_x": float(bx), "base_radius_bins": 1.5, "ratio": float(scores[i].item())})
        if len(peaks) >= 16:
            break
    return peaks, (hp_h, hp_w)


def _build_soft_notch_mask_torch(
    fft_shape: tuple[int, int],
    peaks: list[dict[str, float]],
    notch_depth: float,
    notch_radius_scale: float = 1.5,
    include_harmonics: bool = True,
    axis_guard_bins: int = 3,
    device: torch.device | None = None,
) -> torch.Tensor:
    hp_h, hp_w = int(fft_shape[0]), int(fft_shape[1])
    wf = hp_w // 2 + 1
    mask = torch.ones((hp_h, wf), device=device, dtype=torch.float32)
    if not peaks or notch_depth <= 1e-4:
        return mask

    y_idx = torch.arange(hp_h, device=device, dtype=torch.float32)[:, None]
    x_idx = torch.arange(wf, device=device, dtype=torch.float32)[None, :]
    guard = int(axis_guard_bins)
    for pk in peaks:
        by, bx = float(pk["bin_y"]), float(pk["bin_x"])
        sigma = max(0.75, float(pk.get("base_radius_bins", 1.5)) * float(notch_radius_scale))
        dy = ((y_idx - by + hp_h / 2.0) % hp_h) - hp_h / 2.0
        dx = x_idx - bx
        mask = mask * (1.0 - float(notch_depth) * torch.exp(-0.5 * (dy * dy + dx * dx) / (sigma * sigma)))
        if include_harmonics:
            signed_by = by if by <= hp_h / 2.0 else by - hp_h
            h2_sy, h2_bx = 2.0 * signed_by, 2.0 * bx
            if abs(h2_sy) <= hp_h / 2.0 and h2_bx <= float(wf - 1) and (abs(h2_sy) > guard and h2_bx > guard):
                h2_by = h2_sy % hp_h
                h2_sig = max(0.75, sigma * 0.85)
                dy2 = ((y_idx - h2_by + hp_h / 2.0) % hp_h) - hp_h / 2.0
                dx2 = x_idx - h2_bx
                mask = mask * (1.0 - float(notch_depth) * 0.7 * torch.exp(-0.5 * (dy2 * dy2 + dx2 * dx2) / (h2_sig * h2_sig)))
    mask[0, 0] = 1.0
    return mask.clamp(0.0, 1.0)


def _apply_sobel_detail_preserve_bchw(orig: torch.Tensor, corr: torch.Tensor, detail_preserve: float) -> torch.Tensor:
    """Pure float32 port of flat-field-corrector's edge-aware Sobel detail restoration."""
    dp = max(0.0, min(1.0, float(detail_preserve)))
    if dp <= 1e-4:
        return corr
    dev = corr.device
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3) * 0.25
    sobel_y = sobel_x.transpose(-2, -1).contiguous()
    corr_luma = _LUMA_W[0] * corr[:, 0:1] + _LUMA_W[1] * corr[:, 1:2] + _LUMA_W[2] * corr[:, 2:3]
    lp = F.pad(corr_luma, (1, 1, 1, 1), mode="reflect")
    grad = torch.sqrt(F.conv2d(lp, sobel_x) ** 2 + F.conv2d(lp, sobel_y) ** 2 + 1e-12)
    t = ((grad - 0.04) / 0.12).clamp(0.0, 1.0)
    edge_mask = t * t * (3.0 - 2.0 * t)

    lp_orig = _separable_blur_bchw(orig, radius=4, sigma=1.2)
    lp_corr = _separable_blur_bchw(corr, radius=4, sigma=1.2)
    off = 6.0 / 255.0
    local_gain = ((lp_corr + off) / (lp_orig + off).clamp_min(1e-4)).clamp(0.5, 2.0)
    hp_ref = (orig - lp_orig) * local_gain
    hp_corr = corr - lp_corr
    weight = dp * (0.15 + 0.85 * edge_mask)
    return (corr + weight * (hp_ref - hp_corr)).clamp(0.0, 1.0)


def _area(frames: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """[B, C, H, W] made smaller by averaging. MPS can only do that by whole factors, so there it happens on the processor."""
    if frames.device.type == "mps" and (frames.shape[-2] % size[0] or frames.shape[-1] % size[1]):
        return F.interpolate(frames.cpu(), size=size, mode="area").to(frames.device)
    return F.interpolate(frames, size=size, mode="area")


def measure_flat_field(images: torch.Tensor, seen: Callable[[int, torch.Tensor], None] | None = None) -> tuple[Any, Any, Any]:
    """What the flat field has to know about a whole shot, in one pass: its small mean picture, and the weave in it, standard and fine.

    `seen` gets every few frames as they pass, with the number of the first."""
    t_len, h, w = images.shape[:3]
    scale = min(1.0, 256.0 / float(max(h, w, 1)))
    size = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
    low = luma = 0
    first = 0
    for part in with_progress(parts_of(images, few(h, w)), t_len):
        if seen is not None:
            seen(first, part)
        first += len(part)
        rgb = _on_card(part).movedim(-1, 1)
        # MPS has no float64 tensors. Keep the wider temporal sums on CPU and CUDA.
        wide = torch.float32 if rgb.device.type == "mps" else torch.float64
        low = low + _area(rgb, size).to(wide).sum(dim=0, keepdim=True)
        luma = luma + (_LUMA_W[0] * rgb[:, 0] + _LUMA_W[1] * rgb[:, 1] + _LUMA_W[2] * rgb[:, 2]).to(wide).sum(dim=0)
    mean_luma = (luma / float(t_len)).float()
    fft_pad = min(32, max(0, min(h, w) - 1))

    def weave(**options):
        return (*_detect_offaxis_fft_peaks_torch(mean_luma, fft_pad_px=fft_pad, **options), fft_pad)

    # Desktop fine_weave_fft search range. Keep the wider legacy range for coarse screens.
    fine = weave(period_min_px=3.0, period_max_px=24.0, peak_ratio_threshold=7.0, fft_highpass_sigma=10.0)
    return (low / float(t_len)).float(), weave(), fine


def apply_flat_field_float32(
    images: torch.Tensor,
    strength: float = 0.35,
    blur_radius: int = 48,
    mode: str = "Guided (Vignette / Overlay)",
    detail_preserve: float = 0.35,
    chroma_strength: float = 0.60,
    *,
    notch_width: float = 1.5,
    notch_depth: float = 0.85,
    fine_mesh: bool = False,
    _calibration=None,
) -> torch.Tensor:
    """Float32 temporal flat-field + periodic-weave FFT notch correction (zero 8-bit quantization).

    Pure-PyTorch float32 port of flat-field-corrector supporting:
      - Guided (Vignette / Overlay): log-space luma + chroma-weighted flat-field gain
      - Fine Weave FFT: off-axis 2D rFFT periodic mesh/weave notching + Sobel detail preserve
      - Hybrid Mesh (Guided + FFT): both combined
    """
    st = max(0.0, min(2.0, float(strength)))
    if st <= 1e-4 or images.ndim != 4 or images.shape[0] == 0:
        return images

    h, w = images.shape[1:3]
    m_low = str(mode or "guided").lower()
    do_guided = ("guided" in m_low) or ("hybrid" in m_low) or ("vignette" in m_low)
    do_fft = ("fft" in m_low) or ("weave" in m_low) or ("hybrid" in m_low)
    if not do_guided and not do_fft:
        do_guided = True

    # A few frames of a shot need the statistics of all of it, never an estimate from themselves.
    mean_low, *weaves = _calibration or measure_flat_field(images)
    dev = _on_card(images[:1]).device
    gain_delta_bchw = None
    if do_guided:
        sh, sw = mean_low.shape[-2:]
        scale = min(1.0, 256.0 / float(max(h, w, 1)))
        max_rad = max(2, min(sh, sw) // 6)
        rad_scaled = max(2, min(max_rad, int(round(float(blur_radius) * scale))))
        field_low = _separable_blur_bchw(mean_low, radius=rad_scaled, sigma=max(1.5, rad_scaled * 0.45))
        black_off = 6.0 / 255.0
        log_field = torch.log((field_low + black_off).clamp_min(1e-4))
        pat_log = log_field - log_field.mean(dim=(2, 3), keepdim=True)
        luma_p = pat_log.mean(dim=1, keepdim=True)
        chroma_p = pat_log - luma_p
        pat_eff = luma_p + chroma_p * max(0.0, min(1.0, float(chroma_strength)))
        gain_low = torch.exp(-pat_eff * st).clamp(0.65, 1.50)
        gain_full = F.interpolate(gain_low, size=(h, w), mode="bicubic", align_corners=False).clamp(0.65, 1.50)
        gain_delta_bchw = (gain_full - 1.0).to(dev)

    notch_mask = None
    fft_pad = 0
    if do_fft and notch_depth > 0:
        peaks, fft_shape, fft_pad = weaves[1 if fine_mesh else 0]
        if peaks:
            notch_mask = _build_soft_notch_mask_torch(
                fft_shape, peaks, notch_depth=min(1.0, notch_depth * st),
                notch_radius_scale=max(0.5, min(4.0, notch_width)), device=dev,
            ).unsqueeze(0).unsqueeze(0)

    black_off = 6.0 / 255.0

    def correct(part: torch.Tensor, _first: int) -> torch.Tensor:
        orig_bchw = part.movedim(-1, 1)
        blk = orig_bchw
        if gain_delta_bchw is not None:
            blk = (blk + (blk + black_off) * gain_delta_bchw).clamp(0.0, 1.0)
        if notch_mask is not None:
            y = _LUMA_W[0] * blk[:, 0:1] + _LUMA_W[1] * blk[:, 1:2] + _LUMA_W[2] * blk[:, 2:3]
            y_pad = F.pad(y, (fft_pad, fft_pad, fft_pad, fft_pad), mode="reflect") if fft_pad > 0 else y
            ph, pw = int(y_pad.shape[-2]), int(y_pad.shape[-1])
            y_out = torch.fft.irfft2(torch.fft.rfft2(y_pad, dim=(-2, -1)) * notch_mask, s=(ph, pw), dim=(-2, -1))
            if fft_pad > 0:
                y_out = y_out[..., fft_pad : fft_pad + h, fft_pad : fft_pad + w]
            blk = (blk + (y_out - y)).clamp(0.0, 1.0)
            if float(detail_preserve) > 1e-4:
                blk = _apply_sobel_detail_preserve_bchw(orig_bchw, blk, detail_preserve)
        return blk.movedim(1, -1)

    return _in_parts(images, correct)


def new_scene(before: torch.Tensor, after: torch.Tensor) -> bool:
    """Whether two [3, 32, 32] thumbnails show different pictures, rather than the same one brighter, darker or a little later.

    How far apart they are does not tell: a flash is further from its neighbours than most cuts. So compare what is where."""
    if float((after - before).abs().mean()) < 0.02:  # nearly the same, or nearly nothing to see in a fade
        return False
    weights = before.new_tensor(_LUMA_W)
    a, b = (torch.tensordot(weights, t, dims=1).flatten() for t in (before, after))
    a, b = a - a.mean(), b - b.mean()
    if max(float(a.std()), float(b.std())) < 0.01:  # two empty pictures: only the light changed
        return False
    return float((a * b).sum()) <= 0.5 * float(a.norm() * b.norm())


def deflicker_gains(
    images: torch.Tensor, strength: float = 0.35, window: int = 5, cut_threshold: float = 0.22
) -> tuple[torch.Tensor, int]:
    """What to multiply every frame with against flicker, [frames, 1, 1, 3], and the number of hard cuts. Takes one pass.

    Every scene is evened out by itself, so none is pulled towards the light of the next one. A single flash above
    `cut_threshold` counts as a scene too, and survives."""
    st = max(0.0, min(1.0, float(strength)))
    half = max(3, int(window) | 1) // 2  # odd window >= 3
    means: list[torch.Tensor] = []
    cuts, before = [0], None
    for part in with_progress(parts_of(images, few(images.shape[1], images.shape[2])), images.shape[0]):
        rgb = _on_card(part).movedim(-1, 1)
        for frame, small in zip(rgb.mean(dim=(2, 3)).cpu(), _area(rgb, (32, 32)).cpu(), strict=True):
            if before is not None:
                apart = float((small - before).abs().mean())
                if apart >= max(0.05, float(cut_threshold)) or new_scene(before, small):
                    cuts.append(len(means))
            means.append(frame)
            before = small
    cuts.append(len(means))

    rgb_means = torch.stack(means)  # [T, 3]
    luma = (rgb_means * torch.tensor(_LUMA_W)).sum(dim=-1, keepdim=True).clamp_min(1e-4)  # [T, 1]
    gains = torch.ones_like(rgb_means)
    for s0, s1 in zip(cuts, cuts[1:]):
        if s1 - s0 < 3:
            continue
        for i in range(s0, s1):
            lo, hi = max(s0, i - half), min(s1, i + half + 1)
            # Trimmed temporal mean (drops min & max when window >= 5) so alternating 2-frame
            # flicker smooths cleanly while single-frame flashes/outliers never pull neighbors
            win_luma, win_rgb = luma[lo:hi], rgb_means[lo:hi]
            if hi - lo >= 5:
                win_luma, win_rgb = (torch.sort(x, dim=0)[0][1:-1] for x in (win_luma, win_rgb))
            luma_gain = (win_luma.mean(dim=0) / luma[i]).clamp(0.82, 1.22)
            # Blend 70% luma gain + 30% gentle per-channel balance so color casts don't flicker either
            ch_gain = (win_rgb.mean(dim=0) / rgb_means[i].clamp_min(1e-4)).clamp(0.88, 1.14)
            gains[i] = 1.0 + st * (0.70 * luma_gain + 0.30 * ch_gain - 1.0)
    return gains[:, None, None, :], len(cuts) - 2


def apply_temporal_deflicker_float32(
    images: torch.Tensor,
    strength: float = 0.35,
    window: int = 5,
    cut_threshold: float = 0.22,
) -> tuple[torch.Tensor, int]:
    """Cut-aware float32 temporal deflicker (stabilizes luminance + gentle chroma exposure). Returns (images, cuts)."""
    if float(strength) <= 1e-4 or images.shape[0] < 3:
        return images, 0
    gains, cuts = deflicker_gains(images, strength, window, cut_threshold)
    return _in_parts(images, lambda part, first: (part * gains[first:first + len(part)].to(part.device)).clamp_(0.0, 1.0)), cuts


def apply_finish_float32(
    images: torch.Tensor,
    sharpen: float = 0.0,
    exposure_ev: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    film_grain: float = 0.0,
    grain_seed: int = 42,
    first_frame: int = 0,
) -> torch.Tensor:
    """Float32 DI Finish pass: Exposure -> Contrast -> Saturation -> Luma Unsharp -> Filmic Grain (last!).

    All parameters at neutral defaults (0.0 / 1.0) return the input untouched in 0.000s. `first_frame` is the place of
    `images` in the film: every frame gets its own grain, the same one however the film is divided.
    """
    sh = max(0.0, min(2.0, float(sharpen)))
    ev = max(-2.0, min(2.0, float(exposure_ev)))
    ct = max(0.2, min(2.5, float(contrast)))
    sat = max(0.0, min(2.5, float(saturation)))
    gr = max(0.0, min(0.25, float(film_grain)))

    is_noop = (
        sh <= 1e-4
        and abs(ev) <= 1e-4
        and abs(ct - 1.0) <= 1e-4
        and abs(sat - 1.0) <= 1e-4
        and gr <= 1e-4
    )
    if is_noop or images.ndim != 4 or images.shape[0] == 0:
        return images

    exp_mul = float(2.0 ** ev) if abs(ev) > 1e-4 else 1.0

    def develop(blk: torch.Tensor, first: int) -> torch.Tensor:
        w_vec = torch.tensor(_LUMA_W, device=blk.device, dtype=torch.float32).view(1, 1, 1, 3)
        # 1. Exposure (EV stops)
        if abs(ev) > 1e-4:
            blk = blk * exp_mul

        # 2. Contrast around mid-grey 0.5
        if abs(ct - 1.0) > 1e-4:
            blk = (blk - 0.5) * ct + 0.5

        # 3. Saturation (Rec.709 luminance preserving)
        if abs(sat - 1.0) > 1e-4:
            luma = (blk * w_vec).sum(dim=-1, keepdim=True)
            blk = luma + sat * (blk - luma)

        # 4. Luminance-only Unsharp Mask (sharpens crisp detail without amplifying chroma noise)
        if sh > 1e-4:
            luma = (blk * w_vec).sum(dim=-1, keepdim=True).movedim(-1, 1)  # [B, 1, H, W]
            blurred = _separable_blur_bchw(luma, radius=2, sigma=1.1)
            detail = (luma - blurred).movedim(1, -1)  # [B, H, W, 1]
            blk = blk + sh * detail

        # 5. Filmic Grain (applied DEAD LAST, subtle luminance-weighted bell curve so blacks/whites stay clean)
        if gr > 1e-4:
            b_c, h_c, w_c, _ = blk.shape
            luma = (blk * w_vec).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            # Midtone envelope peaks at luma=0.5, tapers cleanly toward pure black & clipped highlights
            env = 4.0 * luma * (1.0 - luma)
            env = 0.25 + 0.75 * env
            # Mostly monochromatic organic grain + 15% subtle chroma texture
            gen = torch.Generator(device=blk.device)
            noise = torch.empty((b_c, h_c, w_c, 4), device=blk.device)
            for i in range(b_c):
                gen.manual_seed((int(grain_seed) * 1_000_003 + first_frame + first + i) & 0x7FFFFFFFFFFF)
                noise[i].normal_(generator=gen)
            blk = blk + (0.85 * noise[..., :1] + 0.15 * noise[..., 1:]) * (gr * 0.45) * env
        return blk.clamp(0.0, 1.0)

    return _in_parts(images, develop)


def _sound_from(container: Any, begin: float, seconds: float) -> dict[str, Any] | None:
    """The first sound track from `begin` on, a time in the file, and `seconds` long at most. 0 takes all of it.

    A track may start later than the picture. Then the gap is silence, or everybody would speak too early."""
    track = container.streams.audio[0]
    starts = float((track.start_time or 0) * (track.time_base or 0))
    sound = _decode_audio_from_container(container, begin + seconds - starts if seconds else 1e6)
    if sound is None:
        return None
    rate = sound["sample_rate"]
    skip = round((begin - starts) * rate)
    wave = sound["waveform"][..., skip:] if skip > 0 else F.pad(sound["waveform"], (-skip, 0))
    if seconds:
        wave = wave[..., :round(seconds * rate)]
    return {**sound, "waveform": wave.contiguous()} if wave.shape[-1] else None


def _film_times(path: str) -> tuple[list[int] | None, list[float], float]:
    """When each picture of a video is shown, without decoding any: in the file's own ticks, in seconds, and its frame rate."""
    import av

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"[CraftyMediaLoader] No video stream in {path}")
        track = container.streams.video[0]
        fps = float(track.average_rate or track.base_rate or 24.0)
        # A clip cut without encoding still holds the pictures in front of the cut, marked as hidden
        pictures = [p for p in container.demux(track) if p.size and not p.is_discard]
        if not pictures:
            raise ValueError(f"[CraftyMediaLoader] There is not one picture in {path}")
        ticks = [p.pts for p in pictures]
        if "avi" in container.format.name or None in ticks:  # an AVI knows only the order. What stands in pts is a guess
            places = [i if p.dts is None else p.dts * track.time_base * fps for i, p in enumerate(pictures)]
            return None, [float(place) / fps for place in sorted(places)], fps
        ticks.sort()
        return ticks, [float(t * track.time_base) for t in ticks], fps


def _read_pictures(path: str, ticks: list[int] | None, wanted: dict[int, int]) -> Iterator[tuple[int, torch.Tensor]]:
    """The pictures of a video whose numbers are in `wanted`, in order, each with its number."""
    import av

    first, last = min(wanted), max(wanted)
    for jump in (True, False) if ticks and first > 48 else (False,):
        with av.open(path) as container:
            track = container.streams.video[0]
            track.codec_context.thread_type = "AUTO"
            if jump:
                container.seek(ticks[first], stream=track)
            number = -1
            for frame in container.decode(track):
                _stop_if_cancelled()
                number = bisect.bisect_left(ticks, frame.pts) if ticks and frame.pts is not None else number + 1
                if jump and number > first:
                    break  # landed behind it: read from the start instead
                jump = False
                if number in wanted:
                    yield number, _upright(frame, frame.format.components[0].bits > 8)
                if number >= last:
                    return
            else:
                return


def load_video_range_float32(
    path: str,
    start_seconds: float = 0.0,
    duration_seconds: float = 0.0,
    force_fps: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any] | None, float, dict[str, Any]]:
    """A video range via PyAV preserving 10-bit precision as float32 [T, H, W, 3] + synced AUDIO. The pictures stay in the file
    until somebody takes them, and leave it a few at a time.

    With `force_fps` the clip keeps its speed: at 24, of the 60 pictures a phone films in a second only the 24 that are
    due are used, and of a slower clip each one shows for longer.

    Returns (images_float32, audio_dict_or_none, effective_fps, meta_dict).
    """
    import av

    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"[CraftyMediaLoader] Video file not found: {path!r}")
    start_s = max(0.0, float(start_seconds or 0.0))
    dur_s = max(0.0, float(duration_seconds or 0.0))

    ticks, times, src_fps = _film_times(path)
    eff_fps = float(force_fps or 0.0) or src_fps
    most = max(1, round(dur_s * eff_fps)) if dur_s > 0.0 else 10**9
    shown: dict[int, int] = {}  # which pictures are due, and for how many frames each one shows
    count = 0
    for i, now in enumerate(times):
        due = i - round(start_s * src_fps)
        if force_fps:
            due = math.floor((now - times[0] - start_s) * eff_fps + 0.499)  # at half the rate every other one, not the first two
        if due >= count:
            upto = min(due + 1, most)
            shown[i], count = upto - count, upto
            if count >= most:
                break
    if not shown:
        raise ValueError(f"[CraftyMediaLoader] {os.path.basename(path)} is {len(times) / src_fps:.2f} s long, so it has nothing at {start_s:.2f} s.")
    if force_fps:  # the last picture lasts as long as in the file
        upto = min(most, round((times[-1] - times[0] + 1 / src_fps - start_s) * eff_fps))
        shown[max(shown)] += max(0, upto - count)
        count = max(count, upto)

    with av.open(path) as container:
        first = next(container.decode(video=0))
        height, width = _upright(first).shape[:2]
        has_track = bool(container.streams.audio)
        audio_dict = _sound_from(container, times[0] + start_s, dur_s) if has_track else None
    if has_track and audio_dict is None:
        log.warning(f"[CraftyMediaLoader] The sound of {os.path.basename(path)} cannot be read, or there is none in this range.")

    def pictures() -> Iterator[torch.Tensor]:
        have, picture = 0, None
        for number, picture in _read_pictures(path, ticks, shown):
            for _ in range(shown[number]):
                yield picture[None]
                have += 1
        if picture is None:
            raise ValueError(f"[CraftyMediaLoader] No picture of {path} could be decoded.")
        if have < count:
            log.warning(f"[CraftyMediaLoader] {os.path.basename(path)} breaks off after {have} of {count} pictures. The last one is held.")
        for _ in range(count - have):
            yield picture[None]

    meta = {
        "width": width,
        "height": height,
        "frames": count,
        "src_fps": src_fps,
        "eff_fps": eff_fps,
        "bit_depth": first.format.components[0].bits,
        "has_audio": audio_dict is not None,
        "unread_audio": has_track and audio_dict is None,
        "start_seconds": start_s,
        "duration_seconds": count / max(1.0, eff_fps),
    }
    return FramesInParts.of(count, height, width, pictures), audio_dict, eff_fps, meta
