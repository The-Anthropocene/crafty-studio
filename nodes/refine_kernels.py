"""Pure float32 PyTorch video refinement kernels & 10-bit-preserving PyAV media I/O.

Every kernel operates strictly in float32 [T, H, W, 3] (range [0.0, 1.0]) so 10-bit
masters never suffer 8-bit quantization banding between stages.

Stage order matches standard DI finishing pipelines:
  1. Repair    -> apply_flat_field_float32 (removes fixed illumination/vignette/banding before tracking)
  2. Stabilise -> apply_temporal_deflicker_float32 (cut-aware luminance/chroma rolling stabilizer)
  3. Finish    -> apply_finish_float32 (exposure, contrast, saturation, luminance unsharp, filmic grain last)
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_LUMA_W = (0.2126, 0.7152, 0.0722)  # Rec.709 luminance weights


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


def _mean_field(images: torch.Tensor, chunk_size: int):
    t_len, h, w, _ = images.shape
    dev = images.device
    # MPS has no float64 tensors. Keep the wider temporal sums on CPU and CUDA.
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    scale = min(1.0, 256.0 / float(max(h, w, 1)))
    sh = max(8, int(round(h * scale)))
    sw = max(8, int(round(w * scale)))
    acc = torch.zeros((1, 3, sh, sw), device=dev, dtype=acc_dtype)
    # MPS area pooling requires integral ratios. Sum first so only one RGB
    # frame per chunk crosses to CPU for the same linear area resampling.
    cpu_area = dev.type == "mps" and (h % sh != 0 or w % sw != 0)
    for start in range(0, t_len, max(1, chunk_size)):
        sl = images[start : start + chunk_size, ..., :3].float().movedim(-1, 1)
        if cpu_area:
            partial = sl.sum(dim=0, keepdim=True).cpu()
            acc += F.interpolate(partial, size=(sh, sw), mode="area").to(dev)
        else:
            reduced = F.interpolate(sl, size=(sh, sw), mode="area")
            acc += reduced.to(acc_dtype).sum(dim=0, keepdim=True)
    mean_low = (acc / float(t_len)).float()

    return mean_low


def _weave_analysis(images: torch.Tensor, chunk_size: int, *, fine_mesh=False, both=False):
    t_len, h, w, _ = images.shape
    dev = images.device
    # MPS has no float64 tensors. Keep the wider temporal sums on CPU and CUDA.
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    # Compute temporal mean luma at full res to isolate persistent periodic weave peaks
    acc_l = torch.zeros((h, w), device=dev, dtype=acc_dtype)
    for start in range(0, t_len, max(1, chunk_size)):
        sl = images[start : start + chunk_size, ..., :3].float()
        l_sl = _LUMA_W[0] * sl[..., 0] + _LUMA_W[1] * sl[..., 1] + _LUMA_W[2] * sl[..., 2]
        acc_l += l_sl.to(acc_dtype).sum(dim=0)
    mean_luma = (acc_l / float(t_len)).float()
    fft_pad = min(32, max(0, min(h, w) - 1))

    def detect(fine):
        # Desktop fine_weave_fft search range. Keep the wider legacy range for coarse screens.
        options = dict(period_min_px=3.0, period_max_px=24.0, peak_ratio_threshold=7.0,
                       fft_highpass_sigma=10.0) if fine else {}
        peaks, shape = _detect_offaxis_fft_peaks_torch(mean_luma, fft_pad_px=fft_pad, **options)
        return peaks, shape, fft_pad

    # Preview can switch bands without retaining full frames or computing the mean twice.
    return (detect(False), detect(True)) if both else detect(fine_mesh)


def apply_flat_field_float32(
    images: torch.Tensor,
    strength: float = 0.35,
    blur_radius: int = 48,
    chunk_size: int = 24,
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

    t_len, h, w, _ = images.shape
    dev = images.device
    m_low = str(mode or "guided").lower()
    do_guided = ("guided" in m_low) or ("hybrid" in m_low) or ("vignette" in m_low)
    do_fft = ("fft" in m_low) or ("weave" in m_low) or ("hybrid" in m_low)
    if not do_guided and not do_fft:
        do_guided = True

    # A tuner sample reuses the full shot's statistics, never a single-frame estimate.
    gain_delta_bchw = None
    if do_guided:
        mean_low = _mean_field(images, chunk_size) if _calibration is None else _calibration[0]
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
        gain_delta_bchw = gain_full - 1.0

    notch_mask = None
    fft_pad = 0
    if do_fft and notch_depth > 0:
        peaks, fft_shape, fft_pad = (
            _weave_analysis(images, chunk_size, fine_mesh=fine_mesh)
            if _calibration is None else _calibration[2 if fine_mesh else 1]
        )
        if peaks:
            notch_mask = _build_soft_notch_mask_torch(
                fft_shape, peaks, notch_depth=min(1.0, notch_depth * st),
                notch_radius_scale=max(0.5, min(4.0, notch_width)), device=dev,
            ).unsqueeze(0).unsqueeze(0)

    out = images.clone().float()
    black_off = 6.0 / 255.0
    for start in range(0, t_len, max(1, chunk_size)):
        end = min(t_len, start + chunk_size)
        orig_bchw = out[start:end, ..., :3].movedim(-1, 1)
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
        out[start:end, ..., :3] = blk.movedim(1, -1).clamp(0.0, 1.0)
    return out


def detect_scene_cuts_float32(images: torch.Tensor, threshold: float = 0.22) -> list[int]:
    """Return 0-based frame indices where a hard scene cut occurs (plus 0 and T)."""
    t_len = int(images.shape[0])
    if t_len <= 1:
        return [0, t_len]
    thr = max(0.05, float(threshold))
    cuts = [0]
    # Only cut detection needs the area thumbnail. Keep the full clip on its device.
    cpu_area = images.device.type == "mps" and (images.shape[1] % 32 != 0 or images.shape[2] % 32 != 0)

    def thumbnail(i: int) -> torch.Tensor:
        frame = images[i : i + 1, ..., :3].float().movedim(-1, 1)
        return F.interpolate(frame.cpu() if cpu_area else frame, size=(32, 32), mode="area")

    prev_ds = thumbnail(0)
    for i in range(1, t_len):
        cur_ds = thumbnail(i)
        diff = float((cur_ds - prev_ds).abs().mean().item())
        if diff >= thr:
            cuts.append(i)
        prev_ds = cur_ds
    cuts.append(t_len)
    return cuts


def apply_temporal_deflicker_float32(
    images: torch.Tensor,
    strength: float = 0.35,
    window: int = 5,
    cut_threshold: float = 0.22,
) -> tuple[torch.Tensor, int]:
    """Cut-aware float32 temporal deflicker (stabilizes luminance + gentle chroma exposure).

    Automatically splits the sequence at hard cuts (and ignores single-frame flashes above
    cut_threshold) so cuts never bleed across boundaries and intentional flashes survive.
    Returns (stabilized_images, detected_cut_count).
    """
    st = max(0.0, min(1.0, float(strength)))
    t_len = int(images.shape[0])
    if st <= 1e-4 or t_len < 3:
        return images, 0

    win = max(3, int(window) | 1)  # odd window >= 3
    half = win // 2
    cuts = detect_scene_cuts_float32(images, threshold=cut_threshold)
    num_cuts = max(0, len(cuts) - 2)

    # Per-frame RGB means [T, 3]
    rgb_means = images[..., :3].float().mean(dim=(1, 2))  # [T, 3]
    w_vec = torch.tensor(_LUMA_W, device=images.device, dtype=torch.float32)
    luma = (rgb_means * w_vec).sum(dim=-1, keepdim=True).clamp_min(1e-4)  # [T, 1]

    out = images.clone().float()
    for seg_idx in range(len(cuts) - 1):
        s0, s1 = cuts[seg_idx], cuts[seg_idx + 1]
        seg_len = s1 - s0
        if seg_len < 3:
            continue
        seg_luma = luma[s0:s1]  # [L, 1]
        seg_rgb = rgb_means[s0:s1]  # [L, 3]
        for local_i in range(seg_len):
            lo = max(0, local_i - half)
            hi = min(seg_len, local_i + half + 1)
            # Trimmed temporal mean (drops min & max when window >= 5) so alternating 2-frame
            # flicker smooths cleanly while single-frame flashes/outliers never pull neighbors
            win_luma = seg_luma[lo:hi]
            win_rgb = seg_rgb[lo:hi]
            if win_luma.shape[0] >= 5:
                s_l, _ = torch.sort(win_luma, dim=0)
                s_r, _ = torch.sort(win_rgb, dim=0)
                target_luma = s_l[1:-1].mean(dim=0)
                target_rgb = s_r[1:-1].mean(dim=0)
            else:
                target_luma = win_luma.mean(dim=0)
                target_rgb = win_rgb.mean(dim=0)

            luma_gain = (target_luma / seg_luma[local_i].clamp_min(1e-4)).clamp(0.82, 1.22)
            # Blend 70% luma gain + 30% gentle per-channel balance so color casts don't flicker either
            ch_gain = (target_rgb / seg_rgb[local_i].clamp_min(1e-4)).clamp(0.88, 1.14)
            combined_gain = 0.70 * luma_gain + 0.30 * ch_gain
            gain = (1.0 + st * (combined_gain - 1.0)).view(1, 1, 3)

            idx = s0 + local_i
            out[idx, ..., :3] = (out[idx, ..., :3] * gain).clamp(0.0, 1.0)

    return out, num_cuts


def apply_finish_float32(
    images: torch.Tensor,
    sharpen: float = 0.0,
    exposure_ev: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    film_grain: float = 0.0,
    grain_seed: int = 42,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Float32 DI Finish pass: Exposure -> Contrast -> Saturation -> Luma Unsharp -> Filmic Grain (last!).

    All parameters at neutral defaults (0.0 / 1.0) return the input untouched in 0.000s.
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

    t_len = int(images.shape[0])
    out = images.clone().float()
    w_vec = torch.tensor(_LUMA_W, device=out.device, dtype=torch.float32).view(1, 1, 1, 3)
    exp_mul = float(2.0 ** ev) if abs(ev) > 1e-4 else 1.0

    gen = torch.Generator(device=out.device)
    gen.manual_seed(int(grain_seed) & 0x7FFFFFFF)

    for start in range(0, t_len, max(1, chunk_size)):
        end = min(t_len, start + chunk_size)
        blk = out[start:end, ..., :3]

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
            mono_n = torch.randn((b_c, h_c, w_c, 1), generator=gen, device=blk.device, dtype=torch.float32)
            rgb_n = torch.randn((b_c, h_c, w_c, 3), generator=gen, device=blk.device, dtype=torch.float32)
            noise = (0.85 * mono_n + 0.15 * rgb_n) * (gr * 0.45) * env
            blk = blk + noise

        out[start:end, ..., :3] = blk.clamp(0.0, 1.0)

    return out


def load_video_range_float32(
    path: str,
    start_seconds: float = 0.0,
    duration_seconds: float = 0.0,
    force_fps: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any] | None, float, dict[str, Any]]:
    """Decode a video range via PyAV preserving 10-bit precision into float32 [T, H, W, 3] + synced AUDIO.

    Returns (images_float32, audio_dict_or_none, effective_fps, meta_dict).
    """
    import av

    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"[CraftyMediaLoader] Video file not found: {path!r}")

    start_s = max(0.0, float(start_seconds or 0.0))
    dur_s = max(0.0, float(duration_seconds or 0.0))

    frames_f32: list[np.ndarray] = []
    audio_dict: dict[str, Any] | None = None
    src_fps = 24.0
    bit_depth = 8
    total_src_frames = 0

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"[CraftyMediaLoader] No video stream in {path}")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        if vstream.average_rate:
            src_fps = float(vstream.average_rate)
        elif vstream.base_rate:
            src_fps = float(vstream.base_rate)
        eff_fps = float(force_fps) if float(force_fps or 0.0) > 0.0 else src_fps

        pix_fmt = str(getattr(vstream.codec_context, "pix_fmt", "") or "")
        is_10bit = any(tok in pix_fmt for tok in ("10", "12", "16", "p010"))
        bit_depth = 10 if is_10bit else 8

        start_frame = int(round(start_s * src_fps))
        max_frames = int(round(dur_s * src_fps)) if dur_s > 0.0 else 0
        end_frame = (start_frame + max_frames) if max_frames > 0 else 0

        idx = 0
        for frame in container.decode(video=0):
            if idx >= start_frame:
                if is_10bit:
                    arr16 = frame.to_ndarray(format="rgb48le")
                    frames_f32.append(arr16.astype(np.float32) * (1.0 / 65535.0))
                else:
                    arr8 = frame.to_ndarray(format="rgb24")
                    frames_f32.append(arr8.astype(np.float32) * (1.0 / 255.0))
            idx += 1
            if end_frame > 0 and idx >= end_frame:
                break
        total_src_frames = idx

        # Extract exact time-aligned audio slice
        if container.streams.audio:
            try:
                astream = container.streams.audio[0]
                sr = int(astream.rate or 44100)
                container.seek(0)
                chunks: list[np.ndarray] = []
                for af in container.decode(audio=0):
                    a = af.to_ndarray()
                    if a.ndim == 1:
                        a = a[None, :]
                    elif a.shape[0] > a.shape[1] and a.shape[1] <= 8:
                        a = a.T
                    if np.issubdtype(a.dtype, np.integer):
                        a = a.astype(np.float32) / float(max(1, np.iinfo(a.dtype).max))
                    else:
                        a = a.astype(np.float32)
                    chunks.append(a)
                if chunks:
                    wf = np.concatenate(chunks, axis=-1)
                    s_samp = int(round(start_s * sr))
                    if dur_s > 0.0:
                        e_samp = s_samp + int(round(dur_s * sr))
                        wf = wf[:, s_samp:e_samp]
                    elif s_samp > 0:
                        wf = wf[:, s_samp:]
                    if wf.shape[-1] > 0:
                        audio_dict = {
                            "waveform": torch.from_numpy(wf.copy()).unsqueeze(0).contiguous(),
                            "sample_rate": sr,
                        }
            except Exception:
                audio_dict = None

    if not frames_f32:
        raise ValueError(
            f"[CraftyMediaLoader] Decoded 0 frames from {path} "
            f"(start_seconds={start_s}, duration_seconds={dur_s}, src_fps={src_fps:.2f})."
        )

    tensor = torch.from_numpy(np.stack(frames_f32, axis=0)).contiguous()
    meta = {
        "width": int(tensor.shape[2]),
        "height": int(tensor.shape[1]),
        "frames": int(tensor.shape[0]),
        "src_fps": src_fps,
        "eff_fps": eff_fps,
        "bit_depth": bit_depth,
        "has_audio": audio_dict is not None,
        "start_seconds": start_s,
        "duration_seconds": float(tensor.shape[0]) / max(1.0, eff_fps),
        "total_decoded_idx": total_src_frames,
    }
    return tensor, audio_dict, eff_fps, meta
