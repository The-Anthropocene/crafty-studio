"""Local Refine previews. Only display PNGs ever become 8-bit."""

import asyncio
import base64
import secrets
import threading
import time
from collections import OrderedDict
from io import BytesIO
from ipaddress import ip_address
from urllib.parse import urlsplit

import torch
from aiohttp import web
from PIL import Image

from .refine_kernels import apply_flat_field_float32, measure_flat_field
from .refine_nodes import FLAT_FIELD_MODES

# Float RGB at native resolution. A UHD frame alone needs 95 MiB.
_SHOT_BYTES = 108 * 1024**2
_CACHE_BYTES = 160 * 1024**2
_TTL = 600
_cache = OrderedDict()
_lock = threading.Lock()
_render_lock = threading.Lock()


def _discard(ticket):
    with _lock:
        _cache.pop(ticket, None)


@torch.inference_mode()
def capture(images, fps):
    count, height, width, channels = images.shape
    if channels < 3 or not count or min(height, width) < 2:
        raise ValueError("Choose at least one RGB frame, at least 2 × 2 pixels.")
    n = min(9, count, _SHOT_BYTES // (height * width * 12))
    if not n:
        raise ValueError("Preview is limited to 108 MiB per capture. Try a smaller source.")
    indices = [count // 2] if n == 1 else [round(i * (count - 1) / (n - 1)) for i in range(n)]
    # A slice or a contiguous view can retain an entire video. Copy only the chosen RGB frames.
    samples = torch.empty((n, height, width, 3), dtype=torch.float32, device="cpu")

    def keep(first, part):
        for i, frame in enumerate(indices):
            if first <= frame < first + len(part):
                samples[i].copy_(part[frame - first, ..., :3])

    # Full-shot calibration may run on the graphics card. Keep no device tensors between requests.
    mean, weave, fine = measure_flat_field(images, keep)
    mean = mean.cpu()
    size = samples.nbytes + mean.nbytes
    ticket = secrets.token_urlsafe(24)
    timer = threading.Timer(_TTL, _discard, args=(ticket,))
    timer.daemon = True
    with _lock:
        while len(_cache) >= 3 or size + sum(row[0] for row in _cache.values()) > _CACHE_BYTES:
            _, row = _cache.popitem(last=False)
            row[1].cancel()
        _cache[ticket] = (size, timer, samples, (mean, weave, fine))
        timer.start()
    return dict(ticket=ticket, indices=indices, count=count, width=width, height=height, fps=fps,
                modes=FLAT_FIELD_MODES, peaks=len(weave[0]), fine_peaks=len(fine[0]))


def _png(rgb):
    buffer = BytesIO()
    pixels = (rgb.clamp(0, 1) * 255).round().byte().numpy()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _settings(values):
    required = {"mode", "strength", "blur_radius", "detail_preserve"}
    optional = {"fine_mesh", "notch_depth", "notch_width"}
    if not isinstance(values, dict) or not required <= values.keys() <= required | optional:
        raise ValueError("Invalid Flat Field settings.")
    if values["mode"] not in FLAT_FIELD_MODES:
        raise ValueError("Choose a Refine Flat Field mode.")
    if type(values["blur_radius"]) is not int or not 16 <= values["blur_radius"] <= 160:
        raise ValueError("Choose a radius from 16 to 160 pixels.")
    if type(values.get("fine_mesh", False)) is not bool:
        raise ValueError("Choose a mesh range.")
    for key, low, high in (("strength", 0, 2), ("detail_preserve", 0, 1),
                           ("notch_width", 0.5, 4), ("notch_depth", 0, 1)):
        if key in values and (type(values[key]) not in (int, float) or not low <= values[key] <= high):
            raise ValueError(f"Choose {key} between {low} and {high}.")
    return values


@torch.inference_mode()
def render(ticket, index, settings, original):
    options = _settings(settings)
    with _render_lock:
        start = time.monotonic()
        with _lock:
            _, _, samples, calibration = _cache[ticket]
        if type(index) is not int or not 0 <= index < len(samples):
            raise ValueError("Choose one of the sampled frames.")
        before = samples[index:index + 1]
        after = apply_flat_field_float32(before, _calibration=calibration, **options)
        delta = (after[0] - before[0]).abs()
        # Amplify before display conversion so sub-8-bit changes are visible.
        result = dict(before=_png(before[0]) if original else None, after=_png(after[0]),
                      difference=_png(delta * 6), delta=float(delta.mean()))
        result["ms"] = round(1000 * (time.monotonic() - start))
        return result


def _local(request):
    try:
        origin = request.headers.get("Origin")
        return (
            ip_address(request.remote).is_loopback
            and urlsplit("//" + request.host).hostname in ("localhost", "127.0.0.1", "::1")
            and (not origin or origin == request.scheme + "://" + request.host)
            and request.headers.get("X-Crafty-Tuner") == "1"
            and not any(k in request.headers for k in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host"))
        )
    except (TypeError, ValueError):
        return False


_gate = asyncio.Semaphore(1)


async def preview(request):
    if not _local(request):
        raise web.HTTPForbidden(text="Use localhost on the computer running ComfyUI.")
    if request.content_type != "application/json" or not 0 < (request.content_length or 0) <= 2048:
        raise web.HTTPBadRequest(text="Invalid preview request.")
    try:
        body = await request.json()
        if (not isinstance(body, dict) or set(body) != {"ticket", "index", "settings", "original"}
                or not isinstance(body["ticket"], str) or type(body["original"]) is not bool):
            raise ValueError("Invalid preview request.")
        async with _gate:
            data = await asyncio.to_thread(render, **body)
    except KeyError as exc:
        raise web.HTTPGone(text="Capture expired. Select Preview flat field and run again.") from exc
    except (ValueError, RuntimeError) as exc:
        raise web.HTTPBadRequest(text=str(exc)[:260]) from exc
    return web.json_response(data, headers={"Cache-Control": "no-store"})
