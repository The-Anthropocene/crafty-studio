"""The Hi-Res pass in pieces that fit next to the model.

2K has 3.5 times the pixels of the draft. An 8 s take in one go is 205,000 tokens: next to that the model no longer fits on
the card, so its weights travel through RAM in every step, and Windows starts paging. Here no piece is bigger than what the
draft needed, and the draft has just shown that the card can do that.

Tiles: every step gives H3 one tile after the other, each as a picture of its own, and blends its answers before the next step.
All tiles share one noise and one schedule, so there is no finished seam to hide afterwards.
Windows: a long clip runs in parts. Each starts on the finished last 22 frames of the one before, held in place, the way a
continued take starts on the end of the last take.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

FRAMES_PER_LATENT = (1, 4, 4, 4, 4)  # and so on: a clip of 5k + 2 latent frames has 17k + 5 frames
SOUND_PER_FRAME = 5 / 3  # latent sound steps per frame, at 24 frames a second
OVERLAP_T = 7  # latent frames that a window starts on: 22 frames, like the overlap between two takes
SHORTEST_WINDOW = 17  # latent frames, 56 frames
TILE_OVERLAP = 8  # latents, 128 px
TILE_PIXELS = 2_100_000  # 1080p is one tile, 2K is four
MOST_STRETCH = 1.35  # how far the shape of a tile may be from the shape of the picture
SMALLEST_PIECE, LARGEST_PIECE = 32_000, 62_000  # video tokens. Above, exact attention is most of the time
SMALLEST_START = 24  # latents, 384 px: the smallest that NVIDIA starts H3 with (Sol-H3)

MODES = ["Auto", "Whole picture", "Off"]

Tile = tuple[int, int, int, int]  # top, bottom, left, right, in latents


class Pieces(NamedTuple):
    tiles: list[Tile]
    windows: list[tuple[int, int]]  # first and end latent frame
    tokens: int  # everything H3 reads at once, for the largest piece

    def __str__(self) -> str:
        tile, longest = self.tiles[0], max(b - a for a, b in self.windows)
        where = f"{len(self.tiles)} tiles of {(tile[3] - tile[2]) * 16}x{(tile[1] - tile[0]) * 16}" if len(self.tiles) > 1 else "the whole picture"
        when = f"{len(self.windows)} windows of up to {_frame_starts(longest)[-1]} frames" if len(self.windows) > 1 else "the whole clip"
        return f"{where}, {when}, {self.tokens:,} tokens at once"


def _stretches(length: int, parts: int) -> list[tuple[int, int]]:
    """`parts` equal stretches of whole 32 px patches that cover `length` latents and overlap by at least TILE_OVERLAP."""
    if parts == 1:
        return [(0, length)]
    size = min(length, math.ceil((length + (parts - 1) * TILE_OVERLAP) / parts / 2) * 2)
    return [(s, s + size) for s in (round(i * (length - size) / (parts - 1) / 2) * 2 for i in range(parts))]


def _tiles(h: int, w: int) -> list[Tile]:
    """The fewest tiles below TILE_PIXELS that still have about the shape of the picture. H3 takes each for a whole picture."""
    best, best_score = [(0, h, 0, w)], None
    for rows in range(1, 9):
        for cols in range(1, 9):
            ys, xs = _stretches(h, rows), _stretches(w, cols)
            th, tw = ys[0][1], xs[0][1]
            if th * tw * 256 > TILE_PIXELS:
                continue
            stretch = math.exp(abs(math.log((tw / th) / (w / h))))
            score = (stretch > MOST_STRETCH, rows * cols, stretch)
            if best_score is None or score < best_score:
                best, best_score = [(*y, *x) for y in ys for x in xs], score
    return best


def _windows(total: int, longest: int) -> list[tuple[int, int]]:
    """Windows of at most `longest` latent frames, about equally long. They start on multiples of 5 and have 5k + 2 latent
    frames, because H3 knows no other clips."""
    if total <= longest:
        return [(0, total)]
    longest = (max(longest, SHORTEST_WINDOW) - 2) // 5 * 5 + 2
    if total <= longest:
        return [(0, total)]
    count = math.ceil((total - OVERLAP_T) / (longest - OVERLAP_T))
    stride = math.ceil((total - OVERLAP_T) / count / 5) * 5
    return [(i * stride, min(total, (i + 1) * stride + OVERLAP_T)) for i in range(count)]


def plan(mode: str, t: int, h: int, w: int, draft_tokens: int, other_tokens: int = 0, draft_per_frame: int = 0) -> Pieces:
    """How to cut a Hi-Res pass over `t` x `h` x `w` latents. `draft_tokens` is everything H3 read at once for the draft,
    `other_tokens` what every piece reads besides the video (the prompt and the pictures), and `draft_per_frame` what the IC
    refiner reads of the draft in each latent frame."""
    tiles = _tiles(h, w) if mode == "Auto" else [(0, h, 0, w)]
    per_frame = max(
        ((y1 - y0 + 1) // 2) * ((x1 - x0 + 1) // 2) + math.ceil(draft_per_frame * (y1 - y0) * (x1 - x0) / (h * w))
        for y0, y1, x0, x1 in tiles
    )
    windows = [(0, t)]
    if mode != "Off":
        windows = _windows(t, min(LARGEST_PIECE, max(SMALLEST_PIECE, int(1.1 * draft_tokens) - other_tokens)) // per_frame)
    return Pieces(tiles, windows, max(b - a for a, b in windows) * per_frame + other_tokens)


# ── Tiles ────────────────────────────────────────────────────────────────────


def _falloff(a: int, b: int, before: int, after: int) -> torch.Tensor:
    """Weights of one tile along one side: 1 inside, and down to almost nothing across what it shares with a neighbour."""
    i = torch.arange(b - a, dtype=torch.float32) + 0.5
    weight = torch.ones(b - a)
    if before:
        weight = torch.minimum(weight, i / before)
    if after:
        weight = torch.minimum(weight, (b - a - i) / after)
    return weight


def _shared(spans: set[tuple[int, int]], span: tuple[int, int]) -> tuple[int, int]:
    """How much a stretch shares with the one before and the one after it."""
    ordered = sorted(spans)
    i = ordered.index(span)
    return (ordered[i - 1][1] - span[0] if i else 0), (span[1] - ordered[i + 1][0] if i + 1 < len(ordered) else 0)


def _conditions_in(c: dict[str, Any], tile: Tile, h: int, w: int, t: int) -> dict[str, Any]:
    """What H3 reads besides the video, for one tile. The pictures of the cast stay whole."""
    y0, y1, x0, x1 = tile
    out = dict(c)
    if c.get("denoise_mask") is not None:
        out["denoise_mask"] = c["denoise_mask"][..., y0:y1, x0:x1]
    payload = c.get("minimax_payload")
    if payload is None:
        return out
    guides = [
        {**g, "latent": g["latent"][..., y0:y1, x0:x1]} if g.get("latent") is not None else g
        for g in payload.get("keyframes") or []
    ]
    refs = []
    for r in payload.get("refs") or []:
        if r["kind"] in ("video", "video_audio") and r["latent_t"] == t:  # the draft of an IC refiner: the same part of it
            rh, rw = r["latent_h"], r["latent_w"]
            a, b = y0 * rh // h // 2 * 2, min(rh, math.ceil(y1 * rh / h / 2) * 2)
            e, f = x0 * rw // w // 2 * 2, min(rw, math.ceil(x1 * rw / w / 2) * 2)
            r = {**r, "latent": r["latent"][..., a:b, e:f], "latent_h": b - a, "latent_w": f - e}
        refs.append(r)
    out["minimax_payload"] = {
        **{k: v for k, v in payload.items() if k != "layout"},  # H3 builds the layout anew for the size of the tile
        "keyframes": guides, "refs": refs,
        "cond_video_latents": [g["latent"] for g in guides if g.get("latent") is not None] + [r["latent"] for r in refs if r.get("latent") is not None],
    }
    return out


def in_tiles(model: Any, tiles: list[Tile]) -> Any:
    """A copy of `model` that reads the picture tile by tile in every step."""
    if len(tiles) < 2:
        return model
    ys, xs = {(t[0], t[1]) for t in tiles}, {(t[2], t[3]) for t in tiles}
    weights = [
        _falloff(y0, y1, *_shared(ys, (y0, y1)))[:, None] * _falloff(x0, x1, *_shared(xs, (x0, x1)))[None, :]
        for y0, y1, x0, x1 in tiles
    ]
    model = model.clone()
    inner = model.model_options.get("model_function_wrapper")

    def read(apply_model: Callable, args: dict[str, Any]) -> torch.Tensor:
        import comfy.model_management as mm
        import comfy.utils

        x, c = args["input"], args["c"]

        def once(piece: torch.Tensor, conditions: dict[str, Any]) -> torch.Tensor:
            if inner is not None:
                return inner(apply_model, {**args, "input": piece, "c": conditions})
            return apply_model(piece, args["timestep"], **conditions)

        shapes = c.get("latent_shapes")
        if not shapes or len(shapes) < 2 or tuple(shapes[0][-2:]) != (max(y[1] for y in ys), max(s[1] for s in xs)):
            return once(x, c)
        video, *sounds = comfy.utils.unpack_latents(x, shapes)
        t, h, w = video.shape[-3:]
        blend, total, sound = torch.zeros_like(video, dtype=torch.float32), torch.zeros(h, w, device=video.device), None
        for (y0, y1, x0, x1), weight in zip(tiles, weights):
            mm.throw_exception_if_processing_interrupted()
            piece, piece_shapes = comfy.utils.pack_latents([video[..., y0:y1, x0:x1], *sounds])
            answer = once(piece, {**_conditions_in(c, (y0, y1, x0, x1), h, w, t), "latent_shapes": piece_shapes})
            seen, *heard = comfy.utils.unpack_latents(answer, piece_shapes)
            weight = weight.to(video.device)
            blend[..., y0:y1, x0:x1] += seen.float() * weight
            total[y0:y1, x0:x1] += weight
            sound = heard if sound is None else [a + b for a, b in zip(sound, heard)]
        blend = (blend / total).to(x.dtype)
        return comfy.utils.pack_latents([blend, *(s / len(tiles) for s in sound or [])])[0]

    model.set_model_unet_function_wrapper(read)
    share = max((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in tiles) / (max(y[1] for y in ys) * max(s[1] for s in xs))

    def prepare(executor: Any, model: Any, noise_shape: Any, *args: Any, **kwargs: Any) -> Any:
        """ComfyUI makes room for what it thinks one step needs. That is one tile, not the whole picture."""
        return executor(model, [*noise_shape[:-1], int(noise_shape[-1] * share)], *args, **kwargs)

    import comfy.patcher_extension

    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, "crafty_tiles", prepare)
    return model


# ── Windows ──────────────────────────────────────────────────────────────────


def _frame_starts(latent_t: int) -> list[int]:
    """The first frame of every latent frame, and the end of the last."""
    starts = [0]
    for i in range(latent_t):
        starts.append(starts[-1] + FRAMES_PER_LATENT[i % 5])
    return starts


def _guides_in(guides: list[dict[str, Any]], first: int, end: int, sound: tuple[int, int]) -> list[dict[str, Any]]:
    """The guide frames and sounds inside a window from frame `first` to `end`, counted from its start."""
    found = []
    for g in guides:
        at, latent, heard = g["resolved_frame_index"], g.get("latent"), g.get("audio_latent")
        if latent is not None:
            starts = _frame_starts(latent.shape[2])
            # whole groups of 5, so that a longer guide keeps its pattern of 1, 4, 4, 4, 4 frames
            inside = [i for i in range(0, latent.shape[2], 5) if at + starts[i] < end and at + starts[min(i + 5, latent.shape[2])] > first]
            if inside:
                found.append({"resolved_frame_index": at + starts[inside[0]] - first, "latent": latent[:, :, inside[0]:inside[-1] + 5]})
        if heard is not None:
            begins = SOUND_PER_FRAME * at
            a, b = max(0, math.ceil(sound[0] - begins)), min(heard.shape[-1], math.ceil(sound[1] - begins))
            if b > a:
                found.append({"resolved_frame_index": (begins + a - sound[0]) / SOUND_PER_FRAME, "audio_latent": heard[..., a:b]})
    return found


def _positive_in(positive: Any, a: int, b: int, t: int, sound: tuple[int, int]) -> Any:
    """The conditioning for the latent frames `a` to `b` of `t`."""
    out = []
    for cond, info in positive:
        info = dict(info)
        if info.get("minimax_keyframes"):
            starts = _frame_starts(t)
            info["minimax_keyframes"] = _guides_in(info["minimax_keyframes"], starts[a], starts[b], sound)
        if info.get("minimax_refs"):
            info["minimax_refs"] = [
                {**r, "latent": r["latent"][:, :, a:b], "latent_t": b - a}  # the draft of an IC refiner
                if r["kind"] == "video" and r["latent_t"] == t and not r.get("ref_audio_t") else r
                for r in info["minimax_refs"]
            ]
        out.append([cond, info])
    return out


class _Noise:
    """Noise that is there already, for ComfyUI's sampler node."""

    def __init__(self, seed: int, samples: Any):
        self.seed, self.samples = seed, samples

    def generate_noise(self, _latent: dict[str, Any]) -> Any:
        return self.samples


def sample_windows(
    windows: list[tuple[int, int]], latent: dict[str, Any], positive: Any, noise: Any,
    sample: Callable[[int, Any, Any, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Runs `sample(number, conditioning, noise, latent)` for each window and joins the results. The sound must be held
    (`noise_mask` 0), because every window only reads its part of it."""
    if len(windows) < 2:
        return sample(0, positive, noise, latent)
    from comfy.nested_tensor import NestedTensor

    video, audio = latent["samples"].tensors[:2]
    video_mask, audio_mask = latent["noise_mask"].tensors[:2]
    video_noise, audio_noise = noise.generate_noise(latent).tensors[:2]
    t, starts = video.shape[2], _frame_starts(video.shape[2])
    done = video.detach().cpu().clone()
    for number, (a, b) in enumerate(windows):
        ready = OVERLAP_T if number else 0
        sound = tuple(round(starts[i] * audio.shape[-1] / starts[-1]) for i in (a, b))
        mask = video_mask[:, :, a:b].clone()
        mask[:, :, :ready] = 0
        part = {
            **latent,
            "samples": NestedTensor((done[:, :, a:b].clone(), audio[..., sound[0]:sound[1]])),
            "noise_mask": NestedTensor((mask, audio_mask[..., sound[0]:sound[1]])),
        }
        part_noise = _Noise(noise.seed, NestedTensor((video_noise[:, :, a:b], audio_noise[..., sound[0]:sound[1]])))
        result = sample(number, _positive_in(positive, a, b, t, sound), part_noise, part)
        done[:, :, a + ready:b] = result["samples"].tensors[0][:, :, ready:].to(done)
    return {**latent, "samples": NestedTensor((done, audio))}


# ── Small first steps ────────────────────────────────────────────────────────


def small_start(h: int, w: int) -> tuple[int, int]:
    """The size of small first steps, in latents: 5/8 of both sides in whole 32 px patches. 1376x768 starts at 864x480."""
    return round(h * 5 / 16) * 2, round(w * 5 / 16) * 2


def _waves(n: int) -> torch.Tensor:
    """The orthonormal cosine transform of `n` values as a matrix, one wave per row, the longest first."""
    i = torch.arange(n, dtype=torch.float32)
    waves = torch.cos(math.pi / n * i[:, None] * (i[None] + 0.5)) * math.sqrt(2 / n)
    waves[0] /= math.sqrt(2)
    return waves


def resized_noise(noise: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The same noise on another grid. It keeps the long waves, which decide the layout, and leaves out what does not fit.
    Shrunk noise is plain white noise again, whatever the ratio."""
    ys, xs = min(h, noise.shape[-2]), min(w, noise.shape[-1])
    waves = _waves(noise.shape[-2])[:ys] @ noise.float() @ _waves(noise.shape[-1])[:xs].T
    return _waves(h)[:ys].T @ waves @ _waves(w)[:xs]
