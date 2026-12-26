"""The faces of the cast, drawn once more and large.

H3 draws a face badly when the head is less than about a sixth of the picture high, whatever the size of the picture. So every
person is found by their photos and followed through the film. A square around the head is cut out and enlarged, H3 goes over it
with the photos as references, and the new face is laid over the old one with a soft edge in the hair and the background. What
lies outside stays as it is to the last step, and so does the sound.

The idea and the numbers to start with come from ComfyUI-H3-FaceRefine (MIT, Copyright (c) 2026 Carasibana), and laying a face
back with a soft edge from the FaceDetailer of the Impact Pack. No node pack is needed here: the finding is done by the two
small OpenCV models of the face check, on the CPU.

The node finds and plans, and then calls two more: one reads the photos with the text encoder, and one draws. As one node, the
text encoder could not leave RAM before H3 comes, because ComfyUI holds on to what a node was given until that node is done.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .. import face_check
from ..adapters.minimax_h3 import _fit_canvas, _resolve_input_file, count_tokens
from .frame_stream import FramesToDecode, each_frame
from .h3_pieces import FRAMES_PER_LATENT, LARGEST_PIECE, OVERLAP_T, SOUND_PER_FRAME, _windows, sample_windows
from .hires_regen import _invoke_comfy_node
from .live_preview_node import propagate_live_preview
from .refine_kernels import FramesInParts, _on_card, _stop_if_cancelled, few, new_scene, parts_of, with_progress
from .sampler_engine import _decode_all, _patch_model_stack
from .stage_memory import evict_text_encoders_from_ram, memory_line, nothing_left_behind, put_everything_away, without_ram_copies

log = logging.getLogger("CraftyLLMShowrunner")

SHARED = 22  # frames of the take before that a cut-out starts on, as many as two takes share
CANVAS, WIDEST = 768, 992  # pixels of a cut-out. The larger one is the most H3 has practised on, for cut-outs that would lose detail

# Following. Lengths are in faces: the longer side of the box that the finder draws, which is about 0.7 of a head
REACH = 0.75  # how far a face gets from one frame to the next. Two heads that touch are 1 apart
PATIENCE = 12  # frames that a face may be gone for and still be taken for the same one
GAP = 24  # and that a person may be gone for within one cut-out
HELD = 8  # frames without a face that count as a blink of the finder. In longer ones the old picture shows
FADE = 6  # frames in which it comes and goes
SHORTEST = 12  # frames that a person has to be seen in, clearly
KNOWN = 0.1  # of the shorter side of the picture. In 49 clips of H3 nobody with a face from here on was unlike their photo
LOOKS = 8  # of every shot where somebody is clearly themselves, to know them by in the others
# How much more a face has to look like one person than like another: when it is a little like them, and when it is like nobody. Two
# strangers differ by 0.1. One pair in four differs by more than the first number, and one in thirteen by more than the second
APART = 0.13, 0.2

# The new face
INSIDE, SOFT = 0.6, 0.35  # it covers this much around the middle of the face, and fades out over this much more
SOFT_PIXELS = 12  # but never faster than this
MILDER = 0.7  # how much of the denoise a face gets that is right already, when it is almost large enough
PICTURES = 4  # of each person, for H3 to go by
CHECKS = 12  # frames in which the new face is compared with the photos


# ── Finding and following ────────────────────────────────────────────────────


class Seen(NamedTuple):
    """A face in one frame, and the numbers that describe it if it can be judged."""

    n: int
    x: float
    y: float
    size: float
    look: np.ndarray | None
    clear: bool


@dataclasses.dataclass
class Run:
    """One person in one shot, and the cut-out that follows them. The lists have an entry for every frame of it."""

    person: int
    first: int  # frame of the film it starts with
    last: int  # last frame it may read. The cut-out can be longer, and then repeats that one
    frames: int  # 17k + 5, the clips that H3 knows
    canvas: int
    top: list[float]
    left: list[float]
    side: list[float]
    x: list[float]
    y: list[float]
    size: list[float]
    show: list[float]  # how much of the new face shows
    beside: list[list[list[float]]]  # other faces: x, y, size
    denoise: float
    before: float | None  # how much the face looks like the photos now
    held: int = 0  # frames at the start that are finished already


def _far(a: Seen, b: Seen) -> float:
    return math.hypot(b.x - a.x, b.y - a.y) / a.size


def _watch(film: torch.Tensor, reader: face_check.Reader) -> tuple[list[list[Seen]], list[int]]:
    """Looks at every frame once. Returns the faces in each, and the frames that a new shot starts with."""
    faces: list[list[Seen]] = []
    starts, before = [0], None
    for part in with_progress(parts_of(film, few(*film.shape[1:3])), film.shape[0]):
        _stop_if_cancelled()
        for frame, small in zip(part[..., :3], F.interpolate(part[..., :3].movedim(-1, 1).float(), (32, 32), mode="area")):
            n, found = len(faces), []
            if before is not None and new_scene(before, small):
                starts.append(n)
            before = small
            picture = np.ascontiguousarray((frame.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()[..., ::-1])
            for row in reader.rows(picture):
                face = reader.face(picture, row)
                x, y, wide, high = (float(v) for v in row[:4])
                found.append(Seen(n, x + wide / 2, y + high / 2, max(wide, high), face.look if face else None, bool(row[14] >= face_check.CLEAR)))
            faces.append(found)
    return faces, starts


def _threads(faces: list[list[Seen]], start: int, end: int) -> list[list[Seen]]:
    """The faces of one shot joined from frame to frame, for as long as there is no doubt which one goes on where."""
    going: list[list[Seen]] = []
    done: list[list[Seen]] = []
    for n in range(start, end):
        near = []
        for t, thread in enumerate(going):
            for f, face in enumerate(faces[n]):
                far, grown, gone = _far(thread[-1], face), abs(math.log(face.size / thread[-1].size)), n - thread[-1].n - 1
                reach = REACH + 0.05 * min(5, gone) if face.clear else REACH / 2 if gone < 3 else 0  # a doubtful one is easily a neck or an ear
                if far <= reach and grown < 0.5:
                    near.append((far + grown, t, f))
        near.sort()
        goes_on: dict[int, int | None] = {}
        taken: set[int] = set()
        for far, t, f in near:
            if t in goes_on or f in taken:
                continue
            rival = min((d for d, u, g in near if (u == t) != (g == f) and u not in goes_on and g not in taken), default=math.inf)
            goes_on[t] = f if far < rival / 2 else None  # two could be meant. Whoever it is starts anew, and is known by the face
            taken.add(f)
        ended = [t for t, thread in enumerate(going) if goes_on.get(t, -1) is None or (t not in goes_on and n - thread[-1].n >= PATIENCE)]
        for t, f in goes_on.items():
            if f is not None:
                going[t].append(faces[n][f])
        fresh = [[face] for f, face in enumerate(faces[n]) if f not in goes_on.values()]
        done += [going[t] for t in ended]
        going = [thread for t, thread in enumerate(going) if t not in ended] + fresh
    return sorted(done + going, key=lambda thread: thread[0].n)


def _alike(thread: list[Seen], looks: list[np.ndarray]) -> float | None:
    """How much a face looks like somebody. A turned head only ever lowers the number, so its better frames count."""
    likes = sorted(max(float(look @ face.look) for look in looks) for face in thread if face.look is not None)
    return likes[len(likes) * 3 // 4] if len(likes) >= face_check.ENOUGH else None


def _tables(shots: list[list[list[Seen]]], people: list[list[np.ndarray]]) -> tuple[list[list[list[float | None]]], set[int]]:
    """How much every thread looks like every person, for each shot, and who is clearly themselves in one. Those are known by that
    face in the others too, and that counts as just the same person."""
    tables = [[[_alike(thread, looks) for looks in people] for thread in threads] for threads in shots]
    here: list[list[np.ndarray]] = [[] for _ in people]
    for threads, table in zip(shots, tables):
        for t, p in _who_is_who(threads, table)[0].items():
            if (table[t][p] or 0) >= face_check.SAME:
                clear = [face.look for face in threads[t] if face.look is not None]
                here[p] += sorted(clear, key=lambda look: -max(float(look @ mine) for mine in people[p]))[:LOOKS]
    for threads, table in zip(shots, tables):
        for thread, row in zip(threads, table):
            row[:] = [s if s is None or s >= face_check.SAME or not looks else max(s, min(face_check.SAME, _alike(thread, looks))) for s, looks in zip(row, here)]
    return tables, {p for p, looks in enumerate(here) if looks}


def _who_is_who(
    threads: list[list[Seen]], table: list[list[float | None]], sure: set[int] = frozenset(), plain: float = math.inf,
) -> tuple[dict[int, int], list[int]]:
    """Which thread of a shot is which person, {thread: person}, and the threads that could be somebody else just as well.

    Who is `sure` to be in the film, clearly themselves in some shot, is not a face of `plain` pixels or more that is like nobody:
    that one belongs to somebody who has a shot of their own."""
    people = range(len(table[0]) if table else 0)
    size = [float(np.median([face.size for face in thread])) for thread in threads]

    # From when to when, going by the clear faces: a neck that was taken for a face makes nobody be in two places at once
    spans = [(clear[0], clear[-1]) if (clear := [face.n for face in thread if face.clear]) else (thread[0].n, thread[-1].n) for thread in threads]

    def meets(t: int) -> list[int]:
        return [u for u, (first, last) in enumerate(spans) if first <= spans[t][1] and spans[t][0] <= last]

    # Below the bound it is somebody else, or H3 has not drawn them well, and that is what this is for. But not in the background
    large = [len(thread) >= SHORTEST and size[t] >= max(size[u] for u in meets(t)) / 2 for t, thread in enumerate(threads)]
    who: dict[int, int] = {}
    for score, t, p in sorted(((s, t, p) for t, row in enumerate(table) for p, s in enumerate(row) if s is not None), reverse=True):
        mine = [u for u, q in who.items() if q == p]
        if t in who or set(mine) & set(meets(t)):
            continue
        if score < face_check.OTHER and (not large[t] or any(table[u][p] >= face_check.SAME for u in mine)):
            continue
        who[t] = p
    unsure = []
    for t, p in who.items():
        if table[t][p] >= face_check.SAME:
            continue
        like_nobody = table[t][p] < face_check.OTHER
        if like_nobody and p in sure and size[t] >= plain:
            unsure.append(t)
        apart = APART[like_nobody]
        here = {who.get(u): u for u in meets(t) if u != t}
        for q in people:
            if q in here and q != p and table[here[q]][q] < face_check.SAME:  # the two could have changed places
                u = here[q]
                if table[t][p] + table[u][q] - table[t][q] - table[u][p] < 1.5 * apart:
                    unsure.append(t)
            elif q not in here and q != p and table[t][p] - table[t][q] < apart:
                unsure.append(t)
        for u in meets(t):
            if u not in who and large[u] and (like_nobody if table[u][p] is None else table[t][p] - table[u][p] < apart):
                unsure.append(t)
    for t in set(unsure):
        del who[t]
    if not who and not unsure and len(people) == 1:  # too small or too far turned all the time to be compared
        long = [t for t, thread in enumerate(threads) if large[t] and sum(face.clear for face in thread) >= SHORTEST]
        who = {long[0]: 0} if len(long) == 1 else {}
    found = True
    while found:  # a turned head has no number, but it is where the same person was a moment before or is a moment later
        found = False
        for t, thread in enumerate(threads):
            near = set()
            for u, p in who.items():
                a, b = (threads[u][-1], thread[0]) if threads[u][-1].n < thread[0].n else (thread[-1], threads[u][0])
                if t not in who and 0 < b.n - a.n <= GAP and _far(a, b) <= REACH + 0.05 * min(10, b.n - a.n - 1) and p not in {who.get(v) for v in meets(t)}:
                    near.add(p)
            if len(near) == 1:
                who[t], found = near.pop(), True
    return who, [t for t in set(unsure) if t not in who]


def _steady(seen: list[Seen]) -> list[Seen]:
    """One face per frame, without the doubtful places that are off the line between the clear ones: the neck, when somebody looks up."""
    clear = [face for face in seen if face.clear]
    at = np.array([face.n for face in clear])
    off = [
        math.hypot(face.x - np.interp(face.n, at, [f.x for f in clear]), face.y - np.interp(face.n, at, [f.y for f in clear])) / face.size
        if clear else 0.0 for face in seen
    ]
    good = {face.n: face for face, far in zip(seen, off) if not face.clear and far < 0.3} | {face.n: face for face in clear}
    return [good[n] for n in sorted(good)]


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """A Gaussian over `window` frames. The ends are mirrored, so that a face that is there from the start does not begin with a jump."""
    reach = min(window // 2, len(values) - 1)
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / (window / 6)) ** 2)
    return np.convolve(np.pad(values, reach, mode="reflect"), weights / weights.sum(), mode="valid") if reach else values


def _runs(
    faces: list[list[Seen]], starts: list[int], people: list[list[np.ndarray]], high: int, wide: int, *, denoise: float, crop: float,
    large: float, earlier: int = 0,
) -> tuple[list[Run], list[tuple[str, int, int, int, float | None]]]:
    """What to cut out, and what is left alone and why: (reason, person, first frame, last frame, how alike).

    The first `earlier` frames are the end of the take before."""
    runs, left_alone = [], []
    ends = [*starts[1:], len(faces)]
    shots = [_threads(faces, start, end) for start, end in zip(starts, ends)]
    tables, sure = _tables(shots, people)
    for start, end, threads, table in zip(starts, ends, shots, tables):
        who, unsure = _who_is_who(threads, table, sure, KNOWN * min(high, wide))
        left_alone += [("two", -1, threads[t][0].n, threads[t][-1].n, None) for t in unsure if threads[t][-1].n >= earlier]
        for p, looks in enumerate(people):
            seen = _steady(sorted((face for t, q in who.items() if q == p for face in threads[t]), key=lambda face: face.n))
            gaps = [(b.n - a.n, _far(a, b)) for a, b in zip(seen, seen[1:])]
            cuts = [0, *(i + 1 for i, (long, far) in enumerate(gaps) if long > GAP or far > REACH + 0.1 * long), len(seen)]
            for a, b in zip(cuts, cuts[1:]):
                mine = seen[a:b]
                theirs = [face for face in mine if face.n >= earlier]
                if sum(face.clear for face in theirs) < SHORTEST:
                    continue
                first, last = theirs[0].n, theirs[-1].n
                alike, size = _alike(theirs, looks), float(np.median([face.size for face in theirs]))
                share = size / min(high, wide)
                right = alike is not None and alike >= face_check.SAME
                if share >= large and (right or alike is None):
                    left_alone.append(("large", p, first, last, alike))
                    continue
                # The take before is finished. This one starts on its last face, if that is the person: a wrong one would live on
                there = _alike(mine[:len(mine) - len(theirs)], looks)
                held = earlier if start == 0 and there is not None and there >= min(face_check.SAME, (alike or 0) + 2 * APART[0]) else 0
                milder = 1 - (1 - MILDER) * min(1.0, max(0.0, (share - 0.4 * large) / (0.6 * large))) if right else 1.0
                runs.append(_run(p, mine if held else theirs, faces, max(earlier - held, start), end - 1, high, wide, crop, denoise * milder, alike, held))
    return runs, left_alone


def _run(
    person: int, seen: list[Seen], faces: list[list[Seen]], start: int, end: int, high: int, wide: int, crop: float, denoise: float,
    alike: float | None, held: int,
) -> Run:
    """The path of the cut-out for somebody who is seen in `seen`. `start` and `end` are the first and last frame of the shot."""
    first, last = max(start, seen[0].n - FADE), min(end, seen[-1].n + FADE)
    if held:
        first = 0
    frames = max(SHARED, last - first + 1)
    frames += -(frames - 5) % 17
    last = min(end, first + frames - 1)
    if not held:
        first = max(start, last - frames + 1)
    at, there = np.arange(first, last + 1), np.array([face.n for face in seen])
    x, y, size = (np.interp(at, there, [getattr(face, key) for face in seen]) for key in ("x", "y", "size"))
    show = np.array([1 - min(abs(there - n)) / FADE for n in at]).clip(0, 1)
    for a, b in zip([start - 1, *there], [*there, end + 1]):
        if b - a - 1 <= HELD:
            show[max(0, a - first):max(0, b - first + 1)] = 1
    side = np.clip(crop * _smooth(size, 51), 32, min(high, wide))
    top, left = (np.clip(_smooth(c, 21) - side / 2, 0, length - side) for c, length in ((y, high), (x, wide)))
    names = {(face.n, face.x, face.y) for face in seen}
    beside = [
        [[round(f.x, 1), round(f.y, 1), round(f.size, 1)] for f in faces[n]
         if f.clear and (n, f.x, f.y) not in names and math.hypot(f.x - x[i], f.y - y[i]) < 2 * (f.size + size[i])]
        for i, n in enumerate(at)
    ]
    path = [[round(float(v), 2) for v in values] for values in (top, left, side, _smooth(x, 5), _smooth(y, 5), _smooth(size, 5), show)]
    return Run(
        person, int(first), int(last), int(frames), CANVAS if np.median(side) <= 900 else WIDEST, *path, beside, round(denoise, 3),
        None if alike is None else round(alike, 2), held,
    )


# ── Cutting out and laying back ──────────────────────────────────────────────


def _taps(at: float, step: float, count: int, size: int, device: Any) -> torch.Tensor:
    """Weights [count, size] for reading `count` pixels from a row of `size`, the first one starting at `at` and each `step` wide."""
    middle = at + (torch.arange(count, dtype=torch.float32, device=device) + 0.5) * step - 0.5
    d = (torch.arange(size, dtype=torch.float32, device=device)[None] - middle[:, None]).abs() / max(1.0, step)
    weights = torch.where(d < 1, (1.5 * d - 2.5) * d * d + 1, torch.where(d < 2, ((-0.5 * d + 2.5) * d - 4) * d + 2, 0))
    return weights / weights.sum(1, keepdim=True)


def _read(picture: torch.Tensor, top: float, left: float, step: float, rows: int, cols: int) -> torch.Tensor:
    """`rows` x `cols` pixels out of [height, width, 3], each `step` pixels wide, starting at any fraction of one. Cubic, and smooth when it shrinks."""
    room = 2 * max(1.0, step)
    (y0, y1), (x0, x1) = (
        (max(0, math.floor(at - room)), min(size, math.ceil(at + count * step + room)))
        for at, count, size in ((top, rows, picture.shape[0]), (left, cols, picture.shape[1]))
    )
    part = _on_card(picture[y0:y1, x0:x1])
    down, across = _taps(top - y0, step, rows, y1 - y0, part.device), _taps(left - x0, step, cols, x1 - x0, part.device)
    return torch.einsum("ri,ick->rck", down, torch.einsum("cj,ijk->ick", across, part)).clamp(0, 1)


def _mask(run: Run, i: int, high: int, wide: int) -> tuple[int, int, torch.Tensor]:
    """Where the new face shows in frame `i` of a run, and how much: top, left, [rows, cols] from 0 to 1."""
    x, y, size, side = run.x[i], run.y[i], run.size[i], run.side[i]
    soft = max(SOFT * size, SOFT_PIXELS)
    reach = INSIDE * size + soft
    top, left = max(0, math.floor(y - reach), math.ceil(run.top[i])), max(0, math.floor(x - reach), math.ceil(run.left[i]))
    bottom = min(high, math.ceil(y + reach), math.floor(run.top[i] + side))
    right = min(wide, math.ceil(x + reach), math.floor(run.left[i] + side))
    rows, cols = torch.arange(top, max(top, bottom)) + 0.5, torch.arange(left, max(left, right)) + 0.5

    def away(cx: float, cy: float) -> torch.Tensor:
        return torch.hypot(rows[:, None] - cy, cols[None] - cx)

    own = away(x, y)
    shows = ((reach - own) / soft).clamp(0, 1)
    for a, b, length, edge in ((run.top[i], run.top[i] + side, high, rows[:, None]), (run.left[i], run.left[i] + side, wide, cols[None])):
        if a > 0.5:  # not where the cut-out ends with the picture
            shows = torch.minimum(shows, ((edge - a) / soft).clamp(0, 1))
        if b < length - 0.5:
            shows = torch.minimum(shows, ((b - edge) / soft).clamp(0, 1))
    shows = shows * shows * (3 - 2 * shows)
    for ox, oy, osize in run.beside[i]:  # what is nearer to another face belongs to that one
        shows = shows * (0.5 + (away(ox, oy) / osize - own / size) / 0.3).clamp(0, 1)
    return top, left, shows * run.show[i]


def _light(now: torch.Tensor, new: torch.Tensor, shows: torch.Tensor) -> torch.Tensor:
    """What to add to a new face to have the light and the colours of the old picture: [3, 3], for one, down and across.

    Fitted where the two meet, in the hair and the background. The face itself may well have another beard or other brows."""
    rows, cols = now.shape[:2]
    a = torch.stack(torch.broadcast_tensors(
        torch.ones(()), torch.linspace(-1, 1, rows)[:, None], torch.linspace(-1, 1, cols)[None]), -1).reshape(-1, 3).to(now)
    apart = (now - new).reshape(-1, 3)
    seam = (4 * shows * (1 - shows)).reshape(-1, 1).to(now) + 0.02
    seam = seam / (1 + (apart.abs().amax(1, keepdim=True) / 0.1) ** 4)  # a strand of hair that is elsewhere now says nothing about light
    pull = torch.diag(torch.tensor([1e-3, 0.05, 0.05])).to(now) * seam.sum()
    return torch.linalg.solve(a.T @ (seam * a) + pull, a.T @ (seam * apart))


Layers = dict[int, list[tuple[int, int, torch.Tensor, torch.Tensor]]]  # by frame: top, left, colours, how much they show


def _lay(picture: torch.Tensor, y: int, x: int, layer: tuple[int, int, torch.Tensor, torch.Tensor]) -> None:
    """One new face onto a picture, or onto the part of it that starts at `y` and `x`."""
    top, left, colours, shows = layer
    there = picture[top - y:top - y + colours.shape[0], left - x:left - x + colours.shape[1]]
    there.lerp_(colours.to(there), shows.to(there)[..., None])


def _with_layers(film: torch.Tensor, layers: Layers) -> torch.Tensor:
    """The film with the new faces on it, laid on while somebody takes it."""
    frames, high, wide = film.shape[:3]

    def make() -> Iterator[torch.Tensor]:
        at = 0
        for part in parts_of(film, few(high, wide)):
            count = len(part)
            if any(at + i in layers for i in range(count)):
                part = part[..., :3].clone()
                for i in range(count):
                    for layer in layers.get(at + i, ()):
                        _lay(part[i], 0, 0, layer)
            yield part[..., :3]
            del part
            at += count

    return FramesInParts.of(frames, high, wide, make) if layers else film


def _in_rounds(runs: list[Run]) -> list[list[Run]]:
    """Runs that can be drawn together, so that H3 is loaded once for them. Two cut-outs that overlap follow each other: the second
    person is cut out of the picture with the first one done."""
    rounds: list[list[Run]] = []
    for run in runs:
        def touches(other: Run) -> bool:
            both = [(n - run.first, n - other.first) for n in range(max(run.first, other.first), min(run.last, other.last) + 1)]
            return any(
                all(u[a] < v[b] + other.side[b] and v[b] < u[a] + run.side[a] for u, v in ((run.top, other.top), (run.left, other.left)))
                for a, b in both
            )

        after = max((i + 1 for i, others in enumerate(rounds) if any(map(touches, others))), default=0)
        if after == len(rounds):
            rounds.append([])
        rounds[after].append(run)
    return rounds


# ── Drawing ──────────────────────────────────────────────────────────────────


def _pictures(shots: list[list[Any]]) -> list[torch.Tensor]:
    """What H3 goes by for one person: the best face alone and large, then head and shoulders as in the cut-out, from up to three photos."""
    from PIL import Image, ImageOps

    out = []
    for i, (path, box, turned) in enumerate(sorted(shots, key=lambda s: -min(s[1][3], 400) * (1.5 - s[2]))[:PICTURES - 1]):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        small = face_check._photo(path)
        face, scale = face_check.Face(tuple(box), np.zeros(1), turned), im.width / small.shape[1]
        for room in (1.6, 3.0) if i == 0 else (3.0,):
            place = face_check.close_up(small, face, room)
            if room < 3 and min(small.shape[:2]) < 2 * max(box[2:]):  # the photo is hardly more than the face
                continue
            cut = im.crop(tuple(round(v * scale) for v in place))
            grown = CANVAS / max(cut.size)  # small ones are enlarged, or H3 would look at them in very few tokens
            cut = cut.resize([max(32, round(v * grown)) for v in cut.size], Image.Resampling.LANCZOS)
            out.append(torch.from_numpy(np.array(cut, dtype=np.float32) / 255)[None])
    return out


def _prompt(pictures: int) -> str:
    """In the form H3 knows for references. It says who that is, and that all else is as in the film."""
    names = [f"<Picture {i + 1}>" for i in range(pictures)]
    shown = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"""subject_definitions:
<Subject 1> is the person in {shown}.

summary:
[reference generation] A close shot of <Subject 1>, with exactly the face of {shown}.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the shape of the face, the eyes, brows, nose, mouth and jaw, the skin, the age and the hair are those of {shown}.

detailed_description:
The target video is a close shot of one person, in the light and the colors of the place.
[Shot 1] The camera stays with <Subject 1>, who fills the middle of the frame from the shoulders to the top of the head. The head turns and moves as before, with the same expression and the same mouth movements. The face is in sharp focus: clear eyes with distinct irises, single strands of hair and fine natural skin texture.

overall_soundscape:
The sound of the scene.

non_diegetic_music:
None."""


class _Cut:
    """What stays in RAM of a cut-out while H3 is loaded: its latent, how light the picture was where, and a few faces to compare."""

    def __init__(self, run: Run):
        self.run = run
        self.pictures: list[torch.Tensor] = []
        self.light: list[torch.Tensor] = []
        self.views: dict[int, torch.Tensor] = {}
        self.latent: Any = None


def _coarse(picture: torch.Tensor) -> torch.Tensor:
    return F.interpolate(picture.movedim(-1, 0)[None].float(), (16, 16), mode="area")[0].movedim(0, -1).cpu()


def _cut_out(film: torch.Tensor, runs: list[Run], video_vae: Any) -> list[_Cut]:
    """Goes through the film once and cuts out what the runs need. Each one is a latent as soon as it is complete."""
    high, wide = film.shape[1:3]
    cuts, n = [_Cut(run) for run in runs], 0
    looks = {id(c): set(np.linspace(c.run.held, c.run.last - c.run.first, CHECKS).round().astype(int).tolist()) for c in cuts}
    for part in parts_of(film, few(high, wide)):
        for frame in part:
            for cut in cuts:
                run, i = cut.run, n - cut.run.first
                if not 0 <= i <= run.last - run.first:
                    continue
                top, left, shows = _mask(run, i, high, wide)
                cut.light.append(_coarse(frame[top:top + shows.shape[0], left:left + shows.shape[1], :3]) if shows.numel() else torch.zeros(16, 16, 3))
                if i in looks[id(cut)]:
                    y, x, side = int(run.top[i]), int(run.left[i]), math.ceil(run.side[i])
                    cut.views[i] = frame[y:y + side, x:x + side, :3].half().cpu()
                cut.pictures.append(_read(frame, run.top[i], run.left[i], run.side[i] / run.canvas, run.canvas, run.canvas).half().cpu())
                if n == run.last:
                    pictures = torch.stack(cut.pictures + cut.pictures[-1:] * (run.frames - len(cut.pictures)))
                    cut.pictures = []
                    cut.latent = video_vae.encode(pictures).cpu()
                    del pictures
            n += 1
        if n > max(run.last for run in runs):
            break
        del part, frame
    return cuts


def _sound(run: Run, audio: dict[str, Any] | None, fps: float, audio_vae: Any, earlier: int) -> torch.Tensor | None:
    """The sound of a run as a latent, so that the lips keep to it. None without sound."""
    if audio is None or audio_vae is None or audio.get("waveform") is None:
        return None
    from comfy_extras import nodes_minimax_h3 as h3

    wave, rate = audio["waveform"][:1], int(audio["sample_rate"])
    begin, count = round((run.first - earlier) / fps * rate), round(run.frames / fps * rate)
    piece = torch.zeros(1, 2, count)
    a, b = max(begin, 0), min(begin + count, wave.shape[-1])
    if b > a:
        piece[..., a - begin:b - begin] = wave[:, :2, a:b]
    # At another frame rate H3 sees the frames slower or faster than they are, and then it hears them like that too
    latent, _ = h3._encode_ref_audio(audio_vae, {"waveform": piece, "sample_rate": round(rate * 24 / fps)})
    steps = round(run.frames * SOUND_PER_FRAME)
    return torch.cat([latent, latent[..., -1:].repeat(1, 1, 1, max(0, steps - latent.shape[-1]))], -1)[..., :steps].cpu()


def _draw(cuts: list[_Cut], sounds: list[Any], model: Any, people: list[Any], names: list[str], *, seed: int, steps: int, engine: dict[str, Any], done: int, total: int) -> None:
    """The last part of the schedule over every cut-out, with the photos of the person. H3 is loaded once for all of them."""
    from comfy.nested_tensor import NestedTensor

    settings = {key: engine[key] for key in _ENGINE if key in engine}
    m = _patch_model_stack(model, float(engine.get("video_shift", 12.0)), float(engine.get("audio_shift", 3.0)), False, 1.0, 0.0, **settings)
    schedule, sampler = m.get_model_object("model_sampling"), _invoke_comfy_node("KSamplerSelect", sampler_name="euler")
    for number, (cut, sound) in enumerate(zip(cuts, sounds)):
        run, positive = cut.run, people[cut.run.person]
        video = cut.latent
        heard = sound if sound is not None else torch.zeros(1, 32, 2, round(run.frames * SOUND_PER_FRAME))
        mask = torch.ones_like(video)
        if run.held:
            mask[:, :, :OVERLAP_T] = 0
        latent = {"samples": NestedTensor((video, heard)), "noise_mask": NestedTensor((mask, torch.zeros_like(heard) if sound is not None else torch.ones_like(heard)))}
        sigmas = torch.tensor([float(schedule.percent_to_sigma(1 - run.denoise * (1 - i / steps))) for i in range(steps + 1)])
        tokens = count_tokens(positive, latent)
        windows = _windows(video.shape[2], LARGEST_PIECE // (tokens["video"] // video.shape[2]))
        log.info(
            f"[Crafty Face Pass] {names[run.person]}, face {done + number + 1} of {total}: {run.frames} frames at {run.canvas}x{run.canvas}, "
            f"{sum(tokens.values()):,} tokens, {steps} steps from sigma {float(sigmas[0]):.3f} (denoise {run.denoise:.2f}), {len(windows)} window(s)."
        )

        def sample(window: int, conditioning: Any, noise: Any, part: dict[str, Any]) -> dict[str, Any]:
            seen = propagate_live_preview(
                model, m, pass_label=f"{names[run.person]}, face {done + number + 1} of {total}", step_offset=window * steps, total_override=steps * len(windows),
            )
            return _invoke_comfy_node(
                "SamplerCustomAdvanced", noise=noise, guider=_invoke_comfy_node("BasicGuider", model=seen, conditioning=conditioning),
                sampler=sampler, sigmas=sigmas, latent_image=part,
            )

        noise = _invoke_comfy_node("RandomNoise", noise_seed=seed + done + number)
        cut.latent = sample_windows(windows, latent, positive, noise, sample)["samples"].tensors[0].cpu()


# The settings of the engine that the pass goes by as well
_ENGINE = ("attention_backend", "headgroup_tuning", "head_groups", "block_input", "chunk_feed_forward", "chunk_tokens", "final_layer")


def _lay_back(cut: _Cut, video_vae: Any, high: int, wide: int) -> Layers:
    """The new faces in the size of the film, in the light of the old ones, each with its mask."""
    run, i, found, fits = cut.run, 0, {}, []

    def take(frame: torch.Tensor) -> None:
        nonlocal i
        if run.held <= i <= run.last - run.first:
            top, left, shows = _mask(run, i, high, wide)
            fits.append(torch.zeros(3, 3))
            if shows.numel() and float(shows.max()) > 0:
                scale = run.canvas / run.side[i]
                colours = _read(frame, (top - run.top[i]) * scale, (left - run.left[i]) * scale, scale, *shows.shape)
                fits[-1] = _light(cut.light[i], _coarse(colours), _coarse(shows[..., None])[..., 0])
                found[run.first + i] = (top, left, colours.half().cpu(), shows)
        i += 1

    each_frame(FramesToDecode.of(cut.latent, video_vae, lambda: _decode_all({"samples": cut.latent}, video_vae)), take)
    if not fits:
        return {}
    light = _smooth_in_time(torch.stack(fits))
    layers: Layers = {}
    for n, (top, left, colours, shows) in found.items():
        rows, cols = shows.shape
        one, down, across = light[n - run.first - run.held]
        field = one + down * torch.linspace(-1, 1, rows)[:, None, None] + across * torch.linspace(-1, 1, cols)[None, :, None]
        layers[n] = [(top, left, (colours.float() + field).clamp(0, 1).half(), shows.half())]
    return layers


def _smooth_in_time(values: torch.Tensor) -> torch.Tensor:
    """Over five frames. A flash stays a flash, and the light does not tremble."""
    flat = values.reshape(len(values), -1).numpy()
    return torch.from_numpy(np.stack([_smooth(flat[:, k], 5) for k in range(flat.shape[1])], 1)).reshape(values.shape).float()


def _compare(cut: _Cut, layers: Layers, looks: list[np.ndarray], reader: face_check.Reader) -> float | None:
    """How much the face in a few frames of the film looks like the photos, with `layers` on them."""
    run, found = cut.run, []
    for i, view in cut.views.items():
        picture, y0, x0 = view.float().clone(), int(run.top[i]), int(run.left[i])
        for layer in layers.get(run.first + i, ()):
            _lay(picture, y0, x0, layer)
        bgr = np.ascontiguousarray((picture.clamp(0, 1) * 255).round().to(torch.uint8).numpy()[..., ::-1])
        for row in sorted(reader.rows(bgr), key=lambda r: math.hypot(r[0] + r[2] / 2 + x0 - run.x[i], r[1] + r[3] / 2 + y0 - run.y[i]))[:1]:
            face = reader.face(bgr, row)
            if face and math.hypot(row[0] + row[2] / 2 + x0 - run.x[i], row[1] + row[3] / 2 + y0 - run.y[i]) < run.size[i]:
                found.append(max(float(look @ face.look) for look in looks))
    return float(np.median(found)) if len(found) >= face_check.ENOUGH else None


# ── The nodes ────────────────────────────────────────────────────────────────


def _folder() -> Path:
    import folder_paths

    return Path(folder_paths.models_dir) / "face_check"


def _photos(people: str) -> list[tuple[str, str]]:
    """(name, file) for every photo, from a list like the cast of the Director."""
    try:
        cast = json.loads(people)
        return [
            (str(item.get("label") or "").strip() or Path(str(item["filename"])).stem, _resolve_input_file(str(item["filename"])))
            for item in cast if item.get("enabled", True) and item.get("type", "image") == "image"
        ]
    except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError('People has to be a list like this: [{"label": "Mara", "filename": "mara.png"}]') from exc


def _joined(before: torch.Tensor, film: torch.Tensor) -> torch.Tensor:
    """The last SHARED frames of the take before, in the size of the film, and then the film."""
    frames, high, wide = film.shape[:3]
    skip = before.shape[0] - SHARED

    def make() -> Iterator[torch.Tensor]:
        at = 0
        for part in parts_of(before, few(*before.shape[1:3])):
            if at + len(part) > skip:
                yield _fit_canvas(part[max(0, skip - at):], wide, high)
            at += len(part)
            del part
        yield from parts_of(film, few(high, wide))

    return FramesInParts.of(SHARED + frames, high, wide, make)


def _outcome(report: list[str], fixed: int) -> dict[str, Any]:
    """What the Showrunner reads from a run."""
    for line in report:
        log.info(f"[Crafty Face Pass] {line}")
    return {"crafty_faces": [{"faces": fixed, "report": " ".join(report)}]}


class CraftyFacePass:
    """Draws the small faces of the cast once more, large and with their photos next to them."""

    CATEGORY = "Crafty/Refine"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "find"
    DESCRIPTION = (
        "Finds everybody in a film by their photos, cuts out their heads, lets H3 draw them again large with those photos as references, and lays "
        "the faces back. For faces that are small in the picture and came out wrong. The rest of the film and the sound stay as they are."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        later = {"lazy": True, "rawLink": True}  # for the nodes that this one calls. Nothing is loaded when there is nothing to do
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The film. From Crafty Media Loader it stays a file and does not fill RAM."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01, "tooltip": "Frames per second of the film, from the loader."}),
                "model": ("MODEL", {**later, "tooltip": "H3 as for the take, with the same LoRAs."}),
                "clip": ("CLIP", {**later, "tooltip": "The text encoder. It reads the photos and leaves RAM before H3 is loaded."}),
                "video_vae": ("VAE", {**later, "tooltip": "H3's video VAE."}),
                "audio_vae": ("VAE", {**later, "tooltip": "H3's audio VAE. H3 hears the film with it, so that the lips keep to the words."}),
                "people": ("STRING", {"default": '[{"label": "Mara", "filename": "mara.png"}]', "multiline": True, "tooltip": (
                    "Who to look for: a name and a photo in ComfyUI's input folder. Several photos of one person get the same name. "
                    "One clear face per photo, from the front if you have it.")}),
                "denoise": ("FLOAT", {"default": 0.45, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": (
                    "How far H3 may go from the face that is there. 0.35 only sharpens it. Above 0.55 the head can start to move against the body. "
                    "A face that already looks right gets a little less.")}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 53 - 1, "tooltip": "Another seed draws the faces another way."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 50, "tooltip": (
                    "Steps in that last part of the schedule. Eight for an 8-step turbo LoRA. Four take half the time and hold the photos less.")}),
                "crop_factor": ("FLOAT", {"default": 3.0, "min": 1.8, "max": 5.0, "step": 0.1, "tooltip": (
                    "How large the cut-out is, in faces. Smaller draws the face larger, and shows H3 less of the light and the place around it.")}),
                "large_enough": ("FLOAT", {"default": 0.2, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": (
                    "A face from here on is left alone if it looks like the photo: its height as a part of the shorter side of the picture.")}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The sound of the film, for the lips. It is only listened to: connect the loader's audio to the save node as before."}),
                "before": ("IMAGE", {"tooltip": (
                    "The take before, if this one goes on from it without a cut. The faces then start on its last frames, so that nothing jumps at the join.")}),
                "stop_if_fine": ("BOOLEAN", {"default": False, "advanced": True, "tooltip": (
                    "Give out no film when no face was drawn, so that nothing is saved. Off passes the film on as it is.")}),
                "engine_settings": ("STRING", {"default": "", "advanced": True, "tooltip": (
                    "Filled in by Crafty Studio: the settings of the sampler engine in your workflow. Empty takes the usual ones.")}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, people: str = "", **_: Any) -> str:
        with_time = []
        for _name, path in _photos(people) if people else []:
            with_time.append(f"{path}:{os.path.getmtime(path) if os.path.isfile(path) else 0}")
        return "|".join(with_time)

    def find(
        self, images: torch.Tensor, fps: float, model: Any, clip: Any, video_vae: Any, audio_vae: Any, people: str, denoise: float, seed: int,
        steps: int, crop_factor: float, large_enough: float, audio: Any = None, before: Any = None, stop_if_fine: bool = False,
        engine_settings: str = "",
    ) -> dict[str, Any]:
        from comfy_execution.graph_utils import ExecutionBlocker, GraphBuilder

        lacks = face_check.missing(_folder())
        if lacks:
            raise RuntimeError(
                f"The face pass needs two small files from OpenCV (39 MB). In Crafty Studio press Get the files, under Compare faces with the cast "
                f"photos in a scene's settings. By hand they go to {_folder()}." if lacks["fetch"] else
                "The face pass needs OpenCV, and ComfyUI's Python has none. Install opencv-python-headless there and start ComfyUI again."
            )
        reader = face_check.Reader(_folder())
        known = face_check._people(reader, _photos(people))
        if not known:
            raise ValueError("None of these photos shows one clear face, so there is nobody to look for.")
        film, earlier = (_joined(before, images), SHARED) if before is not None and before.shape[0] >= SHARED else (images, 0)
        faces, starts = _watch(film, reader)
        runs, left_alone = _runs(
            faces, starts, [p["looks"] for p in known], *film.shape[1:3], denoise=float(denoise), crop=float(crop_factor),
            large=float(large_enough), earlier=earlier,
        )
        names = [p["name"] for p in known]

        def when(first: int, last: int) -> str:
            return f"{max(0, first - earlier) / fps:.1f} to {(last + 1 - earlier) / fps:.1f} s"

        report = [
            f"{names[p]}, {when(first, last)}: large enough{f' and like the photo ({alike:.2f})' if alike is not None else ''}, so left as it is."
            for why, p, first, last, alike in left_alone if why == "large"
        ]
        if vague := sorted({(first, last) for why, _, first, last, _ in left_alone if why == "two"}):
            could_be = f"could be {' or '.join(names)} just as well" if len(names) > 1 else f"may or may not be {names[0]}"
            report.append(f"{', '.join(when(*span) for span in vague)}: a face that {could_be}, so left as it is.")
        else:
            found = {run.person for run in runs} | {p for _, p, *_ in left_alone}
            report += [f"{name}: no clear face in this film." for p, name in enumerate(names) if p not in found]
        if not runs:
            return {"ui": _outcome(["Nothing to fix.", *report], 0), "result": (ExecutionBlocker(None) if stop_if_fine else images, "\n".join(report))}
        plan = {
            "earlier": earlier, "names": names, "looks": [[[round(float(v), 5) for v in look] for look in p["looks"]] for p in known],
            "runs": [dataclasses.asdict(run) for run in runs], "report": report,
        }
        shots = [[[path, [round(float(v), 1) for v in face.box], round(float(face.turned), 2)] for path, face in p["shots"]] for p in known]
        graph = GraphBuilder()
        read = graph.node(
            "CraftyFacePassPhotos", clip=clip, video_vae=video_vae,
            shots=json.dumps([mine if any(run.person == p for run in runs) else [] for p, mine in enumerate(shots)]),
        )
        draw = graph.node(
            "CraftyFacePassDraw", images=images, fps=float(fps), plan=json.dumps(plan), people=read.out(0), model=model, video_vae=video_vae,
            audio_vae=audio_vae, seed=int(seed), steps=int(steps), engine_settings=engine_settings, stop_if_fine=bool(stop_if_fine),
            **{key: value for key, value in (("audio", audio), ("before", before if earlier else None)) if value is not None},
        )
        return {"expand": graph.finalize(), "result": (draw.out(0), draw.out(1))}


class CraftyFacePassPhotos:
    """Called by Crafty Face Pass: what H3 reads about each person. The text encoder is in use here, and nowhere after it."""

    CATEGORY = "Crafty/Refine"
    DEV_ONLY = True  # not in the list of nodes
    RETURN_TYPES = ("CRAFTY_FACES",)
    FUNCTION = "read"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"clip": ("CLIP",), "video_vae": ("VAE",), "shots": ("STRING", {"default": "[]"})}}

    def read(self, clip: Any, video_vae: Any, shots: str) -> tuple[list[Any]]:
        from comfy_extras import nodes_minimax_h3 as h3

        people = []
        for mine in json.loads(shots):
            pictures = _pictures(mine)
            people.append(h3.MiniMaxH3ReferenceToVideo.execute(
                clip=clip, prompt=_prompt(len(pictures)), width=CANVAS, height=CANVAS, length=SHARED, ref_image_size="match", vae=video_vae,
                ref_images={f"ref_image_{i + 1}": picture for i, picture in enumerate(pictures)},
            ).args[0] if pictures else None)
        return (people,)


class CraftyFacePassDraw:
    """Called by Crafty Face Pass: cuts the faces out, draws them and lays them back."""

    CATEGORY = "Crafty/Refine"
    DEV_ONLY = True
    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "draw"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        later = {"lazy": True}  # H3 is not read from disk while the text encoder still works
        return {
            "required": {
                "images": ("IMAGE",), "fps": ("FLOAT", {"default": 24.0}), "plan": ("STRING", {"default": "{}"}), "people": ("CRAFTY_FACES",),
                "model": ("MODEL", later), "video_vae": ("VAE", later), "audio_vae": ("VAE", later),
                "seed": ("INT", {"default": 0}), "steps": ("INT", {"default": 8}), "engine_settings": ("STRING", {"default": ""}),
            },
            "optional": {"audio": ("AUDIO",), "before": ("IMAGE",), "stop_if_fine": ("BOOLEAN", {"default": False})},
        }

    def check_lazy_status(self, **inputs: Any) -> list[str]:
        return [name for name in ("model", "video_vae", "audio_vae") if inputs.get(name) is None]

    def draw(
        self, images: torch.Tensor, fps: float, plan: str, people: list[Any], model: Any, video_vae: Any, audio_vae: Any, seed: int, steps: int,
        engine_settings: str = "", audio: Any = None, before: Any = None, stop_if_fine: bool = False,
    ) -> dict[str, Any]:
        from comfy_execution.graph_utils import ExecutionBlocker

        # Not before this node has H3. One LoRA stacker often holds both, and ComfyUI would read them once more
        put_everything_away()
        evict_text_encoders_from_ram()
        plan = json.loads(plan)
        names, earlier, report = plan["names"], plan["earlier"], plan["report"]
        looks = [[np.array(look, dtype=np.float32) for look in mine] for mine in plan["looks"]]
        runs = [Run(**run) for run in plan["runs"]]
        engine = json.loads(engine_settings) if engine_settings.strip() else {}
        film = _joined(before, images) if earlier else images
        high, wide = film.shape[1:3]
        layers: Layers = {}
        done = fixed = 0
        for some in _in_rounds(runs):
            memory_line(f"Before {len(some)} of {len(runs)} faces")
            cuts = _cut_out(_with_layers(film, layers), some, video_vae)
            sounds = [_sound(run, audio, float(fps), audio_vae, earlier) for run in some]
            put_everything_away()
            with nothing_left_behind(), without_ram_copies():
                _draw(cuts, sounds, model, people, names, seed=int(seed), steps=max(1, int(steps)), engine=engine, done=done, total=len(runs))
                put_everything_away()
            reader = face_check.Reader(_folder())
            for cut in cuts:
                run, new = cut.run, _lay_back(cut, video_vae, high, wide)
                was, now = (_compare(cut, some_layers, looks[run.person], reader) for some_layers in ({}, new))
                when = f"{names[run.person]}, {max(0, run.first - earlier) / fps:.1f} to {(run.last + 1 - earlier) / fps:.1f} s"
                if was is not None and (now is None or now < min(face_check.SAME, was - 0.05)):
                    worse = "is not clear" if now is None else f"looks less like the photo ({now:.2f} after {was:.2f})"
                    report.append(f"{when}: the new face {worse}, so the old one stays. Another seed may do better.")
                    continue
                fixed += 1
                report.append(f"{when}: drawn again" + ("." if now is None else f", {now:.2f} like the photo now" + ("." if was is None else f" and {was:.2f} before.")))
                for n, layer in new.items():
                    layers.setdefault(n, []).extend(layer)
            del cuts, cut, new
            put_everything_away()
            done += len(some)
        memory_line("After the face pass")
        images = _with_layers(images, {n - earlier: layer for n, layer in layers.items() if n >= earlier})
        return {"ui": _outcome(report, fixed), "result": (images if fixed or not stop_if_fine else ExecutionBlocker(None), "\n".join(report))}
