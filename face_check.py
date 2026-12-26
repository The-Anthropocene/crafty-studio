"""Does the person in a take look like their cast photo? Two small OpenCV models answer that with a number, on the CPU.

Nothing here is required. Without OpenCV or the two model files every take works as before, and `missing` says in one
line what is not there. The files come only when you ask for them, and only if they are exactly the ones named below.

The number is the cosine between two faces: 1 is the same picture, and strangers are near 0. The bounds were set on 53
published H3 clips of five people, each next to one picture, mostly a still from another clip of the same person: 88 of 91
right people reached 0.36 and none of 327 strangers did. Real photos were tried with one person only, who got 0.54 to 0.68.
A pose can only pull the number down, it never makes a stranger look right.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image, ImageOps

# From OpenCV, MIT and Apache 2.0. The address names one version, so it can only ever give this file.
MODELS = (
    ("face_detection_yunet_2023mar.onnx", 232_589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
     "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"),
    ("face_recognition_sface_2021dec.onnx", 38_696_353, "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
     "https://huggingface.co/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/"),
)

SAME = 0.36  # from here it is the same person, which is OpenCV's own bound
OTHER = 0.25  # and below this somebody else. OpenCV says 0.21, but that left 22 of the strangers undecided, and this only 4
LOOKS = 12  # frames, spread over the take
ENOUGH = 3  # with fewer frames that show the face, a person is not judged
FOUND = 0.5  # how sure the finder must be to name a face at all, for following somebody who turns away
CLEAR = 0.8  # how sure the finder must be to judge that face. Below that the right person scored like a stranger
TURNED = 1.0  # the nose this far off the middle of the eyes, in eye distances, is a profile. The right person fell to 0.24 there
SMALL = 40  # pixels a face needs in height. H3 draws smaller ones so vaguely that the right man got 0.26
# "Somebody else" costs a render, so it takes ENOUGH faces that are larger and straighter still, and such a photo. Without this, one take
# seen from the side failed, and with a small or turned face on the photo the right person failed in up to six of seven takes.
SURE_SMALL, SURE_TURNED = 64, 0.7
FALL = 0.15  # how much less than at the start a face has to be like the photo at the end before it is said to change
# Longest sides at which faces are looked for. The finder knows faces of 10 to 300 pixels, so it only sees a close-up in a small copy.
SEARCH_AT = (1280, 640, 320)
MOST = 8  # faces per frame

WORDS = {"same": "looks right", "unsure": "hard to tell", "other": "somebody else", "unseen": "no clear face"}

_one_at_a_time = threading.Lock()


def _has_opencv() -> bool:
    return importlib.util.find_spec("cv2") is not None


def missing(folder: Path) -> dict[str, Any]:
    """{} when faces can be checked. If not, `why`, and whether `fetch` would help."""
    if not _has_opencv():
        return {"why": "Faces are not checked, because ComfyUI’s Python has no OpenCV. Install opencv-python-headless there and start it again.", "fetch": False}
    if not all((folder / name).is_file() and (folder / name).stat().st_size == size for name, size, _sha, _url in MODELS):
        return {"why": "Faces are not checked yet. That needs two small files from OpenCV (39 MB).", "fetch": True}
    return {}


def fetch(folder: Path) -> None:
    """Download the two model files. One is kept only if it is exactly the file that is expected."""
    with _one_at_a_time:
        folder.mkdir(exist_ok=True)
        for name, size, sha, url in MODELS:
            file = folder / name
            if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == sha:
                continue
            with urllib.request.urlopen(url + name, timeout=60) as reply:
                data = reply.read(size + 1)
            if hashlib.sha256(data).hexdigest() != sha:
                raise OSError(f"what came for {name} is not the file that OpenCV published, so it was thrown away")
            part = file.with_suffix(".part")
            part.write_bytes(data)
            os.replace(part, file)


class Face:
    """A face that can be judged: where it is in the picture, the numbers that describe it, and how far it is turned away."""

    def __init__(self, box: tuple[float, float, float, float], look: np.ndarray, turned: float = 0.0):
        self.box, self.height, self.look, self.turned = box, box[3], look, turned


class Reader:
    """The two models. They load in a tenth of a second, so they stay only as long as one check takes."""

    def __init__(self, folder: Path):
        import cv2

        if tuple(int(n) for n in cv2.__version__.split(".")[:2]) < (4, 8):
            raise RuntimeError(f"OpenCV {cv2.__version__} is too old for it, 4.8 or newer is needed")
        self.cv2 = cv2
        self.finder = self._open(cv2.FaceDetectorYN.create, folder / MODELS[0][0], (320, 320), FOUND)
        self.reader = self._open(cv2.FaceRecognizerSF.create, folder / MODELS[1][0])

    def _open(self, create: Callable[..., Any], file: Path, *more: Any) -> Any:
        try:
            return create(str(file), "", *more)
        except self.cv2.error:  # on Windows it cannot open a path with an umlaut in it, but it takes the content
            return create("onnx", np.fromfile(file, np.uint8), np.empty(0, np.uint8), *more)

    def rows(self, picture: np.ndarray) -> list[np.ndarray]:
        """Every face in a BGR picture, small, turned and doubtful ones too, the largest first: its box, five points and how sure it is one."""
        high, wide = picture.shape[:2]
        found: list[np.ndarray] = []
        for side in SEARCH_AT:
            scale = min(1.0, side / max(high, wide))
            small = picture if scale == 1 else self.cv2.resize(picture, (round(wide * scale), round(high * scale)), interpolation=self.cv2.INTER_AREA)
            self.finder.setInputSize((small.shape[1], small.shape[0]))
            rows = self.finder.detect(small)[1]
            for row in [] if rows is None else rows.astype(np.float32):
                row[:14] /= scale
                x, y = row[0] + row[2] / 2, row[1] + row[3] / 2
                here = [i for i, f in enumerate(found) if f[0] < x < f[0] + f[2] and f[1] < y < f[1] + f[3]]
                if row[14] >= CLEAR and all(found[i][14] < CLEAR for i in here):  # a clear look at a face replaces a doubtful one
                    found = [f for i, f in enumerate(found) if i not in here] + [row]
                elif not here:
                    found.append(row)
        return sorted(found, key=lambda r: -r[3])

    def face(self, picture: np.ndarray, row: np.ndarray) -> Face | None:
        """One of `rows` as a face that can be judged, or None if it is too small, too far turned or not clear enough for that."""
        left, right, nose = row[4:6], row[6:8], row[8:10]
        across = right - left
        turned = abs(float((nose - (left + right) / 2) @ across)) / max(float(across @ across), 1e-6)
        if row[14] < CLEAR or row[3] < SMALL or turned >= TURNED:
            return None
        look = self.reader.feature(self.reader.alignCrop(picture, row)).flatten()
        return Face(tuple(float(v) for v in row[:4]), look / np.linalg.norm(look), turned)

    def faces(self, picture: np.ndarray) -> list[Face]:
        """The faces in a BGR picture that can be judged, the largest first."""
        clear = [row for row in self.rows(picture) if row[14] >= CLEAR]
        return [face for row in clear[:MOST] if (face := self.face(picture, row))]


def _photo(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        return np.ascontiguousarray(np.asarray(im)[..., ::-1])


def _frames(video: str) -> Iterator[tuple[float, np.ndarray]]:
    """Pictures spread over a video, each with how far in it is (0 to 1). One at a time: a whole take does not fit in memory."""
    import av

    with av.open(video) as media:
        stream = media.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        unit = float(stream.time_base)
        start = (stream.start_time or 0) * unit
        length = (stream.duration or 0) * unit or (media.duration or 0) / av.time_base or 1.0
        wanted = [start + length * (i + 0.5) / LOOKS for i in range(LOOKS)]
        jump = length > 60  # a long clip of your own is not read from end to end
        while wanted:
            if jump:
                media.seek(int(wanted[0] / unit), stream=stream)
            for frame in media.decode(stream):
                if frame.time is None or frame.time < wanted[0]:
                    continue
                turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4  # a phone says how the picture has to be turned
                yield (frame.time - start) / length, np.ascontiguousarray(np.rot90(frame.to_ndarray(format="bgr24"), turns))
                wanted = [at for at in wanted if at > frame.time]
                if jump or not wanted:
                    break
            else:
                return


def _cut_out(picture: np.ndarray, face: Face) -> Image.Image:
    """The face with some room around it, all in one size, for looking at two side by side."""
    x, y, wide, high = face.box
    x, y, half = x + wide / 2, y + high / 2, max(wide, high) * 0.8
    im = Image.fromarray(picture[..., ::-1]).crop((round(x - half), round(y - half), round(x + half), round(y + half)))
    return im.resize((320, 320), Image.Resampling.LANCZOS)


def close_up(picture: np.ndarray, face: Face, room: float = 3.0) -> tuple[int, int, int, int]:
    """Where to cut head and shoulders out of a picture: left, top, right, bottom. A square `room` faces wide, as far as the picture goes."""
    x, y, wide, high = face.box
    size = max(wide, high)
    side = round(room * size)
    left, top = round(x + wide / 2 - side / 2), round(y + high / 2 - 0.45 * side)
    left, top = (max(0, min(at, length - side)) for at, length in ((left, picture.shape[1]), (top, picture.shape[0])))
    return left, top, min(picture.shape[1], left + side), min(picture.shape[0], top + side)


def _people(reader: Reader, photos: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Who the photos show, and in `shots` which faces in which files. A place, a prop, a back view or a group is nobody.
    A sheet with several views of one person counts."""
    people: list[dict[str, Any]] = []
    for name, path in photos:
        try:
            picture = _photo(path)
        except Exception:  # gone, or not a picture
            continue
        faces = reader.faces(picture)
        faces = [f for f in faces if f.height >= faces[0].height / 2]
        front = min(faces, key=lambda f: f.turned, default=None)
        if front is None or any(f.look @ front.look < OTHER for f in faces):
            continue
        same = [f for f in faces if f.look @ front.look >= SAME]
        looks, shots = [f.look for f in same], [(path, f) for f in same]
        known = next((p for p in people if p["name"] == name or max(float(look @ front.look) for look in p["looks"]) >= SAME), None)
        if known:
            known["looks"] += looks
            known["shots"] += shots
        else:
            people.append({"name": name, "looks": looks, "shots": shots, "photo": _cut_out(picture, front)})
    return people


def portrait(folder: Path, path: str) -> tuple[int, tuple[int, int, int, int]] | None:
    """The one person on a photo: how high the face is, and where to cut out head and shoulders, in pixels of the file."""
    with _one_at_a_time:
        people = _people(Reader(folder), [("", path)])
    if not people:
        return None
    face, picture = min((face for _path, face in people[0]["shots"]), key=lambda f: f.turned), _photo(path)
    with Image.open(path) as im:
        larger = max(im.size) / max(picture.shape[:2])  # than the copy that was looked at
    return round(face.height * larger), tuple(round(at * larger) for at in close_up(picture, face, 2.5))


def _pair(table: np.ndarray) -> dict[int, int]:
    """Who has which face, {person: face}, so that the total is highest. One face is one person."""
    best: dict[int, tuple[float, dict[int, int]]] = {0: (0.0, {})}  # by the people who have one, a bit for each
    for face in range(table.shape[1]):
        for have, (total, pairs) in list(best.items()):
            for person in range(table.shape[0]):
                now, both = total + float(table[person, face]), have | 1 << person
                if both != have and (both not in best or now > best[both][0]):
                    best[both] = now, {**pairs, person: face}
    return max(best.values(), key=lambda b: (len(b[1]), b[0]))[1]


def _large_and_straight(face: Face) -> bool:
    return face.height >= SURE_SMALL and face.turned < SURE_TURNED


def _verdict(seen: list[dict[str, Any]], good_photo: bool) -> dict[str, Any]:
    """What the looks at one person come to. Only a good photo of them can say that this is somebody else."""
    if len(seen) < ENOUGH:
        return {"verdict": "unseen", "score": None, "drifts": False}
    score = float(np.median([s["score"] for s in seen]))
    sure = [s["score"] for s in seen if good_photo and _large_and_straight(s["face"])]
    # Whoever was clearly seen as themselves is in the take. The other face is then of somebody who has a shot of their own.
    there = sum(s["score"] >= SAME for s in seen) >= ENOUGH
    other = score < OTHER and len(sure) >= ENOUGH and np.median(sure) < OTHER and not there
    # A pose alone costs up to 0.25, so the best frame of each third counts, and at the end not even that one may be clearly them.
    first, last = ([s["score"] for s in seen if a <= s["at"] < b] for a, b in ((0, 1 / 3), (2 / 3, 2)))
    return {
        "verdict": "same" if score >= SAME else "other" if other else "unsure",
        "score": round(score, 2),
        "drifts": min(len(first), len(last)) >= 2 and max(first) >= SAME > max(last) and max(first) - max(last) >= FALL,
    }


def check(folder: Path, video: str, photos: list[tuple[str, str]], keep: Path, prefix: str) -> list[dict[str, Any]]:
    """Compare the faces in a video with cast photos, given as (name, file). One entry per person, [] if the photos show nobody.

    The photo and the frame that looks least like it are kept as small pictures in `keep`."""
    with _one_at_a_time:
        reader = Reader(folder)
        people = _people(reader, photos)
        if not people:
            return []
        seen: list[list[dict[str, Any]]] = [[] for _ in people]
        for at, picture in _frames(video):
            faces = reader.faces(picture)
            if not faces:
                continue
            table = np.array([[max(float(look @ f.look) for look in p["looks"]) for f in faces] for p in people])
            for who, i in _pair(table).items():
                if table[who, i] >= OTHER or faces[i].height >= faces[0].height / 2:  # or else it is somebody in the background
                    seen[who].append({
                        "at": at, "score": float(table[who, i]), "face": faces[i], "beside": [f for f in faces if f is not faces[i]],
                        "picture": _cut_out(picture, faces[i]),
                    })
    keep.mkdir(parents=True, exist_ok=True)
    out = []
    for n, (person, looks) in enumerate(zip(people, seen)):
        # Whoever stands beside them, where they are clearly themselves, is not them in a frame where they have turned away.
        others = [f for s in looks if s["score"] >= SAME for f in s["beside"]]
        looks = [s for s in looks if s["score"] >= SAME or all(float(s["face"].look @ f.look) < SAME for f in others)]
        good_photo = any(_large_and_straight(f) for _path, f in person["shots"])
        entry = {"name": person["name"], **_verdict(looks, good_photo), "frames": len(looks), "photo": str(keep / f"{prefix}_{n}_photo.jpg")}
        person["photo"].save(entry["photo"], quality=90)
        if looks:
            worst = min(looks, key=lambda s: s["score"])
            entry.update(worst=str(keep / f"{prefix}_{n}_worst.jpg"), worst_score=round(worst["score"], 2))
            worst["picture"].save(entry["worst"], quality=90)
        out.append(entry)
    return out


def in_words(people: list[dict[str, Any]]) -> str:
    """"Mara 0.62, looks right; Tom, no clear face"."""
    return "; ".join(f"{p['name']}{'' if p['score'] is None else format(p['score'], ' .2f')}, {WORDS[p['verdict']]}" for p in people)


def strangers(people: list[dict[str, Any]] | None) -> list[str]:
    """The names of those whose face is clearly somebody else's."""
    return [p["name"] for p in people or [] if p["verdict"] == "other"]


def likeness(people: list[dict[str, Any]] | None) -> tuple[int, float]:
    """For choosing between attempts: how the person counts who looks least like their photo."""
    rank = {"other": 0, "unseen": 1, "unsure": 1, "same": 2}
    return min(((rank[p["verdict"]], p["score"] or 0.0) for p in people or []), default=(1, 0.0))


def facts(people: list[dict[str, Any]] | None) -> str:
    """What was measured, for a vision model that has to review the take. It is worse at telling faces apart than this."""
    said = {
        "same": "is the person on the photo", "other": "is somebody else than on the photo",
        "unsure": "cannot be told from the numbers, so compare this face yourself", "unseen": "shows no face that is large and straight enough to measure",
    }
    lines = [f"- {p['name']} {said[p['verdict']]}{'' if p['score'] is None else ' (%.2f of 1)' % p['score']}." for p in people or []]
    return "\n".join(["A face recognition program compared the faces of the whole take with the reference photos. Take this as given:", *lines]) if lines else ""
