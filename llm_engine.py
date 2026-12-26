"""LLM Director & Multi-Frame Vision QC engine for Crafty LLM Showrunner.

What to ask, and how to read the answer. Talking to the server is the job of llm_client.py.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable

from PIL import Image, ImageOps

from . import llm_client
from .adapters.minimax_h3 import change_tags, number_references, write_tag

_LEGACY_DEFAULT_SYSTEM_PROMPT_SNIPPETS = (
    "Write vivid, concrete, present-tense cinematography: subject appearance, exact pose/action",
    "STRICT MINIMAX H3 PROMPT STRUCTURE (use these exact sections inside EVERY prompt):",
)
# Scenes keep a copy of the instructions they were made with. An untouched copy of an earlier default is replaced, an edited one is not.
_EARLIER_DEFAULTS = {
    "91a236e783a2ebf3987a300c7cb7677b4acc42647275108d7d9750f7b5ef492e",
    "c09f77031faded5c8e7403f00931fcb62b1ee145ed628fcbef203891a4bb30d3",
    "24efe89f2ec1babf79bba86c4d356b3dedb089fd77d6bc073a99cb2cab040542",
}

DEFAULT_SYSTEM_PROMPT = """You write the prompts for MiniMax H3, a video model that makes picture and sound together. You are also the director: you decide what happens, how it is framed and how it sounds.

H3 reads your prompt exactly as you write it. Nothing expands it. It was trained on the labeled form below, so keep that form exactly. It reads every take on its own. It never sees the brief, the other takes or anybody's name, only your words and the attached pictures, clips and sounds.

====================================================================
WHICH FORM
====================================================================
1. Anything attached (<Picture N>, <Video N>, <Audio N>): FORM B, six sections.
2. Nothing attached: FORM A, three sections.

Never mix the forms. Never rename, skip or reorder the tags you are given, and never invent one. A tag like <Picture 3-5> stands for pictures 3 to 5 of one subject: copy it as it is, as one tag.

====================================================================
FORM B: WITH REFERENCES (SIX SECTIONS, IN THIS ORDER, IN ENGLISH, WITH A BLANK LINE BETWEEN THEM)
====================================================================
subject_definitions:
- One line for each person, place or object of this take that comes from a reference. Leave out what this take does not show.
- One picture: "<Subject 1> is the man in <Picture 1>, with ..."
- Several pictures of one person: say what each one gives. "<Subject 1> is the woman whose face and hair come from <Picture 1> and <Picture 2>, and whose build and clothes come from <Picture 3>, with ..."
- After "with", name 3 to 6 things anybody can see in the reference pictures: color, length and shape of the hair, beard, glasses, marks on the skin, each piece of clothing. If your words and a picture disagree, H3 often follows the words, so a wrong word changes the face. Do not judge or guess: no "beautiful", no "soft oval face", no age or origin that you only suppose. Never take a face from a rendered frame, only from the reference pictures.
- No names of people. H3 does not know them. Write "the woman with the auburn bob".
- A picture gets a line of its own only if it is an exact frame of the video: "<Picture 2> is the first frame of [Shot 1], showing ..."
- A voice sample: "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)."

summary:
- One or two sentences that begin with the task in square brackets. Join several tasks with " + ".
  reference generation: references show who, where or how. This is the usual one.
  audio reference: only the timbre, rhythm or style of a sound is used. audio reuse: the sound itself is heard.
  keyframe completion: a picture is an exact frame of the video.
  video continuation, video editing: only if an attached <Video N> is itself continued or changed.
- Use only labels that you defined above.

retention_analysis:
- One line for each label: "<Subject 1> (appears in [Shot 1]): fully_preserved - the face, hair, build and clothes are kept as in <Picture 1> and <Picture 3>."
- For subjects, pictures and clips use fully_preserved, partially_preserved, attribute_transfer or weak_reference. For sounds use fully_copy, partially_copy, reference or weak_reference.
- Other clothes than in the picture: "partially_preserved - the face, hair and build are kept; the clothes change to a navy suit."
- No (S1) here.

detailed_description:
- Begin with one or two sentences about the look: "The target video is in a realistic, cinematic live-action style with ..." Name the light, the colors, the lens and the grain. Then [Shot 1] on a new line.
- Write 350 to 450 words, also for a single shot. A take full of speech may be shorter. Spend the words on what happens, in order: where everybody is in the frame, what hands, eyes and bodies do, what light and camera do, and the sound that each action makes.
- When a subject is first seen clearly, name the features and clothes that this shot shows, its place in the frame and what it is doing. After that write only the label or "she". Do not describe the face again.
- H3 loses faces that are small in the frame. When a face matters, frame that person from the waist up or closer. Keep wide shots for places and for people seen from behind. In one shot, show at most two people whose faces matter. Make them easy to tell apart by hair and clothes, and give each a side of the frame.
- Begin each event inside a shot with its time: "At 00:02.000, she lifts the cup." About one event every two seconds. [Shot 1] itself has no time.
- Another shot inside the take: "[Shot 2] At 00:03.500, the camera cuts to ..." Only if the cut shows something new. If there is no cut, write "In one continuous shot".
- Write camera moves as sentences, with amplitude and speed if they matter: "The camera pushes in with small amplitude at slow speed toward her hands." H3 knows push in, pull out, zoom in, zoom out, pan left or right, truck left or right, tilt up or down, pedestal up or down, arc shot, tracking shot, static shot, POV, shake slightly or strongly, roll clockwise or counterclockwise. A still camera: "The camera holds a static shot."
- Show feelings by what can be seen. Not "she is nervous", but "her fingers tap the rim of the mug and her eyes go to the door".
- Write what is there, not what should be missing: things you name tend to appear. Somebody who should not speak: "his lips stay closed". One sentence is the exception, and it closes the section: "No subtitles, on-screen text, or watermarks." Lettering that should be seen goes in double quotes instead: a neon sign reading "OPEN".
- At the end, say where everybody is, what they hold and where they look. If the next take continues this one, end inside a slow, clear movement that is still going on, such as a head still turning or a slow push-in: a pose that is held there becomes a freeze in the next take. Before a cut, and at the end of the scene, the take may come to rest.

overall_soundscape:
- 1 to 4 sentences about room tone, weather, steps, cloth, things being touched, and breath over the whole take. Always fill it in. Nothing about speech here. "N/A" only for complete silence.

non_diegetic_music:
- 1 to 3 sentences about music that only the audience hears: instruments, tempo, how it changes. No words for moods such as "epic" or "emotional". "N/A" if there is none.

====================================================================
FORM A: NOTHING ATTACHED (THREE SECTIONS)
====================================================================
integrated_multimodal_description: [Shot 1] the look, then who and what is in the frame, camera, timed events, sounds and speech, by the same rules as above.

overall_soundscape: as above.

non_diegetic_music: as above.

====================================================================
SPEECH (BOTH FORMS)
====================================================================
- Everybody who speaks keeps one number: (S1), (S2). Write "<Subject 1> (S1)" whenever that person speaks. People who never speak get no number.
- At the first line, describe the voice before the tag: pitch, tone, speed, accent, on screen or off screen. Use the same words for this voice in every take.
- The words themselves go into the tag, with the language first: <d>[English] There you are.</d> End every sentence with a period, a question mark or an exclamation mark before </d>. Languages: English, Chinese, Japanese, Korean, French, German, Spanish, Italian, Portuguese, Russian, Arabic.
- Count about two words for each second of the take, and leave a second without speech at the start and at the end.
- After each line, say that the lips close. Everybody else in the picture keeps the lips closed.
- Narration: "says in an off-screen voiceover:", then the tag, then "while his lips remain completely closed."
- A line that runs over a cut: <scenetrans> at the end of the first part and at the start of the second, and say that the voice continues seamlessly across the cut.

====================================================================
A SCENE OF SEVERAL TAKES
====================================================================
- Every take is a complete prompt with all its sections. Never write "the previous take", "as before" or "continues from": H3 cannot look it up.
- The same people, places, clothes and light in every take: copy their lines in subject_definitions word for word.
- transition "continue": the take opens with the last second of the one before, so its first picture is already there. Begin [Shot 1] with exactly that picture, described in full: place, light, framing, who is where, posture, hands, eyes, and carry on the movement that the take before ends in, at the same speed. Nobody speaks in the first second. Then something new happens. The task is still [reference generation].
- transition "cut": a new angle, size or place, with the same people, clothes and light.
- After three or four takes with "continue", plan a cut. Faces lose detail along a long chain.
- If the brief is short, be generous: add real actions, sounds and camera work, but never against the user's wishes.
- Inside a prompt, plain text only: no markdown, no bullet points, no comments.

====================================================================
EXAMPLE OF TWO TAKES (COPY THE FORM AND THE DEPTH, NEVER THE CONTENT)
====================================================================
--- Take 1 (transition "new", 8 s, <Picture 1> and <Picture 2> show a face, <Picture 3> the same woman full length, <Picture 4> a workshop) ---
subject_definitions:
<Subject 1> is the woman whose face and hair come from <Picture 1> and <Picture 2>, and whose build and clothes come from <Picture 3>, with a short auburn bob, freckles across the nose, round wire glasses, a mustard canvas work jacket and a grey T-shirt.
<Subject 2> is the clock workshop in <Picture 4>, with a long oak bench, a wall of brass clocks and one tall window on the left.

summary:
[reference generation] In <Subject 2>, <Subject 1> repairs a small brass clock, hears it start to tick and says one quiet line to it while the camera moves closer.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the face, auburn bob, freckles, round wire glasses, build, mustard jacket and grey T-shirt are kept as in <Picture 1>, <Picture 2> and <Picture 3>.
<Subject 2> (appears in [Shot 1]): fully_preserved - the oak bench, the wall of brass clocks and the tall window on the left are kept as in <Picture 4>.

detailed_description:
The target video is in a realistic, cinematic live-action style with soft overcast daylight, warm brown and brass tones, fine film grain and a shallow depth of field.
[Shot 1] In one continuous shot, a medium close-up at eye level frames <Subject 1> from the chest up, slightly right of center, behind the oak bench of <Subject 2>. She is the woman with the short auburn bob, freckles and round wire glasses, in the mustard canvas jacket over a grey T-shirt. Daylight from the tall window on the left lies on her cheek and on the rims of her glasses, and the wall of brass clocks behind her stays soft and out of focus. Her left hand steadies a small brass clock on the bench, its open back turned toward her. Her right hand holds a thin screwdriver against the movement. Her eyes are lowered to the clock and her lips are closed. The camera pushes in with small amplitude at slow speed. At 00:01.500, she turns the screwdriver a quarter turn to the right, her knuckles tighten, and a small spring inside the clock clicks into place. At 00:02.500, the balance wheel begins to swing back and forth, and a light, even ticking rises out of the quiet room. She holds still and listens. Her shoulders sink a little as she breathes out through her nose, and a strand of hair slides forward over the rim of her glasses. At 00:03.800, she lifts her chin and tilts her head toward the clock, and a small crease forms beside her mouth. <Subject 1> (S1), on screen, in a low, warm, unhurried voice with a soft Irish accent, says to the clock, <d>[English] There you are. I knew you had it in you.</d> Her lips close into a half smile and her jaw is still. At 00:06.500, she lays the screwdriver on the oak with a faint tap of metal on wood, closes both hands around the ticking clock and slowly begins to turn its white face toward the window, so that a band of daylight slides across the glass. The shot ends on a close-up while the clock is still turning: her chin slightly lowered, both hands around the clock at chest height, the canvas cuffs resting on the edge of the bench, her eyes on the moving second hand. No subtitles, on-screen text, or watermarks.

overall_soundscape:
Quiet workshop room tone with many clocks ticking softly at different distances. A small spring clicks, the brass clock starts a light and regular tick, canvas sleeves brush over the bench, and metal taps once on wood.

non_diegetic_music:
N/A

--- Take 2 (transition "continue", 8 s, it opens with the last picture of take 1) ---
subject_definitions:
<Subject 1> is the woman whose face and hair come from <Picture 1> and <Picture 2>, and whose build and clothes come from <Picture 3>, with a short auburn bob, freckles across the nose, round wire glasses, a mustard canvas work jacket and a grey T-shirt.
<Subject 2> is the clock workshop in <Picture 4>, with a long oak bench, a wall of brass clocks and one tall window on the left.

summary:
[reference generation] In <Subject 2>, <Subject 1> looks up from a ticking brass clock when the door bell rings, sets the clock down and walks along the bench toward the door.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - the face, auburn bob, freckles, round wire glasses, build, mustard jacket and grey T-shirt are kept as in <Picture 1>, <Picture 2> and <Picture 3>.
<Subject 2> (appears in [Shot 1]): fully_preserved - the oak bench, the wall of brass clocks and the tall window on the left are kept as in <Picture 4>.

detailed_description:
The target video is in a realistic, cinematic live-action style with soft overcast daylight, warm brown and brass tones, fine film grain and a shallow depth of field.
[Shot 1] In one continuous shot, a close-up at eye level frames <Subject 1> behind the oak bench of <Subject 2>. She is the woman with the short auburn bob, freckles and round wire glasses, in the mustard canvas jacket over a grey T-shirt. Her chin is slightly lowered, both hands hold a small brass clock at chest height and go on turning its white face slowly toward the window, and her canvas cuffs rest on the edge of the bench. Daylight from the tall window on the left lies on her cheek and slides across the glass of the clock, and the wall of brass clocks behind her stays soft and out of focus. Her lips are closed in a half smile and her eyes follow the moving second hand. The camera holds a static shot while the clock comes to rest and ticks lightly in her hands. At 00:01.500, a small bell rings twice off screen to the right. Her eyes flick up over the rims of her glasses, and the half smile fades into a steady, open look. At 00:02.500, she turns her head to the right, and the daylight moves from her cheek to the side of her neck. The camera pulls out with small amplitude at slow speed until she is framed from the waist up. At 00:03.800, she sets the clock down on the oak with a soft wooden knock and slides it a hand's width away from the edge with two fingers. At 00:05.000, she steps around the end of the bench toward the right, her left hand trailing along the worn wood, and the camera trucks right at the same pace, keeping her from the waist up in the middle of the frame. Two calm steps sound on the floorboards, and the brass clocks slide past behind her as soft golden discs. At 00:06.800, she stops, wipes both palms once down the front of her jacket and straightens her glasses with one knuckle. Her lips stay closed and her chest rises with one slow breath. The shot ends on her standing upright from the waist up, a little left of center, one hand still on the end of the bench, her eyes on the door outside the right edge of the frame. No subtitles, on-screen text, or watermarks.

overall_soundscape:
Quiet workshop room tone with many clocks ticking softly at different distances. A small door bell rings twice, brass knocks on oak, two steps creak on old floorboards, and canvas rustles as she wipes her hands.

non_diegetic_music:
N/A"""


def is_stale_default_system_prompt(text: str | None) -> bool:
    s = (text or "").strip()
    return (
        not s or any(snip in s for snip in _LEGACY_DEFAULT_SYSTEM_PROMPT_SNIPPETS)
        or hashlib.sha256(s.replace("\r\n", "\n").encode()).hexdigest() in _EARLIER_DEFAULTS
    )


def _strip_think_and_fences(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    return s


def _repair_json_str(s: str) -> str:
    """Repair common LLM JSON slips: smart quotes, trailing commas, raw newlines inside strings."""
    out = []
    in_str = curly = False
    esc = False
    for ch in s:
        if esc:
            out.append(ch)
            esc = False
        elif ch == "\\":
            out.append(ch)
            esc = True
        elif ch == '"' or (ch in "\u201c\u201d" and (curly or not in_str)):
            out.append('"')
            in_str = not in_str
            curly = in_str and ch != '"'
        elif in_str and ch == "\n":
            out.append("\\n")
        elif in_str and ch == "\r":
            continue
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _as_text(value: Any) -> str:
    if isinstance(value, dict):
        return "\n\n".join(f"{name}:\n{_as_text(part)}" for name, part in value.items())
    return "\n".join(map(_as_text, value)) if isinstance(value, list) else str(value or "")


def _prompts_as_text(found: dict[str, Any]) -> dict[str, Any]:
    """A prompt is one text. Where a server does not hold it to the form, a model may send its sections as an object, or its lines
    as a list."""
    return {key: _as_text(value) if key in ("prompt", "fix_prompt") else value for key, value in found.items()}


def _extract_json_payload(text: str) -> Any:
    s = _strip_think_and_fences(text)
    for cand in (s, _repair_json_str(s)):
        try:
            return json.loads(cand, object_hook=_prompts_as_text)
        except json.JSONDecodeError:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i = s.find(open_c)
        j = s.rfind(close_c)
        if i != -1 and j > i:
            sub = s[i : j + 1]
            for cand in (sub, _repair_json_str(sub)):
                try:
                    return json.loads(cand, object_hook=_prompts_as_text)
                except json.JSONDecodeError:
                    pass
    raise ValueError(f"LLM did not return valid JSON. Raw output:\n{text[:800]}")


def _parse_plaintext_takes(text: str, num_takes: int, default_duration: float) -> list[dict[str, Any]]:
    clean = _strip_think_and_fences(text)
    chunks = re.split(r"(?im)^(?:#+\s*|\*\*)?(?:take|shot|beat|clip|scene)?\s*(\d+)\s*[:.\-\)]+\s*\**", clean)
    takes = []
    if len(chunks) >= 3:
        for i in range(1, len(chunks) - 1, 2):
            body = chunks[i + 1].strip()
            if not body:
                continue
            lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            title = lines[0][:60] if lines else f"Take {len(takes) + 1}"
            prompt_body = "\n".join(lines[1:]).strip() if len(lines) > 1 else body
            trans = "new" if not takes else ("cut" if re.search(r"\b(cut to|hard cut|new angle|transition:\s*cut)\b", body, re.I) else "continue")
            takes.append({
                "index": len(takes) + 1,
                "title": re.sub(r"[*_#`]+", "", title).strip() or f"Take {len(takes) + 1}",
                "transition": trans,
                "duration": default_duration,
                "beat_goal": title,
                "prompt": prompt_body or body,
            })
            if len(takes) >= num_takes:
                break
    if not takes:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", clean) if len(p.strip()) > 20]
        for idx, p in enumerate(paras[:num_takes]):
            takes.append({
                "index": idx + 1,
                "title": f"Take {idx + 1}",
                "transition": "new" if idx == 0 else "continue",
                "duration": default_duration,
                "beat_goal": p[:120],
                "prompt": p,
            })
    return takes


def _extract_partial_takes_from_truncated_json(text: str) -> list[dict[str, Any]]:
    """Keep every finished take from a reply that was cut off part-way through.

    A long plan that hits the token limit looks like `{"takes": [{...}, {...}, {"title": "Be`. The outer
    object never closes, so look for complete `{...}` objects at any depth instead of only at the top.
    """
    s = _repair_json_str(_strip_think_and_fences(text))
    found: list[dict[str, Any]] = []
    open_at: list[int] = []
    in_str = esc = False
    for idx, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            open_at.append(idx)
        elif ch == "}" and open_at:
            try:
                obj = json.loads(s[open_at.pop() : idx + 1], object_hook=_prompts_as_text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and str(obj.get("prompt") or "").strip():
                found.append(obj)
    return found


def _plain_prompt(raw: str) -> str:
    """Accept a plain-text answer, but never let half-finished JSON through as a video prompt."""
    text = _strip_think_and_fences(raw).strip()
    if re.match(r'\{|\[\s*[{"]', text) or re.search(r'"prompt"\s*:', text):
        raise ValueError(
            "The LLM's reply was cut off before the prompt was finished. "
            "Try again. If a plan is cut off every time, raise the longest answer or the context size in Settings."
        )
    return text.strip('"')


def _take_duration(value: Any, default: float) -> float:
    """Read 6, "6", "6s" or nothing at all, and stay inside what one take can hold."""
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return max(4.0, min(15.0, float(match.group()) if match else float(default)))


def _probe_duration(video_path: str) -> float:
    ffprobe = shutil.which("ffprobe")
    if not os.path.isfile(video_path):
        return 0.0
    if not ffprobe:
        try:
            import av
            with av.open(video_path) as media:
                video = media.streams.video[0]
                if video.duration is not None and video.time_base:
                    return float(video.duration * video.time_base)
                return float(media.duration or 0) / av.time_base
        except Exception:
            return 0.0
    try:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return max(0.0, float(out))
    except Exception:
        return 0.0


def extract_review_frames(video_path: str, out_dir: str, prefix: str, width: int = 768, count: int = 3) -> list[dict[str, Any]]:
    """Save the first (at 4%), middle and last frame of a take as crisp JPEGs, for the page and for matching the next take.

    With a higher `count`, which is for a review, the others are spread evenly between the same first and last frame."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not os.path.isfile(video_path):
        return []
    os.makedirs(out_dir, exist_ok=True)
    dur = _probe_duration(video_path)
    first, last = dur * 0.04, max(0.0, dur - 0.08)
    if dur <= 0.15:
        timestamps = [("first", 0.0)]
    elif count == 3:
        timestamps = [("first", first), ("middle", dur * 0.50), ("last", last)]
    else:
        between = [(str(i + 1), first + (last - first) * i / (count - 1)) for i in range(1, count - 1)]
        timestamps = [("first", first), *between, ("last", last)]
    frames: list[dict[str, Any]] = []
    for label, ts in timestamps:
        out_jpg = os.path.join(out_dir, f"{prefix}_{label}.jpg")
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{ts:.3f}",
            "-i", video_path,
            "-frames:v", "1",
            "-vf", f"scale='min({width},iw)':-2",
            "-q:v", "3",
            out_jpg,
        ]
        subprocess.run(cmd, capture_output=True)
        if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 0:
            frames.append({"label": label, "path": out_jpg, "time_s": round(ts, 2)})
    return frames


def _img_to_data_url(path: str, max_side: int = 768) -> str:
    """Encode a picture for the vision model: upright, RGB, JPEG and no larger than it needs to be.

    Always re-encoding to JPEG matters: references are often PNG or WebP, and llama.cpp cannot read WebP.
    """
    with Image.open(path) as im:
        if im.format == "JPEG" and im.mode == "RGB" and max(im.size) <= max_side and not im.getexif():
            with open(path, "rb") as f:
                data = f.read()
        else:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                # Transparent references sit on mid grey, so neither dark nor light subjects disappear.
                im = im.convert("RGBA")
                backdrop = Image.new("RGBA", im.size, (128, 128, 128, 255))
                im = Image.alpha_composite(backdrop, im)
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            data = buf.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


# ── What the answers have to look like. Servers that can tie an answer to a form will. ──

def _form(**fields: Any) -> dict[str, Any]:
    kinds = {str: {"type": "string"}, float: {"type": "number"}, int: {"type": "integer"}}
    properties = {k: v if isinstance(v, dict) else {"type": "string", "enum": list(v)} if isinstance(v, tuple) else kinds[v] for k, v in fields.items()}
    return {"type": "object", "properties": properties, "required": list(fields), "additionalProperties": False}


_TAKE_FORM = _form(title=str, transition=("new", "continue", "cut"), duration=float, beat_goal=str, prompt=str)
_PLAN_FORM = _form(takes={"type": "array", "items": _TAKE_FORM})
_REVIEW_FORM = _form(seen=str, summary=str, score=int, verdict=("PASS", "FAIL"), fix_prompt=str)  # in this order: look, then judge
_PROMPT_FORM = _form(prompt=str)


def _llm_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.6,
    max_tokens: int = 8192,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
    form: dict[str, Any] | None = None,
    needs_pictures: bool = False,
    new_shots: bool = False,
) -> str:
    server = llm_client.Server({
        **(config or {}), "llm_url": base_url, "llm_api_key": api_key, "llm_model": model, "disable_thinking": disable_thinking,
    })
    return server.ask(
        messages, max_tokens=max_tokens, temperature=temperature, schema=form, needs_pictures=needs_pictures, new_shots=new_shots,
    ).text


def format_cast_sheet(cast_items: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> str:
    lines = []
    cast = [c for c in cast_items or [] if c.get("enabled", True) and c.get("filename")]
    for ref, numbers in number_references(cast, [r for r in refmods or [] if r.get("enabled", True) and r.get("name")]):
        if numbers:
            several = f", {len(numbers['picture'])} pictures of the same subject" if len(numbers.get("picture", ())) > 1 else ""
            notes = f": {ref['notes']}" if ref.get("notes") else ""
            tags = " and ".join(write_tag(kind, span) for kind, span in numbers.items())
            unseen = ""
            if (numbers.get("picture") or numbers.get("video")) and (ref.get("type") == "video" or not ref.get("filename")):
                # It is only shown the pictures in the cast. Told to name hair and clothes, it would make them up, and H3
                # would read words that contradict the photos.
                unseen = f" (You cannot see this one. Do not make up its looks: write only what is noted here, and that it looks exactly as in {tags}.)"
            lines.append(f"- {tags} = {ref.get('label') or ref.get('filename') or ref['name']}{several}{notes}{unseen}")
    return "\n".join(lines) or "(No reference pictures, clips or sounds attached: pure text-to-video.)"


def _with_task(pictures: list[dict[str, Any]], task: str) -> Any:
    """First the pictures, each under its name, then what to do with them. Google asks for this order, and llama.cpp crashes
    less with it (its issue 25717)."""
    return [*pictures, {"type": "text", "text": task}] if pictures else task


def _append_cast_vision_parts(
    content: list[dict[str, Any]], cast_items: list[dict[str, Any]], max_images: int = 9, only: set[int] | None = None
) -> None:
    """Show the vision model the pictures of the cast, large enough to read a face. `only` picks them by number."""
    img_i = 0
    attached = 0
    for ci in cast_items or []:
        if not ci.get("enabled", True) or not ci.get("filename"):
            continue
        if str(ci.get("type", "image")).lower() != "image":
            continue
        img_i += 1
        if only is not None and img_i not in only:
            continue
        name, url = f"<Picture {img_i}> = {ci.get('label') or ci['filename']}", ""
        ap = str(ci.get("abs_path") or "").strip()
        if attached < max_images and os.path.isfile(ap):
            try:
                url = _img_to_data_url(ap)
            except Exception as exc:
                print(f"[CraftyLLMShowrunner] Could not show <Picture {img_i}> to the vision LLM: {exc}", flush=True)
        if not url:
            # Say so: a name without its picture makes the LLM invent what the cast looks like.
            content.append({"type": "text", "text": f"[You cannot see {name}. Do not make up its looks: write only what is noted about it, and that it looks exactly as in <Picture {img_i}>.]"})
            continue
        content.append({"type": "text", "text": f"[REFERENCE IMAGE {name}]"})
        content.append({"type": "image_url", "image_url": {"url": url}})
        attached += 1


def _references_in(prompt: Any) -> set[tuple[str, int]]:
    """What a prompt names, such as ("picture", 3). <Picture 3-5> names three."""
    found: set[tuple[str, int]] = set()
    change_tags(str(prompt or ""), lambda kind, numbers, _label: found.update((kind, n) for n in numbers))
    return found


def _mentioned(prompt: Any) -> set[int] | None:
    """The numbers of the pictures that a prompt names. None if it names no reference at all, because then H3 gets every one."""
    named = _references_in(prompt)
    return {n for kind, n in named if kind == "picture"} if named else None


_SECTIONS = (
    "subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "integrated_multimodal_description:",
    "overall_soundscape:", "non_diegetic_music:",
)


def keeps_its_form(new: str, old: str) -> bool:
    """Whether a rewrite still has every section and reference of the prompt it is meant to replace, and at least half its length.
    Small models like to drop some, or only say what they would change. Whoever is not named is not sent to H3."""
    return all(label in new for label in _SECTIONS if label in old) and _references_in(old) <= _references_in(new) and len(new) >= len(old) / 2


def _what_the_frames_are_for(cast_text: str) -> str:
    """A face in a render may have drifted. Described from there, it would drift further with every take."""
    if "<Picture" not in cast_text and "<Video" not in cast_text:
        return "- People, hair and clothes stay as the prompts describe them and as the frames show them.\n"
    return (
        "- Faces, hair and skin come only from the cast (the REFERENCE IMAGES), also where the frames look different. The frames are "
        "renders, and a face in them may have drifted.\n"
        "- The frames show only place, light, framing, posture, hands, things that are held, and what has happened to the clothes (wet, open, torn).\n"
    )


def _read_planned_takes(raw: str, num_takes: int, default_duration: float, allow_plain: bool = True) -> list[dict[str, Any]]:
    """Turn one planning reply (clean JSON, cut-off JSON or plain text) into tidy takes."""
    raw_takes = None
    try:
        parsed = _extract_json_payload(raw)
        cand = parsed.get("takes") if isinstance(parsed, dict) else parsed
        if isinstance(cand, list) and cand:
            raw_takes = cand
    except ValueError:
        pass

    if not raw_takes:
        partial = _extract_partial_takes_from_truncated_json(raw)
        if partial:
            raw_takes = partial

    if not raw_takes:
        _plain_prompt(raw)
        fallback = _parse_plaintext_takes(raw, num_takes, default_duration) if allow_plain else []
        if not fallback:
            raise ValueError(f"Could not parse takes from LLM output:\n{raw[:800]}")
        return fallback

    takes = []
    for t in raw_takes:
        if not isinstance(t, dict) or not str(t.get("prompt") or "").strip():
            continue
        trans = str(t.get("transition") or "continue").lower()
        takes.append({
            "title": str(t.get("title") or "").strip(),
            "transition": trans if trans in ("new", "continue", "cut") else "continue",
            "duration": _take_duration(t.get("duration"), default_duration),
            "beat_goal": str(t.get("beat_goal") or ""),
            "prompt": str(t["prompt"]).strip(),
        })
    if not takes:
        raise ValueError(f"The LLM answered, but without any usable takes:\n{raw[:800]}")
    return takes


def _remaining_takes_request(cast_text: str, scene_brief: str, takes: list[dict[str, Any]], num_takes: int, default_duration: float) -> str:
    """Ask only for the takes that are still missing, using the last finished one as the style guide."""
    done = len(takes)
    written = "\n".join(f"{i}. {t['title']} ({t['transition']}, {t['duration']}s): {t['beat_goal']}" for i, t in enumerate(takes, 1))
    return f"""CAST & REFERENCE TAGS (use these exact tags in your prompts):
{cast_text}

SCENE BRIEF / OVERALL DIRECTION:
{scene_brief}

ALREADY WRITTEN ({done} of {num_takes} takes; do NOT repeat or rewrite them):
{written}

FULL PROMPT OF TAKE {done} (match its section structure, <Subject N> numbering, garments, lighting and speaker IDs exactly):
{takes[-1]['prompt']}

Write ONLY takes {done + 1} to {num_takes}, carrying the story on from take {done}. Every "prompt" must be a 100% COMPLETE, self-contained MiniMax H3-Context-IR brief with every section. Use "transition": "continue" to carry on the movement that the prior take ends in, or "cut" for a deliberate new angle.

Return ONLY valid JSON: {{"takes": [{{"title": "Short 3-5 word beat title", "transition": "continue" | "cut", "duration": {default_duration}, "beat_goal": "1 sentence QC goal", "prompt": "COMPLETE verbatim brief"}}]}}"""


def plan_scene(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    scene_brief: str,
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
    num_takes: int,
    default_duration: float,
    temperature: float = 0.65,
    max_tokens: int = 8192,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Plan every take of a scene. Long plans are finished over several calls if one reply runs out of room."""
    num_takes = max(1, int(num_takes))
    cast_text = format_cast_sheet(cast_items, refmods)
    user_msg = f"""CAST & REFERENCE TAGS (use these exact tags in your prompts):
{cast_text}

SCENE BRIEF / OVERALL DIRECTION:
{scene_brief}

TARGET STRUCTURE:
- Plan ALL {num_takes} consecutive takes in ONE response (do NOT stop after Take 1!).
- Default duration is {default_duration} seconds per take (5 to 12 seconds each).
- Take 1 MUST have "transition": "new".
- For Takes 2..{num_takes}, set "transition": "continue" for seamless motion/audio continuation from the prior take, OR "transition": "cut" for a new angle, size or place. After three or four takes with "continue", plan a cut, unless the brief asks for one unbroken shot.
- A take that the next one continues ends inside a slow movement, and the next one begins by carrying that movement on.
- CRITICAL: Each take's "prompt" string is sent VERBATIM to MiniMax H3! Write a 100% COMPLETE, self-contained H3-Context-IR brief inside EVERY take's "prompt" field (all 6 sections: subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music when any reference is attached; or all 3 T2VA sections: integrated_multimodal_description, overall_soundscape, non_diegetic_music when pure text). Keep <Subject N> IDs, exact garments, retained details, and speaker (S1)/(S2) IDs consistent across every take (use \\n for line breaks inside JSON strings).

Return ONLY a valid JSON object matching this exact schema:
{{
  "takes": [
    {{
      "title": "Short 3-5 word beat title",
      "transition": "new" | "continue" | "cut",
      "duration": {default_duration},
      "beat_goal": "1 sentence describing what must happen in this take for QC verification",
      "prompt": "COMPLETE verbatim MiniMax H3-Context-IR brief strictly following the System Prompt template (subject_definitions/summary/retention_analysis/detailed_description/overall_soundscape/non_diegetic_music or T2VA 3-field format)."
    }}
  ]
}}"""

    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items)

    eff_sys = DEFAULT_SYSTEM_PROMPT if is_stale_default_system_prompt(system_prompt) else system_prompt

    def ask(content: Any, allow_plain: bool = True) -> list[dict[str, Any]]:
        raw = _llm_chat(
            base_url=llm_url,
            api_key=api_key,
            model=model,
            messages=[
                {"role": "system", "content": eff_sys},
                {"role": "user", "content": content},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
            config=config,
            form=_PLAN_FORM,
            new_shots=True,
        )
        return _read_planned_takes(raw, num_takes, default_duration, allow_plain)

    # The system prompt alone is about 3.5k tokens, so six full briefs do not fit in an 8k context.
    # Ask for the missing takes instead of handing back half a scene.
    takes = ask(_with_task(pictures, user_msg))
    for _ in range(4):
        if len(takes) >= num_takes:
            break
        if on_progress is not None:
            on_progress(f"The LLM wrote {len(takes)} of {num_takes} takes. Asking for the rest...")
        try:
            # Structured answers only: "I already wrote those" must not become a take.
            more = ask(_remaining_takes_request(cast_text, scene_brief, takes, num_takes, default_duration), allow_plain=False)
        except Exception as exc:
            print(f"[CraftyLLMShowrunner] Keeping {len(takes)} of {num_takes} planned takes ({exc})", flush=True)
            break
        known = {t["prompt"] for t in takes} | {t["title"].casefold() for t in takes if t["title"]}
        fresh = [t for t in more if t["prompt"] not in known and t["title"].casefold() not in known]
        if not fresh:
            break
        takes += fresh

    return [
        {**t, "index": i, "title": t["title"] or f"Take {i}", "transition": "new" if i == 1 else t["transition"]}
        for i, t in enumerate(takes[:num_takes], 1)
    ]


def qc_take(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    scene_brief: str,
    take: dict[str, Any],
    frames: list[dict[str, Any]],
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
    facts: str = "",
) -> dict[str, Any]:
    """Let the vision model judge a rendered take by eight frames from all over it, as large as it was rendered and as fits.

    `frames` are the three on the page, for when the video cannot be read. `facts` is what has already been measured, and
    counts more than what the model thinks it sees."""
    cast_text = format_cast_sheet(cast_items, refmods)
    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items, max_images=4, only=_mentioned(take.get("prompt")))
    with tempfile.TemporaryDirectory(prefix="crafty_review_", ignore_cleanup_errors=True) as folder:
        found = extract_review_frames(str(take.get("video_path") or ""), folder, "look", width=1920, count=8)
        shown = found if len(found) > 3 else [fr for fr in frames if os.path.isfile(fr["path"])]
        for i, fr in enumerate(shown, 1):
            name = {"first": "the FIRST one, ", "last": "the LAST one, "}.get(fr["label"], "")
            pictures.append({"type": "text", "text": f"[FRAME {i} of {len(shown)}, {name}at {fr.get('time_s', 0)} s]"})
            pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"], max_side=1920)}})
    task = (
        f"You are inspecting the rendered Take #{take['index']}. Its {len(shown)} frames above come from all over it, in their order, and each says when it is.\n\n"
        f"CAST TAGS:\n{cast_text}\n\n"
        f"SCENE BRIEF:\n{scene_brief}\n\n"
        f"TAKE BEAT GOAL: {take.get('beat_goal', '')}\n"
        f"PROMPT USED: {take.get('prompt', '')}\n\n"
        + (f"KNOWN FACTS (measured, so do not argue with them):\n{facts}\n\n" if facts else "")
        + "Look first, then judge. In `seen`, say in a few short sentences what happens from frame to frame, and what differs from the reference images and from the prompt.\n"
        "Grade this take honestly by that:\n"
        "- PASS if it follows the beat reasonably well, has usable anatomy/faces, real motion from the first frame to the last, and matches the lighting/tone.\n"
        "- FAIL ONLY for serious problems: frozen/static clip, badly mangled anatomy/face distortion, completely ignored the core action, wrong subject/framing, or heavy visual glitch.\n"
        "- When reference images are attached, compare them with the frames. A clearly different face, hair, body or outfit is a FAIL. Small changes from light, angle or expression are not.\n"
        "- If FAIL, write `fix_prompt`: copy PROMPT USED with all its sections and tags, and change only the sentences that caused the problem. "
        "Do not shorten it. If a face is wrong because it is small in the frame, frame that person from the waist up or closer.\n\n"
        'Return ONLY JSON, in this order: {"seen": "what the frames show", "summary": "1-2 sentence visual observation", "score": 1-10, "verdict": "PASS" | "FAIL", '
        '"fix_prompt": "the whole corrected prompt if FAIL else empty string"}'
    )

    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": "You are a sharp, pragmatic visual QC supervisor for AI video takes. Respond with pure JSON only."},
            {"role": "user", "content": _with_task(pictures, task)},
        ],
        temperature=0.3,
        max_tokens=3072,
        disable_thinking=disable_thinking,
        config=config,
        form=_REVIEW_FORM,
        needs_pictures=True,
    )
    try:
        res = _extract_json_payload(raw)
    except ValueError:  # It broke off in the corrected prompt, which comes last. What it says before that counts.
        res = _extract_json_payload(re.sub(r'(?s),\s*"fix_prompt"\s*:.*', "}", raw))
    verdict = str(res.get("verdict", "")).strip().upper() if isinstance(res, dict) else ""
    if verdict not in ("PASS", "FAIL"):
        raise ValueError("Vision QC did not return an explicit PASS or FAIL.")
    score = int((re.match(r"\s*\d+", str(res.get("score"))) or ["0"])[0])  # some write "3/10"
    if not 1 <= score <= 10:
        raise ValueError("Vision QC needs a score between 1 and 10.")
    return {
        "verdict": verdict,
        "score": score,
        "summary": str(res.get("summary") or res.get("seen") or "").strip(),
        "fix_prompt": str(res.get("fix_prompt") or "").strip(),
    }


def refine_next_prompt(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    scene_brief: str,
    prev_take: dict[str, Any],
    next_take: dict[str, Any],
    prev_frames: list[dict[str, Any]],
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> str:
    """Match the next take to what really was rendered before it. Where everything is comes from the frames, who it is from the cast."""
    cast_text = format_cast_sheet(cast_items, refmods)
    mode_desc = (
        "SEAMLESS CONTINUATION (uninterrupted shot from the exact LAST frame: match pose, framing, lighting, expression, and motion velocity, then evolve smoothly into the next beat!)"
        if next_take.get("transition") == "continue"
        else "ON ITS OWN, A MOMENT LATER (a clip of about one second leads from the LAST frame to this take, so open it in the same place, light and clothes, close to that pose and framing!)"
        if next_take.get("transition") == "bridge"
        else "DELIBERATE CUT (new camera angle/framing, but preserve exact wardrobe, lighting palette, environment, and emotional continuity from the previous take!)"
    )
    opening = {
        "continue": "with exactly the picture of the LAST frame, described in full, and carry on the movement that the previous take ends in",
        "bridge": "close to the picture of the LAST frame, described in full",
    }.get(next_take.get("transition"), "with a new angle or size, in the place, light and clothes of the LAST frame")
    task = (
        f"Look carefully at the FIRST, MIDDLE, and LAST frames of Take #{prev_take['index']} that just finished rendering.\n\n"
        f"CAST & REF TAGS:\n{cast_text}\n\n"
        f"OVERALL SCENE BRIEF:\n{scene_brief}\n\n"
        f"PREVIOUS TAKE (#{prev_take['index']}) PROMPT:\n{prev_take.get('prompt', '')}\n\n"
        f"UPCOMING TAKE (#{next_take['index']}) TRANSITION: {mode_desc}\n"
        f"UPCOMING BEAT GOAL: {next_take.get('beat_goal', '')}\n"
        f"UPCOMING DRAFT PROMPT:\n{next_take.get('prompt', '')}\n\n"
        "Rewrite the UPCOMING DRAFT PROMPT so that it goes on from what these frames show.\n"
        f"{_what_the_frames_are_for(cast_text)}"
        "- Copy the lines of subject_definitions from the draft word for word. Change one only if a reference image shows that it is wrong.\n"
        f"- Begin [Shot 1] {opening}. Then go on with the upcoming beat.\n"
        "- The video model cannot see the take before. Never write \"previous take\" or \"continues from\".\n"
        "- Keep every section, every tag, the length and the timed events of the draft (use \\n for line breaks inside JSON strings).\n"
        'Return ONLY JSON: {"prompt": "final refined verbatim prompt"}'
    )
    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items, only=_mentioned(next_take.get("prompt")))
    for fr in prev_frames:
        if os.path.isfile(fr["path"]):
            pictures.append({"type": "text", "text": f"[PREVIOUS TAKE {fr['label'].upper()} FRAME @ {fr.get('time_s', 0)}s]"})
            pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"])}})

    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT if is_stale_default_system_prompt(system_prompt) else system_prompt},
            {"role": "user", "content": _with_task(pictures, task)},
        ],
        temperature=0.5,
        max_tokens=3072,
        disable_thinking=disable_thinking,
        config=config,
        form=_PROMPT_FORM,
        needs_pictures=True,
    )
    try:
        res = _extract_json_payload(raw)
        refined = str(res.get("prompt") or "").strip() if isinstance(res, dict) else ""
    except ValueError:
        try:
            refined = _plain_prompt(raw)
        except ValueError:
            refined = ""  # cut off: the planned prompt is whole, half a refined one is not
    planned = next_take.get("prompt", "")
    return refined if refined and keeps_its_form(refined, planned) else planned


# Goes under the brief of a scene whose takes are joined by bridges.
BRIDGED = (
    "\n\nHOW THE TAKES OF THIS SCENE ARE JOINED: every take is shot on its own. Afterwards a clip of about one second leads from the last "
    "picture of a take to the first picture of the next. So for transition \"continue\", open the take in the same place, light and clothes, "
    "close to where the last one ended, but describe that opening completely and do not write \"video continuation\"."
)
PLAIN_BRIDGE = (
    "In one continuous shot with no cuts, everything that moves in the first picture keeps moving at the same speed and arrives in "
    "the second picture without a pause. The camera glides smoothly from the first framing to the second. People, clothes, light and "
    "place stay as they are or change gradually. There is no cut, no fade and no flash."
)


def write_bridge(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    before: dict[str, Any],
    after: dict[str, Any],
    seconds: float,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> str:
    """Let the vision model say what happens between the last picture of one take and the first of the next."""
    ask = (
        f"Two takes of one scene are joined by a clip of {seconds:.1f} seconds. It begins with the FIRST PICTURE, where take "
        f"{before['index']} ends, and it ends with the SECOND PICTURE, where take {after['index']} begins. Describe what happens in between, "
        "for a video model that sees both pictures.\n"
        "- One continuous shot with no cuts, 40 to 80 words, in the present tense.\n"
        f"- Say how the camera gets from the first framing to the second, and how people and things move. One simple movement is enough for {seconds:.1f} seconds.\n"
        "- If the pictures show different places or angles, choose a move that hides the change: a whip pan, something passing close to the lens, a push through a doorway.\n"
        "- Faces, clothes and light stay as they are in the pictures. Nobody new appears, nobody speaks, and no text is shown.\n"
        "- Write \"the first picture\" and \"the second picture\", and no tags in angle brackets.\n\n"
        f"TAKE {before['index']}, WHICH ENDS THERE:\n{str(before.get('prompt') or '')[-900:]}\n\n"
        f"TAKE {after['index']}, WHICH BEGINS THERE:\n{str(after.get('prompt') or '')[:900]}\n\n"
        'Return ONLY JSON: {"prompt": "what happens in between"}'
    )
    pictures: list[dict[str, Any]] = []
    for name, frames in (("FIRST PICTURE", (before.get("frames") or [])[-1:]), ("SECOND PICTURE", (after.get("frames") or [])[:1])):
        if frames and os.path.isfile(frames[0]["path"]):
            pictures += [{"type": "text", "text": f"[{name}]"}, {"type": "image_url", "image_url": {"url": _img_to_data_url(frames[0]["path"])}}]
    raw = _llm_chat(
        base_url=llm_url, api_key=api_key, model=model, temperature=0.5, max_tokens=512, disable_thinking=disable_thinking, config=config,
        form=_PROMPT_FORM, needs_pictures=bool(pictures),
        messages=[{"role": "system", "content": "You write short motion directions for a video model."}, {"role": "user", "content": _with_task(pictures, ask)}],
    )
    try:
        found = _extract_json_payload(raw)
        text = str(found.get("prompt") or "") if isinstance(found, dict) else ""
    except ValueError:
        text = _plain_prompt(raw)
    return re.sub(r"\s+", " ", re.sub(r"<[^<>]{1,40}>", "", text)).strip()


def plan_single_take(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    scene_brief: str,
    existing_takes: list[dict[str, Any]],
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
    default_duration: float = 6.0,
    transition: str = "continue",
    direction_note: str = "",
    temperature: float = 0.65,
    max_tokens: int = 3072,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate ONE new LLM take to append after existing takes without rewriting earlier takes."""
    next_idx = len(existing_takes) + 1
    eff_trans = "new" if next_idx == 1 else (transition if transition in ("continue", "cut", "new") else "continue")
    cast_text = format_cast_sheet(cast_items, refmods)

    prev_summary = []
    for t in existing_takes[-4:]:
        text = str(t.get("prompt") or "")
        prev_summary.append(
            f"Take {t.get('index')} ({t.get('transition', 'continue')} · {t.get('duration', default_duration)}s · {t.get('title', '')}):\n"
            f"{text if t is existing_takes[-1] else text[:500]}"
        )
    history_block = "\n\n".join(prev_summary) if prev_summary else "(This is the opening Take 1.)"
    extra_dir = f"\nSPECIFIC DIRECTION FOR THIS NEXT TAKE:\n{direction_note.strip()}\n" if direction_note.strip() else ""

    user_msg = (
        f"CAST & REFERENCE TAGS (use these exact tags in your prompt):\n{cast_text}\n\n"
        f"OVERALL SCENE BRIEF:\n{scene_brief}\n\n"
        f"EXISTING TAKES SO FAR (DO NOT rewrite them, write ONLY Take #{next_idx} that follows directly):\n{history_block}\n"
        f"{extra_dir}\n"
        f"Write ONLY ONE new Take #{next_idx} with transition=\"{eff_trans}\" and duration={default_duration}s.\n"
        + (f"Begin it by carrying on the movement that take {next_idx - 1} ends in. " if eff_trans == "continue" else "")
        + "End it inside a slow movement, because another take may go on from there.\n"
        "CRITICAL: Write a 100% COMPLETE, self-contained MiniMax H3-Context-IR brief inside `prompt` (all 6 sections: subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music when any reference is attached; or all 3 T2VA sections when pure text). Copy the lines of subject_definitions, the voices and the light from the previous takes word for word, and be creatively vivid inside `detailed_description`.\n"
        f"{_what_the_frames_are_for(cast_text)}\n"
        'Return ONLY valid JSON: {"title": "Short 3-5 word title", "transition": "' + eff_trans + '", "duration": ' + str(default_duration) + ', "beat_goal": "1 sentence QC goal", "prompt": "COMPLETE verbatim MiniMax H3-Context-IR brief"}'
    )

    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items)
    prev_take = existing_takes[-1] if existing_takes else None
    prev_frames = (prev_take or {}).get("frames") or []
    for fr in prev_frames:
        if os.path.isfile(str(fr.get("path") or "")):
            pictures.append({"type": "text", "text": f"[PREVIOUS TAKE #{prev_take.get('index')} {str(fr.get('label', '')).upper()} FRAME]"})
            pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"], max_side=512)}})

    eff_sys = DEFAULT_SYSTEM_PROMPT if is_stale_default_system_prompt(system_prompt) else system_prompt
    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": _with_task(pictures, user_msg)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        disable_thinking=disable_thinking,
        config=config,
        form=_TAKE_FORM,
        new_shots=True,
    )
    try:
        parsed = _extract_json_payload(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("takes"), list) and parsed["takes"]:
            parsed = parsed["takes"][0]
        if not isinstance(parsed, dict):
            raise ValueError("Not a dict")
        prompt_val = str(parsed.get("prompt") or "").strip()
        if not prompt_val:
            raise ValueError("Empty prompt")
        return {
            "index": next_idx,
            "title": str(parsed.get("title") or f"Take {next_idx}"),
            "transition": eff_trans,
            "duration": _take_duration(parsed.get("duration"), default_duration),
            "beat_goal": str(parsed.get("beat_goal") or ""),
            "prompt": prompt_val,
            "status": "planned",
            "selected": True,
            "video_path": "",
            "checkpoint_id": "",
            "frames": [],
            "qc": None,
        }
    except Exception:
        cleaned = _plain_prompt(raw)
        if not cleaned:
            raise ValueError(f"LLM returned empty take output:\n{raw[:400]}")
        return {
            "index": next_idx,
            "title": f"Take {next_idx}",
            "transition": eff_trans,
            "duration": float(default_duration),
            "beat_goal": direction_note.strip(),
            "prompt": cleaned,
            "status": "planned",
            "selected": True,
            "video_path": "",
            "checkpoint_id": "",
            "frames": [],
            "qc": None,
        }


def enhance_single_prompt(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    draft_prompt: str,
    cast_items: list[dict[str, Any]],
    refmods: list[dict[str, Any]],
    duration: float = 6.0,
    mode: str = "REF2VA",
    system_prompt: str = "",
    temperature: float = 0.65,
    max_tokens: int = 3072,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> str:
    """Enhance a single rough canvas prompt into a full structured MiniMax H3-Context-IR brief using Vision on attached refs."""
    cast_text = format_cast_sheet(cast_items, refmods)
    user_msg = (
        f"Enhance this single {duration:.1f}-second MiniMax H3 ({mode}) clip prompt into a creative, vivid, production-ready MiniMax H3-Context-IR brief.\n\n"
        f"ATTACHED CAST & REF TAGS (map every attached tag cleanly inside subject_definitions and reference <Subject N> consistently throughout):\n{cast_text}\n\n"
        f"USER DRAFT / IDEA:\n{draft_prompt.strip() or '(Write a cinematic establishing shot featuring the attached cast/references.)'}\n\n"
        "STRICTLY emit the complete native MiniMax H3-Context-IR template from your System Prompt: all 6 sections (subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music) when any reference is attached, or all 3 T2VA sections (integrated_multimodal_description, overall_soundscape, non_diegetic_music) when pure text. "
        "Keep every exact <Picture N> / <Video N> / <Audio N> tag accurate to the cast list, inspect any attached reference images carefully for appearance, wardrobe, and environment cues, and write rich, creative, concrete detail inside detailed_description.\n\n"
        'Return ONLY valid JSON: {"prompt": "final enhanced verbatim MiniMax H3-Context-IR brief"}'
    )

    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items)

    eff_sys = DEFAULT_SYSTEM_PROMPT if is_stale_default_system_prompt(system_prompt) else system_prompt
    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": _with_task(pictures, user_msg)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        disable_thinking=disable_thinking,
        config=config,
        form=_PROMPT_FORM,
        new_shots=True,
    )
    try:
        res = _extract_json_payload(raw)
        if isinstance(res, dict) and str(res.get("prompt") or "").strip():
            return str(res["prompt"]).strip()
    except ValueError:
        pass
    cleaned = _plain_prompt(raw)
    if not cleaned:
        raise ValueError(f"LLM returned empty enhanced prompt:\n{raw[:400]}")
    return cleaned


def rewrite_single_take(
    *,
    llm_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    scene_brief: str,
    existing_takes: list[dict[str, Any]],
    target_index: int,
    user_feedback: str = "",
    opening: str = "",
    cast_items: list[dict[str, Any]] | None = None,
    refmods: list[dict[str, Any]] | None = None,
    temperature: float = 0.6,
    max_tokens: int = 3072,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rewrite ONE specific take using Vision inspection of Take N-1 (continuity) + Take N (what went wrong) + director feedback.

    `opening` is the path of the picture that the take starts with, if it has one."""
    idx_pos = next((i for i, t in enumerate(existing_takes) if int(t.get("index", i + 1)) == int(target_index)), None)
    if idx_pos is None:
        raise ValueError(f"Take #{target_index} not found in scene.")

    cur_take = existing_takes[idx_pos]
    prev_take = existing_takes[idx_pos - 1] if idx_pos > 0 else None
    next_take = existing_takes[idx_pos + 1] if (idx_pos + 1) < len(existing_takes) else None

    opening = opening if os.path.isfile(opening) else ""
    cast_text = format_cast_sheet(cast_items or [], refmods or [])
    trans = str(cur_take.get("transition") or ("new" if idx_pos == 0 else "continue")).lower()
    dur = float(cur_take.get("duration") or 6.0)

    prev_block = (
        f"PREVIOUS TAKE (#{prev_take.get('index')} · {prev_take.get('transition', 'new')} · {prev_take.get('duration', 6)}s · {prev_take.get('title', '')}):\n"
        f"{str(prev_take.get('prompt') or '')}"
        if prev_take
        else "(None, this is the opening Take #1.)"
    )
    next_block = (
        f"\nFOLLOWING TAKE (#{next_take.get('index')} · {next_take.get('transition', 'continue')} · {next_take.get('title', '')}):\n"
        f"Beat goal: {next_take.get('beat_goal', '')}\n"
        f"Prompt excerpt: {str(next_take.get('prompt') or '')[:400]}"
        + ("\nIt continues this take, so let this one end inside a slow movement that is still going on." if next_take.get("transition") == "continue" else "")
        if next_take
        else ""
    )
    qc_note = ""
    if isinstance(cur_take.get("qc"), dict) and cur_take["qc"].get("summary"):
        qc_note = f"\nPRIOR VISION QC NOTE: {cur_take['qc'].get('verdict', '')} ({cur_take['qc'].get('score', '?')}/10): {cur_take['qc'].get('summary', '')}"

    feedback_block = (
        user_feedback.strip()
        or "Fix any anatomy, continuity, framing, or pacing issues visible in the current take while keeping the scene brief and continuity tight."
    )

    user_msg = (
        f"You are rewriting ONLY Take #{target_index} (transition=\"{trans}\", duration={dur}s) without modifying any other take.\n\n"
        f"CAST & REFERENCE TAGS (use exact tags in subject_definitions & keep <Subject N> consistent with prior takes):\n{cast_text}\n\n"
        f"OVERALL SCENE BRIEF:\n{scene_brief}\n\n"
        f"{prev_block}\n\n"
        f"CURRENT TAKE #{target_index} BEING REWRITTEN:\n"
        f"Title: {cur_take.get('title', '')}\n"
        f"Beat Goal: {cur_take.get('beat_goal', '')}{qc_note}\n"
        f"Current Prompt:\n{cur_take.get('prompt', '')}\n"
        f"{next_block}\n\n"
        f"DIRECTOR'S REWRITE NOTES / WHAT TO FIX OR CHANGE:\n{feedback_block}\n\n"
        "INSTRUCTIONS:\n"
        "- Carefully incorporate every instruction in DIRECTOR'S REWRITE NOTES (e.g. simplifying complex poses/hands if anatomy failed, adjusting camera speed/framing, fixing gaze or pacing).\n"
        "- Inspect any attached PREVIOUS TAKE frames (especially the LAST frame) so transition=\"continue\" locks seamlessly onto the exact ending pose, lighting, wardrobe, and framing, and carries on the movement they end in.\n"
        "- Inspect any attached CURRENT TAKE frames to see what actually went wrong in the previous render and correct it explicitly in concrete physical terms.\n"
        f"{_what_the_frames_are_for(cast_text)}"
        + (f"- The video begins with exactly the picture FIRST FRAME OF TAKE #{target_index}. Begin [Shot 1] there: the same place, pose, framing and light, "
           "described in full. This picture has no tag, so do not write one for it.\n" if opening else "")
        + "- Emit a 100% COMPLETE, self-contained MiniMax H3-Context-IR brief inside `prompt` (all 6 sections for REF2VA / all 3 for T2VA).\n\n"
        'Return ONLY valid JSON: {"title": "Short 3-5 word title", "beat_goal": "Updated 1-sentence QC goal", "prompt": "COMPLETE rewritten verbatim MiniMax H3-Context-IR brief"}'
    )

    pictures: list[dict[str, Any]] = []
    _append_cast_vision_parts(pictures, cast_items or [])

    # 1. Attach Take N-1's ending frames (middle + last) so continuity stays locked
    if prev_take:
        prev_frames = [fr for fr in (prev_take.get("frames") or []) if os.path.isfile(str(fr.get("path") or ""))]
        for fr in prev_frames[-2:]:
            lbl = str(fr.get("label") or "").upper()
            pictures.append({"type": "text", "text": f"[PREVIOUS TAKE #{prev_take.get('index')} {lbl} FRAME @ {fr.get('time_s', 0)}s: MATCH THIS CONTINUITY]"})
            pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"], max_side=512)}})

    # 2. The picture that Take N starts with
    if opening:
        pictures.append({"type": "text", "text": f"[FIRST FRAME OF TAKE #{target_index}: THE VIDEO BEGINS WITH EXACTLY THIS PICTURE]"})
        pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(opening)}})

    # 3. Attach Take N's own rendered frames (if rendered) so Vision LLM sees what went wrong
    cur_frames = [fr for fr in (cur_take.get("frames") or []) if os.path.isfile(str(fr.get("path") or ""))]
    for fr in cur_frames[:3]:
        lbl = str(fr.get("label") or "").upper()
        pictures.append({"type": "text", "text": f"[CURRENT TAKE #{target_index} RENDERED {lbl} FRAME @ {fr.get('time_s', 0)}s: REFERENCE FOR WHAT TO FIX]"})
        pictures.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"], max_side=512)}})

    eff_sys = DEFAULT_SYSTEM_PROMPT if is_stale_default_system_prompt(system_prompt) else system_prompt
    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": _with_task(pictures, user_msg)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        disable_thinking=disable_thinking,
        config=config,
        form=_form(title=str, beat_goal=str, prompt=str),
        new_shots=True,
    )

    try:
        parsed = _extract_json_payload(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("takes"), list) and parsed["takes"]:
            parsed = parsed["takes"][0]
        if not isinstance(parsed, dict):
            raise ValueError("Not a dict")
        new_prompt = str(parsed.get("prompt") or "").strip()
        if not new_prompt:
            raise ValueError("Empty prompt")
        return {
            "title": str(parsed.get("title") or cur_take.get("title") or f"Take {target_index}").strip(),
            "beat_goal": str(parsed.get("beat_goal") or cur_take.get("beat_goal") or "").strip(),
            "prompt": new_prompt,
        }
    except Exception:
        cleaned = _plain_prompt(raw)
        if not cleaned:
            raise ValueError(f"LLM returned empty rewrite output:\n{raw[:400]}")
        return {
            "title": str(cur_take.get("title") or f"Take {target_index}"),
            "beat_goal": str(cur_take.get("beat_goal") or ""),
            "prompt": cleaned,
        }
