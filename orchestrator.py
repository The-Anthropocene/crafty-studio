"""Async ComfyUI multi-take orchestrator for Crafty LLM Showrunner.

- Queues jobs to local ComfyUI over HTTP + WebSocket
- Captures BOTH binary PREVIEW_IMAGE frames AND KJNodes kj_preview_override (MP4/WebP/JPEG)
- Tracks CraftyContinuityVault clip IDs (with graceful fallback for legacy sessions)
- Runs Vision continuity refinement, multi-frame Vision QC + auto-reroll
- Stitches winning takes via 10-bit NVENC and triggers 1-click CraftyStreamRIFE 60fps
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import ctypes
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path, PureWindowsPath
from typing import Any, Awaitable, Callable

import aiohttp

from . import compiler, face_check, llm_client, llm_engine
from .adapters.minimax_h3 import (
    BRIDGE_ENDS, KEPT_ENDING, _resolve_input_file, filter_and_remap_refs_for_prompt, list_available_refmods, list_available_refmods_detailed,
    snap_frame_count, snap_resolution_32,
)
from .continuity_vault import get_default_vault

STILLS = 4  # pictures at a time to choose the start of a take from
QUEUE_PAUSE = 3.0  # seconds until the queue tries again when the language model is writing or ComfyUI is away


def stay_awake(on: bool) -> None:
    """For Windows a render is not a sign of life. When nobody touches the PC, it goes to sleep in the middle of a night."""
    if os.name == "nt":
        with contextlib.suppress(Exception):
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)  # ES_CONTINUOUS, with ES_SYSTEM_REQUIRED


class StopRequested(Exception):
    """The user pressed Stop. Not a failure, so nothing may report or retry it as one."""


class RunnerBusy(RuntimeError):
    """Something else is already using the GPU."""


class NothingToShoot(ValueError):
    """The request can never work as it stands (no takes, an empty prompt, ...)."""


def resolve_comfy_output_dir(config: dict[str, Any]) -> str:
    if config.get("comfy_output_dir"):
        return str(config["comfy_output_dir"])
    try:
        import folder_paths

        return folder_paths.get_output_directory()
    except Exception:
        return os.environ.get("CRAFTY_COMFY_OUTPUT_DIR", "./output")


def resolve_comfy_input_dir(config: dict[str, Any]) -> str:
    if config.get("comfy_input_dir"):
        return str(config["comfy_input_dir"])
    try:
        import folder_paths

        return folder_paths.get_input_directory()
    except Exception:
        return os.environ.get("CRAFTY_COMFY_INPUT_DIR", "./input")


def face_models(config: dict[str, Any]) -> Path:
    """Where the two files of the face check belong: with the other models of ComfyUI."""
    try:
        import folder_paths

        return Path(folder_paths.models_dir) / "face_check"
    except Exception:
        return Path(resolve_comfy_input_dir(config)).resolve().parent / "models" / "face_check"


def refs_in_use(scene: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The cast and the RefMods that a take can be compared with. None if the scene is shot with the references in the workflow
    file: its own cast is kept then, but H3 never saw it."""
    return {key: [] if scene.get("use_workflow_refs") else scene.get(key) or [] for key in ("cast_items", "refmods")}


def _refs_of(scene: dict[str, Any], shot: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The cast and the RefMods that the prompt of a render mentions."""
    _prompt, cast, refmods, _what = filter_and_remap_refs_for_prompt(str(shot.get("prompt") or ""), **refs_in_use(scene))
    return cast, refmods


def compare_faces(scene: dict[str, Any], shot: dict[str, Any], config: dict[str, Any], data_dir: str) -> list[dict[str, Any]]:
    """How much the people in a render look like the cast photos that its prompt mentions. Takes a second or two."""
    cast, refmods = _refs_of(scene, shot)
    photos = [
        (str(c.get("label") or "").strip() or Path(str(c["filename"])).stem, str(c.get("abs_path") or _resolve_input_file(str(c["filename"]))))
        for c in cast if c.get("type") not in ("video", "audio")
    ]
    people = face_check.check(face_models(config), str(shot["video_path"]), photos, Path(data_dir) / "frames" / scene["id"], f"faces_{uuid.uuid4().hex[:12]}")
    if any((mod.get("inside") or {}).get("picture") for mod in refmods):
        # A face that nobody here has may belong to the person in the RefMod. Those photos cannot be compared, so somebody has to look.
        people = [{**p, "verdict": "unsure"} if p["verdict"] == "other" else p for p in people]
    return people


def fetch_available_refmods_detailed(comfy_url: str, input_dir: str | None = None) -> list[dict[str, Any]]:
    """Scan local ComfyUI RefMod folders newest-first with modified dates, plus optional legacy endpoints."""
    items = list_available_refmods_detailed(input_dir)
    seen = {it["name"] for it in items}
    for path in ("/df_h3_refmod/list", "/dasiwa/refmods"):
        try:
            with urllib.request.urlopen(comfy_url.rstrip("/") + path, timeout=2) as r:
                data = json.loads(r.read().decode("utf-8"))
                raw_list = data if isinstance(data, list) else (data.get("refmods") if isinstance(data, dict) else [])
                for x in (raw_list or []):
                    name = str(x.get("name", x) if isinstance(x, dict) else x).strip()
                    if name and name not in seen:
                        seen.add(name)
                        items.append({"name": name, "mtime": 0.0, "date": ""})
        except Exception:
            pass
    return items


def fetch_available_refmods(comfy_url: str, input_dir: str | None = None) -> list[str]:
    """Scan local ComfyUI RefMod folders newest-first, then optionally query legacy endpoints."""
    return [it["name"] for it in fetch_available_refmods_detailed(comfy_url, input_dir)]


async def get_latest_clip_id(
    session_http: aiohttp.ClientSession,
    comfy_url: str,
    session_id: str,
    workflow_kind: str = "pure_crafty",
) -> str:
    """Fetch latest checkpoint clip_id from CraftyContinuityVault (or legacy endpoint if legacy workflow)."""
    vault_cid = get_default_vault().get_latest_clip_id(session_id)
    if workflow_kind == "pure_crafty" and vault_cid:
        return vault_cid

    # Legacy fallback for Golden 01 workflows
    url = f"{comfy_url.rstrip('/')}/df_h3_continuity/session/{session_id}"
    try:
        async with session_http.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                data = await r.json()
                clips = data.get("clips") or []
                if clips:
                    def _key(c):
                        return float(c.get("created_at") or c.get("mtime") or c.get("timestamp") or 0)
                    if any(_key(c) > 0 for c in clips):
                        clips = sorted(clips, key=_key)
                        return str(clips[-1].get("id") or "")
                    return str(clips[0].get("id") or "")
    except Exception:
        pass
    return vault_cid


async def cancel_comfy_prompt(comfy_url: str, prompt_id: str) -> None:
    """Cancel one job of ours. A render somebody started from the canvas must survive our Stop button."""
    base = comfy_url.rstrip("/")
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as s:
            running: set[str] | None = None
            with contextlib.suppress(Exception):
                async with s.post(base + "/queue", json={"delete": [prompt_id]}):
                    pass
                async with s.get(base + "/queue") as r:
                    running = {str(job[1]) for job in (await r.json()).get("queue_running") or []}
            # /interrupt stops whatever is running, so only call it when that is our job (or we cannot tell).
            if running is None or prompt_id in running:
                async with s.post(base + "/interrupt", json={"prompt_id": prompt_id}):
                    pass
    except Exception:
        pass


_QUEUE_POLL_S = 2.0
SETTLE_S = 0.5  # between two looks at how much memory ComfyUI has given back


async def _wait_without_socket(
    session: aiohttp.ClientSession, comfy_url: str, prompt_id: str, stop_event: asyncio.Event
) -> None:
    """The live connection dropped, but ComfyUI may well still be rendering (a PC that is swapping can miss
    a heartbeat). Ask its queue directly until our job has left it, or ComfyUI stops answering."""
    base, misses = comfy_url.rstrip("/"), 0
    while misses < 5:
        if stop_event.is_set():
            await cancel_comfy_prompt(comfy_url, prompt_id)
            raise StopRequested("Stopped by user")
        try:
            async with session.get(base + "/queue", timeout=aiohttp.ClientTimeout(total=10)) as r:
                queue = await r.json()
            jobs = (queue.get("queue_running") or []) + (queue.get("queue_pending") or [])
            if prompt_id not in {str(job[1]) for job in jobs}:
                return
            misses = 0
        except Exception:
            misses += 1
        await asyncio.sleep(_QUEUE_POLL_S)


async def submit_and_wait_comfy(
    comfy_url: str,
    api_prompt: dict[str, Any],
    combine_node: str | None,
    output_dir: str,
    stop_event: asyncio.Event,
    on_progress: Callable[[str, float], None],
    on_preview: Callable[[bytes, str], None] | None = None,
    on_preview_meta: Callable[[dict[str, Any]], None] | None = None,
    vault_node: str | None = None,
    out_meta: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Queue api_prompt to ComfyUI, capturing progress + binary & kj_preview_override live previews."""
    client_id = uuid.uuid4().hex
    ws_url = comfy_url.rstrip("/").replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"
    prompt_url = comfy_url.rstrip("/") + "/prompt"

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(ws_url, heartbeat=30.0, max_msg_size=64 * 1024 * 1024) as ws:
            async with session.post(
                prompt_url,
                json={"prompt": api_prompt, "client_id": client_id},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                resp_data = await resp.json()
                if resp.status != 200 or "error" in resp_data:
                    raise RuntimeError(f"ComfyUI rejected prompt: {json.dumps(resp_data)[:600]}")
                prompt_id = resp_data["prompt_id"]

            on_progress("Waiting in ComfyUI's queue...", 0.02)
            current_node = ""
            current_is_non_sampler = False
            done = False
            error_msg = ""
            t_run_start = time.monotonic()
            last_step_t: float | None = None
            last_step_val: int = 0
            step_durations: list[float] = []
            sampler_step_durations: list[float] = []
            last_block_milestone: int = 0
            _NON_SAMPLER_CLASSES = {
                "CraftyVideoCombine",
                "DaSiWa_EnhancedVideoCombine",
                "VHS_VideoCombine",
                "CraftyStreamRIFE",
                "SaveVideo",
                "SaveImage",
            }

            while not done:
                if stop_event.is_set():
                    await cancel_comfy_prompt(comfy_url, prompt_id)
                    raise StopRequested("Stopped by user")
                try:
                    msg = await ws.receive(timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                if msg.type == aiohttp.WSMsgType.BINARY and on_preview is not None:
                    raw = msg.data
                    if len(raw) > 8:
                        evt_type = int.from_bytes(raw[0:4], "big")
                        img_fmt = int.from_bytes(raw[4:8], "big")
                        if evt_type == 1:
                            mime = "image/png" if img_fmt == 2 else "image/jpeg"
                            on_preview(raw[8:], mime)
                        elif evt_type == 4:
                            meta_len = int.from_bytes(raw[4:8], "big")
                            img_bytes = raw[8 + meta_len:]
                            if len(img_bytes) > 16:
                                mime = "image/png" if img_bytes[:4] == b"\x89PNG" else "image/jpeg"
                                on_preview(img_bytes, mime)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    evt = json.loads(msg.data)
                    etype = evt.get("type")
                    edata = evt.get("data") or {}
                    if edata.get("prompt_id") and edata.get("prompt_id") != prompt_id:
                        continue
                    if etype == "executing":
                        nid = edata.get("node")
                        if nid is None:
                            done = True
                        else:
                            node = api_prompt.get(str(nid)) or api_prompt.get(str(edata.get("display_node"))) or {}  # one that a node has called itself
                            title = node.get("_meta", {}).get("title") or str(nid)
                            current_node = re.sub(r"^[^\w(]+", "", title) or title  # node titles often start with an emoji
                            current_class = str(node.get("class_type") or "")
                            current_is_non_sampler = (
                                current_class in _NON_SAMPLER_CLASSES
                                or (combine_node is not None and str(nid) == str(combine_node))
                            )
                            on_progress(f"Running: {current_node}", 0.15)
                    elif etype == "progress":
                        val = int(float(edata.get("value", 0)))
                        mx = max(1, int(float(edata.get("max", 1))))
                        now_t = time.monotonic()
                        timing = ""
                        if val <= 1 or val < last_step_val:
                            step_durations.clear()
                            last_step_t = now_t
                        elif last_step_t is not None and val > last_step_val:
                            dt_step = (now_t - last_step_t) / max(1, val - last_step_val)
                            if 0.05 < dt_step < 3600.0:
                                step_durations.append(dt_step)
                                if not current_is_non_sampler:
                                    sampler_step_durations = list(step_durations)
                                    avg_s = sum(step_durations) / len(step_durations)
                                    timing = f", {avg_s:.1f} s per step"
                            last_step_t = now_t
                        last_step_val = val
                        last_block_milestone = 0
                        on_progress(f"{current_node or 'Sampling'}, step {val} of {mx}{timing}", val / float(mx))
                    elif etype == "crafty_step_progress":
                        blk = int(edata.get("block", 0) or 0)
                        tot_b = max(1, int(edata.get("total_blocks", 1) or 1))
                        pct = int(edata.get("pct", 0) or 0)
                        elapsed_b = float(edata.get("elapsed_s", 0.0) or 0.0)
                        eta_b = edata.get("eta_s")
                        if on_preview_meta is not None:
                            try:
                                on_preview_meta({
                                    "block": blk,
                                    "total_blocks": tot_b,
                                    "block_pct": pct,
                                    "block_eta_s": eta_b,
                                    "pass_label": edata.get("pass_label") or "",
                                })
                            except Exception:
                                pass
                        milestone = (pct // 25) * 25
                        if elapsed_b >= 15.0 and milestone in (25, 50, 75) and milestone > last_block_milestone:
                            last_block_milestone = milestone
                            eta_txt = ""
                            if isinstance(eta_b, (int, float)) and eta_b > 0:
                                eta_txt = f", ~{eta_b / 60.0:.1f}m left" if eta_b >= 90 else f", ~{int(round(eta_b))}s left"
                            pl = edata.get("pass_label") or current_node or "Sampling"
                            st = int(edata.get("step", 1) or 1)
                            tot_s = max(1, int(edata.get("total", 1) or 1))
                            frac = min(0.99, ((st - 1) + (blk / float(tot_b))) / float(tot_s))
                            on_progress(f"{pl}, step {st} of {tot_s}, block {blk}/{tot_b} ({pct}%{eta_txt})", frac)
                    elif etype in ("crafty_live_preview", "kj_preview_override"):
                        b64 = edata.get("image")
                        if b64 and on_preview is not None:
                            try:
                                mime = str(edata.get("mime") or "image/jpeg")
                                on_preview(base64.b64decode(b64), mime)
                            except Exception:
                                pass
                        if on_preview_meta is not None:
                            try:
                                meta_payload: dict[str, Any] = {}
                                for key in ("step", "total", "sigma", "sigmas", "delta", "step_ms", "avg_step_ms", "audio_spec"):
                                    if key in edata and edata[key] is not None:
                                        meta_payload[key] = edata[key]
                                if "total" not in meta_payload and edata.get("total_steps") is not None:
                                    meta_payload["total"] = edata["total_steps"]
                                if "audio_spec" not in meta_payload and edata.get("audio_spectrogram"):
                                    meta_payload["audio_spec"] = edata["audio_spectrogram"]
                                if meta_payload:
                                    on_preview_meta(meta_payload)
                            except Exception:
                                pass
                    elif etype == "execution_error":
                        error_msg = f"{edata.get('node_type', 'Node')} failed: {edata.get('exception_message', 'Unknown error')}"
                        done = True
                    elif etype == "execution_interrupted":
                        raise StopRequested("ComfyUI execution interrupted")
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break

            if error_msg:
                raise RuntimeError(error_msg)

        if not done:
            on_progress("Live updates dropped. Still waiting for ComfyUI to finish...", 0.5)
            await _wait_without_socket(session, comfy_url, prompt_id, stop_event)

        hist_url = f"{comfy_url.rstrip('/')}/history/{prompt_id}"
        video_path = ""
        hdata: dict[str, Any] = {}
        try:
            async with session.get(hist_url, timeout=aiohttp.ClientTimeout(total=15)) as hr:
                hdata = await hr.json()
        except Exception:
            if done:
                raise
        if not done and prompt_id not in hdata:
            raise RuntimeError(
                "Lost the connection to ComfyUI during the render. It may have crashed or run out of memory; "
                "check its console, then shoot this take again."
            )
        entry = hdata.get(prompt_id) or {}
        for kind, detail in (entry.get("status") or {}).get("messages") or []:
            if kind == "execution_error" and not done:
                raise RuntimeError(f"{detail.get('node_type', 'Node')} failed: {detail.get('exception_message', 'Unknown error')}")
        outputs = entry.get("outputs") or {}
        search_nodes = ([combine_node] if combine_node and combine_node in outputs else []) + [
            k for k in outputs if k != combine_node
        ]
        for nk in search_nodes:
            out = outputs.get(nk) or {}
            for key in ("gifs", "videos", "images"):
                for it in out.get(key) or []:
                    fn = it.get("filename")
                    if fn and fn.lower().endswith((".mp4", ".mkv", ".webm")):
                        sub = it.get("subfolder") or ""
                        cand = os.path.join(output_dir, sub, fn) if sub else os.path.join(output_dir, fn)
                        if os.path.isfile(cand):
                            video_path = cand
                            break
                if video_path:
                    break
            if video_path:
                break

        if out_meta is not None:
            out_meta["elapsed_s"] = round(time.monotonic() - t_run_start, 2)
            pictures = [
                os.path.join(output_dir, it.get("subfolder") or "", it["filename"])
                for it in (outputs.get(combine_node) or {}).get("images") or [] if it.get("filename") and it.get("type") == "output"
            ]
            out_meta["pictures"] = [path for path in pictures if os.path.isfile(path)]
            final_step_durations = sampler_step_durations or step_durations
            if final_step_durations:
                out_meta["avg_step_s"] = round(sum(final_step_durations) / len(final_step_durations), 2)
            out_meta["faces"] = next((out["crafty_faces"][0] for out in outputs.values() if (out or {}).get("crafty_faces")), None)
            clip_nodes = ([vault_node] if vault_node and vault_node in outputs else []) + [
                k for k in outputs if k != vault_node
            ]
            for nk in clip_nodes:
                cids = (outputs.get(nk) or {}).get("crafty_clip_id") or []
                if isinstance(cids, list) and cids and str(cids[0]).strip():
                    out_meta["clip_id"] = str(cids[0]).strip()
                    break

        return prompt_id, video_path


def _picture_format(path: str) -> tuple[int, int, int, str, str] | None:
    """(width, height, colour matrix, codec, pixel format) of a video, or None when it cannot be read."""
    try:
        import av

        with av.open(path) as video:
            frame = next(video.decode(video=0))
            return frame.width, frame.height, int(frame.colorspace), video.streams.video[0].codec_context.name, frame.format.name
    except Exception:
        return None


def _seconds(path: str) -> float:
    """How long the pictures of a video last."""
    import av

    with av.open(path) as video:
        stream = video.streams.video[0]
        return float(stream.duration * stream.time_base) if stream.duration else float(video.duration or 0) / 1e6


def _sound_rate(path: str) -> int:
    """Samples per second of the sound in a video, 0 if it has none."""
    import av

    with av.open(path) as video:
        return video.streams.audio[0].rate if video.streams.audio else 0


def with_the_sound_of(source: str, video: str) -> str:
    """The silent `video` with the sound of `source`, copied and not encoded once more. Returns the file, which is `video` if it can be."""
    if not _sound_rate(source):
        return video
    whole = f"{os.path.splitext(video)[0]}_sound.mp4"
    done = subprocess.run(
        [shutil.which("ffmpeg") or "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", video, "-i", source,
         "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", whole],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if done.returncode:
        raise RuntimeError(f"The sound could not be copied: {done.stderr[:400]}")
    with contextlib.suppress(OSError):  # a virus scanner may still hold the silent one
        os.replace(whole, video)
        return video
    return whole


def _sounds(spans: list[tuple[str, float, float]], first_input: int = 0) -> list[str]:
    """ffmpeg filters for the sound of each clip, [a0], [a1] and so on: from one second to another, and silent where there is none.

    The AAC in a file is a little longer than its pictures. Joined as they are, the sound falls behind with every clip."""
    rates = [_sound_rate(clip) for clip, _, _ in spans]
    rate = max(rates) or 48000  # clips that have it already are not resampled, which would leave a small tick at their ends
    return [
        (f"[{i + first_input}:a:0]aresample={rate},aformat=sample_fmts=fltp:channel_layouts=stereo,apad," if rates[i]
         else f"anullsrc=r={rate}:cl=stereo,aformat=sample_fmts=fltp,") + f"atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{i}]"
        for i, (_, start, end) in enumerate(spans)
    ]


def _with_blends(clips: list[str], shared: list[int], fit: str) -> str:
    """ffmpeg filters that join clips to [v] and [a]. `shared[i]` says how many frames clip i has in common with the one before it.

    A bridge begins with the frames that the take before it ends with. The outer frame on each side is dropped, and the ones
    between them blend, picture and sound alike. Both clips show the same moments there, so nothing doubles or gets out of step."""
    spans = [(int(shared[i] > 0), max(1, int(_seconds(clip) * 24 + 0.5)) - int(i + 1 < len(clips) and shared[i + 1] > 0)) for i, clip in enumerate(clips)]
    graph = _sounds([(clip, first / 24, last / 24) for clip, (first, last) in zip(clips, spans)])
    length = 0
    for i, (first, last) in enumerate(spans):
        graph.append(
            f"[{i}:v:0]fps=24,tpad=stop_mode=clone:stop=24,trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS,{fit},"
            f"format=yuv420p10le,settb=1/24[v{i}]"
        )
        if i == 0:
            graph.append("[v0]null[x0];[a0]anull[y0]")
        elif shared[i]:
            blend = shared[i] - 2
            graph.append(f"[x{i - 1}][v{i}]xfade=transition=fade:duration={blend / 24:.6f}:offset={(length - blend) / 24:.6f},fps=24,settb=1/24[x{i}]")
            graph.append(f"[y{i - 1}][a{i}]acrossfade=d={blend / 24:.6f}:c1=tri:c2=tri[y{i}]")
            length -= blend
        else:
            graph.append(f"[x{i - 1}][v{i}]concat=n=2:v=1,fps=24,settb=1/24[x{i}];[y{i - 1}][a{i}]concat=n=2:v=0:a=1[y{i}]")
        length += last - first
    return ";".join([*graph, f"[x{len(clips) - 1}]null[v];[y{len(clips) - 1}]anull[a]"])


def stitch_scene_videos(video_paths: list[str], out_path: str, shared: list[int] | None = None) -> str:
    """Stitch winning take .mp4s into a single 10-bit HEVC NVENC master (with libx265 fallback).

    `shared` is for bridges: how many frames each clip has in common with the one before it."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    valid = [p for p in video_paths if p and os.path.isfile(p)]
    blends = shared if shared and any(shared) and len(valid) == len(video_paths) else None
    if not valid:
        raise ValueError("No valid rendered takes selected to stitch.")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if len(valid) == 1:
        shutil.copy2(valid[0], out_path)
        return out_path

    list_file = out_path + ".concat.txt"
    lengths = [_seconds(p) for p in valid]
    try:
        with open(list_file, "w", encoding="utf-8") as f:
            for p, seconds in zip(valid, lengths):
                escaped = p.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\nduration {seconds:.6f}\n")

        def joined_sounds(first_input: int) -> str:
            sounds = _sounds([(p, 0, seconds) for p, seconds in zip(valid, lengths)], first_input)
            return ";".join(sounds) + ";" + "".join(f"[a{i}]" for i in range(len(valid))) + f"concat=n={len(valid)}:v=0:a=1[a]"

        formats = [_picture_format(p) for p in valid]
        for_apple = ["-tag:v", "hvc1"]  # the only name under which iPhone, Mac and Safari play H.265
        cmd_copy = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", list_file, *(arg for p in valid for arg in ("-vn", "-i", p)),
            "-filter_complex", joined_sounds(1), "-map", "0:v:0", "-map", "[a]",
            "-copyts", "-c:v", "copy", *(for_apple if formats[0] and formats[0][3] == "hevc" else []), "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            out_path,
        ]
        # A joined file has one colour matrix, the one of its first take. Takes saved before Save Video wrote HD colours
        # have another, so together with newer ones they cannot simply be copied: the colours would jump at the join. And it has
        # one codec, so a player would get stuck on the first take with another one.
        if len(set(formats)) == 1 and not blends:
            res = subprocess.run(cmd_copy, capture_output=True)
            if res.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                return out_path

        width, height, *_ = next((f for f in formats if f), (0, 0))
        fit = f"scale={f'{width}:{height}:' if width else ''}out_color_matrix=bt709:out_range=tv,setsar=1"
        if blends:
            join = _with_blends(valid, blends, fit)
        else:
            join = ";".join(f"[{i}:v:0]{fit}[v{i}]" for i in range(len(valid)))
            join += ";" + "".join(f"[v{i}]" for i in range(len(valid))) + f"concat=n={len(valid)}:v=1[v];" + joined_sounds(0)

        for enc_args in (
            ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "10", "-pix_fmt", "p010le"],
            ["-c:v", "libx265", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p10le"],
        ):
            cmd_enc = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                *(arg for p in valid for arg in ("-threads", "2", "-i", p)),
                "-filter_complex", join, "-map", "[v]", "-map", "[a]",
                *enc_args, *for_apple,
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                out_path,
            ]
            res2 = subprocess.run(cmd_enc, capture_output=True, encoding="utf-8", errors="replace")
            if res2.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                return out_path
        raise RuntimeError(f"ffmpeg stitch failed: {res2.stderr[:400]}")
    finally:
        if os.path.isfile(list_file):
            try:
                os.remove(list_file)
            except OSError:
                pass


async def run_stream_rife_60fps(
    comfy_url: str,
    video_path: str,
    output_dir: str,
    target_fps: float,
    codec: str,
    prefix: str,
    stop_event: asyncio.Event,
    on_progress: Callable[[str, float], None],
) -> str:
    """Trigger CraftyStreamRIFE directly via ComfyUI API on a stitched final .mp4."""
    api = {
        "1": {
            "class_type": "FrameInterpolationModelLoader",
            "inputs": {"model_name": "rife_v4.26.safetensors"},
            "_meta": {"title": "RIFE 4.26 Model"},
        },
        "2": {
            "class_type": "CraftyStreamRIFE",
            "inputs": {
                "interp_model": ["1", 0],
                "mode": "Target FPS (Exact · e.g. 60fps)",
                "target_fps": float(target_fps),
                "multiplier": 2,
                "codec": codec,
                "quality": 10,
                "filename_prefix": prefix,
                "keep_audio": True,
                "tile_mode": "auto",
                "unload_models_first": True,
                "direct_video_path": video_path,
            },
            "_meta": {"title": "Crafty Stream RIFE 60fps"},
        },
    }
    _, out_video = await submit_and_wait_comfy(
        comfy_url=comfy_url,
        api_prompt=api,
        combine_node="2",
        output_dir=output_dir,
        stop_event=stop_event,
        on_progress=on_progress,
    )
    return out_video


# Everything that belongs to one render of a take. A retake that is stopped or fails puts all of it back.
_RENDER_FIELDS = (
    "status", "selected", "video_path", "checkpoint_id", "continued_from", "frames", "qc",
    "seed", "retry", "render_seconds", "prompt", "prompt_before_refine",
)
_ATTEMPT_FIELDS = ("video_path", "checkpoint_id", "continued_from", "frames", "qc", "render_seconds")


def in_comfy_folder(path: str, config: dict[str, Any]) -> str:
    """A file the way ComfyUI writes it, "folder/clip.mp4 [output]", or "" when it is in neither of its folders."""
    if path and os.path.isfile(path):
        for folder, mark in ((resolve_comfy_output_dir(config), " [output]"), (resolve_comfy_input_dir(config), "")):
            with contextlib.suppress(ValueError):  # another drive
                inside = os.path.relpath(os.path.realpath(path), os.path.realpath(folder))
                if not inside.startswith(".."):
                    return inside.replace("\\", "/") + mark
    return ""


def opening_of(take: dict[str, Any]) -> str:
    """The picture that a take starts with. One that goes on from the take before starts with the end of that instead."""
    return "" if take.get("transition") == "continue" else str(take.get("opening") or "")


def first_frame_of_chain(scene: dict[str, Any], take: dict[str, Any]) -> str:
    """A file that starts with the first frame of the chain that `take` goes on with: the picture that its first take began with, or
    else the video it has in the cut. "" if they are gone."""
    takes = {t["index"]: t for t in scene.get("takes") or []}
    first = takes.get(take["index"] - 1) or {}
    while first.get("continued_from") and first["index"] - 1 in takes:
        first = takes[first["index"] - 1]
    files = ((_attempt_in_use(first) or {}).get("opening"), first.get("video_path"))
    return next((file for file in files if file and os.path.isfile(file)), "")


def bridge_into(take: dict[str, Any], before: dict[str, Any] | None) -> dict[str, Any] | None:
    """The bridge that leads from the video of the take before into the video of this one. None once one of them is another."""
    pair = ((before or {}).get("video_path"), take.get("video_path"))
    if take.get("transition") != "bridge" or not all(pair):
        return None
    made = [b for b in take.get("bridges") or [] if (b.get("from"), b.get("to")) == pair and os.path.isfile(b.get("video_path") or "")]
    return made[-1] if made else None


def cut_of(scene: dict[str, Any]) -> tuple[list[str], list[int]]:
    """The clips of the finished film in their order, and how many frames each has in common with the one before it."""
    clips: list[str] = []
    shared: list[int] = []
    before = None
    for take in scene.get("takes") or []:
        if take.get("selected", True) and take.get("video_path"):
            bridge = bridge_into(take, before)
            clips += [bridge["video_path"], take["video_path"]] if bridge else [take["video_path"]]
            shared += [BRIDGE_ENDS] * 2 if bridge else [0]
            before = take
    return clips, shared


def bridges_to_make(scene: dict[str, Any]) -> list[int]:
    """The takes that a bridge should lead into and does not yet, where both takes are in the cut."""
    takes = scene.get("takes") or []
    return [
        take["index"] for before, take in zip(takes, takes[1:])
        if take.get("transition") == "bridge" and all(t.get("video_path") and t.get("selected", True) for t in (before, take)) and not bridge_into(take, before)
    ]


def needs_you(take: dict[str, Any]) -> bool:
    """It was shot and not accepted. Until you have looked at it, nothing should go on from it."""
    return take.get("status") == "review" and not take.get("selected")


def these_takes(indices: list[int]) -> str:
    """"take 3", "takes 3 and 5" or "takes 3, 5 and 6"."""
    names = [str(i) for i in indices]
    return f"take {names[0]}" if len(names) == 1 else f"takes {', '.join(names[:-1])} and {names[-1]}"


def in_words(takes: list[int], finish: str = "", compare: tuple[list[dict[str, Any]], int] | None = None) -> str:
    """What a shoot does, for the queue in the page: "takes 2 and 3", "take 1 with 3 models"."""
    which = these_takes(takes) if len(takes) < 5 else f"{len(takes)} takes"
    if compare and len(compare[0]) > 1:
        return f"{len(compare[0])} Hi-Res passes for {which}" if finish == "hires" else f"{which} with {len(compare[0])} models"
    return {"hires": "Hi-Res pass for ", "draft": "draft of ", "bridge": "bridge into ", "stills": "first frames for ", "faces": "faces in "}.get(finish, "") + which


def how_it_went(
    scene: dict[str, Any], queue: list[int], waiting: list[int], crashed: list[int], unfinished: list[int], gaps: list[int]
) -> tuple[str, str]:
    """The last words of a shoot and its phase. `waiting` are takes that could not be shot yet, `crashed` gave no video,
    `unfinished` lack their Hi-Res pass, and `gaps` the bridge into them."""
    if waiting and waiting == queue:
        n = waiting[0]
        return f"Take {n} goes on from take {n - 1}, which needs your review first. Accept it, shoot it again, or change take {n} to a cut.", "review"
    takes = scene.get("takes") or []
    look, failed = [t["index"] for t in takes if needs_you(t)], [t["index"] for t in takes if t.get("status") == "error"]
    kept = [t["index"] for t in takes if t["index"] in crashed and t.get("status") == "done"]
    said = [
        f"{these_takes(which)} {one if len(which) == 1 else more}." for which, one, more in (
            (look, "needs your review", "need your review"), (failed, "failed", "failed"),
            (kept, "could not be shot again and keeps the video it had", "could not be shot again and keep the videos they had"),
            (waiting, "waits for the one before it", "wait for the ones before them"),
            (unfinished, "is still a draft, because its Hi-Res pass failed", "are still drafts, because their Hi-Res pass failed"),
            (gaps, "has no bridge yet, because making it failed", "have no bridges yet, because making them failed"),
        ) if which
    ]
    if not said:
        return "Shoot complete. Check the takes, then stitch the ones you like.", "done"
    return " ".join(["Shoot finished.", *(words[0].upper() + words[1:] for words in said)]), "review"


def _attempt_in_use(take: dict[str, Any]) -> dict[str, Any] | None:
    return next((a for a in reversed(take.get("history") or []) if a.get("video_path") == take.get("video_path")), None)


def ending_to_keep(scene: dict[str, Any], take: dict[str, Any], queue: list[int]) -> str:
    """The clip in the vault that this take should end like when it is shot again, or "". The take after it was made from the last
    frames of that clip, and is not shot again itself. The same rules as endingToKeep in the page."""
    after = next((t for t in scene.get("takes") or [] if t["index"] == take["index"] + 1), {})
    if not take.get("keep_ending") or not after.get("video_path") or after.get("transition") != "continue" or after["index"] in queue:
        return ""
    clip = after.get("continued_from") or ""
    return clip if clip in (take.get("checkpoint_id"), (_attempt_in_use(take) or {}).get("ending")) else ""


def had_hires(take: dict[str, Any], clip_id: str) -> bool:
    """Has this clip of a take had its Hi-Res pass? Older versions did not write that down, and did it in one go with the draft."""
    said = [a.get("hires") for a in take.get("history") or [] if a.get("checkpoint_id") == clip_id]
    return True in said or False not in said


def saved_draft(scene: dict[str, Any], take: dict[str, Any]) -> dict[str, Any] | None:
    """What a take can go on from without a new draft: the one a stopped render left, or else the attempt in use."""
    vault = get_default_vault()
    for saved in (take.get("draft"), _attempt_in_use(take)):
        if saved and vault.has(scene["id"], str(saved.get("checkpoint_id") or "")):
            return saved
    return None


def keep_draft(scene_id: str, take: dict[str, Any]) -> None:
    """Remember the draft that a render put in the vault before it was stopped in its Hi-Res pass or its decode."""
    made_with = take.pop("rendering", None)
    clips = get_default_vault().list_clips(scene_id) if made_with else []
    if clips and float(clips[-1].get("created_at") or 0) >= made_with["started_at"]:
        take["draft"] = {**made_with, "checkpoint_id": clips[-1]["clip_id"], "prompt": take.get("prompt_rendering") or take.get("prompt") or ""}


class SceneOrchestrator:
    """Manages active hands-free shooting, continuity chaining, Vision QC, and live preview state."""

    def __init__(self, data_dir: str, save_scene_cb: Callable[[dict[str, Any]], None]):
        self.data_dir = data_dir
        self.save_scene_cb = save_scene_cb
        self.active_task: asyncio.Task | None = None
        self.next_task: asyncio.Task | None = None  # starts what waits in the queue
        self.starts: dict[str, Callable[[], Awaitable[None]]] = {}  # how to start each job of the queue, by its id
        self.live_scene: dict[str, Any] | None = None  # the scene being shot, shared with the routes
        self.stop_event = asyncio.Event()  # stops ComfyUI work (a shoot or a smoothing run)
        self.unsaved = False
        self.llm_stop_event = asyncio.Event()  # stops an LLM request made from the Studio
        self.status: dict[str, Any] = {
            "running": False,
            "kind": None,  # "shoot" or "rife"
            "what": "",  # the same in words, "takes 2 and 3"
            "up_next": [],  # what starts after this run: {"id", "scene_id", "uids" of its takes, "what", "seconds" or 0}
            "ran": [],  # what has run since somebody last started one by hand: {"scene_id", "what", "phase", "message"}
            "llm_job": None,  # {"kind", "scene_id", "take_index", "started_at", "message"} while the LLM writes
            "scene_id": None,
            "scene_updated_at": None,
            "take_index": None,
            "bridge": None,  # the take that a bridge is being made for
            "queue": [],
            "attempt": 0,
            "attempts": 0,
            "started_at": None,
            "has_preview": False,
            "phase": "idle",
            "message": "Ready",
            "progress": 0.0,
            "preview_seq": 0,
            "preview_mime": "image/jpeg",
            "preview_stats": {
                "step": 0,
                "total": 0,
                "sigma": None,
                "sigmas": [],
                "delta_history": [],
                "step_ms": None,
                "avg_step_ms": None,
                "audio_spec": None,
            },
            "logs": [],
        }
        self.live_preview_bytes: bytes = b""
        self.live_preview_mime: str = "image/jpeg"

    def reset_preview_stats(self):
        self.status["preview_stats"] = {
            "step": 0,
            "total": 0,
            "sigma": None,
            "sigmas": [],
            "delta_history": [],
            "step_ms": None,
            "avg_step_ms": None,
            "audio_spec": None,
        }

    def set_preview(self, img_bytes: bytes, mime: str):
        self.live_preview_bytes = img_bytes
        self.live_preview_mime = mime
        self.status["has_preview"] = True
        self.status["preview_mime"] = mime
        self.status["preview_seq"] = self.status.get("preview_seq", 0) + 1

    def set_preview_meta(self, meta: dict[str, Any]):
        if not isinstance(meta, dict):
            return
        stats = self.status.get("preview_stats")
        if not isinstance(stats, dict):
            self.reset_preview_stats()
            stats = self.status["preview_stats"]

        step_raw = meta.get("step")
        prev_step = int(stats.get("step") or 0)
        hist = list(stats.get("delta_history") or [])

        if step_raw is not None:
            step = int(step_raw)
            is_new_pass = (
                step == 0
                or step < prev_step
                or (step == 1 and not (len(hist) == 1 and hist[0].get("step") == 0))
            )
            if is_new_pass:
                hist = []
                if "audio_spec" not in meta:
                    stats["audio_spec"] = None
            stats["step"] = step
        else:
            step = prev_step

        if meta.get("total") is not None:
            stats["total"] = int(meta["total"])
        if meta.get("sigma") is not None:
            stats["sigma"] = float(meta["sigma"])
        if isinstance(meta.get("sigmas"), list):
            stats["sigmas"] = [float(x) for x in meta["sigmas"] if x is not None]
        if meta.get("step_ms") is not None:
            stats["step_ms"] = float(meta["step_ms"])
        if meta.get("avg_step_ms") is not None:
            stats["avg_step_ms"] = float(meta["avg_step_ms"])
        if meta.get("audio_spec"):
            stats["audio_spec"] = str(meta["audio_spec"])

        delta_val = meta.get("delta")
        sigma_val = meta.get("sigma")
        if delta_val is not None or sigma_val is not None:
            entry = {
                "step": step,
                "delta": float(delta_val) if delta_val is not None else None,
                "sigma": float(sigma_val) if sigma_val is not None else stats.get("sigma"),
            }
            if hist and hist[-1].get("step") == step:
                hist[-1] = entry
            else:
                hist.append(entry)
            stats["delta_history"] = hist[-128:]
        else:
            stats["delta_history"] = hist[-128:]

    def log(self, msg: str, phase: str | None = None, progress: float | None = None):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.status["logs"] = (self.status["logs"] + [line])[-120:]
        self.status["message"] = msg
        if phase is not None:
            self.status["phase"] = phase
        if progress is not None:
            self.status["progress"] = round(float(progress), 4)
        print(line, flush=True)

    # ── Who may use the GPU ─────────────────────────────────────────────────────

    def is_shooting(self, scene_id: str) -> bool:
        return self.live_scene is not None and self.live_scene.get("id") == scene_id

    def _refuse_if_busy(self, shares_gpu: bool) -> None:
        if self.status["running"]:
            what = "smoothing run" if self.status["kind"] == "rife" else "shoot"
            raise RunnerBusy(f"A {what} is already using the GPU. Wait for it to finish, or press Stop first.")
        if shares_gpu and self.status["llm_job"]:
            raise RunnerBusy("The LLM is still writing. Wait for it to finish, or press Stop first.")

    def _claim(self, kind: str, scene_id: str, what: str) -> None:
        self.stop_event.clear()
        self.reset_preview_stats()
        self.live_preview_bytes = b""
        if asyncio.current_task() is not self.next_task:  # not one of a queue, whose runs are looked at together in the morning
            self.status.update(ran=[], logs=[])
        self.status.update(
            running=True, kind=kind, what=what, scene_id=scene_id, take_index=None, bridge=None, queue=[], attempt=0, attempts=0,
            phase="init", message="Starting...", progress=0.0, has_preview=False, started_at=time.time(),
        )
        stay_awake(True)

    def _over(self) -> None:
        """A run has ended. Unless somebody stopped it, the next one in the queue starts."""
        stay_awake(False)
        self.status.update(running=False, take_index=None, bridge=None)
        self.status["ran"] = [*self.status["ran"], {key: self.status[key] for key in ("scene_id", "what", "phase", "message")}]
        if not self.stop_event.is_set():
            self.go_on()

    def line_up(self, job: dict[str, Any], start: Callable[[], Awaitable[None]]) -> dict[str, Any]:
        """Do this after the run that is on the GPU and after everything that waits already."""
        job = {**job, "id": uuid.uuid4().hex[:8]}
        self.starts[job["id"]] = start
        self.status["up_next"] = [*self.status["up_next"], job]
        return job

    def take_out(self, job_id: str) -> None:
        self.starts.pop(job_id, None)
        self.status["up_next"] = [job for job in self.status["up_next"] if job["id"] != job_id]

    def go_on(self) -> None:
        """Start what waits in the queue."""
        if self.next_task is None or self.next_task.done():
            self.next_task = asyncio.create_task(self._start_next())

    async def _start_next(self) -> None:
        while self.status["up_next"] and not self.status["running"]:
            job = self.status["up_next"][0]
            try:
                await self.starts[job["id"]]()
            except RunnerBusy as exc:  # the language model is still writing, or ComfyUI is away
                if not self.status["running"]:
                    self.status["message"] = str(exc)
                await asyncio.sleep(QUEUE_PAUSE)
                continue
            except Exception as exc:  # its scene has changed since. The one after it can still run
                self.log(f"Left out {job['what']}: {exc}", phase="error")
                self.status["ran"] = [*self.status["ran"], {"scene_id": job["scene_id"], "what": job["what"], "phase": "error", "message": str(exc)}]
            self.take_out(job["id"])

    @contextlib.asynccontextmanager
    async def comfy_job(self, kind: str, scene_id: str, shares_gpu: bool = True):
        """Hold the GPU for one ComfyUI job other than a shoot, and always report how it ended."""
        self._refuse_if_busy(shares_gpu)
        self._claim(kind, scene_id, "the smooth film")
        try:
            yield
            self.log("Done.", phase="done", progress=1.0)
        except (StopRequested, asyncio.CancelledError):
            self.log("Stopped.", phase="cancelled", progress=0.0)
            raise
        except Exception as exc:
            self.log(f"ERROR: {exc}", phase="error")
            raise
        finally:
            self._over()

    @contextlib.asynccontextmanager
    async def llm_job(
        self, kind: str, scene_id: str = "", take_index: int | None = None, shares_gpu: bool = True, config: dict[str, Any] | None = None
    ):
        """One LLM request at a time, and never on a GPU that is busy rendering."""
        if self.status["llm_job"]:
            raise RunnerBusy("The LLM is still busy with the last request. Wait for it, or press Stop.")
        if shares_gpu:
            self._refuse_if_busy(shares_gpu)
        self.llm_stop_event.clear()
        self.status["llm_job"] = {
            "kind": kind, "scene_id": scene_id, "take_index": take_index, "started_at": time.time(), "message": "",
        }
        try:
            if config:
                await self._make_room(config)
            yield
        finally:
            self.status["llm_job"] = None

    def llm_progress(self, message: str) -> None:
        """Called from the LLM thread between requests. Raising here is what stops a multi-part plan."""
        if self.llm_stop_event.is_set():
            raise StopRequested("Stopped by user")
        if self.status["llm_job"]:
            self.status["llm_job"]["message"] = message
        self.log(message)

    def _llm_says(self, message: str) -> None:
        """What the model is doing right now, for the page. Too often for the log."""
        if job := self.status["llm_job"]:
            job["message"] = message

    async def wait_unless_stopped(self, func: Callable[..., Any], *, stop_event: asyncio.Event | None = None, **kwargs: Any) -> Any:
        """Run a blocking LLM call in a thread, but stop waiting for it the moment Stop is pressed.

        The thread itself cannot be killed. Unloading the LLM afterwards makes its request fail quickly.
        """
        event = stop_event or self.stop_event
        if event.is_set():
            raise StopRequested("Stopped by user")
        cancelled = threading.Event()
        tokens = llm_client.CANCELLED.set(cancelled), llm_client.PROGRESS.set(self._llm_says)
        job = asyncio.ensure_future(asyncio.to_thread(func, **kwargs))
        stop = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({job, stop}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
            llm_client.CANCELLED.reset(tokens[0])
            llm_client.PROGRESS.reset(tokens[1])
            if not job.done():
                cancelled.set()
        if job.done():
            return job.result()
        job.add_done_callback(lambda f: f.cancelled() or f.exception())
        raise StopRequested("Stopped by user")

    async def stop(self, _comfy_url: str = "") -> bool:
        """Stop whatever the Studio itself is doing. What waits in the queue stays there. Returns False when there was nothing to stop."""
        stopped = False
        if self.next_task and not self.next_task.done():
            self.next_task.cancel()
            stopped = True
        if self.status["llm_job"]:
            self.llm_stop_event.set()
            stopped = True
        if self.status["running"]:
            self.stop_event.set()
            self.log("Stopping...", phase="stopping")
            stopped = True
        return stopped

    # ── Shooting ────────────────────────────────────────────────────────────────

    @staticmethod
    def pick_takes(
        scene: dict[str, Any], only_take_index: int | None = None, take_indices: list[int] | None = None, finish: str = "",
    ) -> list[int]:
        """Decide which takes to shoot, and refuse now rather than fail halfway through."""
        takes = scene.get("takes") or []
        if not takes:
            raise NothingToShoot("There are no takes yet. Plan your shots or add a take first.")
        chosen = takes
        if only_take_index is not None:
            chosen = [t for t in takes if t["index"] == only_take_index]
            if not chosen:
                raise NothingToShoot(f"Take {only_take_index} does not exist.")
        elif take_indices is not None:
            chosen = [t for t in takes if t["index"] in take_indices]
            if not chosen:
                raise NothingToShoot("Pick at least one take to shoot.")
        if finish == "bridge":
            before = {t["index"] + 1: t for t in takes}
            chosen = [t for t in chosen if t.get("transition") == "bridge" and t["index"] in before]
            if not chosen:
                raise NothingToShoot("There is no bridge to make here.")
            for t in chosen:
                if not (t.get("video_path") and before[t["index"]].get("video_path")):
                    raise NothingToShoot(f"Shoot take {t['index'] - 1} and take {t['index']} first. The bridge leads from one to the other.")
            return [t["index"] for t in chosen]
        if finish == "faces":
            if gone := [t["index"] for t in chosen if not os.path.isfile(t.get("video_path") or "")]:
                raise NothingToShoot(f"There is no video of {these_takes(gone)} on disk, so there are no faces to fix.")
            return [t["index"] for t in chosen]
        if finish == "stills":
            chosen = [t for t in chosen if t.get("transition") != "continue"]
            if not chosen:
                raise NothingToShoot("A take that goes on from the one before starts with its end. Only a new shot can start with a picture.")
        elif finish in ("hires", "draft"):
            if lost := [str(t["index"]) for t in chosen if not saved_draft(scene, t)]:
                raise NothingToShoot(f"Take {', '.join(lost)} has no saved draft, so it has to be shot first." if len(lost) == 1 else f"Takes {', '.join(lost)} have no saved draft, so they have to be shot first.")
            return [t["index"] for t in chosen]
        empty = [str(t["index"]) for t in chosen if not str(t.get("prompt") or "").strip()]
        if empty:
            raise NothingToShoot(f"Take {', '.join(empty)} has no prompt yet." if len(empty) == 1 else f"Takes {', '.join(empty)} have no prompt yet.")
        if gone := [t["index"] for t in chosen if finish != "stills" and opening_of(t) and not os.path.isfile(opening_of(t))]:
            raise NothingToShoot(f"The opening picture of {these_takes(gone)} is gone. Choose another one, or none.")
        return [t["index"] for t in chosen]

    @staticmethod
    def check_endings(scene: dict[str, Any], config: dict[str, Any], queue: list[int]) -> None:
        """Refuse now if a take of this shoot is to keep its ending and cannot."""
        for take in scene.get("takes") or []:
            clip_id = ending_to_keep(scene, take, queue) if take["index"] in queue else ""
            if not clip_id:
                continue
            clip = get_default_vault().about(scene["id"], clip_id)
            own = compiler.workflow_parts(compiler.read_workflow(config["workflow_path"]))["canvas"]
            canvas = snap_resolution_32(scene.get("width_override") or own[0], scene.get("height_override") or own[1])
            was = (int(clip.get("width") or 0) or canvas[0], int(clip.get("height") or 0) or canvas[1])
            why = (
                "its saved frames are gone" if not get_default_vault().has(scene["id"], clip_id)
                else f"it was shot at {was[0]}x{was[1]}, and this scene is now {canvas[0]}x{canvas[1]}" if was != canvas
                else "it needs at least 2 seconds for that" if snap_frame_count(float(take.get("duration") or 6.0))[0] < 2 * KEPT_ENDING
                else ""
            )
            if why:
                raise NothingToShoot(f"Take {take['index']} cannot keep its ending: {why}. Switch that off on its card to shoot it anyway.")

    def what_to_shoot(
        self, scene: dict[str, Any], config: dict[str, Any], only_take_index: int | None = None, take_indices: list[int] | None = None, finish: str = "",
    ) -> list[int]:
        """The takes that a shoot would work on. Refuses what is bound to fail."""
        queue = self.pick_takes(scene, only_take_index, take_indices, finish)
        if not finish:
            self.check_endings(scene, config, queue)
        return queue

    def start_shoot(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        only_take_index: int | None = None,
        take_indices: list[int] | None = None,
        finish: str = "",
        compare: tuple[list[dict[str, Any]], int] | None = None,
    ):
        """`finish` goes on from the saved draft of each take: "hires" for the Hi-Res pass, "draft" only to see it. With
        "bridge" it makes the clips that lead into these takes, and with "stills" pictures that they could start with. "faces" draws
        the small faces in their videos again.
        `compare` shoots one take with several models, each with so many seeds, or does its Hi-Res pass in several ways."""
        self._refuse_if_busy(bool(config.get("auto_unload_llm", True)))
        queue = self.what_to_shoot(scene, config, only_take_index, take_indices, finish)
        self._claim("shoot", scene["id"], in_words(queue, finish, compare))
        self.status["queue"] = [] if finish == "bridge" else queue
        # Routes edit this same object while the shoot runs, so later takes pick up changes made meanwhile.
        self.live_scene = scene
        self.active_task = asyncio.create_task(self._shoot_loop(scene, config, only_take_index is not None, finish, queue, compare))

    async def _free_comfy_memory(self, http_sess: aiohttp.ClientSession, comfy_url: str, keep_in_ram: bool = False) -> None:
        """Make ComfyUI free the graphics card, and drop its models and the finished frames from RAM too, several GB each."""
        try:
            async with http_sess.post(
                f"{comfy_url.rstrip('/')}/free",
                json={"unload_models": True, "free_memory": not keep_in_ram},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                await resp.read()
        except Exception:
            pass

    async def _make_room(self, config: dict[str, Any], keep_in_ram: bool = False) -> None:
        """One graphics card for both: before the language model writes, ComfyUI lets go of what you last rendered on the canvas."""
        url = config["comfy_url"].rstrip("/")
        if not config.get("auto_unload_llm", True) or not llm_client.runs_beside(config, url):
            return
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as http_sess:
            async def ask(path: str) -> dict[str, Any]:
                async with http_sess.get(url + path) as resp:
                    return await resp.json()

            try:
                rendering = (await ask("/queue"))["queue_running"]
            except Exception:  # it is not running, so it holds nothing
                return
            if rendering and not self.status["running"]:
                raise RunnerBusy(
                    "ComfyUI is rendering on the same graphics card. Wait for that, or stop it there. If your language model has a card of "
                    "its own, switch off “Free the graphics card before each render” in Settings."
                )
            await self._free_comfy_memory(http_sess, url, keep_in_ram)
            free: list[int] = []
            with contextlib.suppress(Exception):
                while len(free) < 12 and (len(free) < 3 or free[-1] > free[-2]):  # it answers at once, and unloads after that
                    await asyncio.sleep(SETTLE_S)
                    gpu = (await ask("/system_stats"))["devices"][0]
                    free.append(gpu["vram_free"] - gpu.get("torch_vram_free", 0))

    def _save(self, scene: dict[str, Any]) -> None:
        try:
            self.save_scene_cb(scene)
            self.unsaved = False
        except OSError as exc:  # a scanner or sync client holds the file, or the disk is full: the next save writes everything
            self.unsaved = True
            self.log(f"The scene could not be saved yet ({exc}). Trying again...")
        self.status["scene_updated_at"] = scene.get("updated_at")

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            raise StopRequested("Stopped by user")

    async def _shoot_loop(
        self, scene: dict[str, Any], config: dict[str, Any], single_take: bool, finish: str, queue: list[int],
        compare: tuple[list[dict[str, Any]], int] | None = None,
    ):
        try:
            self.log("Fetching live ComfyUI /object_info...", phase="init", progress=0.01)
            object_info = await asyncio.to_thread(compiler.fetch_object_info, config["comfy_url"])
            await self._make_room(config, bool(scene.get("keep_models_in_ram", False)))  # some runs begin with the language model
            async with aiohttp.ClientSession() as http_sess:
                if finish == "bridge":
                    await self._make_bridges(scene, config, object_info, http_sess, queue)
                    self.log("The bridges are ready. Check the joins, then stitch.", phase="done", progress=1.0)
                    return
                if finish == "stills":
                    await self._make_stills(scene, config, object_info, http_sess, queue)
                    self.log("The pictures are ready. Choose the one that a take should start with.", phase="done", progress=1.0)
                    return
                if compare:
                    await self._shoot_take(scene, config, object_info, http_sess, queue[0], True, finish, compare)
                    return
                if finish == "faces":
                    said = []
                    for idx in queue:
                        self._check_stop()
                        said.append(await self._shoot_take(scene, config, object_info, http_sess, idx, True, finish))
                    self.log(" ".join(said), phase="done", progress=1.0)
                    return
                waiting, crashed, unfinished, failure = [], [], [], None
                if not finish:
                    try:
                        waiting, crashed = await self._shoot_queue(scene, config, object_info, http_sess, queue, single_take)
                    except (StopRequested, asyncio.CancelledError):
                        raise
                    except Exception as exc:
                        failure = exc  # what was accepted before it still gets its Hi-Res pass
                drafts = queue if finish else self._drafts_to_finish(scene, config, queue)
                if drafts:
                    self.status["queue"] = drafts
                for idx in drafts:
                    self._check_stop()
                    if not finish and not self._drafts_to_finish(scene, config, [idx]):
                        continue  # you have put in another version meanwhile, or taken it out of the cut
                    try:
                        await self._shoot_take(scene, config, object_info, http_sess, idx, single_take, finish or "hires")
                    except (StopRequested, asyncio.CancelledError):
                        raise
                    except Exception as exc:
                        failure = failure or exc
                        unfinished.append(idx)
                        self.log(f"Take {idx} could not be finished ({str(exc) or type(exc).__name__}). Its draft is still there.", phase="review")
                small = [] if finish == "draft" else self._faces_to_fix(scene, config, [i for i in queue if i not in unfinished])
                if small:
                    self.status["queue"] = small
                for idx in small:  # before the bridges, which start and end on these pictures
                    self._check_stop()
                    try:
                        await self._shoot_take(scene, config, object_info, http_sess, idx, True, "faces")
                    except (StopRequested, asyncio.CancelledError):
                        raise
                    except Exception as exc:  # the take is as good as before, and its faces can be fixed at any time
                        self.log(f"Take {idx}: the faces could not be fixed ({str(exc) or type(exc).__name__}).")
                if failure and not self._overnight(scene, single_take):
                    raise failure
                gaps = [] if single_take or finish else bridges_to_make(scene)
                if gaps:
                    try:
                        await self._make_bridges(scene, config, object_info, http_sess, gaps)
                    except (StopRequested, asyncio.CancelledError):
                        raise
                    except Exception as exc:  # the takes are fine, and a bridge can be made at any time
                        self.log(f"Not every bridge could be made ({str(exc) or type(exc).__name__}).")
                    gaps = [i for i in bridges_to_make(scene) if i in gaps]
            self._check_stop()
            message, phase = how_it_went(scene, queue, waiting, crashed, unfinished, gaps)
            self.log(message, phase=phase, progress=1.0)
        except (StopRequested, asyncio.CancelledError):
            self.log("Shoot stopped.", phase="cancelled", progress=0.0)
        except Exception as exc:
            self.log(f"ERROR: {str(exc) or type(exc).__name__}", phase="error")
        finally:
            if config.get("auto_unload_llm", True):
                try:
                    await asyncio.to_thread(llm_client.unload, config)
                except Exception as exc:
                    self.log(f"Could not unload the language model ({exc}).")
            for _ in range(60):
                if not self.unsaved:
                    break
                await asyncio.sleep(0.5)
                self._save(scene)
            self.live_scene = None
            self._over()

    @staticmethod
    def _overnight(scene: dict[str, Any], single_take: bool) -> bool:
        """Is this a shoot that should go on by itself, whatever becomes of one take?"""
        return not single_take and bool(scene.get("continue_on_review", False))

    def _wants_hires(self, scene: dict[str, Any], config: dict[str, Any]) -> bool:
        """Is the Hi-Res pass on, on the page or else in the workflow?"""
        chosen = (scene.get("engine_overrides") or {}).get("enable_hires_regen")
        return compiler.workflow_parts(compiler.read_workflow(config["workflow_path"]))["hires"] != "off" if chosen is None else bool(chosen)

    def _drafts_to_finish(self, scene: dict[str, Any], config: dict[str, Any], queue: list[int]) -> list[int]:
        """The takes of this shoot that were accepted as a draft and are to get the Hi-Res pass."""
        if not self._wants_hires(scene, config):
            return []
        return [
            i for i, attempt in self._accepted_now(scene, queue).items()
            if attempt.get("hires") is False and get_default_vault().has(scene["id"], attempt.get("checkpoint_id") or "")
        ]

    def _faces_to_fix(self, scene: dict[str, Any], config: dict[str, Any], queue: list[int]) -> list[int]:
        """The takes of this run that are finished and show people from cast photos, if you want small faces drawn again."""
        if not scene.get("fix_faces") or face_check.missing(face_models(config)):
            return []
        return [
            i for i, attempt in self._accepted_now(scene, queue).items() if not attempt.get("fixed")
            and (scene.get("use_workflow_refs") or any(c.get("type", "image") == "image" for c in _refs_of(scene, attempt)[0]))
        ]

    def _accepted_now(self, scene: dict[str, Any], queue: list[int]) -> dict[int, dict[str, Any]]:
        """The takes that were shot and accepted in this run, each with the attempt it shows."""
        shot = {t["index"]: _attempt_in_use(t) or {} for t in scene.get("takes") or [] if t["index"] in queue and t.get("status") == "done" and t.get("selected")}
        return {i: attempt for i, attempt in shot.items() if self._is_new(attempt)}

    def _is_new(self, attempt: dict[str, Any]) -> bool:
        """Was it shot in this run?"""
        return float(attempt.get("created_at") or 0) >= self.status["started_at"]

    async def _shoot_queue(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        queue: list[int],
        single_take: bool,
    ) -> tuple[list[int], list[int]]:
        """Shoot takes in their order. Returns those that still wait for the one before, and those that no render came out of.

        A take that fails holds back only the takes that go on from it. Overnight it gets a second round when the rest is shot,
        and after that the takes behind it go on from the clip it has. Whatever you accept meanwhile counts at once."""
        left, tries, crashed = list(queue), Counter(), set()
        while True:
            self._check_stop()
            takes = {t["index"]: t for t in scene.get("takes") or []}
            overnight = self._overnight(scene, single_take)
            mine = {i for i, t in takes.items() if (shown := _attempt_in_use(t) or {}).get("imported") and self._is_new(shown)}
            left, crashed = [i for i in left if i in takes and i not in mine], crashed - mine  # a clip of your own, put in meanwhile
            held = [
                i for i in left if takes[i].get("transition") == "continue" and i - 1 in takes
                and (i - 1 in left or i - 1 in crashed or needs_you(takes[i - 1]))
            ]
            free = [i for i in left if i not in held]
            again = [i for i in sorted(tries) if tries[i] < 2 and (i in crashed or needs_you(takes[i]) and (takes[i].get("qc") or {}).get("verdict") == "FAIL")]
            anyway = [i for i in held if i - 1 not in left and (takes[i - 1].get("checkpoint_id") or takes[i - 1].get("video_path"))]
            idx = next(iter(free or (overnight and (again or anyway)) or []), None)
            if idx is None:
                return held, sorted(crashed)
            if idx in tries:
                self.log(f"Take {idx} gets a second round, now that the others are shot.", phase="retrying")
            elif idx in held:
                self.log(f"Take {idx} goes on from the clip that take {idx - 1} has, although that did not pass.", phase="preparing")
            left = [i for i in left if i != idx]
            tries[idx] += 1
            crashed.discard(idx)
            self.status["queue"] = [*(i for i in tries if i != idx), idx, *left]
            try:
                await self._shoot_take(scene, config, object_info, http_sess, idx, single_take)
            except (StopRequested, asyncio.CancelledError):
                raise
            except Exception as exc:
                if not overnight:
                    raise
                crashed.add(idx)
                self.log(f"Take {idx} failed ({str(exc) or type(exc).__name__}). Going on with the others.", phase="review")

    async def _shoot_take(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        idx: int,
        single_take: bool,
        finish: str = "",
        compare: tuple[list[dict[str, Any]], int] | None = None,
    ) -> str:
        """Shoot, review and if needed reroll one take, or go on from its saved draft, or compare models with it, or fix its faces.
        Returns what there is to say about that."""
        takes = {t["index"]: t for t in scene.get("takes") or []}
        take, prev = takes.get(idx), takes.get(idx - 1)
        if take is None:
            return ""
        self.status.update(take_index=idx, attempt=1, attempts=1)
        before = {key: copy.deepcopy(take.get(key)) for key in _RENDER_FIELDS}
        run: dict[str, Any] = {"saved": False, "prompt": None}
        try:
            if compare:
                await self._compare_models(scene, config, object_info, http_sess, take, prev, run, *compare, hires=finish == "hires")
            elif finish == "faces":
                return await self._fix_faces(scene, config, object_info, http_sess, take, prev or {}, run)
            elif finish:
                await self._finish_take(scene, config, object_info, http_sess, take, run, finish == "hires")
            else:
                await self._render_and_review(scene, config, object_info, http_sess, take, prev, single_take, run)
        except (StopRequested, asyncio.CancelledError):
            keep_draft(scene["id"], take)
            self._settle(take, before, run, "cancelled", "")
            self._save(scene)
            raise
        except Exception as exc:
            keep_draft(scene["id"], take)
            self._settle(take, before, run, "error", str(exc) or type(exc).__name__)
            self._save(scene)
            raise
        return ""

    @staticmethod
    def _settle(take: dict[str, Any], before: dict[str, Any], run: dict[str, Any], status: str, error: str) -> None:
        """Leave a stopped or failed take in the most useful state: never lose a good render to a bad retake."""
        take.pop("prompt_rendering", None)
        if run["saved"]:
            take.update(
                status="review", selected=False,
                error=error or "Stopped before the review finished. Check this take, then accept it or shoot it again.",
            )
        elif before["video_path"]:
            # Put the earlier render back, but keep a prompt the user has typed in the meantime.
            prompt = before["prompt"] if take.get("prompt") == run["prompt"] else take.get("prompt")
            take.update({**before, "prompt": prompt, "error": error})
        else:
            take.update(status=status, selected=False, error=error)

    async def _render_and_review(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        take: dict[str, Any],
        prev: dict[str, Any] | None,
        single_take: bool,
        run: dict[str, Any],
    ) -> None:
        idx = take["index"]
        frames_dir = os.path.join(self.data_dir, "frames", scene["id"])
        auto_unload = bool(config.get("auto_unload_llm", True))
        # Read per take, not once per shoot, so toggles changed while shooting apply from the next take.
        auto_qc = bool(scene.get("auto_qc", True))
        auto_refine = bool(scene.get("auto_refine_continuity", True))
        keep_models_in_ram = bool(scene.get("keep_models_in_ram", False))
        variations = max(1, min(4, int(scene.get("variations_per_take", 1) or 1)))
        qc_attempts = max(0, int(scene.get("max_retries", 1))) + 1 if auto_qc else 1
        attempts = max(variations, qc_attempts)
        shot_this_run = [a for a in take.get("history") or [] if self._is_new(a)]  # there are some in its second round
        llm_args: dict[str, Any] = {
            "llm_url": config["llm_url"],
            "api_key": config.get("llm_api_key", ""),
            "model": config["llm_model"],
            "disable_thinking": bool(config.get("disable_thinking", True)),
            "config": config,
        }

        take.update(status="preparing", error="")
        self._save(scene)

        start = self._start_of(scene, take, prev, config)
        opening, ending = start["opening"], start["ending"]
        # The Hi-Res pass takes longer than the draft. Where a draft can be thrown away, it waits until one is accepted. Overnight too:
        # a pass that fails must not cost the draft and all the takes behind it. It also waits when the ending never had that pass:
        # _finish_take knows what to do then.
        only_draft = {}
        if (auto_qc or variations > 1 or self._overnight(scene, single_take) or ending and not had_hires(take, ending)) and self._wants_hires(scene, config):
            only_draft = {"engine_overrides": {**(scene.get("engine_overrides") or {}), "enable_hires_regen": False}}

        # Step A: let the vision LLM look at the previous take before shooting the next one
        prev_frames = (prev or {}).get("frames") or []
        if shot_this_run:
            self._correct_prompt(take, _attempt_in_use(take) or shot_this_run[-1], run)
        elif auto_refine and prev and prev_frames and not (single_take or opening) and not needs_you(prev):
            self.log(f"Take {idx}: Vision LLM is checking how take {idx - 1} ended...", phase="vision_refine", progress=0.05)
            current = take["prompt"]
            planned = take.get("prompt_before_refine") or current
            try:
                refined = await self.wait_unless_stopped(
                    llm_engine.refine_next_prompt,
                    system_prompt=scene.get("system_prompt") or config.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
                    scene_brief=scene.get("brief", ""),
                    prev_take=dict(prev),
                    next_take={**take, "prompt": planned},
                    prev_frames=prev_frames,
                    **refs_in_use(scene),
                    **llm_args,
                )
                if refined and refined != current and take["prompt"] == current:
                    take["prompt"] = run["prompt"] = refined
                    take["prompt_before_refine"] = planned
                    self.log(f"Take {idx}: Prompt matched to the end of take {idx - 1}.", phase="vision_refine")
                    self._save(scene)
            except StopRequested:
                raise
            except Exception as exc:
                self.log(f"Take {idx}: Continuity check skipped ({exc}). Using the planned prompt.", phase="vision_refine")

        # Step B: shoot, with optional Vision QC and automatic rerolls
        for retry in range(attempts):
            self._check_stop()
            if auto_unload:
                _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
                self.log(umsg, phase="unload_llm")

            locked = not shot_this_run and take.get("lock_seed") and take.get("seed") is not None
            seed = int(take["seed"]) if locked else random.randint(1, 2**50)
            prompt_used = take["prompt"]
            take.update(seed=seed, retry=retry, status="rendering", prompt_rendering=prompt_used)
            self.status.update(attempt=retry + 1, attempts=attempts)
            self._save(scene)

            try:
                attempt = await self._shoot_once(
                    scene, config, object_info, http_sess, take, run, retry=retry, attempts=attempts, seed=seed, prompt=prompt_used,
                    duration=float(take.get("duration", scene.get("default_duration", 6.0))), **start, **only_draft,
                )
            except (StopRequested, asyncio.CancelledError):
                raise
            except Exception as exc:
                if not retry:
                    raise
                # Those before it are as good as they were, so the best of them is used and no more are made
                attempt = None
                self.log(f"Take {idx}: attempt {retry + 1} failed ({str(exc) or type(exc).__name__}), so one of those before it is used.", phase="retrying")

            if attempt:
                shot_this_run.append(attempt)

                # Step C: multi-frame Vision QC
                why = await self._review(scene, take, attempt, llm_args) if auto_qc else ""
                if (attempt["qc"] or {}).get("verdict") == "FAIL" and retry < attempts - 1:
                    fixed = self._correct_prompt(take, attempt, run)
                    self.log(f"Take {idx} failed its review. Shooting it again with {'a corrected prompt and ' if fixed else ''}a new seed...", phase="retrying")
                    continue

            self._check_stop()
            # Force additional variations (fresh seeds) when variations_per_take > 1, even without QC failure
            if attempt and retry < variations - 1:
                self.log(
                    f"Take {idx}: saved variation {retry + 1}/{variations}. Shooting variation {retry + 2}/{variations} with a fresh seed...",
                    phase="retrying",
                )
                continue

            # Of several attempts the best one is used, and the others stay one click away in take["history"]: first whether it passed,
            # then whether the faces are right, then the score of the review, where a tenth more likeness is worth a point.
            # Without reviews and faces to compare nothing tells them apart, and the last one stays.
            if len(shot_this_run) > 1 or not attempt:
                def worth(a: dict[str, Any]) -> tuple[bool, int, float]:
                    qc, (right, alike) = a.get("qc") or {}, face_check.likeness(a.get("faces"))
                    return qc.get("verdict") == "PASS", right, float(qc.get("score") or 0) + 10 * alike

                best = max(shot_this_run if auto_qc else shot_this_run[::-1], key=worth)
                if best is not attempt:
                    if take["prompt"] == (attempt["prompt"] if attempt else take.get("prompt_rendering")):
                        take["prompt"] = run["prompt"] = best["prompt"]  # the reviews may have changed it since
                    take.update({k: best[k] for k in (*_ATTEMPT_FIELDS, "seed")})
                if not attempt:
                    for key in ("rendering", "prompt_rendering"):
                        take.pop(key, None)

            accepted = not auto_qc or (take.get("qc") or {}).get("verdict") == "PASS"
            take.update(status="done" if accepted else "review", selected=accepted)
            if not accepted:
                take["error"] = f"{why}. Check it yourself, then accept it or shoot it again."
                self.log(f"Take {idx}: {take['error']}", phase="qc")
            elif len(shot_this_run) > 1:
                self.log(f"Take {idx}: {len(shot_this_run)} variations saved in attempt history. Attempt {take['history'].index(best) + 1} is in use.", phase="qc")
            self._save(scene)
            return

    def _start_of(self, scene: dict[str, Any], take: dict[str, Any], prev: dict[str, Any] | None, config: dict[str, Any]) -> dict[str, str]:
        """What a render of this take begins with: the end of the one before, a picture, or nothing. And the ending it has to keep."""
        source_id = source_video = ""
        if take.get("transition") == "continue" and prev:
            # The file is for a clip of the user's own, and for a take whose checkpoint is gone.
            source_id, source_video = prev.get("checkpoint_id") or "", in_comfy_folder(str(prev.get("video_path") or ""), config)
            if not (source_id or source_video):
                self.log(f"Take {take['index']}: take {take['index'] - 1} has no video to continue from, so this one starts fresh.", phase="preparing")
        chain_picture = ""
        if scene.get("chain_picture") and (source_id or source_video):
            chain_picture = first_frame_of_chain(scene, take)
            if not chain_picture:
                self.log(f"Take {take['index']}: the first frame of its chain is no longer on disk, so it is shot without it.", phase="preparing")
        return {
            "continued_from": (source_id or (prev or {}).get("video_path") or "") if source_id or source_video else "",
            "continuation_source_id": source_id, "continuation_video": source_video, "opening": opening_of(take),
            "chain_picture": chain_picture, "ending": ending_to_keep(scene, take, self.status["queue"]),
        }

    async def _compare_models(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        take: dict[str, Any],
        prev: dict[str, Any] | None,
        run: dict[str, Any],
        recipes: list[dict[str, Any]],
        seeds: int,
        hires: bool = False,
    ) -> None:
        """Shoot a take with several models: the same words, cast, start and seeds, and only the draft. One model after the other,
        so that each is loaded for all its seeds. With `hires` its saved draft gets the Hi-Res pass once with each recipe instead.
        What the take shows now stays in use. A take without a video has to be chosen."""
        idx, in_use, what = take["index"], None, "Hi-Res pass" if hires else "model"
        left = take.get("draft")  # by a stopped render. That is not what the take shows, so it is only finished here if there is nothing else.
        draft = (saved_draft(scene, {**take, "draft": None}) or saved_draft(scene, take)) if hires else None
        if take.get("video_path"):  # without the prompt: that is not changed here, but you may change it meanwhile
            in_use = {key: copy.deepcopy(take.get(key)) for key in (*_RENDER_FIELDS, "error") if not key.startswith("prompt")}
        if config.get("auto_unload_llm", True):
            _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
            self.log(umsg, phase="unload_llm")
        start, together = {} if hires else self._start_of(scene, take, prev, config), time.time()
        numbers = [int(take["seed"])] if take.get("seed") is not None else []
        numbers += [random.randint(1, 2**50) for _ in range(seeds - len(numbers))]
        jobs, made, failed = [(which, seed) for which in range(len(recipes)) for seed in numbers], [], {}
        for number, (which, seed) in enumerate(jobs):
            self._check_stop()
            if which in failed:
                continue  # its other seeds would fail in the same way
            recipe = recipes[which]
            take.update(seed=seed, status="rendering", error="", prompt_rendering=take["prompt"])
            self.status.update(attempt=number + 1, attempts=len(jobs))
            self._save(scene)
            self.log(f"Take {idx}: {what} {which + 1} of {len(recipes)}, {recipe['name']}", phase="preparing", progress=0.02)
            settings = {key: recipe[key] for key in ("model", "text_encoder", "loras") if recipe.get(key) is not None}
            try:
                made.append(await self._finish_take(
                    scene, config, object_info, http_sess, take, run, True, draft=draft, engine=recipe["engine"], compared=together,
                ) if hires else await self._shoot_once(
                    scene, config, object_info, http_sess, take, run, retry=number, attempts=len(jobs), seed=seed, prompt=take["prompt"],
                    duration=float(take.get("duration", scene.get("default_duration", 6.0))), compared=together, **start, **settings,
                    engine_overrides={**(scene.get("engine_overrides") or {}), **recipe["engine"], "enable_hires_regen": False},
                ))
            except (StopRequested, asyncio.CancelledError):
                raise
            except Exception as exc:
                failed[which] = f"{recipe['name']}: {str(exc) or type(exc).__name__}"
                for key in ("rendering", "prompt_rendering"):
                    take.pop(key, None)
                self.log(f"Take {idx}: this one did not work, {failed[which]}. Going on with the next.", phase="review")
            if in_use:
                take.update(copy.deepcopy(in_use))
                run["saved"] = False  # stopping now leaves the take as it was
            if left and left is not draft:
                take["draft"] = left
        if not made:
            raise RuntimeError(" ".join(failed.values()))
        if not in_use:
            best = max(made, key=lambda a: face_check.likeness(a.get("faces")))
            take.update({key: best[key] for key in (*_ATTEMPT_FIELDS, "seed")})
            take.update(status="review", selected=False, error="There are several versions now. Look at them side by side, then accept the one you like.")
        self._save(scene)
        self.log(
            f"Take {idx}: {len(recipes) - len(failed)} of {len(recipes)} {what}{'es' if hires else 's'} done. Look at them side by side."
            + (f" Left out: {' '.join(failed.values())}" if failed else ""), phase="done", progress=1.0,
        )

    @staticmethod
    def _correct_prompt(take: dict[str, Any], attempt: dict[str, Any], run: dict[str, Any]) -> bool:
        """Give a take the prompt that the review of a failed attempt came up with. Not when you have changed it since, and not
        when it is only half a prompt."""
        fix = (attempt.get("qc") or {}).get("fix_prompt")
        if not fix or take["prompt"] != attempt["prompt"] or not llm_engine.keeps_its_form(fix, attempt["prompt"]):
            return False
        take["prompt"] = run["prompt"] = fix
        return True

    def _compile(
        self, scene: dict[str, Any], config: dict[str, Any], object_info: dict[str, Any], take: dict[str, Any], **settings: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The workflow of a scene as ComfyUI wants it, with the settings of the scene. `settings` go before those."""
        loras = compiler.loras_for_take(scene, take, compiler.workflow_parts(compiler.read_workflow(config["workflow_path"]))["loras"])
        api_prompt, meta = compiler.build_director_take_prompt(
            config["workflow_path"],
            object_info,
            **{
                "scene_id": scene["id"],
                "take_index": take["index"],
                "retry_index": 0,
                "cast_items": scene.get("cast_items") or [],
                "refmods": scene.get("refmods") or [],
                "use_workflow_refs": bool(scene.get("use_workflow_refs", False)),
                "overlap_frames": int(scene.get("overlap_frames", 22)),
                "width_override": scene.get("width_override") or None,
                "height_override": scene.get("height_override") or None,
                "force_disable_context_windows": True,
                "engine_overrides": scene.get("engine_overrides") or None,
                "smart_ref_filter": bool(scene.get("smart_ref_filter", True)),
                "model": str(scene.get("model") or ""),
                "text_encoder": str(scene.get("text_encoder") or ""),
                "loras": loras,
                "overlap_anchor": str(scene.get("overlap_anchor") or "in_place"),
                **settings,
            },
        )
        errs = compiler.validate_compiled_prompt(api_prompt, object_info)
        if errs:
            raise RuntimeError("Compiled workflow validation failed: " + "; ".join(errs[:5]))
        return api_prompt, meta

    async def _run_comfy(
        self, config: dict[str, Any], api_prompt: dict[str, Any], meta: dict[str, Any], what: str
    ) -> tuple[str, str, dict[str, Any]]:
        """Let ComfyUI render it. Returns the id of the job, its video and what is known about the run."""
        # Do not leave the last picture up while this one is still loading.
        self.reset_preview_stats()
        self.live_preview_bytes = b""
        self.status["has_preview"] = False
        run_meta: dict[str, Any] = {}
        try:
            prompt_id, video_path = await submit_and_wait_comfy(
                comfy_url=config["comfy_url"],
                api_prompt=api_prompt,
                combine_node=meta.get("combine_node"),
                output_dir=resolve_comfy_output_dir(config),
                stop_event=self.stop_event,
                on_progress=lambda m, p: self.log(f"{what}: {m}", phase="rendering", progress=p),
                on_preview=self.set_preview,
                on_preview_meta=self.set_preview_meta,
                vault_node=meta.get("vault_node"),
                out_meta=run_meta,
            )
        except Exception:  # or you have stopped it: its models are still loaded, and the next thing may be the language model
            async with aiohttp.ClientSession() as http_sess:
                await self._free_comfy_memory(http_sess, config["comfy_url"])
            raise
        if not (video_path or run_meta.get("pictures") or run_meta.get("faces")):
            raise RuntimeError(f"{what} finished in ComfyUI, but its output was not found.")
        return prompt_id, video_path, run_meta

    async def _make_bridges(
        self, scene: dict[str, Any], config: dict[str, Any], object_info: dict[str, Any], http_sess: aiohttp.ClientSession, indices: list[int]
    ) -> None:
        """Make the short clips that lead from the end of one take to the start of the next. Their texts are written first, so
        that the language model is loaded only once."""
        self.status.update(take_index=None, queue=[])  # the takes are done
        takes = {t["index"]: t for t in scene.get("takes") or []}
        frames = max(22, int(scene.get("bridge_frames") or 39))
        jobs = []
        for idx in indices:
            take, before = takes[idx], takes[idx - 1]
            made, text = bridge_into(take, before), take.get("bridge_prompt")
            if text is None and made:  # another try with the same words
                text = made["prompt"]
            if not text:
                self.log(f"Bridge {idx - 1} to {idx}: the language model looks at both pictures...", phase="vision_refine", progress=0.03)
                try:
                    text = await self.wait_unless_stopped(
                        llm_engine.write_bridge, llm_url=config["llm_url"], api_key=config.get("llm_api_key", ""), model=config["llm_model"],
                        before=dict(before), after=dict(take), seconds=(frames - 2 * BRIDGE_ENDS) / 24,
                        disable_thinking=bool(config.get("disable_thinking", True)), config=config,
                    )
                except StopRequested:
                    raise
                except Exception as exc:
                    self.log(f"Bridge {idx - 1} to {idx}: the language model could not help ({exc}). It becomes a plain, smooth move.")
            jobs.append((take, before, text or llm_engine.PLAIN_BRIDGE))
        if config.get("auto_unload_llm", True):
            _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
            self.log(umsg, phase="unload_llm")

        canvas = scene.get("width_override") or compiler.workflow_parts(compiler.read_workflow(config["workflow_path"]))["canvas"][0]
        failure = None
        for number, (take, before, text) in enumerate(jobs, 1):
            self._check_stop()
            name, pair = f"Bridge {before['index']} to {take['index']}", {"from": before["video_path"], "to": take["video_path"]}
            try:
                files = {side: in_comfy_folder(path, config) for side, path in pair.items()}
                if not all(files.values()):
                    raise RuntimeError(f"{name}: one of the two videos is no longer in ComfyUI's folders.")
                self.status["bridge"] = take["index"]
                self.log(f"{name} ({number} of {len(jobs)})", phase="rendering", progress=0.05)
                # As large as the takes beside it. A clip this short needs no shortcuts in how it is read.
                hires = any((_attempt_in_use(t) or {}).get("hires") or ((_picture_format(t["video_path"]) or (0,))[0] > 1.2 * canvas) for t in (before, take))
                seed = random.randint(1, 2**50)
                api_prompt, meta = self._compile(
                    scene, config, object_info, take, bridge=files, prompt_text=compiler.bridge_prompt(text, frames), duration=frames / 24, seed=seed,
                    engine_overrides={**(scene.get("engine_overrides") or {}), "enable_hires_regen": hires, "spark_mode": "Off", "regen_pieces": "Auto", "small_first_steps": 0},
                )
                _id, video_path, run_meta = await self._run_comfy(config, api_prompt, meta, name)
                take["bridges"] = [*(take.get("bridges") or []), {
                    **pair, "video_path": video_path, "prompt": text, "frames": frames, "seed": seed, "created_at": time.time(),
                    "render_seconds": round(float(run_meta.get("elapsed_s") or 0), 1),
                }][-12:]
                if take.get("bridge_prompt") == "":  # it was left to the language model, and the page shows what that wrote
                    take["bridge_prompt"] = None
                self._save(scene)
                self.log(f"{name} is ready -> {os.path.basename(video_path)}", progress=0.92)
                await self._free_comfy_memory(http_sess, config["comfy_url"], bool(scene.get("keep_models_in_ram", False)))
            except (StopRequested, asyncio.CancelledError):
                raise
            except Exception as exc:  # the others have nothing to do with it
                failure = exc
                self.log(f"{name} could not be made ({str(exc) or type(exc).__name__}).")
        self.status["bridge"] = None
        if failure:
            raise failure

    async def _make_stills(
        self, scene: dict[str, Any], config: dict[str, Any], object_info: dict[str, Any], http_sess: aiohttp.ClientSession, indices: list[int]
    ) -> None:
        """Pictures of the first moment of these takes, made with their own prompt, cast and LoRAs. The one you choose becomes the
        first frame, and a still takes seconds where a take takes minutes."""
        if config.get("auto_unload_llm", True):
            _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
            self.log(umsg, phase="unload_llm")
        for idx in indices:
            self._check_stop()
            take = next((t for t in scene.get("takes") or [] if t["index"] == idx), None)
            if take is None:
                continue
            self.status.update(take_index=idx)
            seed, prompt = random.randint(1, 2**50), take["prompt"]
            self.log(f"Take {idx}: {STILLS} pictures to start with...", phase="rendering", progress=0.05)
            api_prompt, meta = self._compile(scene, config, object_info, take, prompt_text=prompt, duration=1.0, seed=seed, stills=STILLS)
            _id, _video, run_meta = await self._run_comfy(config, api_prompt, meta, f"Pictures for take {idx}")
            made = [{"path": path, "seed": seed + i, "prompt": prompt, "created_at": time.time()} for i, path in enumerate(run_meta["pictures"])]
            take["stills"] = [*(take.get("stills") or []), *made][-2 * STILLS:]
            self._save(scene)
            await self._free_comfy_memory(http_sess, config["comfy_url"], bool(scene.get("keep_models_in_ram", False)))

    async def _shoot_once(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        take: dict[str, Any],
        run: dict[str, Any],
        *,
        retry: int,
        attempts: int,
        seed: int | None,
        prompt: str,
        duration: float,
        continued_from: str,
        opening: str = "",
        ending: str = "",
        chain_picture: str = "",
        compared: float = 0.0,
        **settings: Any,
    ) -> dict[str, Any]:
        """One render of a take in ComfyUI. Returns the new attempt, which is also in the history of the take.

        `settings` go to the compiler, over the ones of the scene. Attempts of one comparison share the number `compared`."""
        idx = take["index"]
        api_prompt, meta = self._compile(
            scene, config, object_info, take, retry_index=retry, prompt_text=prompt, duration=duration, seed=seed,
            opening=in_comfy_folder(opening, config), ending_clip_id=ending, chain_picture=in_comfy_folder(chain_picture, config), **settings,
        )
        cont_tag = f"CONTINUE from {os.path.basename(continued_from)[:10]}" if meta.get("is_continue") else "NEW/CUT"
        if settings.get("draft_clip_id"):
            cont_tag = "from its saved draft"
        regen_tag = f" · Regen={meta['hires_regen']}" if meta.get("hires_regen") else ""
        if meta.get("loras"):
            regen_tag += " · LoRAs " + ", ".join(f"{PureWindowsPath(lora['name']).stem} {lora['strength']:g}" for lora in meta["loras"])
        self.log(
            f"Take {idx} (try {retry + 1}/{attempts} · {cont_tag} · {meta['width']}x{meta['height']} · {meta['duration']:g}s{regen_tag} · seed {seed})",
            phase="rendering",
            progress=0.05,
        )
        # What a stopped render needs to be finished from its draft, also after ComfyUI has crashed. The Hi-Res pass of a saved draft
        # leaves no new one.
        if not settings.get("draft_clip_id"):
            take["rendering"] = {
                "started_at": time.time(), "seed": seed, "duration": duration, "continued_from": continued_from, "opening": opening,
                "ending": ending, "chain_picture": chain_picture, "loras": meta.get("loras") or [], "model": meta.get("model") or "",
                "text_encoder": meta.get("text_encoder") or "",
            }
        self._save(scene)
        name = f"Take {idx}"
        if compared:  # it can take all night, so say how far it is
            name += f", {'Hi-Res pass' if settings.get('draft_clip_id') else 'draft'} {self.status['attempt']} of {self.status['attempts']}"
        prompt_id, video_path, run_meta = await self._run_comfy(config, api_prompt, meta, name)
        ckpt_id = str(run_meta.get("clip_id") or "").strip() or await get_latest_clip_id(
            http_sess, config["comfy_url"], scene["id"], workflow_kind=meta.get("workflow_kind", "pure_crafty")
        )
        # Named after the ComfyUI job, so no retake or renumbered take can overwrite these files.
        frames = await asyncio.to_thread(
            llm_engine.extract_review_frames, video_path, os.path.join(self.data_dir, "frames", scene["id"]), f"take{idx:02d}_{prompt_id[:12]}"
        )
        if run["prompt"] == prompt:
            run["prompt"] = take["prompt_rendering"]
        prompt = take.pop("prompt_rendering")  # its tags have followed any cast change
        elapsed_s = float(run_meta.get("elapsed_s") or 0.0)
        avg_step_s = run_meta.get("avg_step_s")
        attempt = {
            "retry": retry,
            "seed": seed,
            "video_path": video_path,
            "checkpoint_id": ckpt_id,
            "continued_from": continued_from,
            "prompt": prompt,
            "duration": meta["duration"],
            "opening": opening,
            "ending": ending,  # it ends on the last frames of this clip, so what went on from that also fits this
            "chain_picture": chain_picture,
            "frames": frames,
            "qc": None,
            "render_seconds": round(elapsed_s, 1),
            "loras": meta.get("loras") or [],
            "model": meta.get("model") or "",
            "text_encoder": meta.get("text_encoder") or "",
            "engine": meta.get("engine") or {},
            **({"compared": compared} if compared else {}),
            "hires": meta.get("hires_regen") not in (None, "Off"),
            "created_at": time.time(),
        }
        # A prior verdict or provisional render must never win selection during QC.
        take.update({k: attempt[k] for k in _ATTEMPT_FIELDS})
        take["selected"] = False
        take.setdefault("history", []).append(attempt)
        for key in ("rendering", "draft"):
            take.pop(key, None)
        run["saved"] = True
        self._save(scene)
        m_el, s_el = divmod(int(round(elapsed_s)), 60)
        dur_lbl = f"{m_el}m {s_el:02d}s" if m_el else f"{elapsed_s:.1f}s"
        step_lbl = f" · {avg_step_s:.1f}s/step avg" if avg_step_s else ""
        self.log(
            f"Take {idx} saved -> {os.path.basename(video_path)} in {dur_lbl}{step_lbl} (ckpt={ckpt_id or 'n/a'})",
            phase="qc",
            progress=0.92,
        )
        # Free ComfyUI execution cache (and by default unload Qwen/H3 models from RAM on 16-32 GB rigs)
        # immediately after each take so multi-GB decoded frame tensors + 9.3 GB Qwen don't OOM!
        keep_models_in_ram = bool(scene.get("keep_models_in_ram", False))
        if bool(config.get("auto_unload_llm", True)) or not keep_models_in_ram:  # the language model may need the card now
            await self._free_comfy_memory(http_sess, config["comfy_url"], keep_models_in_ram)
            self.log(f"Take {idx}: Freed ComfyUI RAM/VRAM (Qwen & H3 unloaded for next take).", phase="qc")
        if scene.get("check_faces", True) and not face_check.missing(face_models(config)):
            await self._compare_faces(scene, idx, attempt, config)
        return attempt

    async def _compare_faces(self, scene: dict[str, Any], idx: int, attempt: dict[str, Any], config: dict[str, Any]) -> None:
        try:
            attempt["faces"] = await asyncio.to_thread(compare_faces, scene, attempt, config, self.data_dir)
        except Exception as exc:  # the render is fine, whatever goes wrong here
            self.log(f"Take {idx}: the faces could not be compared with the cast photos ({exc}).", phase="qc")
        if attempt.get("faces"):
            self._save(scene)
            self.log(f"Take {idx}, faces next to the cast photos: {face_check.in_words(attempt['faces'])}.", phase="qc")

    async def _fix_faces(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        take: dict[str, Any],
        prev: dict[str, Any],
        run: dict[str, Any],
    ) -> str:
        """Draw the small faces in the video of a take again, large and by the cast photos. That is a new attempt with the same draft
        behind it, so what goes on from this take still does. Returns what was done, in words."""
        idx = take["index"]
        old = _attempt_in_use(take)
        if old is None:  # from an older version. Without this its video would be gone from the page
            old = {key: take.get(key) for key in (*_ATTEMPT_FIELDS, "seed", "prompt", "duration")}
            take.setdefault("history", []).append(old)
        was = {key: take.get(key) for key in ("status", "selected", "error")}
        accepted = was["status"] == "done" and bool(was["selected"])
        film, before = in_comfy_folder(old["video_path"], config), ""
        if not film:
            raise RuntimeError(f"The video of take {idx} is not in ComfyUI's folders. Copy it there, then use it as your own clip.")
        if take.get("transition") == "continue" and old.get("continued_from"):
            shown = _attempt_in_use(prev) or {}
            if old["continued_from"] in (prev.get("checkpoint_id"), prev.get("video_path"), shown.get("ending"), (shown.get("fixed") or {}).get("of")):
                before = in_comfy_folder(str(prev.get("video_path") or ""), config)
        if config.get("auto_unload_llm", True):
            _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
            self.log(umsg, phase="unload_llm")
        take.update(status="rendering", error="")
        self._save(scene)
        self.log(f"Take {idx}: looking for the faces of the cast...", phase="rendering", progress=0.05)
        api_prompt, meta = self._compile(
            scene, config, object_info, take, prompt_text=str(old.get("prompt") or take.get("prompt") or ""),
            duration=float(old.get("duration") or take.get("duration") or 6.0), seed=random.randint(1, 2**50), faces={"film": film, "before": before},
            **({"model": old["model"], "loras": old.get("loras") or []} if old.get("model") else {}),
            **({"text_encoder": old["text_encoder"]} if old.get("text_encoder") else {}),
        )
        prompt_id, video_path, run_meta = await self._run_comfy(config, api_prompt, meta, f"Take {idx}")
        # `of` is what the next take went on from, if this one has no checkpoint
        done = {"faces": 0, "report": "", **(run_meta.get("faces") or {}), "at": time.time(), "of": (old.get("fixed") or {}).get("of") or old["video_path"]}
        if video_path:
            video_path = await asyncio.to_thread(with_the_sound_of, old["video_path"], video_path)
            frames = await asyncio.to_thread(
                llm_engine.extract_review_frames, video_path, os.path.join(self.data_dir, "frames", scene["id"]), f"take{idx:02d}_{prompt_id[:12]}"
            )
            attempt = {
                **old, "video_path": video_path, "frames": frames, "faces": None, "fixed": done, "created_at": time.time(),
                "render_seconds": round(float(old.get("render_seconds") or 0) + float(run_meta.get("elapsed_s") or 0), 1),
                "draft_seconds": old.get("draft_seconds") or (0 if old.get("hires") else old.get("render_seconds")) or 0,
                # The words of a review still count, for the pictures are the same. A verdict about the faces does not.
                "qc": None if face_check.strangers(old.get("faces")) else old.get("qc"),
            }
            take["history"].append(attempt)
            take.update({key: attempt[key] for key in _ATTEMPT_FIELDS})
            take.update(status="done" if accepted else "review", selected=accepted, error="" if accepted else "Check this take, then accept it or shoot it again.")
            run["saved"] = True
        else:
            if not (old.get("fixed") or {}).get("faces"):  # or else what it says is how these faces came about
                old["fixed"] = done
            take.update(was)
        self._save(scene)
        await self._free_comfy_memory(http_sess, config["comfy_url"], bool(scene.get("keep_models_in_ram", False)))
        if video_path:
            await self._compare_faces(scene, idx, attempt, config)
        return f"Take {idx}: {done['report']}"

    async def _review(self, scene: dict[str, Any], take: dict[str, Any], attempt: dict[str, Any], llm_args: dict[str, Any]) -> str:
        """Let the vision model look at an attempt. Returns why it cannot be accepted as it is, or ""."""
        idx = take["index"]
        wrong = face_check.strangers(attempt.get("faces"))
        if wrong:  # That is measured, so nobody has to look. The words were not the problem either: no new prompt, only a new seed.
            take["qc"] = attempt["qc"] = {
                "verdict": "FAIL", "summary": f"{' and '.join(wrong)} {'looks' if len(wrong) == 1 else 'look'} like somebody else.", "fix_prompt": "",
            }
            self._save(scene)
            return "This take failed its review"
        if len(attempt["frames"]) < 3:
            return "The review could not run because no frames could be read (is ffmpeg on PATH?)"
        self.log(f"Take {idx}: Vision LLM is reviewing frames from the whole take...", phase="qc", progress=0.95)
        shot_with = attempt["prompt"]
        try:
            qc = await self.wait_unless_stopped(
                llm_engine.qc_take,
                scene_brief=scene.get("brief", ""),
                take={**take, "prompt": attempt["prompt"], "video_path": attempt["video_path"]},
                frames=attempt["frames"],
                **refs_in_use(scene),
                facts=face_check.facts(attempt.get("faces")),
                **llm_args,
            )
        except StopRequested:
            raise
        except Exception as exc:
            take["qc"] = None
            self.log(f"Take {idx}: review skipped ({exc})", phase="qc")
            return f"The review could not run ({exc})"
        if attempt["prompt"] != shot_with:  # its tags have followed a cast change meanwhile, and those in the new prompt have not
            qc["fix_prompt"] = ""
        take["qc"] = attempt["qc"] = qc
        self._save(scene)
        self.log(f"Take {idx} review: {qc['verdict']} ({qc['score']}/10). {qc['summary']}", phase="qc")
        return "" if qc["verdict"] == "PASS" else "This take failed its review"

    async def _finish_take(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        object_info: dict[str, Any],
        http_sess: aiohttp.ClientSession,
        take: dict[str, Any],
        run: dict[str, Any],
        hires: bool,
        draft: dict[str, Any] | None = None,
        engine: dict[str, Any] | None = None,
        compared: float = 0.0,
    ) -> dict[str, Any]:
        """Go on from the saved draft of a take: do its Hi-Res pass, or only decode it to have a look. Returns the new attempt.

        Everything that made the draft stays as it was, also when the scene has other settings by now. In a comparison every pass
        has its own `engine` settings, and is saved as a clip of its own."""
        saved = draft or saved_draft(scene, take)
        if saved is None:
            raise RuntimeError(f"Take {take['index']} has no saved draft any more.")
        vault = get_default_vault()
        clip = vault.about(scene["id"], saved["checkpoint_id"])
        accepted = take.get("status") == "done" and bool(take.get("selected"))
        # Frames that are held in place get no Hi-Res pass. An ending that never had one gets it here, with the rest of the take, and
        # then the take after that starts with this, not with the clip that it was made from.
        ending, source_id = str(saved.get("ending") or ""), str(clip.get("source_clip_id") or "")
        same_draft = bool(saved.get("same_draft"))  # it only ends like that clip because both were finished from one draft, so all of it gets the pass
        keeps = ending if not same_draft and had_hires(take, ending) and vault.has(scene["id"], ending) else ""
        prev = next((t for t in scene["takes"] if t["index"] == take["index"] - 1), {})
        before = _attempt_in_use(prev) or {}
        # It may have been finished on another version of the take before since, so what its draft was made from counts as well.
        fits = {source_id, saved.get("continued_from")} & {before.get("checkpoint_id"), before.get("ending")} - {"", None}
        if source_id and fits and before.get("hires"):  # that ends on the same frames, and these are in the film
            source_id = before.get("checkpoint_id") or source_id
        if config.get("auto_unload_llm", True):
            _ok, umsg = await asyncio.to_thread(llm_client.unload, config)
            self.log(umsg, phase="unload_llm")
        take.update(seed=saved.get("seed"), status="rendering", error="", prompt_rendering=saved.get("prompt") or take.get("prompt") or "")
        attempt = await self._shoot_once(
            scene, config, object_info, http_sess, take, run, retry=0, attempts=1, seed=take["seed"], prompt=take["prompt_rendering"],
            duration=int(clip.get("frame_count") or 0) / float(clip.get("fps") or 24.0) or float(take["duration"]),
            continued_from=str(saved.get("continued_from") or ""), opening=str(saved.get("opening") or ""), ending=keeps,
            chain_picture=str(saved.get("chain_picture") or ""),
            continuation_source_id=source_id,
            continuation_video=in_comfy_folder(str(saved.get("continued_from") or ""), config),
            draft_clip_id=saved["checkpoint_id"],
            overlap_frames=int(clip.get("overlap_frames") or 0) or int(scene.get("overlap_frames", 22)),
            width_override=int(clip.get("width") or 0) or scene.get("width_override") or None,
            height_override=int(clip.get("height") or 0) or scene.get("height_override") or None,
            engine_overrides={**(scene.get("engine_overrides") or {}), **(engine or {}), "enable_hires_regen": hires},
            compared=compared, new_clip=bool(compared),
            **({"model": saved["model"], "loras": saved.get("loras") or []} if saved.get("model") else {}),
            **({"text_encoder": saved["text_encoder"]} if saved.get("text_encoder") else {}),
        )
        after = next((t for t in scene["takes"] if t["index"] == take["index"] + 1), {})
        if compared and (not ending or after.get("continued_from") == saved["checkpoint_id"]):
            ending, same_draft = saved["checkpoint_id"], True  # another clip, but the same draft: what went on from that also fits this
        # Same pictures, so what the review said about the draft still counts. The time is that of both renders, if known, without a
        # Hi-Res pass that the draft had before.
        drafted = saved.get("draft_seconds") or saved.get("render_seconds") or 0
        attempt.update(
            loras=saved.get("loras") or [], qc=saved.get("qc"), duration=saved.get("duration") or attempt["duration"], ending=ending, same_draft=same_draft,
            draft_seconds=drafted, render_seconds=round(drafted and drafted + attempt["render_seconds"], 1),
        )
        take.update(
            qc=attempt["qc"], render_seconds=attempt["render_seconds"], status="done" if accepted else "review", selected=accepted,
            error="" if accepted else "Check this take, then accept it or shoot it again.",
        )
        self._save(scene)
        return attempt
