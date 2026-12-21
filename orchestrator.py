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
import json
import os
import random
import shutil
import subprocess
import time
import urllib.request
import uuid
from typing import Any, Callable

import aiohttp

from . import compiler, llm_engine
from .adapters.minimax_h3 import list_available_refmods
from .continuity_vault import get_default_vault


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


def fetch_available_refmods(comfy_url: str, input_dir: str | None = None) -> list[str]:
    """Scan local ComfyUI RefMod folders first, then optionally query legacy endpoints."""
    names = set(list_available_refmods(input_dir))
    for path in ("/df_h3_refmod/list", "/dasiwa/refmods"):
        try:
            with urllib.request.urlopen(comfy_url.rstrip("/") + path, timeout=2) as r:
                data = json.loads(r.read().decode("utf-8"))
                if isinstance(data, list):
                    names.update(str(x.get("name", x) if isinstance(x, dict) else x) for x in data)
                elif isinstance(data, dict) and isinstance(data.get("refmods"), list):
                    names.update(str(x.get("name", x) if isinstance(x, dict) else x) for x in data["refmods"])
        except Exception:
            pass
    return sorted(n for n in names if n)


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


async def interrupt_comfy(comfy_url: str) -> None:
    try:
        async with aiohttp.ClientSession() as s:
            await s.post(comfy_url.rstrip("/") + "/interrupt", timeout=aiohttp.ClientTimeout(total=5))
    except Exception:
        pass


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

            on_progress(f"Queued ({prompt_id[:8]})", 0.02)
            current_node = ""
            done = False
            error_msg = ""

            while not done:
                if stop_event.is_set():
                    await interrupt_comfy(comfy_url)
                    raise asyncio.CancelledError("Stopped by user")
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
                            current_node = api_prompt.get(str(nid), {}).get("_meta", {}).get("title") or str(nid)
                            on_progress(f"Running: {current_node}", 0.15)
                    elif etype == "progress":
                        val = float(edata.get("value", 0))
                        mx = max(1.0, float(edata.get("max", 1)))
                        on_progress(f"{current_node or 'Sampling'} ({int(val)}/{int(mx)})", val / mx)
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
                        raise asyncio.CancelledError("ComfyUI execution interrupted")
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break

            if error_msg:
                raise RuntimeError(error_msg)

        hist_url = f"{comfy_url.rstrip('/')}/history/{prompt_id}"
        video_path = ""
        async with session.get(hist_url, timeout=aiohttp.ClientTimeout(total=15)) as hr:
            hdata = await hr.json()
            entry = hdata.get(prompt_id) or {}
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
                clip_nodes = ([vault_node] if vault_node and vault_node in outputs else []) + [
                    k for k in outputs if k != vault_node
                ]
                for nk in clip_nodes:
                    cids = (outputs.get(nk) or {}).get("crafty_clip_id") or []
                    if isinstance(cids, list) and cids and str(cids[0]).strip():
                        out_meta["clip_id"] = str(cids[0]).strip()
                        break

        return prompt_id, video_path


def stitch_scene_videos(video_paths: list[str], out_path: str) -> str:
    """Stitch winning take .mp4s into a single 10-bit HEVC NVENC master (with libx265 fallback)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH.")
    valid = [p for p in video_paths if p and os.path.isfile(p)]
    if not valid:
        raise ValueError("No valid rendered takes selected to stitch.")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if len(valid) == 1:
        shutil.copy2(valid[0], out_path)
        return out_path

    list_file = out_path + ".concat.txt"
    try:
        with open(list_file, "w", encoding="utf-8") as f:
            for p in valid:
                escaped = p.replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd_copy = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", list_file,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            out_path,
        ]
        res = subprocess.run(cmd_copy, capture_output=True)
        if res.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            return out_path

        for enc_args in (
            ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "10", "-pix_fmt", "p010le"],
            ["-c:v", "libx265", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p10le"],
        ):
            cmd_enc = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", list_file,
                *enc_args,
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                out_path,
            ]
            res2 = subprocess.run(cmd_enc, capture_output=True, text=True)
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


class SceneOrchestrator:
    """Manages active hands-free shooting, continuity chaining, Vision QC, and live preview state."""

    def __init__(self, data_dir: str, save_scene_cb: Callable[[dict[str, Any]], None]):
        self.data_dir = data_dir
        self.save_scene_cb = save_scene_cb
        self.active_task: asyncio.Task | None = None
        self.stop_event = asyncio.Event()
        self.status: dict[str, Any] = {
            "running": False,
            "scene_id": None,
            "take_index": None,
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

    def start_shoot(
        self,
        scene: dict[str, Any],
        config: dict[str, Any],
        only_take_index: int | None = None,
    ):
        if self.active_task and not self.active_task.done():
            raise RuntimeError("A shoot is already running. Stop it first.")
        self.stop_event.clear()
        self.status["running"] = True
        self.status["scene_id"] = scene["id"]
        self.status["logs"] = []
        self.reset_preview_stats()
        self.active_task = asyncio.create_task(self._shoot_loop(scene, config, only_take_index))

    async def stop(self, comfy_url: str):
        self.stop_event.set()
        self.log("Stopping shoot and interrupting ComfyUI...", phase="stopping")
        await interrupt_comfy(comfy_url)

    async def _shoot_loop(self, scene: dict[str, Any], config: dict[str, Any], only_take_index: int | None):
        comfy_url = config["comfy_url"]
        llm_url = config["llm_url"]
        llm_key = config.get("llm_api_key", "")
        llm_model = config["llm_model"]
        wf_path = config["workflow_path"]
        out_dir = resolve_comfy_output_dir(config)
        frames_dir = os.path.join(self.data_dir, "frames", scene["id"])

        try:
            self.log("Fetching live ComfyUI /object_info...", phase="init", progress=0.01)
            object_info = await asyncio.to_thread(compiler.fetch_object_info, comfy_url)

            takes = scene.get("takes") or []
            if not takes:
                raise RuntimeError("No takes planned yet. Click 'Plan Shots' first.")

            indices = [only_take_index] if only_take_index is not None else [t["index"] for t in takes]
            auto_qc = bool(scene.get("auto_qc", True))
            auto_refine = bool(scene.get("auto_refine_continuity", True))
            max_retries = int(scene.get("max_retries", 1))
            auto_unload = bool(config.get("auto_unload_llm", True))

            async with aiohttp.ClientSession() as http_sess:
                for idx in indices:
                    if self.stop_event.is_set():
                        raise asyncio.CancelledError("Stopped by user")
                    take = next((t for t in takes if t["index"] == idx), None)
                    if not take:
                        continue
                    prev_take = next((t for t in takes if t["index"] == idx - 1), None)
                    if (take.get("transition") == "continue" and prev_take
                            and prev_take.get("status") == "review" and not prev_take.get("selected")):
                        self.log("Review the preceding take and select it, reroll it, or change this transition to Cut.", phase="review")
                        return
                    self.status["take_index"] = idx
                    take.pop("error", None)
                    take["status"] = "preparing"
                    self.save_scene_cb(scene)

                    prev_frames = (prev_take or {}).get("frames") or []
                    source_id = ""
                    if take.get("transition") == "continue" and prev_take:
                        source_id = prev_take.get("checkpoint_id") or ""
                        if not source_id:
                            self.log(f"Take {idx}: no prior checkpoint_id found; running as fresh take.", phase="preparing")

                    # Step A: Vision continuity refinement before shooting Take >= 2
                    if (idx > 1 and auto_refine and prev_take and prev_frames and only_take_index is None
                            and not (prev_take.get("status") == "review" and not prev_take.get("selected"))):
                        self.log(f"Take {idx}: Vision LLM inspecting Take {idx - 1} (First/Mid/Last) for continuity...", phase="vision_refine", progress=0.05)
                        try:
                            refined = await asyncio.to_thread(
                                llm_engine.refine_next_prompt,
                                llm_url=llm_url,
                                api_key=llm_key,
                                model=llm_model,
                                system_prompt=scene.get("system_prompt") or config.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
                                scene_brief=scene.get("brief", ""),
                                prev_take=prev_take,
                                next_take=take,
                                prev_frames=prev_frames,
                                cast_items=scene.get("cast_items") or [],
                                refmods=scene.get("refmods") or [],
                                disable_thinking=bool(config.get("disable_thinking", True)),
                                config=config,
                            )
                            if refined:
                                take["prompt"] = refined
                                self.log(f"Take {idx}: Continuity prompt locked via Vision.", phase="vision_refine")
                                self.save_scene_cb(scene)
                        except Exception as exc:
                            self.log(f"Take {idx}: Vision refine skipped ({exc}); using planned prompt.", phase="vision_refine")

                    # Step B: Shoot + optional Vision QC auto-retry loop
                    attempts = max_retries + 1 if auto_qc else 1
                    for retry in range(attempts):
                        if self.stop_event.is_set():
                            raise asyncio.CancelledError("Stopped by user")
                        if auto_unload:
                            _ok, umsg = await asyncio.to_thread(llm_engine.unload_llm, llm_url, llm_key, llm_model, config)
                            self.log(f"VRAM handoff: {umsg}", phase="unload_llm")

                        seed = take.get("seed") if (retry == 0 and take.get("lock_seed") and take.get("seed") is not None) else random.randint(1, 2**50)
                        take["seed"] = seed
                        take["retry"] = retry
                        take["status"] = "rendering"
                        self.save_scene_cb(scene)

                        api_prompt, meta = compiler.build_director_take_prompt(
                            wf_path,
                            object_info,
                            scene_id=scene["id"],
                            take_index=idx,
                            retry_index=retry,
                            prompt_text=take["prompt"],
                            duration=float(take.get("duration", scene.get("default_duration", 6.0))),
                            seed=seed,
                            cast_items=scene.get("cast_items") or [],
                            refmods=scene.get("refmods") or [],
                            use_workflow_refs=bool(scene.get("use_workflow_refs", False)),
                            continuation_source_id=source_id,
                            overlap_frames=int(scene.get("overlap_frames", 22)),
                            width_override=scene.get("width_override") or None,
                            height_override=scene.get("height_override") or None,
                            force_disable_context_windows=True,
                        )
                        errs = compiler.validate_compiled_prompt(api_prompt, object_info)
                        if errs:
                            raise RuntimeError("Compiled workflow validation failed: " + "; ".join(errs[:5]))

                        cont_tag = f"CONTINUE from {source_id[:10]}" if source_id else "NEW/CUT"
                        self.log(
                            f"Take {idx} (try {retry + 1}/{attempts} · {cont_tag} · {meta['width']}x{meta['height']} · {meta['duration']}s · seed {seed})",
                            phase="rendering",
                            progress=0.05,
                        )

                        self.reset_preview_stats()
                        run_meta: dict[str, Any] = {}
                        _, video_path = await submit_and_wait_comfy(
                            comfy_url=comfy_url,
                            api_prompt=api_prompt,
                            combine_node=meta.get("combine_node"),
                            output_dir=out_dir,
                            stop_event=self.stop_event,
                            on_progress=lambda m, p: self.log(f"Take {idx}: {m}", phase="rendering", progress=p),
                            on_preview=self.set_preview,
                            on_preview_meta=self.set_preview_meta,
                            vault_node=meta.get("vault_node"),
                            out_meta=run_meta,
                        )
                        if not video_path:
                            raise RuntimeError(f"Take {idx} completed in ComfyUI but no output .mp4 was found.")

                        ckpt_id = str(run_meta.get("clip_id") or "").strip() or await get_latest_clip_id(
                            http_sess, comfy_url, scene["id"], workflow_kind=meta.get("workflow_kind", "pure_crafty")
                        )
                        frames = await asyncio.to_thread(
                            llm_engine.extract_review_frames,
                            video_path,
                            frames_dir,
                            f"take{idx:02d}_r{retry}",
                        )
                        # A prior verdict or provisional render must never win selection during QC.
                        take["qc"] = None
                        take["selected"] = False
                        take["video_path"] = video_path
                        take["checkpoint_id"] = ckpt_id
                        take["frames"] = frames
                        take.setdefault("history", []).append({
                            "retry": retry,
                            "seed": seed,
                            "video_path": video_path,
                            "checkpoint_id": ckpt_id,
                            "prompt": take["prompt"],
                        })
                        self.save_scene_cb(scene)
                        self.log(f"Take {idx} saved -> {os.path.basename(video_path)} (ckpt={ckpt_id or 'n/a'})", phase="qc", progress=0.92)

                        # Step C: Multi-frame Vision QC
                        if auto_qc and len(frames) == 3:
                            self.log(f"Take {idx}: Vision LLM reviewing First/Middle/Last frames...", phase="qc", progress=0.95)
                            try:
                                qc = await asyncio.to_thread(
                                    llm_engine.qc_take,
                                    llm_url=llm_url,
                                    api_key=llm_key,
                                    model=llm_model,
                                    scene_brief=scene.get("brief", ""),
                                    take=take,
                                    frames=frames,
                                    cast_items=scene.get("cast_items") or [],
                                    refmods=scene.get("refmods") or [],
                                    disable_thinking=bool(config.get("disable_thinking", True)),
                                    config=config,
                                )
                                take["qc"] = qc
                                self.save_scene_cb(scene)
                                self.log(f"Take {idx} QC: {qc['verdict']} ({qc['score']}/10) — {qc['summary']}", phase="qc")
                                if qc["verdict"] == "FAIL" and retry < attempts - 1:
                                    if qc.get("fix_prompt"):
                                        take["prompt"] = qc["fix_prompt"]
                                    self.log(f"Take {idx} failed QC — auto-rerolling with tweaked prompt & fresh seed...", phase="retrying")
                                    continue
                            except Exception as exc:
                                take["qc"] = None
                                self.log(f"Take {idx}: QC skipped ({exc})", phase="qc")

                        if self.stop_event.is_set():
                            raise asyncio.CancelledError("Stopped by user")
                        accepted = not auto_qc or (take.get("qc") or {}).get("verdict") == "PASS"
                        take["status"] = "done" if accepted else "review"
                        take["selected"] = accepted
                        if not accepted:
                            why = "QC failed" if take.get("qc") else "QC incomplete"
                            take["error"] = f"{why}. Inspect this take before selecting it for stitching or continuation."
                            self.log(f"Take {idx}: {take['error']}", phase="qc")
                        self.save_scene_cb(scene)
                        break

            if self.stop_event.is_set():
                raise asyncio.CancelledError("Stopped by user")
            if any(t.get("status") == "review" and not t.get("selected") for t in takes):
                self.log("Review unselected takes before stitching.", phase="review", progress=1.0)
            else:
                self.log("Shoot complete! Review takes & click 'Stitch Winners' when happy.", phase="done", progress=1.0)
        except asyncio.CancelledError:
            current = self.status.get("take_index")
            for item in scene.get("takes") or []:
                if item.get("index") == current and item.get("status") in ("preparing", "rendering"):
                    item.update(status="cancelled", selected=False)
                    self.save_scene_cb(scene)
            self.log("Shoot cancelled.", phase="cancelled", progress=0.0)
        except Exception as exc:
            self.log(f"ERROR: {exc}", phase="error")
            if self.status.get("take_index") is not None:
                for t in scene.get("takes") or []:
                    if t["index"] == self.status["take_index"]:
                        t["status"] = "error"
                        t["error"] = str(exc)
                self.save_scene_cb(scene)
        finally:
            if config.get("auto_unload_llm", True):
                try:
                    await asyncio.to_thread(llm_engine.unload_llm, llm_url, llm_key, llm_model, config)
                except Exception as exc:
                    self.log(f"Could not unload the language model ({exc}).")
            self.status["running"] = False
            self.status["take_index"] = None
