"""REST API routes under /crafty_showrunner/* for Crafty LLM Showrunner.

Mounts cleanly onto ComfyUI's native PromptServer.instance.routes AND
supports standalone aiohttp execution via standalone.py.
"""

from __future__ import annotations

import asyncio
import io as pyio
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from aiohttp import web
from PIL import Image, ImageOps

from . import compiler, llm_engine, orchestrator
from .adapters import get_adapter
from .adapters.minimax_h3 import compute_effective_ref_dims, probe_media_tokens
from .continuity_vault import get_default_vault

Image.MAX_IMAGE_PIXELS = None

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
SCENES_DIR = DATA_DIR / "scenes"
CONFIG_PATH = DATA_DIR / "config.json"
PROFILES_PATH = DATA_DIR / "cast_profiles.json"
WEB_DIR = APP_DIR / "web"


def _detect_live_comfy_port() -> int | None:
    try:
        from server import PromptServer

        inst = getattr(PromptServer, "instance", None)
        if inst is not None and getattr(inst, "port", None):
            return int(inst.port)
    except Exception:
        pass
    try:
        from comfy.cli_args import args as comfy_args

        if getattr(comfy_args, "port", None):
            return int(comfy_args.port)
    except Exception:
        pass
    return None


def _detect_default_comfy_url() -> str:
    port = _detect_live_comfy_port()
    if port is not None:
        return f"http://127.0.0.1:{port}"
    return os.environ.get("CRAFTY_COMFY_URL", "http://127.0.0.1:8188")


def _detect_default_input_dir() -> str:
    try:
        import folder_paths

        return folder_paths.get_input_directory()
    except Exception:
        return os.environ.get("CRAFTY_COMFY_INPUT_DIR", "./input")


def _detect_default_output_dir() -> str:
    try:
        import folder_paths

        return folder_paths.get_output_directory()
    except Exception:
        return os.environ.get("CRAFTY_COMFY_OUTPUT_DIR", "./output")


DEFAULT_PRESETS: dict[str, dict[str, Any]] = {
    "local_llama": {
        "label": "Local llama-server (On-Demand · 0-GB Standby · :8190)",
        "llm_url": "http://127.0.0.1:8190/v1",
        "llm_model": "local-vision-model",
        "llm_api_key": "",
        "auto_unload_llm": True,
    },
    "unsloth_studio": {
        "label": "Unsloth Studio (Vision · :8888 · Auto-Unload)",
        "llm_url": "http://127.0.0.1:8888/v1",
        "llm_model": "",
        "llm_api_key": "",
        "auto_unload_llm": True,
    },
    "ollama": {
        "label": "Ollama Local (:11434 · Auto-Unload)",
        "llm_url": "http://127.0.0.1:11434/v1",
        "llm_model": "",
        "llm_api_key": "",
        "auto_unload_llm": True,
    },
}


def _detect_default_workflow_path() -> str:
    env_wf = os.environ.get("CRAFTY_WORKFLOW_PATH", "").strip()
    if env_wf:
        return env_wf
    bundled = APP_DIR / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
    if bundled.is_file():
        return str(bundled)
    return ""


def _default_config() -> dict[str, Any]:
    return {
        "comfy_url": _detect_default_comfy_url(),
        "active_preset": "local_llama",
        "llm_presets": json.loads(json.dumps(DEFAULT_PRESETS)),
        "llm_url": "http://127.0.0.1:8190/v1",
        "llm_api_key": "",
        "llm_model": "local-vision-model",
        "auto_unload_llm": True,
        "disable_thinking": True,
        "llm_max_tokens": 8192,
        "llama_server_path": os.environ.get("CRAFTY_LLAMA_SERVER", ""),
        "llama_model_dir": os.environ.get("CRAFTY_LLAMA_MODEL_DIR", ""),
        "llama_gguf_path": os.environ.get("CRAFTY_LLAMA_GGUF", ""),
        "llama_mmproj_path": os.environ.get("CRAFTY_LLAMA_MMPROJ", ""),
        "llama_template_path": os.environ.get("CRAFTY_LLAMA_TEMPLATE", ""),
        "llama_device": os.environ.get("CRAFTY_LLAMA_DEVICE", "CUDA0"),
        "cuda_lib_dir": os.environ.get("CRAFTY_CUDA_LIB_DIR", ""),
        "llama_port": int(os.environ.get("CRAFTY_LLAMA_PORT", "8190") or 8190),
        "workflow_path": _detect_default_workflow_path(),
        "comfy_input_dir": _detect_default_input_dir(),
        "comfy_output_dir": _detect_default_output_dir(),
        "system_prompt": llm_engine.DEFAULT_SYSTEM_PROMPT,
    }


def _ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "frames").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "continuity").mkdir(parents=True, exist_ok=True)


def load_config() -> dict[str, Any]:
    _ensure_dirs()
    cfg = _default_config()
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                saved_presets = saved.get("llm_presets")
                cfg.update(saved)
                merged_presets = json.loads(json.dumps(DEFAULT_PRESETS))
                if isinstance(saved_presets, dict):
                    for k, v in saved_presets.items():
                        if isinstance(v, dict):
                            cleaned = dict(v)
                            if k in DEFAULT_PRESETS and not str(cleaned.get("llm_url") or "").strip():
                                cleaned["llm_url"] = DEFAULT_PRESETS[k]["llm_url"]
                            merged_presets.setdefault(k, {}).update(cleaned)
                cfg["llm_presets"] = merged_presets
        except Exception:
            pass
    # Zero-config portable auto-resolution when running inside ComfyUI or when saved paths are stale/empty
    live_port = _detect_live_comfy_port()
    saved_url = str(cfg.get("comfy_url") or "").strip()
    if not saved_url:
        cfg["comfy_url"] = _detect_default_comfy_url()
    elif live_port is not None and saved_url in ("http://127.0.0.1:8188", "http://localhost:8188") and live_port != 8188:
        cfg["comfy_url"] = f"http://127.0.0.1:{live_port}"

    in_dir = str(cfg.get("comfy_input_dir") or "").strip()
    if not in_dir or not os.path.isdir(in_dir):
        cfg["comfy_input_dir"] = _detect_default_input_dir()
    out_dir = str(cfg.get("comfy_output_dir") or "").strip()
    if not out_dir or not os.path.isdir(out_dir):
        cfg["comfy_output_dir"] = _detect_default_output_dir()

    wf_val = str(cfg.get("workflow_path") or "").strip()
    if not wf_val or not os.path.isfile(wf_val):
        cfg["workflow_path"] = _detect_default_workflow_path()
    # Never allow an empty llm_url to reach urllib as "/v1/chat/completions"
    if not str(cfg.get("llm_url") or "").strip():
        pid = str(cfg.get("active_preset") or "local_llama")
        pr = (cfg.get("llm_presets") or {}).get(pid) or DEFAULT_PRESETS.get(pid) or DEFAULT_PRESETS["local_llama"]
        fallback = DEFAULT_PRESETS.get(pid, DEFAULT_PRESETS["local_llama"])["llm_url"]
        cfg["llm_url"] = str(pr.get("llm_url") or fallback)
    return cfg


def save_config(cfg: dict[str, Any]) -> dict[str, Any]:
    _ensure_dirs()
    merged = load_config()
    merged.update(cfg)
    pid = merged.get("active_preset")
    if pid and pid in merged.get("llm_presets", {}):
        eff_url = str(merged.get("llm_url") or "").strip()
        if not eff_url and pid in DEFAULT_PRESETS:
            eff_url = DEFAULT_PRESETS[pid]["llm_url"]
            merged["llm_url"] = eff_url
        merged["llm_presets"][pid].update({
            "llm_url": eff_url,
            "llm_model": merged.get("llm_model", ""),
            "llm_api_key": merged.get("llm_api_key", ""),
            "auto_unload_llm": bool(merged.get("auto_unload_llm", False)),
        })
    CONFIG_PATH.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    return merged


def load_profiles() -> list[dict[str, Any]]:
    _ensure_dirs()
    if PROFILES_PATH.is_file():
        try:
            return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_profiles(profiles: list[dict[str, Any]]) -> None:
    _ensure_dirs()
    PROFILES_PATH.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")


def _safe_scene_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_")[:60]
    return cleaned or f"scene_{int(time.time())}"


def scene_path(scene_id: str) -> Path:
    return SCENES_DIR / f"{_safe_scene_id(scene_id)}.json"


def load_scene(scene_id: str) -> dict[str, Any] | None:
    p = scene_path(scene_id)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_scene(scene: dict[str, Any]) -> dict[str, Any]:
    _ensure_dirs()
    scene["updated_at"] = time.time()
    scene_path(scene["id"]).write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")
    return scene


def list_scenes() -> list[dict[str, Any]]:
    _ensure_dirs()
    out = []
    for p in sorted(SCENES_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "id": s["id"],
                "name": s.get("name") or s["id"],
                "num_takes": len(s.get("takes") or []),
                "done_takes": sum(1 for t in (s.get("takes") or []) if t.get("status") == "done"),
                "updated_at": s.get("updated_at", p.stat().st_mtime),
            })
        except Exception:
            pass
    return out


scene_runner = orchestrator.SceneOrchestrator(str(DATA_DIR), save_scene)


def _cap_image_short_edge(path: Path, max_short_edge: int) -> tuple[int, int, bool]:
    """Lanczos downscale in-place so min(w, h) <= max_short_edge (divisible by 16, zero crop)."""
    if max_short_edge <= 0 or not path.is_file():
        with Image.open(path) as im:
            return im.size[0], im.size[1], False
    with Image.open(path) as im:
        w, h = im.size
        short = min(w, h)
        if short <= max_short_edge:
            return w, h, False
        scale = float(max_short_edge) / float(short)
        nw = max(32, int(round(w * scale / 16.0)) * 16)
        nh = max(32, int(round(h * scale / 16.0)) * 16)
        rgb = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            resized.convert("RGB").save(path, format="JPEG", quality=95, subsampling=0)
        elif ext == ".webp":
            resized.save(path, format="WEBP", quality=95)
        else:
            resized.save(path, format="PNG")
        return nw, nh, True


# ═══════════════════════════════════════════════════════════════════════════
# Route Handlers
# ═══════════════════════════════════════════════════════════════════════════

async def handle_get_config(_request: web.Request) -> web.Response:
    return web.json_response(load_config())


async def handle_save_config(request: web.Request) -> web.Response:
    body = await request.json()
    return web.json_response(save_config(body))


async def handle_switch_preset(request: web.Request) -> web.Response:
    body = await request.json()
    pid = body.get("preset_id") or ""
    cfg = load_config()
    presets = cfg.get("llm_presets") or {}
    if pid not in presets:
        return web.json_response({"error": f"Unknown preset: {pid}"}, status=400)
    pr = presets[pid]
    cfg["active_preset"] = pid
    cfg["llm_url"] = pr.get("llm_url", "")
    cfg["llm_model"] = pr.get("llm_model", "")
    cfg["llm_api_key"] = pr.get("llm_api_key", "")
    cfg["auto_unload_llm"] = bool(pr.get("auto_unload_llm", False))
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return web.json_response(cfg)


async def handle_health(_request: web.Request) -> web.Response:
    cfg = load_config()
    comfy_ok = False
    llm_ok = False
    llm_standby = False
    llm_models: list[str] = []
    try:
        def _ping_comfy():
            with urllib.request.urlopen(cfg["comfy_url"].rstrip("/") + "/system_stats", timeout=3) as r:
                return r.status == 200
        comfy_ok = await asyncio.to_thread(_ping_comfy)
    except Exception:
        comfy_ok = False

    try:
        llm_models = await asyncio.to_thread(llm_engine.list_llm_models, cfg["llm_url"], cfg.get("llm_api_key", ""))
        llm_ok = True
    except Exception:
        if llm_engine.is_managed_llama_url(cfg["llm_url"], cfg) and llm_engine.managed_llama_files_ready(cfg):
            llm_ok = True
            llm_standby = True
            llm_models = [cfg.get("llm_model") or "local-vision-model"]
        else:
            llm_ok = False

    return web.json_response({
        "comfy_ok": comfy_ok,
        "llm_ok": llm_ok,
        "llm_standby": llm_standby,
        "llm_models": llm_models,
        "workflow_exists": bool(cfg.get("workflow_path") and os.path.isfile(cfg["workflow_path"])),
    })


async def handle_status(_request: web.Request) -> web.Response:
    return web.json_response(scene_runner.status)


async def handle_live_preview(request: web.Request) -> web.Response:
    data = scene_runner.live_preview_bytes
    if not data:
        return web.Response(status=204)
    total = len(data)
    mime = scene_runner.live_preview_mime or "image/jpeg"
    rng = request.headers.get("Range")
    if rng and rng.startswith("bytes="):
        try:
            spec = rng[6:].split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = data[start : end + 1]
            return web.Response(
                status=206,
                body=chunk,
                content_type=mime,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Accept-Ranges": "bytes",
                    "Cache-Control": "no-store",
                },
            )
        except Exception:
            pass
    return web.Response(
        body=data,
        content_type=mime,
        headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"},
    )


async def handle_refmods(_request: web.Request) -> web.Response:
    cfg = load_config()
    names = await asyncio.to_thread(
        orchestrator.fetch_available_refmods, cfg["comfy_url"], cfg.get("comfy_input_dir")
    )
    return web.json_response({"refmods": names})


async def handle_unload_llm(_request: web.Request) -> web.Response:
    cfg = load_config()
    ok, msg = await asyncio.to_thread(
        llm_engine.unload_llm, cfg["llm_url"], cfg.get("llm_api_key", ""), cfg.get("llm_model", ""), cfg
    )
    return web.json_response({"ok": ok, "message": msg})


async def handle_get_profiles(_request: web.Request) -> web.Response:
    return web.json_response({"profiles": load_profiles()})


async def handle_save_profile(request: web.Request) -> web.Response:
    body = await request.json()
    profiles = load_profiles()
    name = (body.get("name") or "").strip()
    if not name:
        return web.json_response({"error": "Profile name required"}, status=400)
    profiles = [p for p in profiles if p.get("name") != name]
    profiles.insert(0, {
        "name": name,
        "cast_items": body.get("cast_items") or [],
        "refmods": body.get("refmods") or [],
    })
    save_profiles(profiles)
    return web.json_response({"profiles": profiles})


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac"}
_INPUT_MEDIA_EXTS = _IMAGE_EXTS | _VIDEO_EXTS | _AUDIO_EXTS


def _classify_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _VIDEO_EXTS or ext in (".avi",):
        return "video"
    if ext in _AUDIO_EXTS or ext in (".ogg", ".m4a", ".aac"):
        return "audio"
    return "image"


def _probe_media_meta(path: Path, media_type: str | None = None) -> dict[str, Any]:
    """Probe image, video, or audio file metadata + H3 token estimates without modifying the file."""
    mtype = media_type or _classify_media_type(path)
    if mtype == "video":
        meta = probe_media_tokens(path, is_video=True)
    elif mtype == "audio":
        audio_tok = 0
        try:
            import shutil
            import subprocess

            ffprobe = shutil.which("ffprobe")
            if ffprobe:
                out = subprocess.check_output(
                    [
                        ffprobe, "-v", "error",
                        "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1",
                        str(path),
                    ],
                    stderr=subprocess.DEVNULL,
                ).decode("utf-8", errors="replace").strip()
                dur = float(out or 0.0)
                audio_tok = max(0, int(round(dur * 40.0)))
        except Exception:
            audio_tok = 0
        meta = {
            "width": 0,
            "height": 0,
            "frames": 0,
            "vae_tokens": audio_tok,
            "vl_tokens": 0,
            "h3_tokens": audio_tok,
        }
    else:
        meta = probe_media_tokens(path, is_video=False)
    return {
        "type": mtype,
        "width": int(meta.get("width") or 0),
        "height": int(meta.get("height") or 0),
        "frames": int(meta.get("frames") or 0),
        "vae_tokens": int(meta.get("vae_tokens") or 0),
        "vl_tokens": int(meta.get("vl_tokens") or 0),
        "h3_tokens": int(meta.get("h3_tokens") or 0),
    }


def _scan_input_files(input_dir: str, max_entries: int = 250) -> list[dict[str, Any]]:
    """Scan comfy_input_dir (root + 1 level of subfolders) for media files sorted by newest mtime."""
    root = Path(input_dir)
    if not root.is_dir():
        return []

    found: list[tuple[float, dict[str, Any]]] = []

    def _collect_dir(folder: Path, prefix: str = "") -> None:
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    try:
                        if entry.is_file():
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext not in _INPUT_MEDIA_EXTS:
                                continue
                            st = entry.stat()
                            rel = f"{prefix}/{entry.name}" if prefix else entry.name
                            found.append((
                                float(st.st_mtime),
                                {
                                    "filename": rel,
                                    "abs_path": os.path.abspath(entry.path),
                                    "type": _classify_media_type(Path(entry.name)),
                                    "size_kb": round(st.st_size / 1024.0, 1),
                                },
                            ))
                    except OSError:
                        continue
        except OSError:
            return

    _collect_dir(root, "")
    try:
        with os.scandir(root) as it:
            for entry in it:
                try:
                    if entry.is_dir() and not entry.name.startswith(".") and entry.name != "__pycache__":
                        _collect_dir(Path(entry.path), entry.name)
                except OSError:
                    continue
    except OSError:
        pass

    found.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in found[:max_entries]]


async def handle_input_files(_request: web.Request) -> web.Response:
    cfg = load_config()
    files = await asyncio.to_thread(_scan_input_files, cfg["comfy_input_dir"], 250)
    return web.json_response({"files": files})


async def handle_probe_input(request: web.Request) -> web.Response:
    body = await request.json()
    raw_name = str(body.get("filename") or "").replace("\\", "/").strip().lstrip("/")
    if not raw_name:
        return web.json_response({"error": "filename is required"}, status=400)
    cfg = load_config()
    in_root = Path(cfg["comfy_input_dir"]).resolve()
    cand = (in_root / raw_name).resolve()
    try:
        if os.path.commonpath((os.path.normcase(str(in_root)), os.path.normcase(str(cand)))) != os.path.normcase(str(in_root)):
            return web.json_response({"error": "Invalid path outside ComfyUI input directory"}, status=403)
    except ValueError:
        return web.json_response({"error": "Invalid path"}, status=403)
    if not cand.is_file():
        return web.json_response({"error": f"Input file not found: {raw_name}"}, status=404)

    rel = cand.relative_to(in_root).as_posix()
    meta = await asyncio.to_thread(_probe_media_meta, cand)
    return web.json_response({
        "filename": rel,
        "abs_path": str(cand),
        **meta,
    })


async def handle_upload_ref(request: web.Request) -> web.Response:
    cfg = load_config()
    in_dir = Path(cfg["comfy_input_dir"])
    in_dir.mkdir(parents=True, exist_ok=True)
    # Default 0 = keep full original pixels on disk so per-ref non-destructive shrink can always scale back up!
    cap_px = int(request.query.get("cap_short_edge", "0") or 0)
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        return web.json_response({"error": "No file uploaded"}, status=400)
    raw_name = os.path.basename(field.filename or f"ref_{int(time.time())}.png")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name)
    sub_dir = in_dir / "ShowrunnerRefs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    dst = sub_dir / safe_name
    with open(dst, "wb") as f:
        while True:
            chunk = await field.read_chunk()
            if not chunk:
                break
            f.write(chunk)
    ext = dst.suffix.lower()
    is_img = ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
    is_vid = ext in (".mp4", ".mov", ".mkv", ".webm", ".avi")
    capped = False
    if is_img and cap_px > 0:
        _, _, capped = await asyncio.to_thread(_cap_image_short_edge, dst, cap_px)
    meta = await asyncio.to_thread(probe_media_tokens, dst, is_vid)
    rel = f"ShowrunnerRefs/{safe_name}"
    return web.json_response({
        "filename": rel,
        "abs_path": str(dst),
        "capped": capped,
        **meta,
    })


async def handle_cap_ref(request: web.Request) -> web.Response:
    body = await request.json()
    raw_path = body.get("abs_path") or ""
    cap_px = int(body.get("cap_short_edge", 1024))
    cfg = load_config()
    in_root = Path(cfg["comfy_input_dir"]).resolve()
    allowed_dirs = [
        (in_root / "ShowrunnerRefs").resolve(),
        (in_root / "AutoDirectorRefs").resolve(),
    ]
    p = Path(raw_path).resolve()
    if not any(str(p).lower().startswith(str(a).lower()) for a in allowed_dirs) or not p.is_file():
        return web.json_response({"error": "Ref file not found in ShowrunnerRefs"}, status=404)
    _, _, capped = await asyncio.to_thread(_cap_image_short_edge, p, cap_px)
    meta = await asyncio.to_thread(probe_media_tokens, p, False)
    return web.json_response({"ok": True, "capped": capped, **meta})


async def handle_token_estimate(request: web.Request) -> web.Response:
    body = await request.json()
    adapter_name = str(body.get("model_adapter") or "minimax_h3")
    w = int(body.get("width") or 1376)
    h = int(body.get("height") or 768)
    dur = float(body.get("duration") or 6.0)
    overlap_frames = int(body.get("overlap_frames") or 0)
    ref_image_size = str(body.get("ref_image_size") or "match").lower()
    cast_items = body.get("cast_items") or []
    refmods = body.get("refmods") or []
    adapter = get_adapter(adapter_name)
    res = await asyncio.to_thread(
        adapter.estimate_tokens, w, h, dur, cast_items, refmods, overlap_frames, ref_image_size
    )
    return web.json_response(res)


def _render_effective_ref_preview(
    path: Path, cap_short_edge: int, canvas_w: int, canvas_h: int, ref_image_size: str
) -> tuple[bytes, int, int, int, int]:
    with Image.open(path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        ow, oh = im.size
        ew, eh = compute_effective_ref_dims(
            ow, oh,
            cap_short_edge=cap_short_edge,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            ref_image_size=ref_image_size,
        )
        if (ew, eh) != (ow, oh):
            im = im.resize((ew, eh), Image.Resampling.LANCZOS)
        buf = pyio.BytesIO()
        im.save(buf, format="JPEG", quality=92, subsampling=0)
        return buf.getvalue(), ow, oh, ew, eh


async def handle_ref_preview(request: web.Request) -> web.Response:
    """Serve the exact aspect-preserved, zero-crop Lanczos image that MiniMax H3 will encode."""
    raw_name = str(request.query.get("filename") or "").replace("\\", "/").strip().lstrip("/")
    raw_path = str(request.query.get("path") or "").strip()
    cap_px = int(request.query.get("cap_short_edge", "0") or 0)
    canvas_w = int(request.query.get("canvas_w", "1376") or 1376)
    canvas_h = int(request.query.get("canvas_h", "768") or 768)
    ref_image_size = str(request.query.get("ref_image_size", "match") or "match").lower()

    cfg = load_config()
    in_root = Path(cfg["comfy_input_dir"]).resolve()
    out_root = Path(cfg["comfy_output_dir"]).resolve()

    cand: Path | None = None
    if raw_name:
        c = (in_root / raw_name).resolve()
        try:
            if os.path.commonpath((os.path.normcase(str(in_root)), os.path.normcase(str(c)))) == os.path.normcase(str(in_root)) and c.is_file():
                cand = c
        except ValueError:
            pass
    if cand is None and raw_path:
        c = Path(raw_path).resolve()
        for root in (in_root, out_root):
            try:
                if os.path.commonpath((os.path.normcase(str(root)), os.path.normcase(str(c)))) == os.path.normcase(str(root)) and c.is_file():
                    cand = c
                    break
            except ValueError:
                pass
    if cand is None:
        return web.json_response({"error": "Reference image not found"}, status=404)

    data, ow, oh, ew, eh = await asyncio.to_thread(
        _render_effective_ref_preview, cand, cap_px, canvas_w, canvas_h, ref_image_size
    )
    return web.Response(
        body=data,
        content_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Crafty-Orig-Dims": f"{ow}x{oh}",
            "X-Crafty-Eff-Dims": f"{ew}x{eh}",
        },
    )


async def handle_sync_canvas(request: web.Request) -> web.Response:
    """Sync the live CraftyShowrunnerDirector canvas node into a Full Studio scene so opening Studio
    immediately carries over cast refs, RefMods, prompt, resolution, duration, and continuity."""
    body = await request.json()
    cfg = load_config()
    in_root = Path(cfg["comfy_input_dir"]).resolve()

    raw_sid = str(body.get("session_id") or "").strip()
    existing = load_scene(_safe_scene_id(raw_sid)) if raw_sid and raw_sid != "default" else None
    sid = existing["id"] if existing else "canvas_sync"
    scene = existing or load_scene(sid)

    cast_out: list[dict[str, Any]] = []
    for ci in body.get("cast_items") or []:
        if not isinstance(ci, dict) or not ci.get("filename"):
            continue
        item = dict(ci)
        if not item.get("abs_path") or not os.path.isfile(str(item.get("abs_path"))):
            rel = str(item["filename"]).replace("\\", "/").lstrip("/")
            cand = (in_root / rel).resolve()
            if cand.is_file():
                item["abs_path"] = str(cand)
        cast_out.append(item)

    refmods_out = [dict(r) for r in (body.get("refmods") or []) if isinstance(r, dict) and r.get("name")]
    prompt_txt = str(body.get("prompt") or "").strip()
    width = int(body.get("width") or 1376)
    height = int(body.get("height") or 768)
    dur = float(body.get("duration") or 6.0)
    ov = int(body.get("overlap_frames") or 22)

    if scene is None:
        scene = {
            "id": sid,
            "name": "Canvas Director Sync" if sid == "canvas_sync" else raw_sid,
            "brief": prompt_txt,
            "system_prompt": cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
            "num_takes": 4,
            "default_duration": dur,
            "overlap_frames": ov,
            "auto_qc": True,
            "auto_refine_continuity": True,
            "max_retries": 1,
            "use_workflow_refs": False,
            "width_override": width,
            "height_override": height,
            "cast_items": cast_out,
            "refmods": refmods_out,
            "takes": [],
            "stitched_path": "",
            "stitched_60fps_path": "",
            "created_at": time.time(),
        }
    else:
        if prompt_txt:
            scene["brief"] = prompt_txt
        scene["width_override"] = width
        scene["height_override"] = height
        scene["default_duration"] = dur
        scene["overlap_frames"] = ov
        scene["cast_items"] = cast_out
        scene["refmods"] = refmods_out
        scene["use_workflow_refs"] = False

    save_scene(scene)
    return web.json_response({"ok": True, "scene_id": scene["id"], "scene": scene})


async def handle_list_scenes(_request: web.Request) -> web.Response:
    return web.json_response({"scenes": list_scenes()})


async def handle_create_scene(request: web.Request) -> web.Response:
    body = await request.json()
    cfg = load_config()
    name = (body.get("name") or "New Scene").strip()
    sid = _safe_scene_id(body.get("id") or f"{name}_{int(time.time()) % 100000}")
    scene = {
        "id": sid,
        "name": name,
        "brief": body.get("brief", ""),
        "system_prompt": body.get("system_prompt") or cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
        "num_takes": int(body.get("num_takes", 6)),
        "default_duration": float(body.get("default_duration", 6.0)),
        "overlap_frames": int(body.get("overlap_frames", 22)),
        "auto_qc": bool(body.get("auto_qc", True)),
        "auto_refine_continuity": bool(body.get("auto_refine_continuity", True)),
        "max_retries": int(body.get("max_retries", 1)),
        "use_workflow_refs": bool(body.get("use_workflow_refs", False)),
        "width_override": body.get("width_override") or None,
        "height_override": body.get("height_override") or None,
        "cast_items": body.get("cast_items") or [],
        "refmods": body.get("refmods") or [],
        "takes": [],
        "stitched_path": "",
        "stitched_60fps_path": "",
        "created_at": time.time(),
    }
    save_scene(scene)
    return web.json_response(scene)


async def handle_get_scene(request: web.Request) -> web.Response:
    s = load_scene(request.match_info["id"])
    if not s:
        return web.json_response({"error": "Scene not found"}, status=404)
    return web.json_response(s)


async def handle_update_scene(request: web.Request) -> web.Response:
    sid = request.match_info["id"]
    cur = load_scene(sid)
    if not cur:
        return web.json_response({"error": "Scene not found"}, status=404)
    body = await request.json()
    cur.update(body)
    cur["id"] = sid
    return web.json_response(save_scene(cur))


async def handle_delete_scene(request: web.Request) -> web.Response:
    p = scene_path(request.match_info["id"])
    if p.is_file():
        p.unlink()
    return web.json_response({"ok": True})


async def handle_plan_scene(request: web.Request) -> web.Response:
    sid = request.match_info["id"]
    scene = load_scene(sid)
    if not scene:
        return web.json_response({"error": "Scene not found"}, status=404)
    body = await request.json()
    scene.update({
        k: v for k, v in body.items()
        if k in (
            "brief", "system_prompt", "num_takes", "default_duration", "overlap_frames",
            "auto_qc", "auto_refine_continuity", "max_retries", "use_workflow_refs",
            "width_override", "height_override", "cast_items", "refmods", "name",
        )
    })
    cfg = load_config()
    try:
        takes = await asyncio.to_thread(
            llm_engine.plan_scene,
            llm_url=cfg["llm_url"],
            api_key=cfg.get("llm_api_key", ""),
            model=cfg["llm_model"],
            system_prompt=scene.get("system_prompt") or cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
            scene_brief=scene.get("brief", ""),
            cast_items=scene.get("cast_items") or [],
            refmods=scene.get("refmods") or [],
            num_takes=int(scene.get("num_takes", 6)),
            default_duration=float(scene.get("default_duration", 6.0)),
            max_tokens=int(cfg.get("llm_max_tokens", 8192)),
            disable_thinking=bool(cfg.get("disable_thinking", True)),
            config=cfg,
        )
        for t in takes:
            t.update({"status": "planned", "selected": True, "video_path": "", "checkpoint_id": "", "frames": [], "qc": None})
        scene["takes"] = takes
        save_scene(scene)
        if cfg.get("auto_unload_llm", True):
            await asyncio.to_thread(
                llm_engine.unload_llm, cfg["llm_url"], cfg.get("llm_api_key", ""), cfg.get("llm_model", ""), cfg
            )
        return web.json_response(scene)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_shoot_scene(request: web.Request) -> web.Response:
    sid = request.match_info["id"]
    scene = load_scene(sid)
    if not scene:
        return web.json_response({"error": "Scene not found"}, status=404)
    body = await request.json() if request.can_read_body else {}
    only_take = body.get("only_take_index")
    cfg = load_config()
    try:
        scene_runner.start_shoot(scene, cfg, only_take_index=int(only_take) if only_take is not None else None)
        return web.json_response({"ok": True})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=409)


async def handle_stop_shoot(_request: web.Request) -> web.Response:
    cfg = load_config()
    await scene_runner.stop(cfg["comfy_url"])
    return web.json_response({"ok": True})


async def handle_stitch_scene(request: web.Request) -> web.Response:
    sid = request.match_info["id"]
    scene = load_scene(sid)
    if not scene:
        return web.json_response({"error": "Scene not found"}, status=404)
    cfg = load_config()
    selected = [t["video_path"] for t in (scene.get("takes") or []) if t.get("selected", True) and t.get("video_path")]
    if not selected:
        return web.json_response({"error": "No rendered & selected takes to stitch."}, status=400)
    out_path = os.path.join(cfg["comfy_output_dir"], "Crafty", "Showrunner", sid, f"FINAL_{sid}_{int(time.time()) % 10000}.mp4")
    try:
        final = await asyncio.to_thread(orchestrator.stitch_scene_videos, selected, out_path)
        scene["stitched_path"] = final
        save_scene(scene)
        return web.json_response({"ok": True, "stitched_path": final, "scene": scene})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_rife60(request: web.Request) -> web.Response:
    sid = request.match_info["id"]
    scene = load_scene(sid)
    if not scene or not scene.get("stitched_path"):
        return web.json_response({"error": "Stitch your winning takes first."}, status=400)
    body = await request.json() if request.can_read_body else {}
    target_fps = float(body.get("target_fps", 60.0))
    cfg = load_config()
    try:
        out_video = await orchestrator.run_stream_rife_60fps(
            comfy_url=cfg["comfy_url"],
            video_path=scene["stitched_path"],
            output_dir=cfg["comfy_output_dir"],
            target_fps=target_fps,
            codec="H.265 (HEVC 10-bit NVENC)",
            prefix=f"Crafty/Showrunner/{sid}/FINAL_60fps",
            stop_event=scene_runner.stop_event,
            on_progress=lambda m, p: scene_runner.log(f"Stream RIFE: {m}", phase="rife", progress=p),
        )
        scene["stitched_60fps_path"] = out_video
        save_scene(scene)
        return web.json_response({"ok": True, "stitched_60fps_path": out_video, "scene": scene})
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=500)


async def handle_media(request: web.Request) -> web.Response:
    """Safely stream rendered scene takes, review frames, and uploaded Showrunner refs."""
    raw = request.query.get("path", "")
    if not raw:
        return web.Response(status=400)
    cfg = load_config()
    p = Path(raw).resolve()
    out_root = Path(cfg["comfy_output_dir"]).resolve()
    allowed_roots = [
        (DATA_DIR / "frames").resolve(),
        (out_root / "Crafty").resolve(),
        Path(cfg["comfy_input_dir"]).resolve(),
    ]
    if not any(str(p).lower().startswith(str(r).lower()) for r in allowed_roots) or not p.is_file():
        return web.Response(status=403)
    return web.FileResponse(p)


async def handle_get_continuity(request: web.Request) -> web.Response:
    session_id = request.match_info["session_id"]
    vault = get_default_vault()
    clips = await asyncio.to_thread(vault.list_clips, session_id)
    latest = clips[-1]["clip_id"] if clips else ""
    return web.json_response({
        "session_id": session_id,
        "latest_clip_id": latest,
        "clips": clips,
    })


async def handle_delete_continuity(request: web.Request) -> web.Response:
    session_id = request.match_info["session_id"]
    vault = get_default_vault()
    deleted = await asyncio.to_thread(vault.delete_session, session_id)
    return web.json_response({"ok": True, "deleted": deleted})


async def handle_dryrun(_request: web.Request) -> web.Response:
    cfg = load_config()
    try:
        oi = await asyncio.to_thread(compiler.fetch_object_info, cfg["comfy_url"])
        api, meta = await asyncio.to_thread(
            compiler.build_director_take_prompt,
            cfg["workflow_path"], oi,
            scene_id="dryrun_check",
            take_index=1,
            retry_index=0,
            prompt_text="Dry-run compilation verification.",
            duration=5.0,
            seed=42,
        )
        errs = compiler.validate_compiled_prompt(api, oi)
        return web.json_response({"ok": len(errs) == 0, "node_count": len(api), "meta": meta, "errors": errs})
    except Exception as exc:
        return web.json_response({"ok": False, "errors": [str(exc)]}, status=400)


async def handle_refine_preview(request: web.Request) -> web.Response:
    from .nodes.refine_tuner import preview
    return await preview(request)


async def handle_refine_capabilities(_request: web.Request) -> web.Response:
    """Return live availability of installed Crafty Refine optional backends."""
    from .nodes.refine_nodes import detect_refine_capabilities

    return web.json_response({"capabilities": detect_refine_capabilities()})


async def handle_refine_videos(_request: web.Request) -> web.Response:
    """List recent rendered videos from output/ and input/ for CraftyMediaLoader's 1-click picker."""
    from .nodes.refine_nodes import _list_recent_videos

    vids = await asyncio.to_thread(_list_recent_videos, 150)
    return web.json_response({"videos": vids})


async def handle_studio_ui(_request: web.Request) -> web.Response:
    """Serve the full Crafty Showrunner Studio HTML UI (sidebar, modal popout, or standalone)."""
    studio_file = WEB_DIR / "studio.html"
    if not studio_file.is_file():
        return web.json_response({"error": "Studio UI not found (web/studio.html missing)."}, status=404)
    return web.FileResponse(studio_file, headers={"Cache-Control": "no-cache"})


ROUTE_TABLE = [
    ("GET", "/crafty_showrunner/ui", handle_studio_ui),
    ("GET", "/crafty_showrunner/config", handle_get_config),
    ("POST", "/crafty_showrunner/config", handle_save_config),
    ("POST", "/crafty_showrunner/preset", handle_switch_preset),
    ("GET", "/crafty_showrunner/health", handle_health),
    ("GET", "/crafty_showrunner/status", handle_status),
    ("GET", "/crafty_showrunner/live-preview", handle_live_preview),
    ("GET", "/crafty_showrunner/refmods", handle_refmods),
    ("POST", "/crafty_showrunner/llm/unload", handle_unload_llm),
    ("GET", "/crafty_showrunner/profiles", handle_get_profiles),
    ("POST", "/crafty_showrunner/profiles", handle_save_profile),
    ("GET", "/crafty_showrunner/input-files", handle_input_files),
    ("POST", "/crafty_showrunner/probe-input", handle_probe_input),
    ("POST", "/crafty_showrunner/upload-ref", handle_upload_ref),
    ("POST", "/crafty_showrunner/cap-ref", handle_cap_ref),
    ("GET", "/crafty_showrunner/ref-preview", handle_ref_preview),
    ("POST", "/crafty_showrunner/sync-canvas", handle_sync_canvas),
    ("POST", "/crafty_showrunner/token-estimate", handle_token_estimate),
    ("GET", "/crafty_showrunner/scenes", handle_list_scenes),
    ("POST", "/crafty_showrunner/scenes", handle_create_scene),
    ("GET", "/crafty_showrunner/scenes/{id}", handle_get_scene),
    ("PUT", "/crafty_showrunner/scenes/{id}", handle_update_scene),
    ("DELETE", "/crafty_showrunner/scenes/{id}", handle_delete_scene),
    ("POST", "/crafty_showrunner/scenes/{id}/plan", handle_plan_scene),
    ("POST", "/crafty_showrunner/scenes/{id}/shoot", handle_shoot_scene),
    ("POST", "/crafty_showrunner/stop", handle_stop_shoot),
    ("POST", "/crafty_showrunner/scenes/{id}/stitch", handle_stitch_scene),
    ("POST", "/crafty_showrunner/scenes/{id}/rife60", handle_rife60),
    ("GET", "/crafty_showrunner/media", handle_media),
    ("GET", "/crafty_showrunner/continuity/{session_id}", handle_get_continuity),
    ("DELETE", "/crafty_showrunner/continuity/{session_id}", handle_delete_continuity),
    ("POST", "/crafty_showrunner/refine/preview", handle_refine_preview),
    ("GET", "/crafty_showrunner/refine/capabilities", handle_refine_capabilities),
    ("GET", "/crafty_showrunner/refine/videos", handle_refine_videos),
    ("POST", "/crafty_showrunner/dryrun", handle_dryrun),
]


def register_routes(target) -> int:
    """Register all /crafty_showrunner/* routes onto PromptServer.instance.routes OR web.Application."""
    count = 0
    if isinstance(target, web.Application):
        for method, path, handler in ROUTE_TABLE:
            target.router.add_route(method, path, handler)
            count += 1
    else:
        # aiohttp RouteTableDef (PromptServer.instance.routes)
        for method, path, handler in ROUTE_TABLE:
            target.route(method, path)(handler)
            count += 1
    return count


def register_prompt_server_routes() -> bool:
    """Gracefully mount /crafty_showrunner/* onto ComfyUI's live PromptServer if available."""
    try:
        from server import PromptServer

        inst = getattr(PromptServer, "instance", None)
        if inst is not None and hasattr(inst, "routes"):
            n = register_routes(inst.routes)
            print(f"[CraftyLLMShowrunner] Mounted {n} API routes under /crafty_showrunner/*")
            return True
    except Exception as exc:
        print(f"[CraftyLLMShowrunner] PromptServer route mount deferred ({exc})")
    return False
