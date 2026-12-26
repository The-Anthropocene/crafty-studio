"""REST API routes under /crafty_showrunner/* for Crafty LLM Showrunner.

Mounts cleanly onto ComfyUI's native PromptServer.instance.routes AND
supports standalone aiohttp execution via standalone.py.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import filecmp
import functools
import io as pyio
import json
import os
import re
import shutil
import subprocess
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from aiohttp import web
from PIL import Image, ImageOps

from . import compiler, face_check, llm_client, llm_engine, orchestrator
from .adapters import get_adapter
from .adapters.minimax_h3 import (
    MOST_PICTURES,
    change_tags,
    compute_effective_ref_dims,
    encoder_view,
    filter_and_remap_refs_for_prompt,
    media_facts,
    name_refmods_by_number,
    number_references,
    ref_tokens,
    refmod_contents,
    speaks_h3,
    token_load,
    write_tag,
)
from .continuity_vault import _atomic_write_json, get_default_vault

Image.MAX_IMAGE_PIXELS = None

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
SCENES_DIR = DATA_DIR / "scenes"
CONFIG_PATH = DATA_DIR / "config.json"
PROFILES_PATH = DATA_DIR / "cast_profiles.json"
WEB_DIR = APP_DIR / "web"


class StudioError(Exception):
    """A problem worth explaining to the person using the Studio."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _explain_errors(handler: Callable[[web.Request], Any]) -> Callable[[web.Request], Any]:
    """Give every failure the same shape, {"error": "..."}, so the Studio can always say what went wrong."""

    @functools.wraps(handler)
    async def wrapped(request: web.Request) -> web.StreamResponse:
        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except StudioError as exc:
            return web.json_response({"error": str(exc)}, status=exc.status)
        except orchestrator.NothingToShoot as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except orchestrator.RunnerBusy as exc:
            return web.json_response({"error": str(exc), "busy": True}, status=409)
        except orchestrator.StopRequested:
            return web.json_response({"error": "Stopped.", "stopped": True}, status=409)
        except Exception as exc:
            traceback.print_exc()
            said = str(exc) or type(exc).__name__
            if isinstance(exc, (LookupError, TypeError, AttributeError)):  # a bug, and its text alone explains nothing
                said = f"Something went wrong inside Showrunner ({type(exc).__name__}: {exc}). The ComfyUI console has the details."
            return web.json_response({"error": said}, status=500)

    return wrapped


# Routes that change a scene read the request first, then load, change and save the scene without waiting for anything
# in between. Another window that saves at the same moment would lose its edits otherwise.
async def _body(request: web.Request) -> dict[str, Any]:
    if not request.can_read_body:
        return {}
    try:
        data = await request.json()
    except ValueError as exc:
        raise StudioError("That request was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise StudioError("That request was not a JSON object.")
    return data


def _is_inside(path: Path, root: Path) -> bool:
    """True only for files really below root. Comparing text prefixes would let `Crafty` open `CraftyPrivate`."""
    a, b = (os.path.normcase(str(x.resolve())) for x in (path, root))
    try:
        return os.path.commonpath((a, b)) == b
    except ValueError:  # different drives on Windows
        return False


def _fresh_path(path: Path) -> Path:
    """path, or path_2, path_3, ... so nothing on disk is ever replaced by accident."""
    n, candidate = 2, path
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    return candidate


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
    pid: {"label": label, "llm_url": f"http://127.0.0.1:{port}/v1", "llm_model": "", "llm_api_key": "", "auto_unload_llm": True}
    for pid, label, port in (
        ("local_llama", "Built-in llama-server", 8190), ("unsloth_studio", "Unsloth Studio", 8888),
        ("ollama", "Ollama", 11434), ("lm_studio", "LM Studio", 1234),
    )
}
_OLD_LABELS = {
    "Local llama-server (On-Demand · 0-GB Standby · :8190)", "Unsloth Studio (Vision · :8888 · Auto-Unload)", "Ollama Local (:11434 · Auto-Unload)",
}
SETTINGS_VERSION = 3
_OLD_CONTEXT = {1: 8192, 2: 16384}  # what the default was in the settings of that version


def _detect_default_workflow_path() -> str:
    env_wf = os.environ.get("CRAFTY_WORKFLOW_PATH", "").strip()
    if env_wf:
        return env_wf
    bundled = APP_DIR / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.6).json"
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
        "llm_model": "",
        "auto_unload_llm": True,
        "disable_thinking": True,
        "llm_max_tokens": 8192,
        "llama_server_path": os.environ.get("CRAFTY_LLAMA_SERVER", ""),
        "llama_model_dir": os.environ.get("CRAFTY_LLAMA_MODEL_DIR", ""),
        "llama_gguf_path": os.environ.get("CRAFTY_LLAMA_GGUF", ""),
        "llama_mmproj_path": os.environ.get("CRAFTY_LLAMA_MMPROJ", ""),
        "llama_template_path": os.environ.get("CRAFTY_LLAMA_TEMPLATE", ""),
        "llama_device": os.environ.get("CRAFTY_LLAMA_DEVICE", ""),
        "llama_extra_options": os.environ.get("CRAFTY_LLAMA_OPTIONS", ""),
        "cuda_lib_dir": os.environ.get("CRAFTY_CUDA_LIB_DIR", ""),
        "llama_port": int(os.environ.get("CRAFTY_LLAMA_PORT", "8190") or 8190),
        "llama_ctx_size": int(os.environ.get("CRAFTY_LLAMA_CTX") or llm_client.CONTEXT),
        "settings_version": SETTINGS_VERSION,
        "workflow_path": _detect_default_workflow_path(),
        "comfy_input_dir": _detect_default_input_dir(),
        "comfy_output_dir": _detect_default_output_dir(),
        "system_prompt": llm_engine.DEFAULT_SYSTEM_PROMPT,
        "start_with": "last",  # what the page opens after ComfyUI has started: the "last" scene, or a "new" one
        "last_scene_id": "",
    }


def _ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "frames").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "continuity").mkdir(parents=True, exist_ok=True)


def _read_json(path: Path, empty: Any) -> Any:
    """What was saved, or `empty` when nothing was. A file we cannot read is never treated as empty: the next save would erase it."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return empty
    except OSError as exc:
        raise StudioError(f"{path.name} cannot be read right now ({exc}). Try again.", 503) from exc
    except ValueError as exc:
        kept = _fresh_path(path.with_name(f"{path.stem}.damaged{path.suffix}"))
        os.replace(path, kept)
        print(f"[Showrunner] {path.name} is damaged ({exc}). It is kept as {kept.name}; the Studio starts with the defaults.")
        return empty


def load_config() -> dict[str, Any]:
    _ensure_dirs()
    cfg = _default_config()
    if CONFIG_PATH.is_file():
        try:
            saved = _read_json(CONFIG_PATH, {})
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
                            if cleaned.get("label") in _OLD_LABELS:
                                del cleaned["label"]
                            merged_presets.setdefault(k, {}).update(cleaned)
                cfg["llm_presets"] = merged_presets
                version = saved.get("settings_version", 1) if saved else SETTINGS_VERSION
                if saved.get("llama_ctx_size") == _OLD_CONTEXT.get(version, ""):  # nobody chose it
                    cfg["llama_ctx_size"] = _default_config()["llama_ctx_size"]
                if version == 1:
                    for part in (cfg, *merged_presets.values()):  # a made-up name that no server knows
                        if part.get("llm_model") == "local-vision-model":
                            part["llm_model"] = ""
                cfg["settings_version"] = SETTINGS_VERSION
        except StudioError:
            raise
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
    # Auto-upgrade unmodified legacy default system_prompt to the structured MiniMax H3 prompt
    if llm_engine.is_stale_default_system_prompt(cfg.get("system_prompt")):
        cfg["system_prompt"] = llm_engine.DEFAULT_SYSTEM_PROMPT
    return cfg


def public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The settings as the browser may see them: API keys stay on the server, only "is one saved" goes out."""
    out = json.loads(json.dumps(cfg))
    for part in (out, *(p for p in (out.get("llm_presets") or {}).values() if isinstance(p, dict))):
        part["llm_api_key_set"] = bool(part.pop("llm_api_key", ""))
    out["default_system_prompt"] = llm_engine.DEFAULT_SYSTEM_PROMPT
    return out


_CONNECTION = ("llm_url", "llm_model", "llm_api_key", "auto_unload_llm")


def _with_changes(cfg: dict[str, Any]) -> dict[str, Any]:
    """The settings with these changes, not saved yet. A connection brings its own address, model and API key along."""
    merged = load_config()
    cfg = {k: v for k, v in cfg.items() if k not in ("llm_api_key_set", "default_system_prompt", "settings_version")}
    # The Studio gets presets without their keys, so merge them back in instead of replacing them.
    for pid, preset in (cfg.pop("llm_presets", None) or {}).items():
        if isinstance(preset, dict):
            merged["llm_presets"].setdefault(pid, {}).update({k: v for k, v in preset.items() if k != "llm_api_key_set"})
    if cfg.get("active_preset") not in (None, merged.get("active_preset")):
        own = merged["llm_presets"].get(cfg["active_preset"]) or {}
        merged.update({key: own.get(key, "") for key in _CONNECTION}, auto_unload_llm=bool(own.get("auto_unload_llm", True)))
    host = lambda url: urllib.parse.urlsplit(url if "://" in str(url) else f"http://{url}").hostname  # noqa: E731
    if cfg.get("llm_url") and "llm_api_key" not in cfg and host(cfg["llm_url"]) != host(merged.get("llm_url") or ""):
        merged["llm_api_key"] = ""  # a key belongs to one service, and must not be shown to another
    merged.update(cfg)
    return merged


def save_config(cfg: dict[str, Any]) -> dict[str, Any]:
    _ensure_dirs()
    merged = _with_changes(cfg)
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
    _atomic_write_json(merged, CONFIG_PATH)
    return merged


def load_profiles() -> list[dict[str, Any]]:
    _ensure_dirs()
    saved = _read_json(PROFILES_PATH, [])
    return saved if isinstance(saved, list) else []


def save_profiles(profiles: list[dict[str, Any]]) -> None:
    _ensure_dirs()
    _atomic_write_json(profiles, PROFILES_PATH)


def _safe_scene_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_")[:60]
    return cleaned or f"scene_{int(time.time())}"


def scene_path(scene_id: str) -> Path:
    return SCENES_DIR / f"{_safe_scene_id(scene_id)}.json"


def _new_scene_id(name: str) -> str:
    """A readable id that can never land on another scene's file, however long or repeated the name is."""
    base = _safe_scene_id(name)[:40].strip("_") or "scene"
    return _fresh_path(SCENES_DIR / f"{base}_{int(time.time()) % 100000}.json").stem


_TAKE_DEFAULTS: dict[str, Any] = {
    "title": "", "transition": "continue", "duration": 6.0, "beat_goal": "", "prompt": "", "opening": "", "status": "planned",
    "selected": True, "video_path": "", "checkpoint_id": "", "frames": [], "qc": None, "error": "",
}


def _new_take(source: dict[str, Any] | None = None, **values: Any) -> dict[str, Any]:
    return {**json.loads(json.dumps(_TAKE_DEFAULTS)), **(source or {}), **values}


def _join(scene: dict[str, Any], takes: list[dict[str, Any]]) -> None:
    """Takes that go on from the last one do it the way that is set for the scene. Cuts and new shots stay."""
    was, now = ("continue", "bridge") if scene.get("joins") == "bridge" else ("bridge", "continue")
    for take in takes:
        for key in ("transition", "transition_wanted"):
            if take.get(key) == was:
                take[key] = now


def _renumber(scene: dict[str, Any]) -> bool:
    """Number takes 1..n and give each a stable uid, so edits still reach the right take after a move or delete."""
    changed, seen = False, set()
    for i, take in enumerate(scene.get("takes") or [], 1):
        uid = str(take.get("uid") or "")
        if not uid or uid in seen:
            uid = "t" + uuid.uuid4().hex[:10]
        seen.add(uid)
        transition = take.get("transition") or "continue"
        if i == 1 and transition != "new":
            take["transition_wanted"], transition = transition, "new"
        elif i > 1 and take.get("transition_wanted"):
            transition = take.pop("transition_wanted")
        if (take.get("uid"), take.get("index"), take.get("transition")) != (uid, i, transition):
            take.update(uid=uid, index=i, transition=transition)
            changed = True
    return changed


def _settle_interrupted_takes(scene: dict[str, Any]) -> bool:
    """A crash or restart can leave takes "rendering" for ever. Nothing is rendering them any more."""
    changed = False
    for take in scene.get("takes") or []:
        if take.get("status") in ("preparing", "rendering"):
            orchestrator.keep_draft(str(scene.get("id") or ""), take)
            take.pop("prompt_rendering", None)
            if take.get("video_path") and take.get("selected"):  # it closed before a new render was there: the accepted one still counts
                shot = next((h for h in reversed(take.get("history") or []) if h.get("video_path") == take["video_path"]), take)
                take.update(status="done", error="", seed=shot.get("seed"))
            elif take.get("video_path"):
                take.update(status="review", selected=False, error="ComfyUI closed before this take was reviewed. Check it, then accept it or shoot it again.")
            else:
                take.update(status="cancelled", error="ComfyUI closed before this take finished.")
            changed = True
    return changed


def load_scene(scene_id: str) -> dict[str, Any] | None:
    """Read one saved scene from disk."""
    p = scene_path(scene_id)
    if not p.is_file():
        return None
    try:
        sc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(sc, dict):
            raise ValueError("not a scene")
    except ValueError as exc:
        raise StudioError(f"The scene file {p.name} is damaged and cannot be opened. It is in data/scenes if you want to repair it.", 500) from exc
    sc["id"] = p.stem
    if llm_engine.is_stale_default_system_prompt(sc.get("system_prompt")):
        sc["system_prompt"] = llm_engine.DEFAULT_SYSTEM_PROMPT
    changed = [_renumber(sc), _set_refs(sc, *_refs(sc)), _settle_interrupted_takes(sc)]
    if any(changed):
        _atomic_write_json(sc, p)
    return sc


def current_scene(scene_id: str) -> dict[str, Any]:
    """The scene as it is right now. During a shoot that is the very object the shoot is using, so edits
    reach the takes still to come and nobody works from an out-of-date copy."""
    sid = _safe_scene_id(scene_id)
    scene = scene_runner.live_scene if scene_runner.is_shooting(sid) else load_scene(sid)
    if scene is None:
        raise StudioError("That scene no longer exists.", 404)
    return scene


def _refs(scene: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return scene.get("cast_items") or [], scene.get("refmods") or []


def _look_inside(refmod: dict[str, Any]) -> dict[str, Any]:
    """A RefMod with how many pictures, videos and sounds are in it, which says how many numbers it takes. When its file
    cannot be found, the scene goes by what it knew before, or every number after it would mean the next one along."""
    known = refmod.get("inside") if isinstance(refmod.get("inside"), dict) else {}
    known = {kind: known[kind] for kind in ("picture", "video", "audio") if isinstance(known.get(kind), int) and 0 <= known[kind] < 100}
    return {**refmod, "inside": refmod_contents(str(refmod.get("name") or "")) or known}


def _numbered_rows(cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cast, and after it each picture, video and sound inside the RefMods as a row of its own. Tags count them like that."""
    return [*cast, *(
        {"type": kind, "enabled": rm.get("enabled", True), **{key: value and f"{value}#{i}" for key, value in (("filename", rm.get("name")), ("label", rm.get("label")))}}
        for rm in refmods for kind, many in (rm.get("inside") or {}).items() for i in range(many)
    )]


def _moved_tags(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[tuple[str, int], int]:
    """Where the number of each tag goes when the references change, for example {("picture", 2): 1}. See _numbered_rows."""
    moved: dict[tuple[str, int], int] = {}
    for kind in ("picture", "video", "audio"):
        # Tags count what H3 gets. Rows without a file and rows that are switched off count on from there, so that
        # their number points at nobody else and comes back unharmed.
        old, new = (
            sorted(
                (c for c in cast if (c.get("type") if c.get("type") in ("video", "audio") else "picture") == kind),
                key=lambda c: (not c.get("enabled", True), not c.get("filename")),
            )
            for cast in (before, after)
        )
        left, free = list(range(1, len(old) + 1)), list(range(1, len(new) + 1))
        for alike in (("filename", "label"), ("filename",), ("label",)):
            for n in list(left):
                me = [old[n - 1].get(key) for key in alike]
                to = next((m for m in free if all(me) and [new[m - 1].get(key) for key in alike] == me), None)
                if to:
                    moved[kind, n] = to
                    left.remove(n)
                    free.remove(to)
        # A new row takes over from one that is gone, so a recast keeps the script.
        came = len(free) - len(left)
        left += range(len(old) + 1, len(old) + 1 + came)
        free += range(len(new) + 1, len(new) + 1 - came)
        moved.update({(kind, n): to for n, to in zip(left, free)})
    return moved


def _set_refs(scene: dict[str, Any], cast: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> bool:
    """Change the cast or the RefMods, and keep the tags in everything already written pointing at the same people.

    <Picture 2> means the second picture that is switched on. Without this, switching the first one off would hand
    its lines to the next, and you would only find out after the render. Says whether anything changed.
    """
    before = _refs(scene)
    scene["cast_items"], scene["refmods"] = [c for c in cast if isinstance(c, dict)], [_look_inside(r) for r in refmods if isinstance(r, dict)]
    takes = scene.get("takes") or []
    shots = [shot for take in takes for shot in (*(take.get("history") or []), take.get("draft") or {})]
    reviews = {id(shot["qc"]): shot["qc"] for shot in shots if shot.get("qc")}  # a draft and its Hi-Res pass share theirs
    followed = _follow_refs(before, _refs(scene), [scene, *takes, *shots, *reviews.values()])
    return followed or before != _refs(scene)


def _follow_refs(before: tuple[list, list], after: tuple[list, list], texts: list[dict[str, Any]]) -> bool:
    """Rewrite the tags in texts that were written for the references `before`, so they mean the same people in `after`.
    A <RefMod 1:Name>, as older scenes have them, becomes the numbers of what is inside it."""
    moved = _moved_tags(_numbered_rows(*before), _numbered_rows(*after))

    def follow(kind: str, numbers: list[int], label: str | None) -> str | None:
        to = [moved.get((kind, n), n) for n in numbers]
        return None if to == numbers else write_tag(kind, to, label)

    changed = False
    for text in texts:
        for key in ("brief", "beat_goal", "prompt", "prompt_before_refine", "prompt_rendering", "fix_prompt"):
            if text.get(key):
                new = name_refmods_by_number(change_tags(str(text[key]), follow), *after)
                changed, text[key] = changed or new != text[key], new
    return changed


def _refuse_while_shooting(scene: dict[str, Any], what: str) -> None:
    if scene_runner.is_shooting(scene["id"]):
        raise StudioError(f"This scene is being shot. Stop the shoot before you {what}.", 409)


def _find_take(scene: dict[str, Any], key: str) -> dict[str, Any]:
    """Look a take up by its uid, or by its number."""
    for take in scene.get("takes") or []:
        if key in (take.get("uid"), str(take.get("index"))):
            return take
    raise StudioError(f"Take {key} is no longer in this scene.", 404)


def save_scene(scene: dict[str, Any]) -> dict[str, Any]:
    _ensure_dirs()
    scene["updated_at"] = time.time()
    _atomic_write_json(scene, scene_path(scene["id"]))
    status = scene_runner.status  # windows in another browser only learn of a change from here
    if status["scene_id"] == scene["id"] or not (status["running"] or status["phase"] == "review"):
        status.update(scene_id=scene["id"], scene_updated_at=scene["updated_at"])
    return scene


def list_scenes() -> list[dict[str, Any]]:
    _ensure_dirs()
    out = []
    for p in sorted(SCENES_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            takes = s.get("takes") or []
            frames = [f.get("path") for t in takes for f in (t.get("frames") or [])]
            out.append({
                "id": p.stem,
                "name": s.get("name") or p.stem,
                "num_takes": len(takes),
                "done_takes": sum(1 for t in takes if t.get("status") == "done"),
                "poster": next((f for f in frames if f and os.path.isfile(f)), ""),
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

_open_scene = ""  # since ComfyUI was started


def _remember_scene(sid: str) -> None:
    global _open_scene
    _open_scene = sid
    if load_config().get("last_scene_id") != sid:
        save_config({"last_scene_id": sid})


async def handle_get_config(_request: web.Request) -> web.Response:
    cfg = load_config()
    first = _open_scene or (cfg["last_scene_id"] if cfg["start_with"] != "new" else "")
    return web.json_response({**public_config(cfg), "open_scene": first if first and scene_path(first).is_file() else ""})


async def handle_save_config(request: web.Request) -> web.Response:
    return web.json_response(public_config(save_config(await _body(request))))


async def handle_switch_preset(request: web.Request) -> web.Response:
    pid = (await _body(request)).get("preset_id") or ""
    if pid not in load_config()["llm_presets"]:
        raise StudioError(f"There is no connection called {pid}.")
    return web.json_response(public_config(save_config({"active_preset": pid})))


async def handle_remove_preset(request: web.Request) -> web.Response:
    """Forget a connection you added, with its API key."""
    pid, cfg = request.query.get("id") or "", load_config()
    if pid in DEFAULT_PRESETS:
        raise StudioError("This connection comes with Showrunner and cannot be removed.")
    if cfg.get("active_preset") == pid:
        cfg = save_config({"active_preset": "local_llama"})
    cfg["llm_presets"].pop(pid, None)
    _atomic_write_json(cfg, CONFIG_PATH)
    return web.json_response(public_config(cfg))


async def handle_llm_models(request: web.Request) -> web.Response:
    """What is on a server, before its settings are saved. Loads nothing."""
    cfg = _with_changes(await _body(request))
    try:
        return web.json_response(await asyncio.to_thread(llm_client.status, cfg))
    except llm_client.PROBLEMS as exc:
        return web.json_response({"ok": False, "models": [], "error": llm_client.in_words(exc)})


async def handle_llm_test(request: web.Request) -> web.Response:
    """Load the model, show it a picture, and say what it can do. With the settings as they are in the dialog."""
    cfg = _with_changes(await _body(request))
    async with scene_runner.llm_job("test", shares_gpu=bool(cfg.get("auto_unload_llm", True)), config=cfg):
        try:
            return web.json_response({"ok": True, **await scene_runner.wait_unless_stopped(llm_client.check, stop_event=scene_runner.llm_stop_event, config=cfg)})
        except llm_client.PROBLEMS as exc:
            return web.json_response({"ok": False, "error": llm_client.in_words(exc)})
        finally:
            if cfg.get("auto_unload_llm", True):
                await asyncio.to_thread(llm_client.unload, cfg)


def _comfy_memory(comfy_url: str) -> dict[str, Any]:
    """RAM and VRAM as ComfyUI sees them. An OSError means that it does not answer."""
    with urllib.request.urlopen(comfy_url.rstrip("/") + "/system_stats", timeout=3) as r:
        stats = json.load(r)
    gpu = (stats.get("devices") or [{}])[0]
    ram = stats.get("system") or {}
    return {**_pick(ram, ("ram_total", "ram_free")), **_pick(gpu, ("vram_total", "vram_free"))}


async def handle_health(_request: web.Request) -> web.Response:
    cfg = load_config()
    comfy_ok = False
    memory: dict[str, Any] = {}
    try:
        memory = await asyncio.to_thread(_comfy_memory, cfg["comfy_url"])
        comfy_ok = True
    except Exception:
        comfy_ok = False

    llm: dict[str, Any] = {"ok": False, "standby": False, "models": []}
    try:
        llm = await asyncio.to_thread(llm_client.status, cfg)
    except Exception as exc:
        llm["error"] = str(exc)
    loaded = next((m["id"] for m in llm["models"] if m.get("loaded")), "")

    return web.json_response({
        "comfy_ok": comfy_ok,
        "llm_ok": llm["ok"],
        "llm_standby": llm["standby"],
        "llm_models": [m["id"] for m in llm["models"]],
        "llm_model": cfg.get("llm_model") or loaded or (llm["models"][0]["id"] if len(llm["models"]) == 1 else ""),
        "llm_error": llm.get("error", ""),
        "memory": memory,
        "workflow_exists": bool(cfg.get("workflow_path") and os.path.isfile(cfg["workflow_path"])),
        "faces": face_check.missing(orchestrator.face_models(cfg)),
    })


async def handle_status(_request: web.Request) -> web.Response:
    return web.json_response({**scene_runner.status, "now": time.time()})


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
    items = await asyncio.to_thread(
        orchestrator.fetch_available_refmods_detailed, cfg["comfy_url"], cfg.get("comfy_input_dir")
    )
    return web.json_response({"refmods": [it["name"] for it in items], "items": items})


async def handle_unload_llm(_request: web.Request) -> web.Response:
    cfg = load_config()
    ok, msg = await asyncio.to_thread(llm_client.unload, cfg)
    return web.json_response({"ok": ok, "message": msg})


async def handle_get_profiles(_request: web.Request) -> web.Response:
    return web.json_response({"profiles": load_profiles()})


async def handle_save_profile(request: web.Request) -> web.Response:
    body = await _body(request)
    profiles = load_profiles()
    name = (body.get("name") or "").strip()
    if not name:
        raise StudioError("Give the cast preset a name.")
    profiles = [p for p in profiles if p.get("name") != name]
    profiles.insert(0, {
        "name": name,
        "cast_items": body.get("cast_items") or [],
        "refmods": body.get("refmods") or [],
    })
    save_profiles(profiles)
    return web.json_response({"profiles": profiles})


async def handle_delete_profile(request: web.Request) -> web.Response:
    name = request.query.get("name", "")
    profiles = [p for p in load_profiles() if p.get("name") != name]
    save_profiles(profiles)
    return web.json_response({"profiles": profiles})


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
_INPUT_MEDIA_EXTS = _IMAGE_EXTS | _VIDEO_EXTS | _AUDIO_EXTS


def _classify_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _AUDIO_EXTS:
        return "audio"
    return "image"


def _probe_media_meta(path: Path, media_type: str | None = None) -> dict[str, Any]:
    """Size, length and token cost of a picture, video or sound."""
    kind = media_type or _classify_media_type(path)
    w, h, seconds, _sound = media_facts(path, kind)
    cost = ref_tokens({"type": kind, "abs_path": str(path)})
    return {
        "type": kind, "width": w, "height": h, "seconds": round(seconds, 2), "frames": round(seconds * 24) if kind == "video" else 0,
        **{key: cost[key] for key in ("vae_tokens", "vl_tokens", "h3_tokens")},
    }


def _scan_media(folder: str, kinds: set[str] = _INPUT_MEDIA_EXTS, levels: int = 1, most: int = 3000) -> list[dict[str, Any]]:
    """The media files in a folder and `levels` of folders in it, newest first."""
    found: list[dict[str, Any]] = []

    def look(path: str, inside: str, levels: int) -> None:
        with contextlib.suppress(OSError), os.scandir(path) as entries:
            for entry in entries:
                with contextlib.suppress(OSError):
                    name = inside + entry.name
                    if entry.is_dir():
                        if levels and not entry.name.startswith(".") and entry.name != "__pycache__":
                            look(entry.path, name + "/", levels - 1)
                    elif os.path.splitext(name)[1].lower() in kinds:
                        st = entry.stat()
                        found.append({
                            "filename": name, "abs_path": os.path.abspath(entry.path), "type": _classify_media_type(Path(name)),
                            "size_kb": round(st.st_size / 1024, 1), "changed": st.st_mtime,
                        })

    if folder:
        look(folder, "", levels)
    return sorted(found, key=lambda f: f["changed"], reverse=True)[:most]


async def handle_input_files(request: web.Request) -> web.Response:
    """What is in ComfyUI's input folder, or with ?folder=output the videos in its output folder (&type=image: the pictures)."""
    cfg = load_config()
    if request.query.get("folder") == "output":
        kinds = _IMAGE_EXTS if request.query.get("type") == "image" else _VIDEO_EXTS
        return web.json_response({"files": await asyncio.to_thread(_scan_media, cfg["comfy_output_dir"], kinds, 4)})
    return web.json_response({"files": await asyncio.to_thread(_scan_media, cfg["comfy_input_dir"])})


def _may_show(raw: str, cfg: dict[str, Any], other_renders: bool = False) -> Path | None:
    """A file the page may play: review frames, our own renders and ComfyUI's input folder. With `other_renders`, the rest
    of the output folder as well: to pick a clip from there, the page gets its name and a small picture."""
    path, output = Path(raw).resolve() if raw else None, Path(cfg["comfy_output_dir"])
    roots = (DATA_DIR / "frames", output if other_renders else output / "Crafty", Path(cfg["comfy_input_dir"]))
    return path if path and path.is_file() and any(_is_inside(path, root) for root in roots) else None


_thumb_workers = concurrent.futures.ThreadPoolExecutor(2, "crafty-thumb")  # a wall of files must not keep a render waiting


@functools.lru_cache(maxsize=256)
def _thumbnail(path: str, _changed: float, side: int) -> bytes:
    """A small JPEG of a picture, or of a video a second after it starts."""
    if _classify_media_type(Path(path)) == "video":
        import av

        with av.open(path) as video:
            seconds = float(video.duration or 0) / 1e6
            if seconds > 0.5:
                video.seek(int(min(1.0, seconds / 2) * 1e6))
            frame = next(video.decode(video=0))
            scale = side / max(frame.width, frame.height)
            size = {"width": max(2, round(frame.width * scale)), "height": max(2, round(frame.height * scale))} if scale < 1 else {}
            im = Image.fromarray(frame.to_ndarray(format="rgb24", **size)).rotate(getattr(frame, "rotation", 0) or 0, expand=True)
    else:
        im = Image.open(path)
        im.draft("RGB", (side * 2, side * 2))  # a JPEG can be read smaller right away
        im = ImageOps.exif_transpose(im)
        im.thumbnail((side, side))
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (96, 96, 96, 255)), im)
    out = pyio.BytesIO()
    im.convert("RGB").save(out, "JPEG", quality=78)
    return out.getvalue()


async def handle_thumb(request: web.Request) -> web.Response:
    """A picture of about 10 KB for the file lists, so that they never load the files themselves."""
    path = _may_show(request.query.get("path", ""), load_config(), other_renders=True)
    if path is None:
        return web.Response(status=403)
    side = max(64, min(512, int(request.query.get("size") or 240)))
    try:
        data = await asyncio.get_running_loop().run_in_executor(_thumb_workers, _thumbnail, str(path), path.stat().st_mtime, side)
    except Exception:  # half written, damaged, or something the reader does not know
        return web.Response(status=404)
    # With ?v=<time of the last change> the browser may keep its copy. Without, it asks again: the file may be gone or another one.
    keep = "private, max-age=604800" if request.query.get("v") else "no-cache"
    return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": keep})


async def handle_probe_input(request: web.Request) -> web.Response:
    body = await _body(request)
    raw_name = str(body.get("filename") or "").replace("\\", "/").strip().lstrip("/")
    if not raw_name:
        raise StudioError("filename is required")
    cfg = load_config()
    in_root = Path(cfg["comfy_input_dir"]).resolve()
    cand = (in_root / raw_name).resolve()
    if not _is_inside(cand, in_root):
        raise StudioError("That file is outside ComfyUI's input folder.", 403)
    if not cand.is_file():
        raise StudioError(f"{raw_name} is no longer in ComfyUI's input folder.", 404)

    rel = cand.relative_to(in_root).as_posix()
    meta = await asyncio.to_thread(_probe_media_meta, cand)
    return web.json_response({
        "filename": rel,
        "abs_path": str(cand),
        **meta,
    })


async def handle_upload_ref(request: web.Request) -> web.Response:
    cfg = load_config()
    # Default 0 = keep full original pixels on disk so per-ref non-destructive shrink can always scale back up!
    cap_px = int(request.query.get("cap_short_edge", "0") or 0)
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        raise StudioError("No file was uploaded.")
    raw_name = os.path.basename(field.filename or f"ref_{int(time.time())}.png")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name)
    if Path(safe_name).suffix.lower() not in _INPUT_MEDIA_EXTS:
        raise StudioError(f"{raw_name} is not a picture, video or audio file ComfyUI can use here.")
    sub_dir = Path(cfg["comfy_input_dir"]) / "ShowrunnerRefs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    part = sub_dir / f".upload-{uuid.uuid4().hex}{Path(safe_name).suffix.lower()}"
    try:
        with open(part, "wb") as f:
            while chunk := await field.read_chunk():
                f.write(chunk)
        dst = sub_dir / safe_name
        if dst.exists() and not await asyncio.to_thread(filecmp.cmp, part, dst, False):
            # Two different people called hero.png: keep both. Other scenes may still use the first one.
            dst = _fresh_path(dst)
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)
    capped = False
    if dst.suffix.lower() in _IMAGE_EXTS and cap_px > 0:
        _, _, capped = await asyncio.to_thread(_cap_image_short_edge, dst, cap_px)
    meta = await asyncio.to_thread(_probe_media_meta, dst)
    return web.json_response({
        "filename": f"ShowrunnerRefs/{dst.name}",
        "abs_path": str(dst),
        "capped": capped,
        **meta,
    })


async def handle_cap_ref(request: web.Request) -> web.Response:
    body = await _body(request)
    cap_px = int(body.get("cap_short_edge", 1024))
    in_root = Path(load_config()["comfy_input_dir"]).resolve()
    p = Path(body.get("abs_path") or "").resolve()
    if not any(_is_inside(p, in_root / d) for d in ("ShowrunnerRefs", "AutoDirectorRefs")) or not p.is_file():
        raise StudioError("Ref file not found in ShowrunnerRefs", 404)
    _, _, capped = await asyncio.to_thread(_cap_image_short_edge, p, cap_px)
    meta = await asyncio.to_thread(_probe_media_meta, p, "image")
    return web.json_response({"ok": True, "capped": capped, **meta})


def _own_workflow(sid: str) -> Path:
    return DATA_DIR / "workflows" / f"{_safe_scene_id(sid)}.json"


def scene_workflow(sid: str, cfg: dict[str, Any]) -> Path:
    """The workflow a scene is shot with: the one copied from the canvas for it, or else the file from the settings."""
    own = _own_workflow(sid) if sid else None
    return own if own and own.is_file() else Path(cfg["workflow_path"])


def _scene_workflow_parts(sid: str, cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        return compiler.workflow_parts(compiler.read_workflow(scene_workflow(sid, cfg)))
    except Exception:  # there is none, or it cannot be read. "Check workflow" says why.
        return compiler.workflow_parts({})


def _installed(cfg: dict[str, Any], node: str, field: str) -> list[str]:
    """The files that ComfyUI offers in this field of a node."""
    try:
        return [name for name in compiler.fetch_object_info(cfg["comfy_url"], node)[node]["input"]["required"][field][0] if name != "None"]
    except Exception:
        return []


def _engine_choices(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Live sampler and scheduler lists from ComfyUI's CraftyH3SamplerEngine (with KSampler fallback)."""
    try:
        req = compiler.fetch_object_info(cfg["comfy_url"], "CraftyH3SamplerEngine")["CraftyH3SamplerEngine"]["input"]["required"]
        samplers = [str(x) for x in req["sampler_name"][0]] if isinstance(req.get("sampler_name", [None])[0], list) else []
        schedulers = [str(x) for x in req["scheduler"][0]] if isinstance(req.get("scheduler", [None])[0], list) else []
        return samplers, schedulers
    except Exception:
        return _installed(cfg, "KSamplerSelect", "sampler_name"), _installed(cfg, "BasicScheduler", "scheduler")


async def handle_scene_loras(request: web.Request) -> web.Response:
    """The LoRAs and model files that a scene is shot with, and the LoRAs, checkpoints, encoders, samplers and schedulers that ComfyUI has."""
    scene, cfg = current_scene(request.match_info["id"]), load_config()
    parts, installed, models, encoders, (samplers, schedulers) = await asyncio.gather(
        asyncio.to_thread(_scene_workflow_parts, scene["id"], cfg),
        asyncio.to_thread(_installed, cfg, "CraftyLoraStacker", "lora_1"), asyncio.to_thread(_installed, cfg, "UNETLoader", "unet_name"),
        asyncio.to_thread(_installed, cfg, "CraftyTextEncoderLoader", "clip_name"),
        asyncio.to_thread(_engine_choices, cfg),
    )
    from_canvas = _own_workflow(scene["id"]).is_file()
    return web.json_response({
        **parts, "installed": installed, "models": models, "encoders": encoders, "samplers": samplers, "schedulers": schedulers,
        "from_canvas": from_canvas, "file": "" if from_canvas else Path(cfg["workflow_path"]).name,
    })


async def handle_scene_workflow(request: web.Request) -> web.Response:
    """Shoot this scene with the workflow on the canvas ({"workflow": an API prompt}), or with the file again (null)."""
    workflow = (await _body(request)).get("workflow")
    scene = current_scene(request.match_info["id"])
    _refuse_while_shooting(scene, "change its workflow")
    if workflow is None:
        _own_workflow(scene["id"]).unlink(missing_ok=True)
    else:
        nodes = workflow.values() if isinstance(workflow, dict) else []
        if not any(isinstance(n, dict) and n.get("class_type") == "CraftyShowrunnerDirector" for n in nodes):
            raise StudioError("There is no Crafty Showrunner Director in that workflow. Open workflow 01 and try again.")
        _own_workflow(scene["id"]).parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(_atomic_write_json, workflow, _own_workflow(scene["id"]))
        scene = current_scene(scene["id"])  # that took a moment, and you may have typed meanwhile
    scene.update(model="", text_encoder="", loras=None)  # they come with the workflow
    return web.json_response(save_scene(scene))


async def handle_token_estimate(request: web.Request) -> web.Response:
    body = await _body(request)
    adapter_name = str(body.get("model_adapter") or "minimax_h3")
    parts = await asyncio.to_thread(_scene_workflow_parts, str(body.get("scene_id") or ""), load_config())
    w, h = (int(body.get(key) or own) for key, own in zip(("width", "height"), parts["canvas"]))
    dur = float(body.get("duration") or 6.0)
    overlap_frames = int(body.get("overlap_frames") or 0) if body.get("overlap_anchor") == "guide" else 0  # in place it is free
    ref_image_size = str(body.get("ref_image_size") or "match").lower()
    cast_items = body.get("cast_items") or []
    refmods = body.get("refmods") or []
    adapter = get_adapter(adapter_name)
    platos_key = not speaks_h3(body["text_encoder"]) if body.get("text_encoder") else parts["platos_key"]
    seen = {"sees": encoder_view(parts["reference_size"], platos_key)} if adapter_name == "minimax_h3" else {}
    res = await asyncio.to_thread(
        adapter.estimate_tokens, w, h, dur, cast_items, refmods, overlap_frames, ref_image_size, **seen
    )

    # What each take will really cost: takes differ in length, and most mention only some of the references.
    cast_items, refmods = (
        [{**ref, "cost": tokens} for ref, tokens in zip(refs, res.get(key) or [0] * len(refs))]
        for refs, key in ((cast_items, "per_item_tokens"), (refmods, "per_refmod_tokens"))
    )
    smart = bool(body.get("smart_ref_filter", True))
    # The first frame of a chain is one more picture of the size of the canvas
    chain_picture = ref_tokens({"width": w, "height": h}, 0, w, h, **seen)["h3_tokens"] if seen else 0
    per_take: dict[str, Any] = {}
    for i, take in enumerate(body.get("takes") or []):
        if smart:
            _, *kept, _ = filter_and_remap_refs_for_prompt(str(take.get("prompt") or ""), cast_items, refmods)
        else:
            kept = [[r for r in refs if r.get("enabled", True)] for refs in (cast_items, refmods)]
        sent, goes_on = [*kept[0], *kept[1]], bool(i) and take.get("transition") == "continue"
        overlap = overlap_frames if goes_on else 0
        alone = adapter.estimate_tokens(w, h, float(take.get("duration") or dur), [], [], overlap, ref_image_size)
        total = alone["total_tokens"] + sum(ref["cost"] for ref in sent)
        if take.get("opening") and take.get("transition") != "continue":  # pinned, as a reference, and in the text encoder
            total += 3 * (w // 32) * (h // 32)
        if goes_on and body.get("chain_picture") and sum(len(n.get("picture", ())) for _, n in number_references(*kept)) < MOST_PICTURES:
            total += chain_picture
        per_take[str(take.get("uid") or i + 1)] = {"total_tokens": total, "refs_sent": len(sent), **token_load(total)}
    return web.json_response({**res, "chain_picture_tokens": chain_picture, "per_take": per_take})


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
        if _is_inside(c, in_root) and c.is_file():
            cand = c
    if cand is None and raw_path:
        c = Path(raw_path).resolve()
        if c.is_file() and any(_is_inside(c, root) for root in (in_root, out_root)):
            cand = c
    if cand is None:
        raise StudioError("Reference image not found", 404)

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


def _resolve_cast(items: Any, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Cast rows from the canvas, with a full path filled in wherever the file is in ComfyUI's input folder."""
    in_root = Path(cfg["comfy_input_dir"]).resolve()
    out: list[dict[str, Any]] = []
    for ci in items or []:
        if not isinstance(ci, dict) or not ci.get("filename"):
            continue
        item = dict(ci)
        if not item.get("abs_path") or not os.path.isfile(str(item.get("abs_path"))):
            cand = (in_root / str(item["filename"]).replace("\\", "/").lstrip("/")).resolve()
            if cand.is_file():
                item["abs_path"] = str(cand)
        out.append(item)
    return out


async def handle_sync_canvas(request: web.Request) -> web.Response:
    """Sync the live CraftyShowrunnerDirector canvas node into a Full Studio scene so opening Studio
    immediately carries over cast refs, RefMods, prompt, resolution, duration, and continuity."""
    body = await _body(request)
    cfg = load_config()

    raw_sid = str(body.get("session_id") or "").strip()
    sid = _safe_scene_id(raw_sid) if raw_sid and raw_sid != "default" else "canvas_sync"
    if sid != "canvas_sync" and not scene_path(sid).is_file():
        sid = "canvas_sync"
    if scene_runner.is_shooting(sid):
        # Opening the Studio to watch a shoot must not change what is being shot.
        scene = current_scene(sid)
        return web.json_response({"ok": True, "scene_id": sid, "scene": scene, "shooting": True})
    scene = load_scene(sid)

    cast_out = _resolve_cast(body.get("cast_items"), cfg)
    refmods_out = [dict(r) for r in (body.get("refmods") or []) if isinstance(r, dict) and r.get("name")]
    prompt_txt = str(body.get("prompt") or "").strip()
    width = int(body.get("width") or 1376)
    height = int(body.get("height") or 768)
    dur = float(body.get("duration") or 6.0)
    ov = int(body.get("overlap_frames") or 22)
    eng_ov = body.get("engine_overrides") if isinstance(body.get("engine_overrides"), dict) else None

    kept_cast = False
    if scene is None:
        scene = _new_scene(
            sid, "Canvas Director Sync", cfg, brief=prompt_txt, num_takes=4, default_duration=dur, overlap_frames=ov,
            width_override=width, height_override=height, engine_overrides=eng_ov or {}, cast_items=cast_out, refmods=refmods_out,
        )
    else:
        # A canvas with nothing attached must not wipe a cast that was built here in the Studio.
        kept_cast = not cast_out and not refmods_out and bool(scene.get("cast_items") or scene.get("refmods"))
        if not kept_cast:
            # The node has no place for notes, so what was written here stays.
            known = {c.get("filename") or c.get("name"): c for c in (*(scene.get("cast_items") or []), *(scene.get("refmods") or []))}
            for item in (*cast_out, *refmods_out):
                for key in ("notes", "cap_short_edge"):
                    was = known.get(item.get("filename") or item["name"], {})
                    if key not in item and key in was:
                        item[key] = was[key]
            _set_refs(scene, cast_out, refmods_out)
        if prompt_txt:
            scene["brief"] = prompt_txt
        scene.update(width_override=width, height_override=height, default_duration=dur, overlap_frames=ov, use_workflow_refs=False)
        if eng_ov is not None:
            scene["engine_overrides"] = eng_ov

    _set_refs(scene, *_refs(scene))
    save_scene(scene)
    return web.json_response({"ok": True, "scene_id": scene["id"], "scene": scene, "kept_cast": kept_cast})


# ── Scenes ──────────────────────────────────────────────────────────────────

_SCENE_SETTINGS = (
    "name", "brief", "system_prompt", "num_takes", "default_duration", "overlap_frames", "auto_qc",
    "auto_refine_continuity", "check_faces", "fix_faces", "max_retries", "variations_per_take", "continue_on_review",
    "use_workflow_refs", "smart_ref_filter", "keep_models_in_ram",
    "width_override", "height_override", "engine_overrides", "cast_items", "refmods", "model", "text_encoder", "loras", "overlap_anchor", "joins", "bridge_frames", "chain_picture",
)


def _new_scene(sid: str, name: str, cfg: dict[str, Any], **values: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "id": sid,
        "name": name,
        "brief": "",
        "system_prompt": cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
        "num_takes": 6,
        "default_duration": 6.0,
        "overlap_frames": 22,
        "overlap_anchor": "in_place",
        "joins": "overlap",  # how a take goes on from the last one: "overlap", or "bridge" for a short clip in between
        "bridge_frames": 39,
        "chain_picture": False,  # show H3 the first frame of a chain in every take that goes on from it
        "model": "",  # a checkpoint, or "" for the one in the workflow
        "text_encoder": "",  # the same
        "loras": None,
        "auto_qc": True,
        "auto_refine_continuity": True,
        "check_faces": True,
        "fix_faces": False,  # draw the small faces again when a take is finished
        "max_retries": 1,
        "variations_per_take": 1,
        "continue_on_review": False,
        "use_workflow_refs": False,
        "smart_ref_filter": True,
        "keep_models_in_ram": False,
        "width_override": None,
        "height_override": None,
        "engine_overrides": {},
        "cast_items": [],
        "refmods": [],
        "takes": [],
        "stitched_path": "",
        "stitched_60fps_path": "",
        "stitched_from": [],
        "created_at": time.time(),
    }
    scene.update({k: v for k, v in values.items() if v is not None})
    return scene


async def handle_list_scenes(_request: web.Request) -> web.Response:
    return web.json_response({"scenes": list_scenes()})


async def handle_create_scene(request: web.Request) -> web.Response:
    body = await _body(request)
    name = str(body.get("name") or "").strip() or "New Scene"
    settings = {k: body[k] for k in _SCENE_SETTINGS if k in body and k != "name"}
    scene = _new_scene(_new_scene_id(name), name, load_config(), **settings)
    _set_refs(scene, *_refs(scene))
    return web.json_response(save_scene(scene))


async def handle_get_scene(request: web.Request) -> web.Response:
    scene = current_scene(request.match_info["id"])
    if request.query.get("opened"):
        _remember_scene(scene["id"])
    return web.json_response(scene)


async def handle_update_scene(request: web.Request) -> web.Response:
    """Change any part of a scene. Send only what changed: everything else is left exactly as it is."""
    body = await _body(request)
    scene = current_scene(request.match_info["id"])
    body.pop("id", None)
    takes = body.pop("takes", None)
    # A whole scene comes with prompts that already fit its cast
    cast, refmods = (body.pop(key, None) if takes is None else None for key in ("cast_items", "refmods"))
    if scene_runner.is_shooting(scene["id"]):
        scene.update({k: v for k, v in body.items() if k in _SCENE_SETTINGS})
        # Whoever sent a whole scene mid-shoot has an old copy of the takes. Accept their text for takes
        # that are still to come, and ignore the rest, so finished renders cannot be wiped.
        for old in takes or []:
            with contextlib.suppress(StudioError):
                take = _find_take(scene, str(old.get("uid") or old.get("index")))
                if take.get("status") in ("planned", "cancelled", "error"):
                    take.update({k: old[k] for k in ("title", "transition", "duration", "beat_goal", "prompt") if k in old})
    else:
        scene.update(body)
        if takes is not None:
            scene["takes"] = [_new_take(t) for t in takes if isinstance(t, dict)]
            _renumber(scene)
    if "joins" in body:
        _join(scene, scene.get("takes") or [])
    had = _refs(scene)
    _set_refs(scene, had[0] if cast is None else cast, had[1] if refmods is None else refmods)
    return web.json_response(save_scene(scene))


async def handle_delete_scene(request: web.Request) -> web.Response:
    """Remove a scene and its review thumbnails. Rendered videos stay in ComfyUI's output folder."""
    sid = _safe_scene_id(request.match_info["id"])
    if scene_runner.is_shooting(sid):
        raise StudioError("This scene is being shot. Stop the shoot before you delete it.", 409)
    scene_path(sid).unlink(missing_ok=True)
    _own_workflow(sid).unlink(missing_ok=True)
    await asyncio.to_thread(shutil.rmtree, DATA_DIR / "frames" / sid, True)
    return web.json_response({"ok": True})


# ── Sharing ─────────────────────────────────────────────────────────────────

# Allow-lists, so a field added later stays private until somebody decides otherwise.
_SHARED_SCENE = (
    "name", "brief", "num_takes", "default_duration", "overlap_frames", "auto_qc", "auto_refine_continuity",
    "check_faces", "fix_faces", "max_retries", "smart_ref_filter", "width_override", "height_override", "joins", "bridge_frames", "chain_picture",
)
_SHARED_TAKE = ("title", "transition", "duration", "beat_goal", "prompt")
_SHARED_CAST = ("type", "label", "notes", "cap_short_edge", "enabled")
_SHARED_REFMOD = ("label", "notes", "strength", "enabled", "inside")


def _pick(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: source[k] for k in keys if k in source}


def shareable_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """The idea of a scene without its owner: no paths, file names, model names, renders, seeds or ids."""
    out = _pick(scene, _SHARED_SCENE)
    prompt = scene.get("system_prompt")
    if prompt and prompt != llm_engine.DEFAULT_SYSTEM_PROMPT:
        out["system_prompt"] = prompt
    out["engine_overrides"] = {
        k: v for k, v in (scene.get("engine_overrides") or {}).items()
        if k != "regen_refiner_lora" and (isinstance(v, (bool, int, float)) or not re.search(r"[\\/]|\.\w{2,}$", str(v)))
    }
    out["cast_items"] = [_pick(c, _SHARED_CAST) for c in scene.get("cast_items") or []]
    out["refmods"] = [_pick(r, _SHARED_REFMOD) for r in scene.get("refmods") or []]
    out["takes"] = [_pick(t, _SHARED_TAKE) for t in scene.get("takes") or []]
    # The Studio names a new reference after its file, and so its close-up and its voice. The LLM repeats that name in tags.
    def plain(name: Any) -> str:  # an upload is stored like this, so its file and its label differ
        return re.sub(r"[^a-z0-9._-]+", "_", str(name or "").lower())

    neutral: dict[str, str] = {}
    for group, key, word in (("cast_items", "filename", "Reference"), ("refmods", "name", "RefMod")):
        for n, (item, source) in enumerate(zip(out[group], scene.get(group) or []), 1):
            file = plain(str(source.get(key) or "").replace("\\", "/").rsplit("/", 1)[-1])
            stem = Path(file).stem
            called = {file, stem, re.sub(r"(_face)?(_\d+)?$", "", stem)} - {""}
            for name in called:
                neutral.setdefault(name, f"{word} {n}")
            if plain(item.get("label")) in called:
                item["label"] = neutral[plain(item["label"])]
    for item in out["cast_items"]:
        name, voice, _ = str(item.get("label") or "").partition("’s voice")
        if voice:
            item["label"] = neutral.get(plain(name), name) + voice
    for text in (out, *out["takes"]):
        for key in ("brief", "beat_goal", "prompt"):
            if text.get(key):
                text[key] = re.sub(r"(<\s*\w+(?:\s+[\d\s-]+)?\s*:\s*)([^>]*?)(\s*>)", lambda m: m[1] + neutral.get(plain(m[2]), m[2]) + m[3], text[key])
    return out


async def handle_export_scene(request: web.Request) -> web.Response:
    scene = current_scene(request.match_info["id"])
    mode = "backup" if request.query.get("mode") == "backup" else "share"
    return web.json_response({"crafty_scene": 1, "mode": mode, "scene": scene if mode == "backup" else shareable_scene(scene)})


def _fitting(source: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """The fields of a file someone sent you, without the ones that hold another kind of value than they should."""
    def fits(key: str, value: Any, default: Any) -> bool:
        if default is None and not isinstance(value, list):
            return isinstance(value, (int, float, dict))
        if isinstance(default, (int, float)):
            return isinstance(value, (int, float))
        if default is None or isinstance(default, list):
            return isinstance(value, list) and all(isinstance(item, str if key == "stitched_from" else dict) for item in value)
        return isinstance(value, type(default))

    return {k: v for k, v in source.items() if v is not None and (k not in defaults or fits(k, v, defaults[k]))}


async def handle_import_scene(request: web.Request) -> web.Response:
    """Open an exported scene as a new one. Also reads the plain scene files older Studios exported."""
    body = await _body(request)
    source = body.get("scene") if isinstance(body.get("scene"), dict) else body
    if not isinstance(source.get("takes"), list) and "brief" not in source:
        raise StudioError("That file is not a Crafty scene.")
    name = str(source.get("name") or "").strip() or "Imported scene"
    # Restoring a backup under its old id keeps continuity checkpoints working, but never replaces a scene.
    old_id = _safe_scene_id(str(source.get("id") or "")) if source.get("id") else ""
    sid = old_id if old_id and not scene_path(old_id).exists() else _new_scene_id(name)
    scene = _new_scene(sid, name, load_config())
    scene.update(_fitting({k: v for k, v in source.items() if k not in ("id", "name", "takes")}, scene))
    scene["takes"] = [_new_take(_fitting(t, {**_TAKE_DEFAULTS, "history": [], "stills": [], "loras": {}, "draft": {}})) for t in source.get("takes") or [] if isinstance(t, dict)]
    _renumber(scene)
    _set_refs(scene, *_refs(scene))
    _settle_interrupted_takes(scene)
    return web.json_response(save_scene(scene))


# ── Takes ───────────────────────────────────────────────────────────────────

_DRAFT_FIELDS = {"started_at": 0, "seed": 0, "duration": 0, "continued_from": "", "opening": "", "ending": "", "chain_picture": "", "model": "", "text_encoder": "", "loras": [], "checkpoint_id": "", "prompt": ""}


def _take_edits(body: dict[str, Any]) -> dict[str, Any]:
    """Check the parts of a take a person may change. Everything about its render belongs to the shoot."""
    edits: dict[str, Any] = {}
    for key, value in body.items():
        try:
            if key in ("title", "beat_goal", "prompt"):
                edits[key] = str(value or "")
            elif key == "transition":
                if value not in ("new", "continue", "bridge", "cut"):
                    raise ValueError
                edits[key] = value
            elif key == "duration":
                edits[key] = max(1.0, min(60.0, float(value)))
            elif key in ("selected", "lock_seed", "keep_ending"):
                edits[key] = bool(value)
            elif key == "loras":  # {name: strength}, 0 for off. Only what differs from the scene.
                edits[key] = {str(name): max(-10.0, min(10.0, float(strength))) for name, strength in dict(value or {}).items()}
            elif key == "opening":  # the path of a picture that the take starts with
                path = _may_show(str(value), load_config(), other_renders=True) if value else None
                if value and (path is None or path.suffix.lower() not in _IMAGE_EXTS):
                    raise StudioError("Choose a picture in ComfyUI's input or output folder.", 404)
                edits[key] = str(path or "")
            elif key == "bridge_prompt":  # None: as it was. "": the language model writes it
                edits[key] = None if value is None else str(value)
            elif key == "draft":  # None forgets what a stopped render left, Undo puts it back
                edits[key] = _fitting(dict(value), _DRAFT_FIELDS) if value else None
            elif key == "seed":
                edits[key] = None if value in (None, "") else max(0, min(2**63 - 1, int(value)))
            else:
                raise StudioError(f"{key} is not something you can edit on a take.")
        except (TypeError, ValueError) as exc:
            raise StudioError(f"{value!r} is not a valid {key.replace('_', ' ')}.") from exc
    return edits


async def handle_edit_take(request: web.Request) -> web.Response:
    body = await _body(request)
    chosen = body.pop("use_bridge", None)
    edits, cfg, sid = _take_edits(body), load_config(), _safe_scene_id(request.match_info["id"])
    if edits.get("opening") and _may_show(edits["opening"], cfg) is None:  # from another workflow
        folder = Path(cfg["comfy_output_dir"]) / "Crafty" / "Showrunner" / sid
        edits["opening"] = str(await asyncio.to_thread(_bring_in, Path(edits["opening"]), folder))
    scene = current_scene(sid)
    take = _find_take(scene, request.match_info["idx"])
    take.update(edits)
    if "transition" in edits:
        take.pop("transition_wanted", None)
    if "prompt" in edits:
        take.pop("prompt_before_refine", None)
    if chosen:  # an earlier version of the bridge into this take: the last one in the list is in use
        take["bridges"] = sorted(take.get("bridges") or [], key=lambda bridge: bridge.get("video_path") == chosen)
    if edits.get("selected") and take.get("status") == "review":
        take.update(status="done", error="")  # accepting a take settles its review
    _renumber(scene)
    save_scene(scene)
    return web.json_response({"ok": True, "take": take, "updated_at": scene["updated_at"]})


async def handle_add_take(request: web.Request) -> web.Response:
    """Add a take at the end, or at position `at` (which is also how a removed take is put back)."""
    body = await _body(request)
    scene = current_scene(request.match_info["id"])
    takes = scene.setdefault("takes", [])
    at = max(1, min(len(takes) + 1, int(body.get("at") or len(takes) + 1)))
    if at <= len(takes):
        _refuse_while_shooting(scene, "insert a take")
    source = body.get("take") if isinstance(body.get("take"), dict) else {}
    take = _new_take({"duration": float(scene.get("default_duration") or 6.0), **source})
    take["title"] = take["title"] or f"Take {at}"
    if "transition" not in source:
        _join(scene, [take])
    takes.insert(at - 1, take)
    _renumber(scene)
    save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


def _bring_in(path: Path, folder: Path) -> Path:
    """The same file in the folder of a scene. As a second name for it, so it takes no room and stays when the first is deleted."""
    folder.mkdir(parents=True, exist_ok=True)
    here = _fresh_path(folder / path.name)
    try:
        os.link(path, here)
    except OSError:  # another drive, or one that cannot do this
        shutil.copy2(path, here)
    return here


async def handle_import_take(request: web.Request) -> web.Response:
    """Use a video that was not shot here, {"path": ...}: as a new take, or with {"take": ...} as an attempt of that take."""
    body, cfg, sid = await _body(request), load_config(), _safe_scene_id(request.match_info["id"])
    path = _may_show(str(body.get("path") or ""), cfg, other_renders=True)
    if path is None or path.suffix.lower() not in _VIDEO_EXTS:
        raise StudioError("Choose a video in ComfyUI's input or output folder.", 404)
    _w, _h, seconds, _sound = await asyncio.to_thread(media_facts, path, "video")
    if not seconds:
        raise StudioError(f"{path.name} cannot be read as a video.")
    if _may_show(str(path), cfg) is None:
        path = await asyncio.to_thread(_bring_in, path, Path(cfg["comfy_output_dir"]) / "Crafty" / "Showrunner" / sid)
    frames = await asyncio.to_thread(llm_engine.extract_review_frames, str(path), str(DATA_DIR / "frames" / sid), "own_" + uuid.uuid4().hex[:12])
    scene = current_scene(sid)
    if body.get("take"):
        take = _find_take(scene, str(body["take"]))
        if scene_runner.is_shooting(scene["id"]) and scene_runner.status["take_index"] == take["index"]:
            raise StudioError("This take is being shot right now. Wait for it to finish, or press Stop first.", 409)
    else:
        take = _new_take({"title": "My own clip", "transition": "cut", "history": []})
        scene.setdefault("takes", []).append(take)
    attempt = {
        "imported": True, "video_path": str(path), "duration": round(seconds, 2), "frames": frames, "prompt": take.get("prompt") or "",
        # Without a checkpoint, the next take goes on from the file. What this one went on from is not known.
        "checkpoint_id": "", "continued_from": None, "qc": None, "seed": None, "render_seconds": 0, "loras": [], "created_at": time.time(),
    }
    take.setdefault("history", []).append(attempt)
    take.update({k: attempt[k] for k in ("video_path", "checkpoint_id", "continued_from", "frames", "qc", "render_seconds", "duration")},
                status="done", selected=True, error="")
    take.pop("draft", None)
    _renumber(scene)
    save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


async def handle_take_voice(request: web.Request) -> web.Response:
    """The sound of a take as a file for the cast, so that other takes can keep the voice in it."""
    take = _find_take(current_scene(request.match_info["id"]), request.match_info["idx"])
    folder = Path(load_config()["comfy_input_dir"]) / "ShowrunnerRefs"
    folder.mkdir(parents=True, exist_ok=True)
    sound = _fresh_path(folder / f"voice_take_{take['index']}.flac")
    cut = [shutil.which("ffmpeg") or "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(take.get("video_path") or ""), "-map", "0:a:0", str(sound)]
    try:
        await asyncio.to_thread(subprocess.run, cut, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        sound.unlink(missing_ok=True)
        raise StudioError("No sound could be read from this take.") from None
    meta = await asyncio.to_thread(_probe_media_meta, sound)
    return web.json_response({"filename": f"ShowrunnerRefs/{sound.name}", "abs_path": str(sound), **meta})


async def handle_remove_take(request: web.Request) -> web.Response:
    scene = current_scene(request.match_info["id"])
    _refuse_while_shooting(scene, "remove a take")
    take = _find_take(scene, request.match_info["idx"])
    scene["takes"].remove(take)
    _renumber(scene)
    save_scene(scene)
    return web.json_response({"ok": True, "removed": take, "scene": scene})


async def handle_move_take(request: web.Request) -> web.Response:
    to = int((await _body(request)).get("to") or 1)
    scene = current_scene(request.match_info["id"])
    _refuse_while_shooting(scene, "move a take")
    take = _find_take(scene, request.match_info["idx"])
    scene["takes"].remove(take)
    scene["takes"].insert(max(0, min(len(scene["takes"]), to - 1)), take)
    _renumber(scene)
    save_scene(scene)
    return web.json_response({"ok": True, "scene": scene})


async def handle_use_attempt(request: web.Request) -> web.Response:
    """Go back to an earlier render of a take, with the prompt, seed and checkpoint that made it."""
    number = int((await _body(request)).get("attempt", -1))

    def find() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        scene = current_scene(request.match_info["id"])
        take = _find_take(scene, request.match_info["idx"])
        if scene_runner.is_shooting(scene["id"]) and scene_runner.status["take_index"] == take["index"]:
            raise StudioError("This take is being shot right now. Wait for it to finish, or press Stop first.", 409)
        history = take.get("history") or []
        if not 0 <= number < len(history):
            raise StudioError("That attempt no longer exists.", 404)
        if not os.path.isfile(str(history[number].get("video_path") or "")):
            raise StudioError("The video for that attempt is no longer on disk.", 404)
        return scene, take, history[number]

    scene, take, attempt = find()
    if not attempt.get("frames"):  # attempts saved by older versions have no thumbnails yet
        frames = await asyncio.to_thread(
            llm_engine.extract_review_frames, attempt["video_path"], str(DATA_DIR / "frames" / scene["id"]), "attempt_" + uuid.uuid4().hex[:12]
        )
        scene, take, attempt = find()  # that took a moment, and the scene may have changed meanwhile
        attempt["frames"] = frames
    take.update(
        {k: attempt.get(k) for k in ("video_path", "checkpoint_id", "continued_from", "frames", "qc", "seed", "render_seconds", "prompt")},
        status="done", selected=True, error="", duration=attempt.get("duration") or take["duration"],
    )
    take.pop("prompt_before_refine", None)
    save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


async def handle_check_faces(request: web.Request) -> web.Response:
    """Compare every render of a take with the cast photos as they are now, older ones and clips of your own too."""
    def renders() -> list[dict[str, Any]]:  # the take itself is one when its video is older than its history
        history = take.get("history") or []
        return history if any(a.get("video_path") == take.get("video_path") for a in history) else [*history, take]

    cfg = load_config()
    lacking = face_check.missing(orchestrator.face_models(cfg))
    if lacking:
        raise StudioError(lacking["why"], 409)
    scene = current_scene(request.match_info["id"])
    take = _find_take(scene, request.match_info["idx"])
    shots = {s["video_path"]: {"prompt": take.get("prompt"), **s} for s in renders() if os.path.isfile(str(s.get("video_path") or ""))}
    if not shots:
        raise StudioError("This take has no video to look at.")
    for path, shot in shots.items():
        try:
            people = await asyncio.to_thread(orchestrator.compare_faces, scene, shot, cfg, str(DATA_DIR))
        except Exception as exc:
            raise StudioError(f"The faces in {os.path.basename(path)} could not be checked ({exc}).", 500) from exc
        scene = current_scene(scene["id"])  # that took a moment, and it may have changed meanwhile
        take = _find_take(scene, take.get("uid") or str(take["index"]))
        for render in renders():
            if render.get("video_path") == path:
                render["faces"] = people
        save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


@functools.lru_cache(maxsize=256)
def _portrait(path: str, _changed: float, models: Path) -> tuple[int, tuple[int, int, int, int]] | None:
    return face_check.portrait(models, path)


async def _cast_photo(raw: Any) -> tuple[Path, tuple[int, tuple[int, int, int, int]] | None]:
    """A photo of the cast, how high the face on it is, and where head and shoulders are. Nothing if it does not show one person."""
    cfg = load_config()
    path, models = _may_show(str(raw or ""), cfg), orchestrator.face_models(cfg)
    if path is None or path.suffix.lower() not in _IMAGE_EXTS:
        raise StudioError("That picture is no longer there.", 404)
    if face_check.missing(models):
        return path, None
    return path, await asyncio.to_thread(_portrait, str(path), path.stat().st_mtime, models)


async def handle_face_size(request: web.Request) -> web.Response:
    _path, found = await _cast_photo(request.query.get("path"))
    return web.json_response({"high": found[0] if found else 0})


async def handle_face_close_up(request: web.Request) -> web.Response:
    """Head and shoulders, cut out of the full photo, as one more picture for the cast."""
    path, found = await _cast_photo((await _body(request)).get("path"))
    if not found:
        raise StudioError("There is no single clear face on this picture.")

    def cut() -> Path:
        folder = Path(load_config()["comfy_input_dir"]) / "ShowrunnerRefs"
        folder.mkdir(parents=True, exist_ok=True)
        file = _fresh_path(folder / f"{path.stem}_face.png")
        with Image.open(path) as im:
            ImageOps.exif_transpose(im).convert("RGB").crop(found[1]).save(file)
        return file

    file = await asyncio.to_thread(cut)
    return web.json_response({"filename": f"ShowrunnerRefs/{file.name}", "abs_path": str(file), **await asyncio.to_thread(_probe_media_meta, file)})


async def handle_face_models(_request: web.Request) -> web.Response:
    """Download the two small models of the face check, because somebody asked for them."""
    folder = orchestrator.face_models(load_config())
    if not folder.parent.is_dir():
        raise StudioError("ComfyUI's models folder was not found. Check the folders in Settings first.", 409)
    try:
        await asyncio.to_thread(face_check.fetch, folder)
    except OSError as exc:
        raise StudioError(f"The two files could not be downloaded ({exc}). Try again later.", 502) from exc
    return web.json_response({"ok": True})


# ── The LLM ─────────────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def _llm_session(cfg: dict[str, Any], kind: str, scene_id: str = "", take_index: int | None = None):
    """Borrow the LLM for one request, and hand its VRAM back afterwards even when the request fails."""
    unload = bool(cfg.get("auto_unload_llm", True))
    async with scene_runner.llm_job(kind, scene_id, take_index, shares_gpu=unload, config=cfg):

        async def ask(func: Callable[..., Any], **kwargs: Any) -> Any:
            return await scene_runner.wait_unless_stopped(
                func,
                stop_event=scene_runner.llm_stop_event,
                llm_url=cfg["llm_url"],
                api_key=cfg.get("llm_api_key", ""),
                model=cfg["llm_model"],
                disable_thinking=bool(cfg.get("disable_thinking", True)),
                config=cfg,
                **kwargs,
            )

        try:
            yield ask
        finally:
            if unload:
                await asyncio.to_thread(llm_client.unload, cfg)


def _director_args(scene: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "system_prompt": scene.get("system_prompt") or cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT,
        "scene_brief": str(scene.get("brief") or "") + (llm_engine.BRIDGED if scene.get("joins") == "bridge" else ""),
        "cast_items": scene.get("cast_items") or [],
        "refmods": scene.get("refmods") or [],
    }


async def _scene_for_llm(request: web.Request, body: dict[str, Any]) -> dict[str, Any]:
    """The scene to write for, after saving any settings that were sent along with the request."""
    scene = current_scene(request.match_info["id"])
    settings = {k: v for k, v in body.items() if k in _SCENE_SETTINGS and v is not None}
    if settings:
        scene.update(settings)
        save_scene(scene)
    return scene


async def handle_plan_scene(request: web.Request) -> web.Response:
    _refuse_while_shooting(current_scene(request.match_info["id"]), "plan new shots")
    scene = await _scene_for_llm(request, await _body(request))
    cfg = load_config()
    seen = _refs(scene)  # what the LLM is about to see
    async with _llm_session(cfg, "plan", scene["id"]) as ask:
        takes = await ask(
            llm_engine.plan_scene,
            num_takes=max(1, min(24, int(scene.get("num_takes") or 6))),
            default_duration=float(scene.get("default_duration") or 6.0),
            max_tokens=int(cfg.get("llm_max_tokens") or 8192),
            on_progress=scene_runner.llm_progress,
            **_director_args(scene, cfg),
        )
        # Planning can take minutes. Work on the scene as it is now, not on the copy from before.
        scene = current_scene(scene["id"])
        _follow_refs(seen, _refs(scene), takes)
        scene["takes"] = [_new_take(t) for t in takes]
        _join(scene, scene["takes"])
        _renumber(scene)
        save_scene(scene)
    return web.json_response(scene)


async def handle_add_llm_take(request: web.Request) -> web.Response:
    """Append ONE LLM-written continuation/cut take to a scene without rewriting existing takes."""
    body = await _body(request)
    scene = await _scene_for_llm(request, body)
    cfg = load_config()
    seen = _refs(scene)  # what the LLM is about to see
    async with _llm_session(cfg, "add_take", scene["id"]) as ask:
        take = await ask(
            llm_engine.plan_single_take,
            existing_takes=json.loads(json.dumps(scene.get("takes") or [])),
            default_duration=float(scene.get("default_duration") or 6.0),
            transition=str(body.get("transition") or "continue").lower(),
            direction_note=str(body.get("direction_note") or "").strip(),
            **_director_args(scene, cfg),
        )
        scene = current_scene(scene["id"])
        _follow_refs(seen, _refs(scene), [take])
        take = _new_take(take)
        _join(scene, [take])
        scene.setdefault("takes", []).append(take)
        _renumber(scene)
        save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


async def handle_rewrite_take(request: web.Request) -> web.Response:
    """Rewrite ONE take's prompt with the Vision LLM (previous take + this take's own frames + your notes).

    Only the text changes. A render you already have stays usable until you shoot the take again.
    """
    body = await _body(request)
    scene = await _scene_for_llm(request, body)
    target = _find_take(scene, request.match_info["idx"])
    cfg = load_config()
    seen = _refs(scene)  # what the LLM is about to see
    async with _llm_session(cfg, "rewrite", scene["id"], target["index"]) as ask:
        rewritten = await ask(
            llm_engine.rewrite_single_take,
            existing_takes=json.loads(json.dumps(scene.get("takes") or [])),
            target_index=target["index"],
            user_feedback=str(body.get("feedback") or "").strip(),
            opening=orchestrator.opening_of(target),
            **_director_args(scene, cfg),
        )
        scene = current_scene(scene["id"])
        take = _find_take(scene, target["uid"])
        _follow_refs(seen, _refs(scene), [rewritten])
        take.update({k: rewritten[k] for k in ("title", "beat_goal", "prompt")})
        take.pop("prompt_before_refine", None)
        save_scene(scene)
    return web.json_response({"ok": True, "take": take, "scene": scene})


async def handle_reset_scene(request: web.Request) -> web.Response:
    """Clear rendered videos/checkpoints/stitched masters (or all takes) while preserving cast, RefMods & brief."""
    body = await _body(request)
    scene = current_scene(request.match_info["id"])
    _refuse_while_shooting(scene, "reset it")
    scene.update(stitched_path="", stitched_60fps_path="", stitched_from=[])
    scene.pop("stitched_rife_fps", None)
    if not body.get("only_stitched"):
        keep = ("uid", "title", "transition", "duration", "beat_goal", "prompt", "seed", "lock_seed", "loras", "bridge_prompt", "opening", "stills")
        scene["takes"] = [] if body.get("clear_takes") else [_new_take(_pick(t, keep)) for t in scene.get("takes") or []]
        _renumber(scene)
    save_scene(scene)
    if not body.get("only_stitched"):
        await asyncio.to_thread(shutil.rmtree, DATA_DIR / "frames" / scene["id"], True)
    return web.json_response({"ok": True, "scene": scene})


async def handle_enhance_prompt(request: web.Request) -> web.Response:
    """Single-prompt Vision LLM enhancer invoked right from CraftyShowrunnerDirector on the canvas."""
    body = await _body(request)
    cfg = load_config()
    async with _llm_session(cfg, "enhance") as ask:
        enhanced = await ask(
            llm_engine.enhance_single_prompt,
            draft_prompt=str(body.get("prompt") or ""),
            cast_items=_resolve_cast(body.get("cast_items"), cfg),
            refmods=[dict(r) for r in (body.get("refmods") or []) if isinstance(r, dict)],
            duration=float(body.get("duration") or 6.0),
            mode=str(body.get("mode") or "REF2VA"),
            system_prompt=str(body.get("system_prompt") or cfg.get("system_prompt") or llm_engine.DEFAULT_SYSTEM_PROMPT),
        )
    return web.json_response({"ok": True, "prompt": enhanced})


# ── Shooting and finishing ──────────────────────────────────────────────────

def _missing_cast(scene: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Files of the cast that are gone. H3 would skip them, and every tag after them would mean the next person along."""
    folders = [Path(cfg[key]) for key in ("comfy_input_dir", "comfy_output_dir")]
    if scene.get("use_workflow_refs") or not folders[0].is_dir():  # not a folder: ComfyUI runs on another PC, so we cannot tell
        return []
    names = [str(c["filename"]) for c in scene.get("cast_items") or [] if c.get("enabled", True) and c.get("filename")]
    return [name for name in names if not any((folder / name).is_file() for folder in folders)]


def _recipes(rows: Any, hires: bool) -> list[dict[str, Any]]:
    """What to compare: models, or ways to do the Hi-Res pass. What a row leaves out stays as the take has it now."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 8 or not all(isinstance(row, dict) for row in rows):
        raise StudioError("Choose between one and eight to compare.")
    settings = compiler.HIRES_SETTINGS if hires else {
        "steps": int, "sampler_name": str, "scheduler": str, "video_shift": float, "spark_mode": str,
    }
    return [
        {
            "name": str(row.get("name") or row.get("model") or "as it is now")[:200],
            "model": str(row["model"]) if row.get("model") else None,
            "text_encoder": str(row["text_encoder"]) if row.get("text_encoder") else None,
            "loras": None if row.get("loras") is None else [{"name": str(lora["name"]), "strength": float(lora.get("strength", 1.0))} for lora in row["loras"]],
            "engine": {key: kind(row[key]) for key, kind in settings.items() if row.get(key) not in (None, "")},
        }
        for row in rows
    ]


def _shoot_order(sid: str, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """What a request for a shoot asks for: the scene, the settings, and what else `start_shoot` wants to know."""
    scene, cfg = current_scene(sid), load_config()
    only, chosen = body.get("only_take_index"), body.get("take_indices")
    if body.get("uids"):  # it has waited in the queue, and its takes may have moved since
        chosen = [t["index"] for t in scene.get("takes") or [] if t["uid"] in body["uids"]]
        if not chosen:
            raise StudioError("Its takes are no longer in the scene.")
        only = chosen[0] if only is not None else None
    job = scene_runner.status["llm_job"] or {}
    if job.get("kind") == "plan" and job.get("scene_id") == scene["id"]:
        raise orchestrator.RunnerBusy("New shots are being planned for this scene. Wait for them, or press Stop.")
    finish = body["finish"] if body.get("finish") in ("hires", "draft", "bridge", "stills", "faces") else ""
    if finish == "faces" and (lacking := face_check.missing(orchestrator.face_models(cfg))):
        raise StudioError(lacking["why"], 409)
    compare = None
    if body.get("recipes") is not None:
        if only is None:
            raise StudioError("Only one take at a time can be compared. Say which one.")
        compare = _recipes(body["recipes"], finish == "hires"), 1 if finish == "hires" else max(1, min(4, int(body.get("seeds") or 1)))
    if missing := [] if finish == "bridge" else _missing_cast(scene, cfg):
        raise StudioError(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} no longer in ComfyUI's input folder. Choose the file again in the cast, or switch it off.")
    return scene, {**cfg, "workflow_path": str(scene_workflow(scene["id"], cfg))}, {
        "only_take_index": int(only) if only is not None else None,
        "take_indices": [int(i) for i in chosen] if chosen is not None else None,
        "finish": finish, "compare": compare,
    }


def _start_shoot(sid: str, body: dict[str, Any]) -> None:
    scene, cfg, order = _shoot_order(sid, body)
    scene_runner.start_shoot(scene, cfg, **order)


async def handle_shoot_scene(request: web.Request) -> web.Response:
    """Shoot every take, one take ({"only_take_index": 3}) or a chosen few ({"take_indices": [2, 3]}).

    With {"finish": "hires"} their saved drafts get the Hi-Res pass, with {"finish": "draft"} they are only decoded,
    {"finish": "bridge"} makes the short clips that lead into these takes, {"finish": "stills"} pictures to start with, and
    {"finish": "faces"} draws the small faces in their videos again, by the cast photos.
    {"only_take_index": 3, "recipes": [...], "seeds": 2} shoots one take with several models, and with {"finish": "hires"} its
    saved draft gets the Hi-Res pass once with each recipe. With {"queue": true} it waits while something else is running."""
    body, sid = await _body(request), current_scene(request.match_info["id"])["id"]
    if not (body.pop("queue", False) and scene_runner.status["running"]):
        _start_shoot(sid, body)
        return web.json_response({"ok": True, "queue": scene_runner.status["queue"]})
    scene, cfg, order = _shoot_order(sid, body)
    compare = order.pop("compare")
    takes = scene_runner.what_to_shoot(scene, cfg, **order)
    uids = [t["uid"] for t in scene["takes"] if t["index"] in takes]

    async def start() -> None:
        try:
            await asyncio.to_thread(_comfy_memory, load_config()["comfy_url"])
        except OSError:  # it crashed or restarts. Without this, every job of the night would fail within a second
            raise orchestrator.RunnerBusy("ComfyUI does not answer. The queue goes on as soon as it is back.") from None
        _start_shoot(sid, {**body, "uids": uids})

    job = {"scene_id": sid, "uids": uids, "what": orchestrator.in_words(takes, order["finish"], compare), "seconds": float(body.get("seconds") or 0)}
    return web.json_response({"ok": True, "queued": scene_runner.line_up(job, start)})


async def handle_start_queue(_request: web.Request) -> web.Response:
    """Go on with what waits, after somebody pressed Stop."""
    scene_runner.go_on()
    return web.json_response({"ok": True})


async def handle_take_out_of_queue(request: web.Request) -> web.Response:
    scene_runner.take_out(request.match_info["job"])
    return web.json_response({"ok": True})


async def handle_stop_shoot(_request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "stopped": await scene_runner.stop()})


def _output_path(cfg: dict[str, Any], sid: str) -> str:
    folder = Path(cfg["comfy_output_dir"]) / "Crafty" / "Showrunner" / sid
    return str(_fresh_path(folder / f"FINAL_{sid}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"))


async def handle_stitch_scene(request: web.Request) -> web.Response:
    scene = current_scene(request.match_info["id"])
    cfg = load_config()
    chosen = [t for t in (scene.get("takes") or []) if t.get("selected", True) and t.get("video_path")]
    if not chosen:
        raise StudioError("No rendered & selected takes to stitch.")
    missing = [f"Take {t['index']}" for t in chosen if not os.path.isfile(t["video_path"])]
    if missing:
        raise StudioError(f"{', '.join(missing)}: the render is no longer on disk. Shoot it again, or leave it out of the cut.")
    clips, shared = orchestrator.cut_of(scene)
    final = await asyncio.to_thread(orchestrator.stitch_scene_videos, clips, _output_path(cfg, scene["id"]), shared)
    scene = current_scene(scene["id"])
    scene.update(stitched_path=final, stitched_from=clips, stitched_60fps_path="")  # a smooth copy of the old cut is out of date
    scene.pop("stitched_rife_fps", None)
    save_scene(scene)
    return web.json_response({"ok": True, "stitched_path": final, "scene": scene})


async def handle_rife60(request: web.Request) -> web.Response:
    scene = current_scene(request.match_info["id"])
    source = scene.get("stitched_path")
    if not source or not os.path.isfile(source):
        raise StudioError("Stitch your winning takes first.")
    fps = float((await _body(request)).get("target_fps") or 48.0)
    fps_tag = int(round(fps))
    cfg = load_config()
    async with scene_runner.comfy_job("rife", scene["id"], shares_gpu=bool(cfg.get("auto_unload_llm", True))):
        out_video = await orchestrator.run_stream_rife_60fps(
            comfy_url=cfg["comfy_url"],
            video_path=source,
            output_dir=cfg["comfy_output_dir"],
            target_fps=fps,
            codec="H.265 (HEVC 10-bit NVENC)",
            prefix=f"Crafty/Showrunner/{scene['id']}/FINAL_{fps_tag}fps",
            stop_event=scene_runner.stop_event,
            on_progress=lambda m, p: scene_runner.log(f"Stream RIFE ({fps_tag}fps): {m}", phase="rife", progress=p),
        )
        if not out_video:
            raise StudioError("Stream RIFE finished, but ComfyUI did not report a video.", 500)
        scene = current_scene(scene["id"])
        scene.update(stitched_60fps_path=out_video, stitched_rife_fps=fps_tag)
        save_scene(scene)
    return web.json_response({"ok": True, "stitched_60fps_path": out_video, "target_fps": fps_tag, "scene": scene})


async def handle_media(request: web.Request) -> web.Response:
    """Safely stream rendered scene takes, review frames, and uploaded Showrunner refs."""
    path = _may_show(request.query.get("path", ""), load_config())
    if path is None:
        return web.Response(status=403)
    # "no-cache" lets the browser keep its copy but always ask first, so a replaced file is never shown stale.
    return web.FileResponse(path, headers={"Cache-Control": "no-cache"})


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


async def handle_dryrun(request: web.Request) -> web.Response:
    cfg = load_config()
    workflow = scene_workflow(str((await _body(request)).get("scene_id") or ""), cfg)
    try:
        oi = await asyncio.to_thread(compiler.fetch_object_info, cfg["comfy_url"])
        api, meta = await asyncio.to_thread(
            compiler.build_director_take_prompt,
            str(workflow), oi,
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
        return web.json_response({"ok": False, "error": str(exc), "errors": [str(exc)]}, status=400)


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
    ("DELETE", "/crafty_showrunner/preset", handle_remove_preset),
    ("POST", "/crafty_showrunner/llm/models", handle_llm_models),
    ("POST", "/crafty_showrunner/llm/test", handle_llm_test),
    ("GET", "/crafty_showrunner/health", handle_health),
    ("GET", "/crafty_showrunner/status", handle_status),
    ("GET", "/crafty_showrunner/live-preview", handle_live_preview),
    ("GET", "/crafty_showrunner/refmods", handle_refmods),
    ("POST", "/crafty_showrunner/llm/unload", handle_unload_llm),
    ("GET", "/crafty_showrunner/profiles", handle_get_profiles),
    ("POST", "/crafty_showrunner/profiles", handle_save_profile),
    ("DELETE", "/crafty_showrunner/profiles", handle_delete_profile),
    ("GET", "/crafty_showrunner/input-files", handle_input_files),
    ("GET", "/crafty_showrunner/thumb", handle_thumb),
    ("POST", "/crafty_showrunner/probe-input", handle_probe_input),
    ("POST", "/crafty_showrunner/upload-ref", handle_upload_ref),
    ("POST", "/crafty_showrunner/cap-ref", handle_cap_ref),
    ("GET", "/crafty_showrunner/ref-preview", handle_ref_preview),
    ("POST", "/crafty_showrunner/sync-canvas", handle_sync_canvas),
    ("POST", "/crafty_showrunner/token-estimate", handle_token_estimate),
    ("GET", "/crafty_showrunner/scenes", handle_list_scenes),
    ("POST", "/crafty_showrunner/scenes", handle_create_scene),
    ("POST", "/crafty_showrunner/scenes/import", handle_import_scene),
    ("GET", "/crafty_showrunner/scenes/{id}", handle_get_scene),
    ("PUT", "/crafty_showrunner/scenes/{id}", handle_update_scene),
    ("DELETE", "/crafty_showrunner/scenes/{id}", handle_delete_scene),
    ("GET", "/crafty_showrunner/scenes/{id}/loras", handle_scene_loras),
    ("PUT", "/crafty_showrunner/scenes/{id}/workflow", handle_scene_workflow),
    ("GET", "/crafty_showrunner/scenes/{id}/export", handle_export_scene),
    ("POST", "/crafty_showrunner/scenes/{id}/takes", handle_add_take),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/import", handle_import_take),
    ("PATCH", "/crafty_showrunner/scenes/{id}/takes/{idx}", handle_edit_take),
    ("DELETE", "/crafty_showrunner/scenes/{id}/takes/{idx}", handle_remove_take),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/{idx}/move", handle_move_take),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/{idx}/use-attempt", handle_use_attempt),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/{idx}/voice", handle_take_voice),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/{idx}/faces", handle_check_faces),
    ("POST", "/crafty_showrunner/faces/models", handle_face_models),
    ("GET", "/crafty_showrunner/faces/size", handle_face_size),
    ("POST", "/crafty_showrunner/faces/close-up", handle_face_close_up),
    ("POST", "/crafty_showrunner/scenes/{id}/plan", handle_plan_scene),
    ("POST", "/crafty_showrunner/scenes/{id}/add-llm-take", handle_add_llm_take),
    ("POST", "/crafty_showrunner/scenes/{id}/takes/{idx}/rewrite", handle_rewrite_take),
    ("POST", "/crafty_showrunner/scenes/{id}/reset", handle_reset_scene),
    ("POST", "/crafty_showrunner/enhance-prompt", handle_enhance_prompt),
    ("POST", "/crafty_showrunner/scenes/{id}/shoot", handle_shoot_scene),
    ("POST", "/crafty_showrunner/queue/start", handle_start_queue),
    ("DELETE", "/crafty_showrunner/queue/{job}", handle_take_out_of_queue),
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
            target.router.add_route(method, path, _explain_errors(handler))
            count += 1
    else:
        # aiohttp RouteTableDef (PromptServer.instance.routes)
        for method, path, handler in ROUTE_TABLE:
            target.route(method, path)(_explain_errors(handler))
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
