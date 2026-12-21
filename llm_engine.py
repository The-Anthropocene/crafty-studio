"""LLM Director & Multi-Frame Vision QC engine for Crafty LLM Showrunner.

Connects to any OpenAI-compatible local or remote server (on-demand llama-server,
Unsloth Studio, Ollama, vLLM, LM Studio, etc.) and unloads VRAM cleanly before ComfyUI renders.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_llama_lock = threading.Lock()
_llama_proc: subprocess.Popen | None = None
_llama_active_port: int = 8190


def _resolve_llama_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve on-demand llama-server settings from config dict first, then env vars."""
    cfg = config or {}
    server_path = str(cfg.get("llama_server_path") or os.environ.get("CRAFTY_LLAMA_SERVER", "")).strip()
    model_dir = str(cfg.get("llama_model_dir") or os.environ.get("CRAFTY_LLAMA_MODEL_DIR", "")).strip()
    gguf_path = str(cfg.get("llama_gguf_path") or os.environ.get("CRAFTY_LLAMA_GGUF", "")).strip()
    mmproj_path = str(cfg.get("llama_mmproj_path") or os.environ.get("CRAFTY_LLAMA_MMPROJ", "")).strip()
    template_path = str(cfg.get("llama_template_path") or os.environ.get("CRAFTY_LLAMA_TEMPLATE", "")).strip()
    device = str(cfg.get("llama_device") or os.environ.get("CRAFTY_LLAMA_DEVICE", "CUDA0")).strip() or "CUDA0"
    cuda_lib_dir = str(cfg.get("cuda_lib_dir") or os.environ.get("CRAFTY_CUDA_LIB_DIR", "")).strip()
    port = int(cfg.get("llama_port") or os.environ.get("CRAFTY_LLAMA_PORT", "8190") or 8190)

    # Auto-discover .gguf / mmproj*.gguf / chat_template.jinja inside model_dir when not explicitly set
    if model_dir and os.path.isdir(model_dir):
        try:
            entries = sorted(os.listdir(model_dir))
        except OSError:
            entries = []
        if not mmproj_path:
            for fn in entries:
                if fn.lower().startswith("mmproj") and fn.lower().endswith(".gguf"):
                    mmproj_path = os.path.join(model_dir, fn)
                    break
        if not gguf_path:
            for fn in entries:
                low = fn.lower()
                if low.endswith(".gguf") and not low.startswith("mmproj"):
                    gguf_path = os.path.join(model_dir, fn)
                    break
        if not template_path:
            cand = os.path.join(model_dir, "chat_template.jinja")
            if os.path.isfile(cand):
                template_path = cand

    return {
        "server_path": server_path,
        "model_dir": model_dir,
        "gguf_path": gguf_path,
        "mmproj_path": mmproj_path,
        "template_path": template_path,
        "device": device,
        "cuda_lib_dir": cuda_lib_dir,
        "port": port,
    }


def is_managed_llama_url(base_url: str, config: dict[str, Any] | None = None) -> bool:
    u = (base_url or "").lower()
    port = _resolve_llama_settings(config)["port"]
    return (f"127.0.0.1:{port}" in u) or (f"localhost:{port}" in u)


def managed_llama_files_ready(config: dict[str, Any] | None = None) -> bool:
    s = _resolve_llama_settings(config)
    return bool(s["server_path"] and os.path.isfile(s["server_path"]) and s["gguf_path"] and os.path.isfile(s["gguf_path"]))


def managed_llama_is_alive(config: dict[str, Any] | None = None) -> bool:
    port = _resolve_llama_settings(config)["port"]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                body = r.read().decode("utf-8", errors="replace").lower()
                return "ok" in body
    except Exception:
        pass
    return False


def _build_llama_child_env(settings: dict[str, Any]) -> dict[str, str]:
    """Build subprocess env for llama-server without inheriting ComfyUI's --cuda-device mask.

    When ComfyUI is launched with `--cuda-device 0`, it sets `CUDA_VISIBLE_DEVICES=0` in its own
    environment, which hides secondary GPUs like `CUDA1` (e.g. a dedicated RTX 3060 for the LLM)
    from child `llama-server` processes and makes `--device CUDA1` exit immediately with code 1.
    """
    env = os.environ.copy()
    for mask_var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(mask_var, None)
    extra_paths = [p for p in (settings.get("cuda_lib_dir", ""), os.path.dirname(settings.get("server_path", ""))) if p]
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    return env


def ensure_managed_llama_running(config: dict[str, Any] | None = None, timeout: int = 90) -> None:
    """On-demand start local llama-server (0-GB standby when idle)."""
    global _llama_proc, _llama_active_port
    if managed_llama_is_alive(config):
        return
    with _llama_lock:
        if managed_llama_is_alive(config):
            return
        s = _resolve_llama_settings(config)
        if not (s["server_path"] and os.path.isfile(s["server_path"]) and s["gguf_path"] and os.path.isfile(s["gguf_path"])):
            raise RuntimeError(
                "Local llama-server files not configured. Set llama_server_path & llama_model_dir in "
                "data/config.json (or CRAFTY_LLAMA_SERVER & CRAFTY_LLAMA_MODEL_DIR env vars), "
                "or start your OpenAI-compatible LLM server manually."
            )
        env = _build_llama_child_env(s)

        alias = str((config or {}).get("llm_model") or os.path.splitext(os.path.basename(s["gguf_path"]))[0])
        port = s["port"]
        ctx_size = int((config or {}).get("llama_ctx_size") or os.environ.get("CRAFTY_LLAMA_CTX", "8192") or 8192)
        _llama_active_port = port
        # Let llama.cpp's built-in VRAM fitter balance GPU/host layers (avoid forcing -ngl 99, which
        # disables auto-fit and OOMs on 12 GB display GPUs) and use q8_0 KV cache to halve KV VRAM.
        cmd = [
            s["server_path"],
            "-m", s["gguf_path"],
            "--alias", alias,
            "--device", s["device"],
            "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-c", str(ctx_size),
            "-np", "1",
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--jinja",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if s["mmproj_path"] and os.path.isfile(s["mmproj_path"]):
            cmd.extend(["--mmproj", s["mmproj_path"], "--mmproj-device", s["device"]])
        if s["template_path"] and os.path.isfile(s["template_path"]):
            cmd.extend(["--chat-template-file", s["template_path"]])

        log_path = os.path.join(tempfile.gettempdir(), f"crafty_llama_server_{port}.log")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_fh = open(log_path, "wb")
        try:
            _llama_proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=log_fh,
                creationflags=creation_flags,
            )
        finally:
            log_fh.close()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if managed_llama_is_alive(config):
                return
            if _llama_proc.poll() is not None:
                detail = ""
                try:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                        tail = [ln.strip() for ln in rf.read().splitlines() if ln.strip()][-6:]
                    if tail:
                        detail = " | " + " ; ".join(tail)
                except Exception:
                    pass
                raise RuntimeError(f"Managed llama-server exited early (code {_llama_proc.returncode}){detail}")
            time.sleep(0.75)
        raise RuntimeError(f"Timed out waiting for managed llama-server on :{port} to become ready.")


def stop_managed_llama(config: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Stop on-demand llama-server immediately to return GPU VRAM to 0 GB standby."""
    global _llama_proc
    port = _resolve_llama_settings(config)["port"]
    stopped_any = False
    with _llama_lock:
        if _llama_proc is not None and _llama_proc.poll() is None:
            try:
                _llama_proc.terminate()
                _llama_proc.wait(timeout=5)
                stopped_any = True
            except Exception:
                try:
                    _llama_proc.kill()
                    stopped_any = True
                except Exception:
                    pass
        _llama_proc = None
        if os.name == "nt" and managed_llama_is_alive(config):
            try:
                out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, stderr=subprocess.DEVNULL)
                pids = set()
                for line in out.splitlines():
                    if f":{port}" in line and "LISTENING" in line:
                        parts = line.split()
                        if parts and parts[-1].isdigit():
                            pids.add(parts[-1])
                for pid in pids:
                    subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
                    stopped_any = True
            except Exception:
                pass
    if stopped_any:
        return True, f"Stopped on-demand llama-server (:{port}) — 0 GB VRAM standby."
    return True, f"On-demand llama-server (:{port}) already asleep (0 GB VRAM standby)."


DEFAULT_SYSTEM_PROMPT = """You are an elite cinematic director and MiniMax H3 video prompt writer.

RULES FOR MINIMAX H3 PROMPTS:
1. Write vivid, concrete, present-tense cinematography: subject appearance, exact pose/action, facial expression, physical interaction, camera angle/lens/movement, lighting/atmosphere, and synchronized sound/voice/ambient audio.
2. When referencing labeled cast or visual references, ALWAYS use their exact reference tags (e.g. <Picture 1>, <Picture 2>, <RefMod 1:Name>) naturally inside the description.
3. For a single take (5-12 seconds), describe ONE coherent, continuous beat — never cram 3 separate scenes or timestamps into a single take.
4. When a take has transition="continue":
   - Do NOT restart the action from scratch, do NOT cut to a different room/lighting, and do NOT reset character positions.
   - Begin directly from the exact ending body position, gaze, wardrobe, framing, and momentum visible in the previous take's frames, then evolve smoothly into the new beat.
5. When a take has transition="cut":
   - Establish a deliberate new camera angle, framing, or beat while preserving consistent character appearance, wardrobe, and environment lighting.
6. Never include markdown formatting, bullet points, disclaimers, or meta-commentary inside a prompt."""


def _strip_think_and_fences(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    return s


def _repair_json_str(s: str) -> str:
    """Repair common LLM JSON slips: smart quotes, trailing commas, raw newlines inside strings."""
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    out = []
    in_str = False
    esc = False
    for ch in s:
        if esc:
            out.append(ch)
            esc = False
        elif ch == "\\":
            out.append(ch)
            esc = True
        elif ch == '"':
            out.append(ch)
            in_str = not in_str
        elif in_str and ch == "\n":
            out.append("\\n")
        elif in_str and ch == "\r":
            continue
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _extract_json_payload(text: str) -> Any:
    s = _strip_think_and_fences(text)
    for cand in (s, _repair_json_str(s)):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i = s.find(open_c)
        j = s.rfind(close_c)
        if i != -1 and j > i:
            sub = s[i : j + 1]
            for cand in (sub, _repair_json_str(sub)):
                try:
                    return json.loads(cand)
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
    s = _repair_json_str(_strip_think_and_fences(text))
    found = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for idx, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                frag = s[start : idx + 1]
                try:
                    obj = json.loads(frag)
                    if isinstance(obj, dict) and ("prompt" in obj or "title" in obj):
                        if "takes" in obj and isinstance(obj["takes"], list):
                            found.extend(obj["takes"])
                        else:
                            found.append(obj)
                except Exception:
                    pass
                start = -1
    return found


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


def extract_review_frames(video_path: str, out_dir: str, prefix: str, width: int = 768) -> list[dict[str, Any]]:
    """Extract First (~4%), Middle (50%), and Last (~96%) frames as crisp JPEGs for Vision QC & UI."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not os.path.isfile(video_path):
        return []
    os.makedirs(out_dir, exist_ok=True)
    dur = _probe_duration(video_path)
    if dur <= 0.15:
        timestamps = [("first", 0.0)]
    else:
        timestamps = [
            ("first", max(0.0, dur * 0.04)),
            ("middle", dur * 0.50),
            ("last", max(0.0, dur - 0.08)),
        ]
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


def _img_to_data_url(path: str) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def normalize_llm_chat_url(base_url: str, config: dict[str, Any] | None = None) -> str:
    """Validate and normalize an OpenAI-compatible base URL into a full http(s) /chat/completions endpoint."""
    raw = str(base_url or "").strip()
    if not raw and isinstance(config, dict):
        raw = str(config.get("llm_url") or "").strip()
        if not raw:
            pid = str(config.get("active_preset") or "local_llama")
            preset = (config.get("llm_presets") or {}).get(pid) or {}
            raw = str(preset.get("llm_url") or "").strip()
    if not raw:
        raise ValueError(
            "LLM URL is not configured. Open Showrunner Studio ⚙️ Settings, pick an LLM preset "
            "(e.g. Local llama-server http://127.0.0.1:8190/v1, Unsloth :8888, or Ollama :11434), and Save."
        )
    if "://" not in raw:
        if raw.startswith("/"):
            raise ValueError(
                f"Invalid relative LLM URL '{raw}'. Enter a full URL like http://127.0.0.1:8190/v1 in ⚙️ Settings."
            )
        raw = "http://" + raw
    url = raw.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url += "/v1"
        url += "/chat/completions"
    return url


def _llm_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.6,
    max_tokens: int = 8192,
    timeout: int = 900,
    disable_thinking: bool = True,
    config: dict[str, Any] | None = None,
) -> str:
    url = normalize_llm_chat_url(base_url, config)
    if is_managed_llama_url(url, config):
        ensure_managed_llama_running(config)

    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"

    def _post(body_dict: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body_dict).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))

    try:
        body = _post(payload)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        if disable_thinking and exc.code in (400, 422):
            payload.pop("chat_template_kwargs", None)
            payload.pop("reasoning_effort", None)
            try:
                body = _post(payload)
            except urllib.error.HTTPError as exc2:
                err2 = exc2.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"LLM HTTP {exc2.code}: {err2}") from exc2
        else:
            raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
    except Exception as exc:
        raise RuntimeError(f"LLM connection failed ({url}): {exc}") from exc

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM returned no choices: {str(body)[:400]}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    if not content.strip() and msg.get("reasoning_content"):
        raise RuntimeError(
            "LLM exhausted max_tokens inside its <think> block before writing any takes! "
            "Keep 'Disable Thinking' ON in Settings (or raise Max Output Tokens)."
        )
    return content


def unload_llm(
    base_url: str,
    api_key: str = "",
    model: str = "",
    config: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Universal VRAM unload: stops managed llama-server, unloads Ollama, or calls /v1/unload."""
    if is_managed_llama_url(base_url, config):
        return stop_managed_llama(config)

    low = (base_url or "").lower()
    if ":11434" in low:
        ollama_root = base_url.split("/v1")[0].rstrip("/")
        targets = [model] if model else []
        if not targets:
            try:
                with urllib.request.urlopen(ollama_root + "/api/ps", timeout=5) as r:
                    ps = json.loads(r.read().decode("utf-8", errors="replace"))
                    targets = [m.get("name") for m in (ps.get("models") or []) if m.get("name")]
            except Exception:
                pass
        if not targets:
            return True, "Ollama has no models loaded in VRAM."
        unloaded = []
        for m in targets:
            try:
                req = urllib.request.Request(
                    ollama_root + "/api/generate",
                    data=json.dumps({"model": m, "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    r.read()
                unloaded.append(m)
            except Exception:
                pass
        return bool(unloaded), f"Unloaded Ollama model(s): {', '.join(unloaded) or 'none'}"

    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if not url.endswith("/v1"):
        url += "/v1"
    unload_url = url + "/unload"
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(unload_url, data=b"{}", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            txt = r.read().decode("utf-8", errors="replace")[:200]
            return True, f"Unloaded LLM ({r.status}): {txt}"
    except Exception as exc:
        return False, f"Unload skipped/unavailable ({unload_url}): {exc}"


def list_llm_models(base_url: str, api_key: str = "") -> list[str]:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    headers = {}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(url + "/models", headers=headers)
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    return [m.get("id") for m in data.get("data", []) if m.get("id")]


def format_cast_sheet(cast_items: list[dict[str, Any]], refmods: list[dict[str, Any]]) -> str:
    lines = []
    img_i = 0
    vid_i = 0
    aud_i = 0
    for ci in cast_items or []:
        if not ci.get("enabled", True) or not ci.get("filename"):
            continue
        t = str(ci.get("type", "image")).lower()
        if t == "image":
            img_i += 1
            tag = f"<Picture {img_i}>"
        elif t == "video":
            vid_i += 1
            tag = f"<Video {vid_i}>"
        else:
            aud_i += 1
            tag = f"<Audio {aud_i}>"
        label = ci.get("label") or ci.get("filename")
        notes = f" — {ci['notes']}" if ci.get("notes") else ""
        lines.append(f"- {tag} = {label}{notes}")
    rm_slot = 0
    for rm in refmods or []:
        if not rm.get("enabled", True) or not rm.get("name"):
            continue
        rm_slot += 1
        label = rm.get("label") or rm["name"]
        notes = f" — {rm['notes']}" if rm.get("notes") else ""
        lines.append(f"- <RefMod {rm_slot}:{label}> = {label} (strength {rm.get('strength', 1.0)}){notes}")
    return "\n".join(lines) if lines else "(No reference images or RefMods attached — pure text-to-video.)"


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
) -> list[dict[str, Any]]:
    cast_text = format_cast_sheet(cast_items, refmods)
    no_think_hint = "\n/no_think" if disable_thinking else ""
    user_msg = f"""CAST & REFERENCE TAGS (use these exact tags in your prompts):
{cast_text}

SCENE BRIEF / OVERALL DIRECTION:
{scene_brief}

TARGET STRUCTURE:
- Plan ALL {num_takes} consecutive takes in ONE response (do NOT stop after Take 1!).
- Default duration is {default_duration} seconds per take (4 to 12 seconds each).
- Take 1 MUST have "transition": "new".
- For Takes 2..{num_takes}, set "transition": "continue" for seamless motion/audio continuation from the prior take, OR "transition": "cut" ONLY when a deliberate angle/location cut serves the brief.
- CRITICAL: Each take's "prompt" string is sent VERBATIM to the video model! Strictly follow EVERY formatting rule, section header, and stylistic requirement from your System Prompt inside each take's "prompt" field (use \\n for line breaks inside JSON strings).

Return ONLY a valid JSON object matching this exact schema:
{{
  "takes": [
    {{
      "title": "Short 3-5 word beat title",
      "transition": "new" | "continue" | "cut",
      "duration": {default_duration},
      "beat_goal": "1 sentence describing what must happen in this take for QC verification",
      "prompt": "VERBATIM video prompt strictly following the System Prompt's structure and using exact <Picture N> / <RefMod N:...> cast tags."
    }}
  ]
}}{no_think_hint}"""

    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=900,
        disable_thinking=disable_thinking,
        config=config,
    )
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
        fallback = _parse_plaintext_takes(raw, num_takes, default_duration)
        if not fallback:
            raise ValueError(f"Could not parse takes from LLM output:\n{raw[:800]}")
        return fallback

    takes = []
    for idx, t in enumerate(raw_takes[: max(1, num_takes)]):
        trans = "new" if idx == 0 else str(t.get("transition", "continue")).lower()
        if trans not in ("new", "continue", "cut"):
            trans = "continue"
        dur = float(t.get("duration", default_duration))
        dur = max(4.0, min(15.0, dur))
        takes.append({
            "index": idx + 1,
            "title": str(t.get("title") or f"Take {idx + 1}"),
            "transition": trans,
            "duration": dur,
            "beat_goal": str(t.get("beat_goal") or ""),
            "prompt": str(t.get("prompt") or "").strip(),
        })
    return takes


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
) -> dict[str, Any]:
    """Review First, Middle, and Last frames of a rendered take with Vision LLM."""
    cast_text = format_cast_sheet(cast_items, refmods)
    no_think_hint = "\n/no_think" if disable_thinking else ""
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"You are inspecting 3 chronological keyframes (FIRST, MIDDLE, LAST) from rendered Take #{take['index']}.\n\n"
                f"CAST TAGS:\n{cast_text}\n\n"
                f"SCENE BRIEF:\n{scene_brief}\n\n"
                f"TAKE BEAT GOAL: {take.get('beat_goal', '')}\n"
                f"PROMPT USED: {take.get('prompt', '')}\n\n"
                "Grade this take honestly:\n"
                "- PASS if it follows the beat reasonably well, has usable anatomy/faces, real motion progression across first->middle->last, and matches the lighting/tone.\n"
                "- FAIL ONLY for serious problems: frozen/static clip, badly mangled anatomy/face distortion, completely ignored the core action, wrong subject/framing, or heavy visual glitch.\n"
                "- If FAIL, write an improved `fix_prompt` (full prompt keeping exact cast tags) that fixes the issue on retry.\n\n"
                'Return ONLY JSON: {"verdict": "PASS" | "FAIL", "score": 1-10, "summary": "1-2 sentence visual observation", "fix_prompt": "improved prompt if FAIL else empty string"}'
                + no_think_hint
            ),
        }
    ]
    for fr in frames:
        if os.path.isfile(fr["path"]):
            content.append({"type": "text", "text": f"[{fr['label'].upper()} FRAME @ {fr.get('time_s', 0)}s]"})
            content.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"])}})

    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": "You are a sharp, pragmatic visual QC supervisor for AI video takes. Respond with pure JSON only."},
            {"role": "user", "content": content},
        ],
        temperature=0.3,
        max_tokens=2048,
        timeout=600,
        disable_thinking=disable_thinking,
        config=config,
    )
    res = _extract_json_payload(raw)
    verdict = str(res.get("verdict", "")).strip().upper() if isinstance(res, dict) else ""
    if verdict not in ("PASS", "FAIL"):
        raise ValueError("Vision QC did not return an explicit PASS or FAIL.")
    score = int(res.get("score", 0))
    if not 1 <= score <= 10:
        raise ValueError("Vision QC needs a score between 1 and 10.")
    return {
        "verdict": verdict,
        "score": score,
        "summary": str(res.get("summary", "")).strip(),
        "fix_prompt": str(res.get("fix_prompt", "")).strip(),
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
    """Use Vision on Previous Take's First/Middle/Last frames to continuity-lock Next Take's prompt."""
    cast_text = format_cast_sheet(cast_items, refmods)
    no_think_hint = "\n/no_think" if disable_thinking else ""
    mode_desc = (
        "SEAMLESS CONTINUATION (uninterrupted shot from the exact LAST frame — match pose, framing, lighting, expression, and motion velocity, then evolve smoothly into the next beat!)"
        if next_take.get("transition") == "continue"
        else "DELIBERATE CUT (new camera angle/framing, but preserve exact wardrobe, lighting palette, environment, and emotional continuity from the previous take!)"
    )
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Look carefully at the FIRST, MIDDLE, and LAST frames of Take #{prev_take['index']} that just finished rendering.\n\n"
                f"CAST & REF TAGS:\n{cast_text}\n\n"
                f"OVERALL SCENE BRIEF:\n{scene_brief}\n\n"
                f"PREVIOUS TAKE (#{prev_take['index']}) PROMPT:\n{prev_take.get('prompt', '')}\n\n"
                f"UPCOMING TAKE (#{next_take['index']}) TRANSITION: {mode_desc}\n"
                f"UPCOMING BEAT GOAL: {next_take.get('beat_goal', '')}\n"
                f"UPCOMING DRAFT PROMPT:\n{next_take.get('prompt', '')}\n\n"
                "Rewrite/refine the UPCOMING TAKE prompt so it locks visually onto what actually rendered in the previous take's frames (especially the LAST frame) while executing the upcoming beat cleanly, preserving exact cast reference tags, and STRICTLY keeping the exact section structure/formatting from your System Prompt (use \\n for line breaks inside JSON strings).\n"
                'Return ONLY JSON: {"prompt": "final refined verbatim prompt"}'
                + no_think_hint
            ),
        }
    ]
    for fr in prev_frames:
        if os.path.isfile(fr["path"]):
            content.append({"type": "text", "text": f"[PREVIOUS TAKE {fr['label'].upper()} FRAME @ {fr.get('time_s', 0)}s]"})
            content.append({"type": "image_url", "image_url": {"url": _img_to_data_url(fr["path"])}})

    raw = _llm_chat(
        base_url=llm_url,
        api_key=api_key,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        temperature=0.5,
        max_tokens=2048,
        timeout=600,
        disable_thinking=disable_thinking,
        config=config,
    )
    try:
        res = _extract_json_payload(raw)
        refined = str(res.get("prompt", "")).strip() if isinstance(res, dict) else ""
    except ValueError:
        refined = _strip_think_and_fences(raw).strip().strip('"')
    return refined or next_take.get("prompt", "")
