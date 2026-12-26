"""Portable AV latent checkpoint store for Crafty LLM Showrunner.

Saves MiniMax H3 NestedTensor (video + audio) or generic video latents under:
    <data_dir>/continuity/<session_id>/<clip_id>.safetensors
    <data_dir>/continuity/<session_id>/<clip_id>.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = _PACKAGE_DIR / "data"

_LOCK = threading.Lock()


def sanitize_id(raw: str, fallback: str = "default") -> str:
    raw = (raw or "").strip()
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_")[:80]
    if not raw.isascii() and not re.search("[a-zA-Z]", cleaned):  # a name in another script: too little is left to tell it from the next one
        cleaned = f"{cleaned}_{hashlib.sha1(raw.encode()).hexdigest()[:8]}".strip("_")
    return cleaned or fallback


def get_continuity_root(data_dir: str | Path | None = None) -> Path:
    base = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    root = base / "continuity"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_session_dir(session_id: str, data_dir: str | Path | None = None, create: bool = False) -> Path:
    sid = sanitize_id(session_id, "default")
    sdir = get_continuity_root(data_dir) / sid
    if create:
        sdir.mkdir(parents=True, exist_ok=True)
    return sdir


def _replace(src: str, dst: Path) -> None:
    """os.replace, but patient: on Windows a virus scanner or indexer can hold the old file for a moment."""
    for wait in (0.02, 0.05, 0.1, 0.2, 0.0):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not wait:
                raise
            time.sleep(wait)


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path, metadata: dict[str, str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt-", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_path, metadata=metadata)
        _replace(tmp_path, dst)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_json(obj: Any, dst: Path) -> None:
    """Write JSON so that a crash or a full disk leaves the old file, never half of a new one."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".meta-", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp_path, dst)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class ContinuityVault:
    """Thread-safe disk store for AV latent continuity checkpoints."""

    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR

    def save_checkpoint(
        self,
        session_id: str,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor | None = None,
        *,
        clip_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        draft: torch.Tensor | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """`draft` is the video before its Hi-Res pass, if it had one. It is often smaller."""
        sid = sanitize_id(session_id, "default")
        cid = sanitize_id(clip_id, "") if clip_id else f"clip_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        sdir = get_session_dir(sid, self.data_dir, create=True)

        tensors: dict[str, torch.Tensor] = {
            "video": video_latent.detach().to(device="cpu").contiguous(),
        }
        if audio_latent is not None:
            tensors["audio"] = audio_latent.detach().to(device="cpu").contiguous()
        if draft is not None:
            tensors["draft"] = draft.detach().to(device="cpu").contiguous()

        now = time.time()
        meta: dict[str, Any] = {
            "clip_id": cid,
            "id": cid,
            "session_id": sid,
            "created_at": now,
            "has_audio": audio_latent is not None,
            "video_shape": list(tensors["video"].shape),
            "audio_shape": list(tensors["audio"].shape) if "audio" in tensors else None,
        }
        if isinstance(metadata, dict):
            for k, v in metadata.items():
                if k not in ("video", "audio"):
                    try:
                        json.dumps(v)
                        meta[k] = v
                    except (TypeError, ValueError):
                        meta[k] = str(v)

        st_path = sdir / f"{cid}.safetensors"
        js_path = sdir / f"{cid}.json"
        with _LOCK:
            _atomic_save_safetensors(tensors, st_path, {"crafty_continuity_meta": json.dumps(meta, ensure_ascii=False)})
            _atomic_write_json(meta, js_path)
        return cid, meta

    def load_checkpoint(
        self,
        session_id: str,
        clip_id: str,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        sid = sanitize_id(session_id, "default")
        cid = sanitize_id(clip_id, "")
        if not cid:
            raise ValueError("Continuity clip_id is empty.")
        sdir = get_session_dir(sid, self.data_dir, create=False)
        st_path = sdir / f"{cid}.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Continuity checkpoint not found: {sid}/{cid}")

        tensors = load_file(str(st_path), device=device)
        video = tensors["video"].clone()
        audio = tensors["audio"].clone() if "audio" in tensors else None

        return video, audio, self.about(sid, cid)

    def about(self, session_id: str, clip_id: str) -> dict[str, Any]:
        """What was written down about a clip when it was saved: its size, length and what it went on from."""
        path = get_session_dir(session_id, self.data_dir) / f"{sanitize_id(clip_id, '')}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def has(self, session_id: str, clip_id: str) -> bool:
        return bool(clip_id) and (get_session_dir(session_id, self.data_dir) / f"{sanitize_id(clip_id, '')}.safetensors").is_file()

    def load_draft(self, session_id: str, clip_id: str) -> torch.Tensor | None:
        """The video of a clip before its Hi-Res pass, if it had one."""
        path = get_session_dir(sanitize_id(session_id, "default"), self.data_dir, create=False) / f"{sanitize_id(clip_id, '')}.safetensors"
        with safe_open(str(path), framework="pt") as clip:
            return clip.get_tensor("draft").clone() if "draft" in clip.keys() else None

    def list_clips(self, session_id: str) -> list[dict[str, Any]]:
        sid = sanitize_id(session_id, "default")
        sdir = get_session_dir(sid, self.data_dir, create=False)
        if not sdir.is_dir():
            return []
        clips: list[dict[str, Any]] = []
        for st_file in sdir.glob("*.safetensors"):
            cid = st_file.stem
            meta = self.about(sid, cid)
            st = st_file.stat()
            meta.setdefault("clip_id", cid)
            meta.setdefault("id", cid)
            meta.setdefault("session_id", sid)
            meta.setdefault("created_at", st.st_mtime)
            meta["size_bytes"] = st.st_size
            clips.append(meta)
        clips.sort(key=lambda c: float(c.get("created_at", 0.0)))
        return clips

    def get_latest_clip_id(self, session_id: str) -> str:
        clips = self.list_clips(session_id)
        if not clips:
            return ""
        return str(clips[-1].get("clip_id") or clips[-1].get("id") or "")

    def delete_session(self, session_id: str) -> bool:
        sid = sanitize_id(session_id, "default")
        sdir = get_session_dir(sid, self.data_dir, create=False)
        if sdir.is_dir():
            shutil.rmtree(sdir, ignore_errors=True)
            return True
        return False


_DEFAULT_VAULT = ContinuityVault(DEFAULT_DATA_DIR)


def get_default_vault() -> ContinuityVault:
    return _DEFAULT_VAULT
