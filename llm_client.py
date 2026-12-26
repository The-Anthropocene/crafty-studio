"""One way to talk to a language model, whoever made the server.

Every server speaks OpenAI's /v1/chat/completions. They differ in the rest: how much text fits, how thinking is switched
off, whether an answer can be tied to a form, and how the model leaves the graphics card before a render. This file knows
those differences, so that nothing else has to. It also starts and stops a llama-server of our own, if you want that.
"""

from __future__ import annotations

import base64
import contextvars
import dataclasses
import http.client
import io
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from PIL import Image

CANCELLED: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar("crafty_llm_cancelled", default=None)
PROGRESS: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar("crafty_llm_progress", default=None)

CONTEXT = 32768  # a plan of six takes needs about 14,000 tokens, so does a review with its eight frames, and some models think first
UNTOLD = 16384  # what we take for the context of a server that does not say
THOUGHTS = 6000  # tokens of room for a model that thinks before it answers
PICTURE = 1040  # tokens of a picture on our own server, at most: 32 x 32 pixels each. A frame of 1376 x 768 has 1,032
VISION_FIT_MARGIN_MIB = 1600  # MiB left free for --fit when an mmproj is attached (default 1024 MiB can OOM mtmd on 12 GB cards)
IDLE_SECONDS = 600  # how long a server may be silent, which it is while it loads a model or reads a long prompt


class LLMError(RuntimeError):
    """Something about the language model that you can do something about."""


class NobodyThere(LLMError):
    pass


def _raise_if_cancelled() -> None:
    """The thread of a stopped request lives on. It must not ask again, and above all not start the model again."""
    flag = CANCELLED.get()
    if flag is not None and flag.is_set():
        raise RuntimeError("Stopped by user")


def _tell(message: str) -> None:
    if tell := PROGRESS.get():
        tell(message)


# ── Addresses and requests ──────────────────────────────────────────────────

def normalize_llm_chat_url(base_url: str, config: dict[str, Any] | None = None) -> str:
    """The full address of /chat/completions, from whatever was typed: `127.0.0.1:8190`, `.../v1` or all of it."""
    raw = str(base_url or "").strip()
    if not raw and isinstance(config, dict):
        raw = str(config.get("llm_url") or "").strip()
        if not raw:
            preset = (config.get("llm_presets") or {}).get(str(config.get("active_preset") or "local_llama")) or {}
            raw = str(preset.get("llm_url") or "").strip()
    if not raw:
        raise ValueError(
            "No language model address is set. Open Settings in Showrunner and enter one, "
            "for example http://127.0.0.1:8190/v1 for llama-server, or pick a connection in the header."
        )
    if "://" not in raw:
        if raw.startswith("/"):
            raise ValueError(f"'{raw}' is not a full language model address. Enter one like http://127.0.0.1:8190/v1 in Settings.")
        raw = "http://" + raw
    url = raw.rstrip("/").removesuffix("/chat/completions")
    # Some services have a path of their own, like Gemini's /v1beta/openai
    if not re.search(r"/(v\d+\w*|openai)(/|$)", urllib.parse.urlsplit(url).path):
        url += "/v1"
    return url + "/chat/completions"


def _open(url: str, key: str, body: Any = None, timeout: float = 10):
    headers = {"Content-Type": "application/json", "User-Agent": "CraftyShowrunner"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout)


def _said(error: urllib.error.HTTPError) -> str:
    """The reason a server gives, without the JSON around it."""
    text = error.read().decode("utf-8", errors="replace")
    try:
        said = json.loads(text)
        for key in ("error", "detail", "message"):
            if isinstance(said, dict) and said.get(key):
                said = said[key]
        text = said.get("message") or json.dumps(said) if isinstance(said, dict) else str(said)
    except ValueError:
        pass
    return text.strip()[:500]


# ── Servers ─────────────────────────────────────────────────────────────────

NAMES = {
    "ollama": "Ollama", "unsloth": "Unsloth Studio", "lmstudio": "LM Studio", "llama.cpp": "llama-server",
    "router": "llama-server", "other": "the server",
}
_PROBES: tuple[tuple[str, str, Callable[[dict[str, Any]], bool]], ...] = (  # where to look, and what only that server says
    ("/api/version", "ollama", lambda d: "version" in d),
    ("/api/health", "unsloth", lambda d: "unsloth" in str(d.get("service")).lower()),
    ("/api/v1/models", "lmstudio", lambda d: isinstance(d.get("models"), list)),
    ("/props", "router", lambda d: d.get("role") == "router"),
    ("/props", "llama.cpp", lambda d: "default_generation_settings" in d),
)
_NO_THINKING = {
    "ollama": {"think": False}, "unsloth": {"enable_thinking": False}, "lmstudio": {"reasoning_effort": "none"},
    "llama.cpp": {"chat_template_kwargs": {"enable_thinking": False}, "thinking_budget_tokens": 0},
    "router": {"chat_template_kwargs": {"enable_thinking": False}, "thinking_budget_tokens": 0},
    "other": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"},
}
# How far a word may be from the likeliest one, beside the temperature. Near is what Qwen gives for answers without thinking,
# and is for reviews and small changes. Far is what Google gives for Gemma, and is for new shots.
_NEAR, _FAR = {"top_p": 0.8, "top_k": 20, "min_p": 0}, {"top_p": 0.95, "top_k": 64, "min_p": 0}
_kinds: dict[str, tuple[str, float]] = {}       # server -> what it is, and when we asked
_refused: dict[tuple[str, str], set[str]] = {}  # (server, model) -> what it does not understand
_thinkers: set[tuple[str, str]] = set()         # (server, model) that thinks even when it is asked not to
_last_used: dict[str, str] = {}                 # server -> the model to load again after a render


@dataclasses.dataclass(frozen=True)
class Model:
    id: str
    loaded: bool | None = None  # None: the server does not say
    sees: bool | None = None  # whether it can look at pictures
    context: int = 0  # how many tokens fit, or 0 if unknown


HERE = ("127.0.0.1", "localhost", "::1")


def runs_beside(config: dict[str, Any], url: str) -> bool:
    """Whether the language model runs on the same PC as the server at this address, and may want the same graphics card."""
    try:
        server = Server(config)
    except ValueError:  # there is no address in the settings yet
        return False
    host = urllib.parse.urlsplit(url).hostname
    return host == urllib.parse.urlsplit(server.root).hostname or server.here and host in HERE


class Server:
    """The server in the settings, and the model on it."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.base = normalize_llm_chat_url("", config).removesuffix("/chat/completions")
        parts = urllib.parse.urlsplit(self.base)
        self.root = f"{parts.scheme}://{parts.netloc}"
        self.key = str(config.get("llm_api_key") or "").strip()
        self.wanted = str(config.get("llm_model") or "").strip()
        self.room = int(config.get("llama_ctx_size") or CONTEXT)
        self.managed = is_managed_llama_url(self.base, config)
        self.here = parts.hostname in HERE

    def call(self, url: str, body: Any = None, timeout: float = 10) -> Any:
        """One request for JSON. `url` may start at the server."""
        url = url if "://" in url else self.root + url
        try:
            with _open(url, self.key, body, timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                where = " Create one in Unsloth under Settings, API." if ":8888" in self.root else ""
                raise LLMError(f"{self.root} did not accept the API key. Paste a valid one in Settings.{where}") from exc
            raise
        except TimeoutError as exc:
            raise LLMError(f"{self.root} did not answer in time.") from exc
        except (OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            raise NobodyThere(f"Nothing answers at {self.root} ({reason}). Start the server, or choose another connection in Settings.") from exc

    @property
    def kind(self) -> str:
        if self.managed:
            return "llama.cpp"
        known, asked = _kinds.get(self.root, ("", 0.0))
        if not known or time.time() - asked > 300:
            was, known, late = known, "other", False
            for path, kind, fits in _PROBES:
                try:
                    answer = self.call(path, timeout=4)
                except NobodyThere:
                    raise
                except (LLMError, ValueError, urllib.error.HTTPError) as exc:
                    late = late or isinstance(exc.__cause__, TimeoutError)
                    continue
                if isinstance(answer, dict) and fits(answer):
                    known = kind
                    break
            if late and was and known == "other":  # too busy to say, as during a render. It is still what it was.
                known = was
            _kinds[self.root] = known, time.time()
        return known

    @property
    def name(self) -> str:
        return NAMES[self.kind]

    # ── Its models

    def models(self) -> list[Model]:
        """What the server has. Each one says it in its own words."""
        if self.kind == "ollama":
            running = {m.get("name"): int(m.get("context_length") or 0) for m in self.call("/api/ps").get("models") or []}
            return [Model(m["name"], m["name"] in running, None, running.get(m["name"], 0)) for m in self.call("/api/tags").get("models") or []]
        if self.kind == "lmstudio":
            return [
                Model(m["key"], bool(m.get("loaded_instances")), (m.get("capabilities") or {}).get("vision"),
                      min([int(i.get("config", {}).get("context_length") or 0) for i in m.get("loaded_instances") or []] or [int(m.get("max_context_length") or 0)]))
                for m in self.call("/api/v1/models")["models"] if m.get("type") == "llm"
            ]
        try:
            rows = self.call(self.base + "/models").get("data") or []
        except urllib.error.HTTPError:
            if self.kind != "other" or not self.wanted:
                raise
            rows = []  # not every service has a list. The name you typed will do.
        return [_model_from(row) for row in rows if row.get("id")]

    def model(self) -> Model:
        """The model to use: the one you chose, or else the one that is loaded."""
        found = self.models()
        if self.kind == "llama.cpp":  # it has one, whatever it is called
            props = self.call("/props")
            sees = (props.get("modalities") or {}).get("vision")
            return Model(found[0].id if found else self.wanted, True, sees, int((props.get("default_generation_settings") or {}).get("n_ctx") or 0))
        name = self.wanted or next((m.id for m in found if m.loaded), "") or _last_used.get(self.root, "") or (found[0].id if len(found) == 1 else "")
        if not name:
            raise LLMError(f"No model is chosen, and {self.name} has none loaded. Choose one in Settings.")
        chosen = next((m for m in found if m.id.lower().removesuffix(":latest") == name.lower().removesuffix(":latest")), None)
        if chosen is None:
            if self.kind != "other" and found:
                raise LLMError(f"There is no model called {name} in {self.name}. Choose another one in Settings, such as {found[0].id}.")
            chosen = Model(name)
        if self.kind == "ollama":
            about = self.call("/api/show", {"model": chosen.id})
            most = next((int(v) for k, v in (about.get("model_info") or {}).items() if k.endswith(".context_length")), self.room)
            chosen = dataclasses.replace(chosen, sees="vision" in (about.get("capabilities") or ["vision"]), context=min(self.room, most))
        _last_used[self.root] = chosen.id
        return chosen

    def ready(self) -> Model:
        """The model, loaded and with enough room to write a plan."""
        if self.managed:
            ensure_managed_llama_running(self.config)
        model = self.model()
        if self.kind == "unsloth" and not model.loaded:
            _tell(f"Loading {model.id} in Unsloth Studio...")
            path, _, quant = model.id.partition(":")
            answer = self.call("/v1/load", {"model_path": path, "use_saved_settings": True, **({"gguf_variant": quant} if quant else {})}, timeout=1800)
            model = self.model()
            if not model.loaded:
                raise LLMError(f"Unsloth Studio could not load {model.id}: {str(answer)[:300]}")
        if self.kind == "lmstudio" and (not model.loaded or model.context < self.room):
            # Opened by a request, LM Studio gives a model 4,096 tokens. Our instructions alone fill that.
            most = next((int(m.get("max_context_length") or 0) for m in self.call("/api/v1/models")["models"] if m.get("key") == model.id), 0)
            room = min(self.room, most or self.room)
            if not model.loaded or model.context < room:
                _tell(f"Loading {model.id} in LM Studio...")
                if model.loaded:
                    self.unload()
                self.call("/api/v1/models/load", {"model": model.id, "context_length": room}, timeout=1800)
                model = dataclasses.replace(model, loaded=True, context=room)
        return model

    def unload(self) -> tuple[bool, str]:
        """Free the graphics card. Says what happened, because a model that stays is a render that crawls."""
        if self.managed:
            return stop_managed_llama(self.config)
        if self.kind in ("llama.cpp", "other"):
            if not self.here:
                return True, f"The language model runs on {urllib.parse.urlsplit(self.root).hostname}, so there is nothing to free here."
            tip = " Start it with --sleep-idle-seconds 5, or let Showrunner start it." if self.kind == "llama.cpp" else ""
            return False, f"The language model at {self.root} cannot be unloaded from outside, so it keeps its share of the memory.{tip}"
        plain = lambda name: name.lower().split(":")[0] if self.kind == "unsloth" else name.lower().removesuffix(":latest")  # noqa: E731
        ours = {plain(n) for n in (self.wanted, _last_used.get(self.root, "")) if n}
        loaded = {plain(m.id): m.id for m in self.models() if m.loaded}
        others = sorted(name for key, name in loaded.items() if ours and key not in ours)
        for name in (name for key, name in loaded.items() if name not in others):
            if self.kind == "ollama":
                self.call("/api/generate", {"model": name, "keep_alive": 0}, timeout=60)
            elif self.kind == "unsloth":
                self.call("/v1/unload", {"model_path": name.split(":")[0]}, timeout=180)
            elif self.kind == "router":
                self.call("/models/unload?wait=1", {"model": name}, timeout=60)
            else:
                rows = [m for m in self.call("/api/v1/models")["models"] if m.get("key") == name]
                for instance in rows[0]["loaded_instances"] if rows else []:
                    self.call("/api/v1/models/unload", {"instance_id": instance["id"]}, timeout=60)
        freed = [name for name in loaded.values() if name not in others]
        if stayed := [m.id for m in self.models() if m.loaded and plain(m.id) in map(plain, freed)] if freed else []:
            return False, f"{self.name} still has {stayed[0]} loaded, although it was asked to free it. Close it there."
        said = f"{self.name} freed {', '.join(freed)}." if freed else f"{self.name} had none of our models loaded."
        return True, said + (f" It still has {', '.join(others)} loaded, which takes memory from the render." if others else "")

    # ── Asking it something

    def ask(
        self, messages: list[dict[str, Any]], *, max_tokens: int = 8192, temperature: float = 0.6,
        schema: dict[str, Any] | None = None, needs_pictures: bool = False, new_shots: bool = False,
    ) -> Answer:
        """Ask, and adapt to what this server and model can do.

        `schema` ties the answer to a form, wherever the server can. `needs_pictures` is for questions that make no sense
        without them. For others, a model that cannot see gets the text alone. `new_shots` is for writing them: that may stray
        further, and take its time to think if the settings allow it. Reviews and small changes never think.
        """
        _raise_if_cancelled()
        think = new_shots and not self.config.get("disable_thinking", True)
        model, shown, crashed = self.ready(), _has_pictures(messages), False
        if shown and model.sees is False:
            messages = self._without_pictures(messages, model, needs_pictures)
        while True:
            try:
                answer = self._request(model, messages, max_tokens, temperature, schema, think, _FAR if new_shots else _NEAR)
            except _NoPictures:
                messages = self._without_pictures(messages, model, needs_pictures)
                continue
            except _Crashed as exc:
                if crashed:
                    raise LLMError(f"llama-server stopped working twice in the middle of an answer: {' | '.join(_llama_log(self.config)[-5:]) or exc}") from exc
                crashed = True
                _tell("llama-server stopped working in the middle of an answer. Starting it again...")
                model = self.ready()
                continue
            if think or (self.root, model.id) in _thinkers or not answer.thinks:
                break
            _thinkers.add((self.root, model.id))  # although it was asked not to, so from now on it gets room for that
            if answer.finish != "length":
                break
        answer.model, answer.saw_pictures = model, shown and _has_pictures(messages)
        if not answer.text.strip():
            if answer.finish == "length":
                raise LLMError(f"{model.id} used up its whole answer thinking. Switch thinking off for it, or raise the longest answer in Settings.")
            raise LLMError(f"{model.id} gave an empty answer. Try again, or try another model.")
        return answer

    def _without_pictures(self, messages: list[dict[str, Any]], model: Model, needed: bool) -> list[dict[str, Any]]:
        if needed:
            raise LLMError(f"{model.id} cannot look at pictures, so it cannot judge a take. Choose a vision model in Settings.")
        _tell(f"{model.id} cannot look at pictures. It only gets the names and notes of your cast.")
        # Told to name hair and clothes, it would make them up
        note = "You cannot see pictures, so the ones named here are missing. Do not make up what is on them: write only what is noted, and that somebody looks exactly as in their <Picture N>."
        return [
            {**m, "content": "\n".join([note, *(p["text"] for p in m["content"] if p.get("type") == "text")])} if isinstance(m["content"], list) else m
            for m in messages
        ]

    def _request(
        self, model: Model, messages: list[dict[str, Any]], max_tokens: int, temperature: float, schema: Any, think: bool, choice: dict[str, float],
    ) -> Answer:
        least = min(max(max_tokens, 600), 2048)  # what an answer needs: a whole prompt and what goes around it
        if think or (self.root, model.id) in _thinkers:  # its thoughts count too
            max_tokens, least = max_tokens + THOUGHTS, least + THOUGHTS
        messages = _fitted(messages, (model.context or UNTOLD) - least, PICTURE * 1024 if self.managed else None)
        if model.context:
            left = model.context - _size(messages)
            if left < 600:
                raise LLMError(f"This does not fit: {model.id} has room for {model.context:,} tokens. {self._more_room}")
            max_tokens = min(max_tokens, left)
        if not think and re.search(r"qwen-?3(?![.\d])", model.id, re.I) and self.kind in ("lmstudio", "other"):
            messages = [*messages[:-1], _with_text(messages[-1], "\n/no_think")]  # the only switch they have for it
        if self.kind == "ollama":  # its /v1 has no way to ask for more than 4,096 tokens of context
            url = self.root + "/api/chat"
            body = {"model": model.id, "messages": [_for_ollama(m) for m in messages], "stream": True,
                    "options": {"num_ctx": model.context, "num_predict": max_tokens, "temperature": temperature, **choice}}
            extras = {**({} if think else _NO_THINKING["ollama"]), **({"format": schema} if schema else {})}
        else:
            url = self.base + "/chat/completions"
            body = {"model": model.id, "messages": messages, "stream": True, "max_tokens": max_tokens}
            # OpenAI's own API only has top_p, so an unknown service gets no more than that
            extras = {"temperature": temperature, **({"top_p": choice["top_p"]} if self.kind == "other" else choice)}
            if not think:
                extras |= _NO_THINKING[self.kind]
            elif self.kind in ("llama.cpp", "router"):
                extras["thinking_budget_tokens"] = min(THOUGHTS, max_tokens // 2)  # then it has to come to its answer
            if schema:
                extras["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        refused = set(_refused.get((self.root, model.id), ()))
        while True:
            _raise_if_cancelled()
            sent = {**body, **{k: v for k, v in extras.items() if k not in refused}}
            if "max_tokens" in refused and "max_tokens" in sent:  # newer OpenAI models have another name for it
                sent["max_completion_tokens"] = sent.pop("max_tokens")
            try:
                answer = _read_answer(url, self.key, sent)
            except urllib.error.HTTPError as exc:
                said = _said(exc)
                if (more := _what_it_refuses(said, exc.code, sent, extras)) is None:
                    raise self._in_words(exc.code, said, model) from exc
                refused |= more
                continue
            except ValueError as exc:
                raise LLMError(f"{self.root} sent something that is not an answer. Is it the address of a language model? ({exc})") from exc
            except (OSError, http.client.HTTPException) as exc:
                _raise_if_cancelled()
                if self.managed and _llama_crashed():
                    raise _Crashed(exc) from exc
                raise LLMError(f"The connection to {self.root} was lost ({getattr(exc, 'reason', exc) or type(exc).__name__}).") from exc
            if self.managed and not answer.finish and _llama_crashed():  # half an answer looks like a whole one that just ends
                raise _Crashed("the answer broke off")
            _refused[self.root, model.id] = refused  # only what an answer has proven, not guesses after another problem
            return answer

    @property
    def _more_room(self) -> str:  # only some take the context size from our Settings
        where = "Settings" if self.managed or self.kind in ("ollama", "lmstudio") else self.name
        return f"Raise the context size in {where}, or shorten the brief and the cast."

    def _in_words(self, code: int, said: str, model: Model) -> LLMError:
        if code in (401, 403):
            return LLMError(f"{self.root} did not accept the API key. Paste a valid one in Settings.")
        if re.search(r"context|too long|maximum.{0,20}token", said, re.I) and re.search(r"exceed|too long|maximum|larger|length", said, re.I):
            return LLMError(f"This does not fit in the context of {model.id}. {self._more_room} ({said})")
        return LLMError(f"{self.root} refused the request ({code}): {said}")


@dataclasses.dataclass
class Answer:
    text: str
    finish: str = ""
    thought: int = 0  # characters it spent on thinking
    model: Model | None = None
    saw_pictures: bool = False

    @property
    def thinks(self) -> bool:
        """Some say so, and some only have nothing left to say when their room is used up."""
        return self.thought > 0 or self.finish == "length" and not self.text.strip()


class _NoPictures(Exception):
    pass


class _Crashed(Exception):
    """Our own llama-server died while it was answering."""


def _model_from(row: dict[str, Any]) -> Model:
    """A row of /v1/models. OpenAI only promises an id. What else there is differs, so take what is there."""
    can, inputs = row.get("capabilities"), (row.get("architecture") or {}).get("input_modalities")
    sees = can.get("vision") if isinstance(can, dict) else "image" in inputs if inputs else "multimodal" in can if isinstance(can, list) else None
    status = row["status"].get("value") if isinstance(row.get("status"), dict) else None
    loaded = row["loaded"] if isinstance(row.get("loaded"), bool) else status in ("loaded", "sleeping") if status else None
    context = next((int(row[k]) for k in ("context_length", "max_model_len", "max_context_length") if row.get(k)), 0)
    return Model(str(row["id"]), loaded, sees, context if loaded is not False else 0)


def _what_it_refuses(said: str, code: int, sent: dict[str, Any], extras: dict[str, Any]) -> set[str] | None:
    """Which of the optional parts of a request to leave out next time, or None if that is not the problem."""
    low = said.lower()
    if _has_pictures(sent["messages"]) and re.search(r"image|vision|mmproj|multimodal|multi-modal", low) and "context" not in low:
        raise _NoPictures
    if "max_completion_tokens" in low and "max_tokens" in sent:
        return {"max_tokens"}
    open_ = [k for k in extras if k in sent]
    if named := {k for k in open_ if k in low}:
        return named
    if code not in (400, 422, 501) or re.search(r"context|too long|not found|does not exist|quota|billing", low):
        return None
    thinking = {"think", "chat_template_kwargs", "enable_thinking", "reasoning_effort", "thinking_budget_tokens"}
    for guess in (thinking, {"response_format", "format"}, {"top_p", "top_k", "min_p"}, {"temperature"}):
        if left := guess & set(open_):
            return left
    return None


def _has_pictures(messages: list[dict[str, Any]]) -> bool:
    return any(m.get("images") or isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"]) for m in messages)


def _with_text(message: dict[str, Any], text: str) -> dict[str, Any]:
    content = message["content"]
    return {**message, "content": content + text if isinstance(content, str) else [*content, {"type": "text", "text": text}]}


def _for_ollama(message: dict[str, Any]) -> dict[str, Any]:
    """Ollama takes the pictures of a message apart from its text, and puts them where the text says [img]."""
    content = message["content"]
    if isinstance(content, str):
        return message
    pictures = [p["image_url"]["url"].split(",", 1)[-1] for p in content if p["type"] == "image_url"]
    return {"role": message["role"], "content": "\n".join(p.get("text", "[img]") for p in content), "images": pictures}


def _picture_size(url: str) -> int:
    """About how many tokens a vision model spends on a picture: one for every 32 x 32 pixels."""
    try:
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))) as im:
            return _tokens(im.width * im.height)
    except (OSError, ValueError):
        return 600


def _tokens(pixels: int) -> int:
    return pixels // 1000 + 8


def _size(messages: list[dict[str, Any]]) -> int:
    """About how many tokens these are. A little too many rather than too few."""
    parts = [p for m in messages for p in (m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}])]
    return sum(_picture_size(p["image_url"]["url"]) if p["type"] == "image_url" else len(p["text"]) * 10 // 36 + 8 for p in parts)


def _fitted(messages: list[dict[str, Any]], room: int, pixels: int | None = None) -> list[dict[str, Any]]:
    """The same messages in `room` tokens. The largest pictures shrink first, and none keeps more than so many `pixels`."""
    urls = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    sizes = sorted(map(_picture_size, urls))
    if not sizes:
        return messages
    most, left = _tokens(pixels) if pixels else sizes[-1], room - _size(messages) + sum(sizes)
    for place, size in enumerate(sizes):
        share = left // (len(sizes) - place)  # of what the smaller ones leave
        if size > share:
            most = min(most, max(share, 150))  # that is 512 x 288. With less there is nothing to see: rather say that it does not fit
            break
        left -= size
    if sizes[-1] <= most:
        return messages
    smaller = {url: _shrunk(url, most) for url in urls}
    return [
        {**m, "content": [{**p, "image_url": {"url": smaller[p["image_url"]["url"]]}} if p["type"] == "image_url" else p for p in m["content"]]}
        if isinstance(m["content"], list) else m for m in messages
    ]


def _shrunk(url: str, tokens: int) -> str:
    if _picture_size(url) <= tokens:
        return url
    try:
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))) as im:
            scale = ((tokens - 8) * 1000 / (im.width * im.height)) ** 0.5
            data = io.BytesIO()
            im.convert("RGB").resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS).save(data, format="JPEG", quality=90)
    except (OSError, ValueError):
        return url
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def _read_answer(url: str, key: str, body: dict[str, Any]) -> Answer:
    """Read an answer as it is written. That keeps slow answers from timing out, and Stop then stops the model too."""
    answer, told = Answer(""), 0.0
    with _open(url, key, body, IDLE_SECONDS) as r:
        for raw in r:
            _raise_if_cancelled()  # leaving closes the connection, and the server stops writing
            line = raw.decode("utf-8", errors="replace").strip().removeprefix("data:").strip()
            if line == "[DONE]":
                break
            if not line.startswith("{"):
                continue
            try:
                part = json.loads(line)
            except ValueError:  # not a stream after all, but one answer spread over several lines
                part = json.loads(raw + r.read())
            if part.get("error"):
                said = part["error"]
                raise LLMError(f"The model stopped with an error: {said.get('message', said) if isinstance(said, dict) else said}")
            choice = (part.get("choices") or [part])[0]  # Ollama has no choices
            words = choice.get("delta") or choice.get("message") or {}
            text = words.get("content") or ""
            answer.text += text if isinstance(text, str) else "".join(p.get("text", "") for p in text)
            answer.thought += len(words.get("reasoning_content") or words.get("reasoning") or words.get("thinking") or "")
            answer.finish = choice.get("finish_reason") or choice.get("done_reason") or answer.finish
            if time.time() - told > 0.7 and (answer.text or answer.thought):
                told = time.time()
                _tell(f"Writing, {len(answer.text.split()):,} words so far..." if answer.text else "Thinking...")
    # Some servers leave the thoughts in the answer. The first tag may be missing there, when the template of the model writes it.
    thought, closed, text = answer.text.rpartition("</think>")
    if not closed:
        text, _, thought = answer.text.partition("<think>")  # it never came to its answer
    answer.text = text
    answer.thought += len(thought.replace("<think>", "").strip())
    return answer


# ── What the rest of the Showrunner uses ────────────────────────────────────

PROBLEMS = (LLMError, ValueError, urllib.error.HTTPError)


def in_words(problem: Exception) -> str:
    return f"The server refused that ({problem.code}): {_said(problem)}" if isinstance(problem, urllib.error.HTTPError) else str(problem)


def unload(config: dict[str, Any]) -> tuple[bool, str]:
    try:
        return Server(config).unload()
    except PROBLEMS as exc:
        return False, f"The language model could not be unloaded. {in_words(exc)}"


def status(config: dict[str, Any]) -> dict[str, Any]:
    """What the header and the list of models show. Asks the server, but never loads anything."""
    if is_managed_llama_url(normalize_llm_chat_url("", config), config) and not managed_llama_is_alive(config):
        exact = _setting(config, "llama_gguf_path", "CRAFTY_LLAMA_GGUF")
        models = [os.path.splitext(os.path.basename(exact))[0]] if exact else list(local_models(config))
        return {"ok": managed_llama_files_ready(config), "standby": True, "server": "llama-server", "models": [{"id": m} for m in models]}
    server = Server(config)
    models = server.models()
    return {"ok": True, "standby": False, "server": server.name, "models": [dataclasses.asdict(m) for m in models]}


def check(config: dict[str, Any]) -> dict[str, Any]:
    """The Test button: load the model, show it a picture and see whether it answers."""
    start = time.time()
    server = Server(config)
    picture = io.BytesIO()
    Image.new("RGB", (96, 96), (235, 0, 0)).save(picture, format="JPEG")
    answer = server.ask([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(picture.getvalue()).decode("ascii")}},
        {"type": "text", "text": "Which colour fills this picture? Answer with one word."},
    ]}], max_tokens=1500, temperature=0)
    can_free = server.managed or server.kind not in ("llama.cpp", "other")
    return {
        "server": server.name, "model": answer.model.id, "context": answer.model.context, "seconds": round(time.time() - start, 1),
        "sees": answer.saw_pictures and "red" in answer.text.lower(), "thinks": answer.thinks,
        "frees_memory": can_free, "elsewhere": not server.here,
    }


# ── A llama-server of our own ───────────────────────────────────────────────

_llama_lock = threading.Lock()
_llama_proc: subprocess.Popen | None = None
_llama_started: list[list[str]] = []  # the options it runs with
_folders: dict[str, tuple[dict[str, str], float]] = {}


def _setting(config: dict[str, Any] | None, key: str, variable: str, default: str = "") -> str:
    return str((config or {}).get(key) or os.environ.get(variable) or default).strip()


def _is_draft(name: str) -> bool:
    """A small model that only guesses ahead for the big one it is named after. Many downloads have some next to it."""
    return re.match(r"(mtp|dflash|dspark)[-_]", name, re.IGNORECASE) is not None


def local_models(config: dict[str, Any] | None = None) -> dict[str, str]:
    """Every model in the model folder and the folders in it, by name."""
    folder = _setting(config, "llama_model_dir", "CRAFTY_LLAMA_MODEL_DIR")
    known, seen = _folders.get(folder, ({}, 0.0))
    if time.time() - seen < 20 or not os.path.isdir(folder):
        return known
    found: dict[str, str] = {}
    for root, folders, files in os.walk(folder, followlinks=True):
        folders[:] = sorted(folders) if root[len(folder):].count(os.sep) < 5 else []
        for name in sorted(files):
            stem, ext = os.path.splitext(name)
            part = re.search(r"-(\d{5})-of-\d{5}$", stem)
            if ext.lower() == ".gguf" and "mmproj" not in stem.lower() and not _is_draft(stem) and (not part or int(part[1]) == 1):
                found.setdefault(stem, os.path.join(root, name))
    _folders[folder] = found, time.time()
    return found


def _projector_in(folder: str, above: bool = False) -> str:
    """The vision part in the folder of a model, or in the one `above`: models in several files are often one folder deeper. Up
    there it only counts when no other model lies beside it, which it would belong to."""
    try:
        found = sorted(f for f in os.listdir(folder) if f.lower().endswith(".gguf") and not _is_draft(f))
    except OSError:
        return ""
    vision = [f for f in found if "mmproj" in f.lower()]
    return os.path.join(folder, vision[0]) if vision and (len(found) == len(vision) or not above) else ""


def _resolve_llama_settings(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """What to start: from the settings, or else from the environment. Files next to the model are found by themselves."""
    gguf = _setting(config, "llama_gguf_path", "CRAFTY_LLAMA_GGUF")
    if not gguf:
        models = local_models(config)
        gguf = models.get(str((config or {}).get("llm_model") or "")) or next(iter(models.values()), "")
    mmproj = _setting(config, "llama_mmproj_path", "CRAFTY_LLAMA_MMPROJ")
    template = _setting(config, "llama_template_path", "CRAFTY_LLAMA_TEMPLATE")
    folder = os.path.dirname(gguf)
    if folder and os.path.isdir(folder):
        mmproj = mmproj or _projector_in(folder) or _projector_in(os.path.dirname(folder), above=True)
        if not template and os.path.isfile(os.path.join(folder, "chat_template.jinja")):
            template = os.path.join(folder, "chat_template.jinja")
    return {
        "server_path": _setting(config, "llama_server_path", "CRAFTY_LLAMA_SERVER"),
        "gguf_path": gguf, "mmproj_path": mmproj, "template_path": template,
        "device": _setting(config, "llama_device", "CRAFTY_LLAMA_DEVICE"),
        "extra": _setting(config, "llama_extra_options", "CRAFTY_LLAMA_OPTIONS"),
        "cuda_lib_dir": _setting(config, "cuda_lib_dir", "CRAFTY_CUDA_LIB_DIR"),
        "port": int(_setting(config, "llama_port", "CRAFTY_LLAMA_PORT", "8190")),
    }


def _managed_port(config: dict[str, Any] | None) -> int:
    return int(_setting(config, "llama_port", "CRAFTY_LLAMA_PORT", "8190"))


def is_managed_llama_url(base_url: str, config: dict[str, Any] | None = None) -> bool:
    return bool(re.search(rf"(127\.0\.0\.1|localhost):{_managed_port(config)}(/|$)", (base_url or "").lower()))


def managed_llama_files_ready(config: dict[str, Any] | None = None) -> bool:
    s = _resolve_llama_settings(config)
    return os.path.isfile(s["server_path"]) and os.path.isfile(s["gguf_path"])


def managed_llama_is_alive(config: dict[str, Any] | None = None) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{_managed_port(config)}/health", timeout=2) as r:
            return r.status == 200 and "ok" in r.read().decode("utf-8", errors="replace").lower()
    except Exception:
        return False


def _build_llama_child_env(settings: dict[str, Any]) -> dict[str, str]:
    """ComfyUI hides other graphics cards from itself with these. A llama-server on a second card must see them all."""
    env = os.environ.copy()
    for mask_var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(mask_var, None)
    extra_paths = [p for p in (settings.get("cuda_lib_dir", ""), os.path.dirname(settings.get("server_path", ""))) if p]
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    return env


def _llama_options(config: dict[str, Any] | None, s: dict[str, Any]) -> list[list[str]]:
    """What llama-server is started with. It fits the layers to the free VRAM by itself, so nothing here forces them.

    No flash attention: with it, llama.cpp crashes on CUDA in the middle of long prompts, mostly on Windows, with Qwen, Gemma
    and others (its issues 26609, 33871 and 34157). A q8_0 cache would need it. The cache of old prompts would take up to 8 GB
    of RAM, where a large model keeps the part of itself that does not fit on the card (33970).
    """
    config = config or {}
    options = [
        ["-m", s["gguf_path"]],
        ["--alias", str(config.get("llm_model") or os.path.splitext(os.path.basename(s["gguf_path"]))[0])],
        ["-c", str(int(config.get("llama_ctx_size") or os.environ.get("CRAFTY_LLAMA_CTX") or CONTEXT))],
        ["-fa", "off"], ["--cache-ram", "0"], ["-np", "1"], ["--jinja"],
        ["--host", "127.0.0.1"], ["--port", str(s["port"])],
    ]
    if s["device"]:
        options.append(["--device", s["device"]])
    if os.path.isfile(s["mmproj_path"]):
        options.append(["--mmproj", s["mmproj_path"]])
        with open(s["mmproj_path"], "rb") as f:
            if b"vl_merger" in f.read(1 << 16):
                # Qwen takes pictures of any size. Without flash attention, llama-server keeps 4.5 GB of VRAM free for the
                # largest one, and with this 1.3 GB.
                options.append(["--image-max-tokens", str(PICTURE)])
        # Leave headroom for the mmproj vision compute graph (~1.2-1.3 GB) so --fit does not pack a 12 GB card to 0 MiB free.
        options.append(["--fit-target", str(VISION_FIT_MARGIN_MIB)])
    if os.path.isfile(s["template_path"]):
        options.append(["--chat-template-file", s["template_path"]])
    return options


def _words(line: str) -> list[str]:
    """Split options like a shell does. Only a backslash is nothing special, because Windows paths are full of them."""
    reader = shlex.shlex(line, posix=True)
    reader.whitespace_split, reader.escape, reader.commenters = True, "", ""
    try:
        return list(reader)
    except ValueError as exc:
        raise LLMError(f"The extra options for llama-server cannot be read: {exc}.") from exc


def _llama_log(config: dict[str, Any] | None) -> list[str]:
    try:
        with open(_llama_log_path(config), encoding="utf-8", errors="replace") as log:
            return [line.strip() for line in log if line.strip()]
    except OSError:
        return []


def _llama_log_path(config: dict[str, Any] | None) -> str:
    return os.path.join(tempfile.gettempdir(), f"crafty_llama_server_{_managed_port(config)}.log")


def _llama_crashed() -> bool:
    """Whether our llama-server has gone although nobody stopped it."""
    process = _llama_proc
    if process is None or getattr(process, "stopped", False):
        return False
    try:
        process.wait(timeout=3)  # its connections close a moment before it is gone
    except subprocess.TimeoutExpired:
        return False
    return not getattr(process, "stopped", False)


def ensure_managed_llama_running(config: dict[str, Any] | None = None, timeout: int = 240) -> None:
    """Start our llama-server if it is not up. It uses no memory at all while nobody needs it."""
    global _llama_proc, _llama_started
    s = _resolve_llama_settings(config)
    extra = _words(s["extra"])
    extra_flags = set(extra)
    if "-fitt" in extra_flags:
        extra_flags.add("--fit-target")
    options = [o for o in _llama_options(config, s) if o[0] not in extra_flags]  # yours count more than ours
    if _llama_proc is not None and _llama_proc.poll() is None and _llama_started != [*options, extra]:
        stop_managed_llama(config)  # you chose another model or context since
    if managed_llama_is_alive(config):
        return
    with _llama_lock:
        _raise_if_cancelled()
        if managed_llama_is_alive(config):
            return
        if not os.path.isfile(s["server_path"]):
            raise LLMError("The built-in llama-server is not set up yet. Enter where the llama-server program is in Settings, or choose another connection.")
        if not os.path.isfile(s["gguf_path"]):
            raise LLMError("The built-in llama-server has no model. Enter the folder with your .gguf files in Settings.")
        _tell(f"Loading {os.path.basename(s['gguf_path'])}...")
        _llama_started = [*options, extra]
        log_path = _llama_log_path(config)
        deadline = time.time() + timeout
        while True:
            with open(log_path, "wb") as log:
                _llama_proc = subprocess.Popen(
                    [s["server_path"], *(word for option in options for word in option), *extra], env=_build_llama_child_env(s),
                    stdout=subprocess.DEVNULL, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            while _llama_proc.poll() is None and not managed_llama_is_alive(config):
                if time.time() > deadline:
                    _llama_proc.terminate()
                    raise LLMError(f"llama-server did not get ready within {timeout // 60} minutes. Its log is {log_path}.")
                time.sleep(0.5)
            if _llama_proc.poll() is None:
                return
            _raise_if_cancelled()
            lines = _llama_log(config)
            unknown = re.search(r"(?:invalid|unknown) argument: (\S+)", "\n".join(lines))
            fewer = [o for o in options if not unknown or o[0] != unknown[1]]
            if len(fewer) == len(options):
                raise LLMError(f"llama-server stopped right away (code {_llama_proc.returncode}): {' | '.join(lines[-5:]) or 'it said nothing'}")
            options = fewer  # an older build that does not know this option


def stop_managed_llama(config: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Stop our llama-server, which gives all its memory back."""
    global _llama_proc
    port, stopped, loading = _managed_port(config), False, _llama_proc
    if loading is not None and loading.poll() is None:
        loading.stopped = True  # on purpose, so whoever waits for an answer must not start it again
        loading.terminate()  # before waiting for the lock: whoever is loading the model holds it until the model is up
        stopped = True
    with _llama_lock:
        if _llama_proc is not None and _llama_proc.poll() is None:
            try:
                _llama_proc.terminate()
                _llama_proc.wait(timeout=5)
            except Exception:
                _llama_proc.kill()
            stopped = True
        _llama_proc = None
        if os.name == "nt" and managed_llama_is_alive(config):  # one from before ComfyUI was restarted
            try:
                table = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, errors="replace", stderr=subprocess.DEVNULL)
                for pid in {line.split()[-1] for line in table.splitlines() if f":{port} " in line and "LISTENING" in line}:
                    subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
                    stopped = True
            except Exception:
                pass
    return True, "llama-server stopped and gave its memory back." if stopped else "llama-server was not running."
