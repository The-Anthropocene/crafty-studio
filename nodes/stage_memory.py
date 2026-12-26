"""Keeps a take out of the pagefile on a 12 GB card with 32 GB of RAM.

ComfyUI tidies RAM up when a node ends. Our engine makes the draft, the Hi-Res pass and the decode inside one node, so it
has to tidy up between them itself. Reading a model from disk again takes seconds. Windows paging it takes hours.
"""

from __future__ import annotations

import contextlib
import gc
import logging
from collections.abc import Iterator
from typing import Any

log = logging.getLogger("CraftyLLMShowrunner")

SMALL_RAM_GB = 48  # up to here, RAM copies of a 15 GB model push everything else into the pagefile


def _gb(n: float) -> str:
    return f"{n / 1024 ** 3:.1f}"


def memory_line(stage: str) -> str:
    """One line with everything that decides whether the next stage fits. Also goes to the log."""
    parts = []
    try:
        import psutil

        me, ram = psutil.Process().memory_info(), psutil.virtual_memory()
        committed = getattr(me, "private", None)  # only Windows tells how much it has promised to this process
        parts.append(f"RAM {_gb(me.rss)} GB in use" + (f", {_gb(committed)} GB committed" if committed else ""))
        parts.append(f"{_gb(ram.available)} of {_gb(ram.total)} GB free")
        parts.append(f"pagefile {psutil.swap_memory().percent:.0f}% full")
    except Exception:  # psutil missing or not allowed to look
        pass
    try:
        import torch

        if torch.cuda.is_available():
            parts.append(f"VRAM {_gb(torch.cuda.memory_allocated())} GB used, {_gb(torch.cuda.memory_reserved())} GB reserved")
        import comfy.model_management as mm

        parts.append(f"{len(mm.current_loaded_models)} models loaded")
    except Exception:
        pass
    line = f"[Crafty memory] {stage}: {' | '.join(parts)}"
    log.info(line)
    return line


def put_everything_away() -> None:
    """Every model leaves VRAM and RAM.

    First what ComfyUI does itself when a node ends: without that, the RAM copies made for the LoRAs of the last stage stay.
    """
    import comfy.model_management as mm

    with contextlib.suppress(Exception):
        import comfy.memory_management
        import comfy.model_prefetch

        if comfy.memory_management.aimdo_enabled:
            comfy.model_prefetch.cleanup_prefetch_queues()
            mm.reset_cast_buffers()
    with contextlib.suppress(Exception):
        mm.unload_all_models()
    gc.collect()
    with contextlib.suppress(Exception):
        mm.cleanup_models_gc()
    with contextlib.suppress(Exception):
        mm.soft_empty_cache()


@contextlib.contextmanager
def nothing_left_behind() -> Iterator[None]:
    """When a render is stopped or fails, its models go as well. The next one begins with the text encoder, which needs the room."""
    try:
        yield
    except BaseException:
        put_everything_away()
        raise


def _has_text_encoder(output: Any) -> bool:
    if isinstance(output, dict):
        output = output.values()
    elif not isinstance(output, (list, tuple)):
        return hasattr(output, "cond_stage_model") and hasattr(output, "patcher")
    return any(map(_has_text_encoder, output))


def _forget_text_encoders() -> int:
    """Takes every text encoder out of what ComfyUI keeps, and returns how many that were."""
    from comfy_execution.caching import BasicCache

    dropped: list[Any] = []
    for cache in [o for o in gc.get_objects() if issubclass(type(o), BasicCache)]:  # whichever cache it was started with
        for key in [k for k, kept in cache.cache.items() if _has_text_encoder(getattr(kept, "outputs", None))]:
            dropped.append(cache.cache.pop(key))
            for name in ("used_generation", "timestamps", "children"):
                getattr(cache, name, {}).pop(key, None)
    # What was in the cache when this prompt started is also in a list that ComfyUI only lets go of when the prompt ends
    ids = set(map(id, dropped))
    for holder in gc.get_referrers(*dropped) if dropped else ():
        if type(holder) is list and holder is not dropped:
            holder[:] = [None if id(x) in ids else x for x in holder]
    return len(dropped)


def evict_text_encoders_from_ram() -> int:
    """Drops every text encoder that ComfyUI still keeps, from this prompt or an earlier one. Returns how many that were.

    9 GB for Qwen3.5-9B, or 18 GB for the 32B, do not fit into 32 GB next to H3. The next prompt reads it from disk again.
    """
    count = 0
    with contextlib.suppress(Exception):  # another version of ComfyUI
        count = _forget_text_encoders()
    gc.collect()  # only now, when nothing in there holds on to one any more
    if count:
        log.info(f"[Crafty memory] Text encoder dropped from RAM before sampling ({count} in ComfyUI's cache).")
    return count


@contextlib.contextmanager
def without_ram_copies() -> Iterator[bool]:
    """While this lasts, weights that do not fit on the card come straight from the file.

    ComfyUI would keep locked copies of them in RAM, up to 40% of it, and gives those back on Windows only once the pagefile
    is in use. That is the same switch as its --disable-pinned-memory, but only while we sample and only on a PC with little
    RAM. A forward takes a minute or more here, and reading what is missing takes seconds. Start ComfyUI with --high-ram to
    keep the copies."""
    needed = False
    with contextlib.suppress(Exception):  # another version of ComfyUI, or none
        import comfy.model_management as mm
        from comfy.cli_args import args

        needed = not mm.DISABLE_PINNED_MEMORY and not getattr(args, "high_ram", False) and mm.total_ram <= SMALL_RAM_GB * 1024
    if not needed:
        yield False
        return
    log.info(f"[Crafty memory] {mm.total_ram / 1024:.0f} GB of RAM: weights stream from the file, without copies in RAM.")
    # Without dynamic VRAM, ComfyUI locks a model's own weights in RAM with this function, which does not look at the switch, only at
    # MAX_PINNED_MEMORY. That limit has to stay: at 0, a model that loads now could not be copied for a later node either
    lock = mm.pin_memory
    mm.DISABLE_PINNED_MEMORY, mm.pin_memory = True, lambda *_args, **_kwargs: False
    try:
        yield True
    finally:
        mm.DISABLE_PINNED_MEMORY, mm.pin_memory = False, lock
