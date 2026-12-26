"""Frames that are decoded only when somebody wants them.

192 frames in 2K are 8.5 GB of RAM as one IMAGE, next to a model that needs that RAM. H3's own decoder finishes a clip in parts of
17 frames. So the engine hands out an IMAGE that knows its size but is not decoded yet: Crafty Video Combine takes the parts as they
come and sends them straight to the encoder. Any other node gets a normal IMAGE the moment it touches it.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._pytree import tree_map

log = logging.getLogger("CraftyLLMShowrunner")


class FramesToDecode(torch.Tensor):
    """An IMAGE [frames, height, width, 3] that is still a latent. Everything but its size makes it decode."""

    latent: torch.Tensor
    vae: Any
    whole: Callable[[], torch.Tensor]
    pictures: torch.Tensor | None

    @staticmethod
    def of(latent: torch.Tensor, vae: Any, whole: Callable[[], torch.Tensor]) -> torch.Tensor:
        """`whole` decodes everything at once, the normal way. That is also what a VAE without parts gets right here."""
        decoder = getattr(vae, "first_stage_model", None)
        if (
            not getattr(decoder, "comfy_has_chunked_io", False) or latent.ndim != 5 or latent.shape[0] != 1
            or any(getattr(vae, "seamless_tiling", None) or ())
        ):
            return whole()
        _, _, frames, h, w = decoder.decode_output_shape(latent.shape)
        self = torch.empty((frames, h, w, 3), device="meta").as_subclass(FramesToDecode)
        self.latent, self.vae, self.whole, self.pictures = latent, vae, whole, None
        return self

    def decoded(self) -> torch.Tensor:
        if self.pictures is None:
            log.info(f"[Crafty decode] A node needs all {self.shape[0]} frames at once: decoding them into RAM.")
            self.pictures = self.whole()
        return self.pictures

    def stream(self, take: Callable[[torch.Tensor], None]) -> None:
        """Decode, and call `take` with every frame [height, width, 3] in order. Only one part is in memory at a time."""
        import comfy.model_management as mm

        vae = self.vae
        no_graph: Any = contextlib.nullcontext
        with contextlib.suppress(Exception):
            from comfy.model_prefetch import pause_malloc_graph as no_graph
        needed = vae.memory_used_decode(self.latent.shape, vae.vae_dtype)
        with torch.inference_mode(), mm.cuda_device_context(vae.device):
            with no_graph():
                mm.load_models_gpu([vae.patcher], memory_required=needed, force_full_load=getattr(vae, "disable_offload", False))
            sink = _Sink(self.shape, lambda frame: take(vae.process_output(frame)[0, :, 0].movedim(0, -1)), no_graph)
            vae.first_stage_model.decode(self.latent.to(device=vae.device, dtype=vae.vae_dtype), output_buffer=sink)

    # torch asks here before it does anything with this tensor
    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        name = getattr(func, "__name__", "")
        if name == "__get__":
            name = getattr(getattr(func, "__self__", None), "__name__", "")
        if args and isinstance(args[0], cls) and name in _KNOWN:
            with torch._C.DisableTorchFunctionSubclass():
                return _KNOWN[name](args[0], *args[1:], **(kwargs or {}))
        args, kwargs = tree_map(lambda a: a.decoded() if isinstance(a, cls) else a, (args, kwargs or {}))
        return func(*args, **kwargs)


# What can be said without decoding. ComfyUI asks for the last two of every output, to see how much RAM it holds, and for the first
# one when a node fails, for its report
_KNOWN: dict[str, Callable[..., Any]] = {
    "__repr__": lambda x, **_: f"{x.shape[0]} frames of {x.shape[2]}x{x.shape[1]}, not decoded",
    "shape": lambda x: x.shape, "size": lambda x, *a, **k: x.size(*a, **k), "ndim": lambda x: x.ndim, "dim": lambda x: x.ndim,
    "numel": lambda x: x.numel(), "nelement": lambda x: x.numel(), "__len__": lambda x: x.shape[0], "dtype": lambda x: x.dtype,
    "is_nested": lambda x: False, "is_sparse": lambda x: False, "requires_grad": lambda x: False,
    "device": lambda x: torch.device("cpu"),
    "untyped_storage": lambda x: torch.UntypedStorage(0) if x.pictures is None else x.pictures.untyped_storage(),
}


class _Sink:
    """Stands in for the output buffer of a VAE. H3's decoders fill theirs in order, part by part, and never read it."""

    def __init__(self, shape: Any, take: Callable[[torch.Tensor], None], no_graph: Any):
        frames, h, w, c = shape
        self.shape, self.take, self.no_graph, self.next = torch.Size((1, c, frames, h, w)), take, no_graph, 0

    def __getitem__(self, key: Any) -> _Part:
        frames = key[2] if isinstance(key, tuple) and len(key) > 2 else slice(None)
        return _Part(self, frames.indices(self.shape[2]))

    def copy_(self, pixels: torch.Tensor) -> None:
        self[:].copy_(pixels)


class _Part:
    def __init__(self, sink: _Sink, span: tuple[int, int, int]):
        self.sink, self.first, self.end = sink, span[0], span[1]

    def copy_(self, pixels: torch.Tensor) -> None:
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()
        if self.first != self.sink.next:
            raise RuntimeError(f"The VAE skipped from frame {self.sink.next} to {self.first}.")
        with self.sink.no_graph():
            for i in range(self.end - self.first):
                self.sink.take(pixels[:, :, i:i + 1].to(torch.float32, copy=True))  # a copy, because most VAEs finish it in place
        self.sink.next = self.end


def each_frame(images: torch.Tensor, take: Callable[[torch.Tensor], None]) -> None:
    """Call `take` with every frame of an IMAGE in order, decoding on the way if that has not happened yet."""
    if isinstance(images, FramesToDecode) and images.pictures is None:
        images.stream(take)
        return
    for i in range(images.shape[0]):
        take(images[i])
