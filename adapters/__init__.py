"""Model adapter registry for Crafty LLM Showrunner."""

from __future__ import annotations

from .base import BaseModelAdapter, DirectorRequest, DirectorResult
from .generic_i2v import GenericI2VAdapter
from .minimax_h3 import MiniMaxH3Adapter

_ADAPTERS: dict[str, BaseModelAdapter] = {
    "minimax_h3": MiniMaxH3Adapter(),
    "generic_i2v": GenericI2VAdapter(),
}


def list_adapters() -> list[str]:
    return list(_ADAPTERS.keys())


def get_adapter(name: str) -> BaseModelAdapter:
    key = (name or "minimax_h3").strip().lower()
    if key not in _ADAPTERS:
        raise ValueError(f"Unknown model_adapter '{name}'. Available: {list_adapters()}")
    return _ADAPTERS[key]


def register_adapter(adapter: BaseModelAdapter) -> None:
    _ADAPTERS[adapter.name] = adapter


__all__ = [
    "BaseModelAdapter",
    "DirectorRequest",
    "DirectorResult",
    "MiniMaxH3Adapter",
    "GenericI2VAdapter",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
