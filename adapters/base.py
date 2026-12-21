"""Model-agnostic base adapter contract for CraftyShowrunnerDirector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DirectorRequest:
    """Normalized execution payload passed from CraftyShowrunnerDirector to a model adapter."""

    clip: Any
    vae: Any
    audio_vae: Any = None
    mode: str = "T2VA"  # "T2VA" | "REF2VA" | "FL2VA"
    width: int = 1376
    height: int = 768
    duration: float = 6.0
    fps: float = 24.0
    ref_image_size: str = "match"  # "match" | "max"
    prompt: str = ""
    cast_items: list[dict[str, Any]] = field(default_factory=list)
    refmods: list[dict[str, Any]] = field(default_factory=list)
    continuity: dict[str, Any] = field(default_factory=dict)
    first_frame: Any = None
    last_frame: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DirectorResult:
    """Standardized outputs returned to CraftyShowrunnerDirector."""

    positive: Any
    latent: dict[str, Any]
    continuity_ctx: dict[str, Any]
    token_report: str


class BaseModelAdapter(ABC):
    """Abstract base class so MiniMax H3, Wan, LTX, or future models plug in cleanly."""

    name: str = "base"

    @abstractmethod
    def build_conditioning(self, req: DirectorRequest) -> DirectorResult:
        """Build model-native conditioning, AV/video latent, continuity context, and token report."""

    @abstractmethod
    def estimate_tokens(
        self,
        width: int,
        height: int,
        duration: float,
        cast_items: list[dict[str, Any]] | None = None,
        refmods: list[dict[str, Any]] | None = None,
        overlap_frames: int = 0,
        ref_image_size: str = "match",
    ) -> dict[str, Any]:
        """Estimate token budget and throughput metrics without running inference."""
