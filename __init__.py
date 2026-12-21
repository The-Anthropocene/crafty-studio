"""Crafty LLM Showrunner — Pure-Crafty, model-agnostic ComfyUI native custom node pack.

Zero DaSiWa dependency. Provides:
  - CraftyShowrunnerDirector (pluggable MiniMax H3 native & Generic I2V adapters)
  - CraftyContinuityVault (file-backed AV latent checkpoint & overlap trimmer)
  - CraftyHiResRegen (optional latent Hi-Res / detail-polish second pass)
  - CraftyLoraStacker (lightweight 4-slot native LoRA stacker)
  - CraftyTextEncoderLoader (unified text encoder + Plato's Key vision patch)
  - CraftyVideoCombine (zero-RAM 10-bit NVENC streaming encoder + AAC audio + frame PNGs)
  - CraftySeedControl (deterministic / randomized seed generator)
  - /crafty_showrunner/* REST API mounted directly onto ComfyUI's PromptServer
"""

from __future__ import annotations

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .server_routes import register_prompt_server_routes

WEB_DIRECTORY = "./web"

# Gracefully mount REST API routes when loaded inside ComfyUI (safe no-op during unit tests)
try:
    register_prompt_server_routes()
except Exception:
    pass

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
