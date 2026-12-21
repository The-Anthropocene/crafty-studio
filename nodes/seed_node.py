"""CraftySeedControl — Deterministic or randomized seed generator (zero DaSiWa dependency)."""

from __future__ import annotations

import random

MAX_SEED = 0xFFFFFFFFFFFFFFFF


class CraftySeedControl:
    """Simple fixed/randomize seed provider for pure-Crafty workflows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": MAX_SEED,
                    "control_after_generate": True,
                    "tooltip": "Base noise seed. Used verbatim when Seed Mode = fixed.",
                }),
                "mode": (["fixed", "randomize"], {
                    "default": "randomize",
                    "tooltip": "• randomize = fresh seed on every Queue\n• fixed = locks the seed so you can A/B prompt, LoRA, or shift tweaks",
                }),
            },
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "get_seed"
    CATEGORY = "Crafty/Showrunner"

    @classmethod
    def IS_CHANGED(cls, seed=0, mode="randomize"):
        if mode == "randomize":
            return float("nan")
        return int(seed)

    def get_seed(self, seed: int, mode: str = "fixed"):
        if mode == "randomize":
            return (random.randint(1, 2**50),)
        return (int(seed),)
