"""Native ComfyUI custom nodes for Crafty LLM Showrunner."""

from .continuity_node import CraftyContinuityVault
from .director_node import CraftyShowrunnerDirector
from .face_pass import CraftyFacePass, CraftyFacePassDraw, CraftyFacePassPhotos
from .hires_regen import CraftyHiResRegen
from .live_preview_node import CraftyLivePreview
from .lora_stacker import CraftyLoraStacker
from .ref_normalizer import CraftyRefNormalizer
from .refine_nodes import CraftyMediaLoader, CraftyRefineDesk
from .sampler_engine import CraftyH3SamplerEngine
from .seed_node import CraftySeedControl
from .stream_rife import CraftyStreamRIFE, CraftyStreamVSRDecode
from .text_encoder_node import CraftyTextEncoderLoader
from .video_combine import CraftyVideoCombine

NODE_CLASS_MAPPINGS = {
    "CraftyShowrunnerDirector": CraftyShowrunnerDirector,
    "CraftyH3SamplerEngine": CraftyH3SamplerEngine,
    "CraftyLivePreview": CraftyLivePreview,
    "CraftyContinuityVault": CraftyContinuityVault,
    "CraftyHiResRegen": CraftyHiResRegen,
    "CraftyLoraStacker": CraftyLoraStacker,
    "CraftyTextEncoderLoader": CraftyTextEncoderLoader,
    "CraftyVideoCombine": CraftyVideoCombine,
    "CraftySeedControl": CraftySeedControl,
    "CraftyMediaLoader": CraftyMediaLoader,
    "CraftyRefineDesk": CraftyRefineDesk,
    "CraftyFacePass": CraftyFacePass,
    "CraftyFacePassPhotos": CraftyFacePassPhotos,
    "CraftyFacePassDraw": CraftyFacePassDraw,
    "CraftyRefNormalizer": CraftyRefNormalizer,
    "CraftyStreamVSRDecode": CraftyStreamVSRDecode,
    "CraftyStreamRIFE": CraftyStreamRIFE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CraftyShowrunnerDirector": "Crafty Showrunner Director",
    "CraftyH3SamplerEngine": "Crafty H3 Sampler Engine",
    "CraftyLivePreview": "Crafty Live Preview (TAEH3)",
    "CraftyContinuityVault": "Crafty Continuity Vault",
    "CraftyHiResRegen": "Crafty Hi-Res Regen (Optional)",
    "CraftyLoraStacker": "Crafty LoRA Stacker",
    "CraftyTextEncoderLoader": "Crafty Text Encoder (+ Plato's Key)",
    "CraftyVideoCombine": "Crafty Video Combine (10-bit NVENC)",
    "CraftySeedControl": "Crafty Seed Control",
    "CraftyMediaLoader": "Crafty Media Loader (10-bit / Vault)",
    "CraftyRefineDesk": "Crafty Refine Desk (Repair · Stabilise · Enhance · Finish)",
    "CraftyFacePass": "Crafty Face Pass (Small Faces, Drawn Large)",
    "CraftyFacePassPhotos": "Crafty Face Pass: photos",
    "CraftyFacePassDraw": "Crafty Face Pass: drawing",
    "CraftyRefNormalizer": "Crafty Ref Normalizer (Zero-Crop H3 Budget)",
    "CraftyStreamVSRDecode": "Crafty Stream VSR Decode (Zero-RAM 4K/5K)",
    "CraftyStreamRIFE": "Crafty Stream RIFE (Zero-RAM 60fps)",
}

__all__ = [
    "CraftyShowrunnerDirector",
    "CraftyH3SamplerEngine",
    "CraftyLivePreview",
    "CraftyContinuityVault",
    "CraftyHiResRegen",
    "CraftyLoraStacker",
    "CraftyTextEncoderLoader",
    "CraftyVideoCombine",
    "CraftySeedControl",
    "CraftyMediaLoader",
    "CraftyRefineDesk",
    "CraftyFacePass",
    "CraftyRefNormalizer",
    "CraftyStreamVSRDecode",
    "CraftyStreamRIFE",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
