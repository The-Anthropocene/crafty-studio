# Crafty Studio Workflows (`Pure Crafty v3.1`)

Drag any `.json` file below straight into ComfyUI after installing **`crafty-studio`**. Every workflow is sterile, self-contained, and includes 1-click Hugging Face model links in its green **Model Links** note.

## Core Workflows

| File | Description |
|---|---|
| [`01 - Crafty H3 Video (Pure Crafty v3.6).json`](01%20-%20Crafty%20H3%20Video%20(Pure%20Crafty%20v3.6).json) | Primary 5-column MiniMax H3 video workflow (`T2VA / REF2VA / FL2VA`) with Plato's Key auto-guard, 6-slot LoRA stacker, live TAEH3 + Noise-ogram preview, Spark-Attn (`exact_kv_and_rows`), Pure Clean Finish, Open-H3-Regenerate-2K (`Original / 1080p / 2K`), and 10-bit NVENC export |
| [`02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json`](02%20-%20Crafty%20Refine%20(Repair%20·%20Stabilise%20·%20Enhance%20·%20Finish).json) | Unified 4-stage float32 finishing desk with interactive Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, in-memory 10-bit RTX Denoise → Deblur → VSR chain, Zero-RAM RelayVSR 2× streaming, and `0.0 ms` drift 10-bit export |
| [`03 - Crafty RefMod Maker (Pure Crafty v3.1).json`](03%20-%20Crafty%20RefMod%20Maker%20(Pure%20Crafty%20v3.1).json) | Clean 4-column character/style `.safetensors` RefMod extractor using full FP16 Video VAE + Frame-1 sanity decode |
| [`04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json`](04%20-%20Crafty%20Video%20Ref%20Prep%20(Trim%20·%20Restore%20·%20Normalize).json) | Zero-crop float32 aspect-preserving H3 reference clip prepper with causal `17k + 5` frame snapping and H3 token cost reporting |

## Optional Workflows (`optional/`)

| File | Description |
|---|---|
| [`optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json`](optional/05%20-%20Crafty%20P-H3%20Image%20(T2I%20+%20Multi-Edit).json) | Fast 8-step `p-image-oss` Text-to-Image & Multi-Edit workflow (up to 4 refs) for opening stills |
| [`optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json`](optional/06%20-%20Crafty%20H3%20Still%20Maker%20(1-Frame%20Opening%20Still).json) | 1-frame MiniMax H3 opening still generator reusing your `01` models for FL2VA and Apple Silicon MLX drafts |
