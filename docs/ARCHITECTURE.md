# Crafty LLM Showrunner & Refine — Architecture Reference

Living technical documentation for maintaining, debugging, and extending **`crafty-studio`** (`01` Showrunner + `02` Refine).

---

See the [PC and Mac handoff](HANDOFF.md) for ownership, device checks and the LTX workflow export.

## 1. Repository Map

| Path | Responsibility |
|---|---|
| `__init__.py` | ComfyUI entrypoint: exports `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`, `WEB_DIRECTORY = "./web"`, and mounts `/crafty_showrunner/*` routes onto `PromptServer.instance.routes`. |
| `adapters/base.py` | Model-agnostic `DirectorRequest`, `DirectorResult`, `BaseModelAdapter` contract. |
| `adapters/minimax_h3.py` | Pure-native MiniMax H3 driver: `snap_resolution_32`, native `24.0 fps` `snap_frame_count`, exact zero-crop `compute_effective_ref_dims`, RefMod `.safetensors` loader + header token prober, Continuity Vault latent anchoring (`minimax_keyframes`), and calibrated H3 token estimator. |
| `adapters/generic_i2v.py` | Lightweight model-agnostic fallback adapter for non-H3 video models. |
| `continuity_vault.py` | Portable on-disk AV latent checkpoint vault (`data/continuity/<session>/<clip_id>.safetensors + .json`). |
| `compiler.py` | Flattens ComfyUI canvas workflows (including subgraphs, bypass/mute modes) into API prompts, injecting take prompt, seed (preserving `seed == 0`), cast/RefMod state, FL2VA anchors, and continuity source IDs. |
| `orchestrator.py` | Hands-free multi-take shoot loop: LLM scene planning -> VRAM handoff -> ComfyUI WebSocket execution -> exact `ui.crafty_clip_id` history binding -> 3-frame PyAV review extraction -> strict Vision QC (`PASS`/`FAIL`) -> FFmpeg 10-bit stitch + optional StreamRIFE 60fps. |
| `llm_engine.py` | OpenAI-compatible Vision LLM client + managed on-demand `llama-server` lifecycle (`CUDA0`/`CUDA1`, 0 GB idle standby) + PyAV-backed frame extractor (works even without `ffprobe`). |
| `server_routes.py` | All `/crafty_showrunner/*` REST endpoints: Studio UI, config/presets, canvas-to-Studio handoff (`/sync-canvas`), zero-crop ref preview (`/ref-preview`), live token estimation (`/token-estimate`), Continuity Vault, and Refine capability/video discovery (`/refine/capabilities`, `/refine/videos`). |
| `nodes/director_node.py` | `CraftyShowrunnerDirector` — interactive canvas node outputting `(positive, latent, continuity_ctx, token_report, fps)`. |
| `nodes/sampler_engine.py` | `CraftyH3SamplerEngine` — Pass 1 + Pure Clean Finish (clean base UNET) + Spark-Attn + optional unshifted Open-H3-Regenerate-2K + Continuity Vault save/trim + AV VAE decode. Emits `ui.crafty_clip_id`. |
| `nodes/live_preview_node.py` | `CraftyLivePreview` — self-contained TAEH3 (`_FlatTAEDecoder`) / TAEHV / Latent2RGB live looping MP4 + audio spectrogram + Video Noise-ogram previewer. Unpacks packed AV `x0` via `comfy.utils.unpack_latents(x0, latent_shapes)` and broadcasts `crafty_live_preview` (`sid=None`). |
| `nodes/text_encoder_node.py` | `CraftyTextEncoderLoader` — unified Text Encoder + optional Plato's Key (`PlatosKeyPatchCLIP`, auto-skips on native 32B Qwen3-VL). |
| `nodes/lora_stacker.py` | `CraftyLoraStacker` — 6-slot compact LoRA stacker that passes `clip=None` for UNET-only H3 LoRAs so `PlatosKeyPatchCLIP` projection patches are never stripped by `clip.clone()`. |
| `nodes/video_combine.py` | `CraftyVideoCombine` — zero-RAM streaming 10-bit NVENC PyAV encoder with ordered fallback (`av1_nvenc -> hevc_nvenc -> libx265 -> libx264`), strict FFmpeg AAC 192k muxing (never publishes silent `_audio.mp4`), optional `unload_after_save`, and zero-re-encode `passthrough_video_path` handoff for Refine streaming masters. |
| `nodes/seed_node.py` | `CraftySeedControl` — compact Fixed / Random seed generator. |
| `nodes/continuity_node.py` | `CraftyContinuityVault` — standalone AV latent checkpoint saver & causal overlap trimmer (`17k + 5` grid). |
| `nodes/refine_kernels.py` | Pure float32 PyTorch DSP kernels: `apply_flat_field_float32` (pure-float32 zero-cv2 port of `The-Anthropocene/flat-field-corrector`: `Guided`, off-axis 2D rFFT `Fine Weave FFT` + 2nd harmonic notch + Sobel detail preserve, and `Hybrid Mesh`), `detect_scene_cuts_float32`, `apply_temporal_deflicker_float32`, `apply_finish_float32`, and 10-bit-preserving PyAV `load_video_range_float32`. |
| `nodes/refine_nodes.py` | `CraftyMediaLoader` (10-bit float32 file/Vault loader + A/B test range trim) and `CraftyRefineDesk` (4-stage `Repair -> Stabilise -> Enhance -> Finish` finishing desk). |
| `nodes/ref_normalizer.py` | `CraftyRefNormalizer` — zero-crop float32 aspect-preserving pixel-budget normalizer (`0.25 MP / 0.50 MP / 1.0 MP`, 32px snap) + H3 `17k + 5` causal frame-grid trimmer with synced audio trim + H3 token cost readout. |
| `web/showrunner_ext.js` | Unified Dark-Glass House Style DOM panels for all Crafty nodes + Full Studio modal + live WebSocket preview routing (with leaf-ID / single-node fallback for duplicated workflows). |
| `web/studio.html` | Full-screen Showrunner Studio web UI (Cast/RefMods, LLM take planner, live TAEH3 preview + Noise-ogram, Vision QC, 10-bit stitcher). |

---

## 2. Key Engineering Invariants (Do Not Break!)

### A. MiniMax H3 Timing & Causal Frame Grid
- MiniMax H3 is trained natively at **24.0 fps** with a **40 Hz** audio latent clock.
- `adapters/minimax_h3.py` locks both `snap_frame_count` (`17k + 5` frames, `5k + 2` latent video tokens) and `continuity_ctx["fps"]` to `24.0 fps` so audio and lip-sync never drift.
- Higher delivery frame rates (`48 fps`, `60 fps`) belong strictly in **`02 - Crafty Refine`** (`StreamRIFE`).

### B. Exact Reference Scaling & Zero-Crop Guarantee
- `compute_effective_ref_dims()` in `adapters/minimax_h3.py` mirrors `_load_image_tensor` (per-ref `cap_short_edge`, 16px snap) followed by ComfyUI's exact `MiniMaxH3ReferenceToVideo` scaling (`match` = canvas pixel area, `max` = 2048px short edge, 32px snap, `crop="disabled"`).
- `/crafty_showrunner/token-estimate` and `/crafty_showrunner/ref-preview` both call `compute_effective_ref_dims()`, so token counts and preview pixels match H3's actual VAE/Qwen-VL inputs 1:1 with **0% cropping**.

### C. Packed AV Latents in `CraftyLivePreview`
- Inside ComfyUI's `CFGGuider.sample()`, 2-tensor AV `NestedTensor`s are flat-packed via `comfy.utils.pack_latents` before entering `WrappersMP.OUTER_SAMPLE`.
- `_CraftyPreviewWrapper` MUST unpack `x0` using `comfy.utils.unpack_latents(x0, latent_shapes)` before decoding video/audio frames, and MUST broadcast with `PromptServer.instance.send_sync("crafty_live_preview", payload)` (`sid=None`) so batched runs and refreshed tabs never drop frames.

### D. `Crafty Refine` Float32 Precision & Zero-RAM 4K/60fps Streaming
- **Stage order** · Repair → Stabilise → native RTX denoise → native RTX deblur → one resize → Finish. Each cleanup strength defaults to zero. The older standalone RTX choices override their matching pass once. RTX passes exchange IMAGE frames in memory. RelayVSR runs Finish before streamed decoding. StreamRIFE consumes an encoded intermediate.
- **Tuner** · Strong weave selects a 3–24 px detector, width 2.25, depth 0.95, strength 1.15 and detail 0.10. Standard detection stays at 4–48 px. Preview computes both peak lists from one temporal mean. Apply computes only the selected band. Notch centre suppression is capped at 1.0 before edge recovery.
- **Flat-Field Parity with `flat-field-corrector`:** `nodes/refine_kernels.py` implements a zero-OpenCV pure-PyTorch float32 port of `The-Anthropocene/flat-field-corrector` (log-space luma + chroma flat-field gain, off-axis 2D rFFT periodic weave peak detector with `axis_guard_bins=3` + 2nd harmonic soft Gaussian notch on `delta_Y`, and Sobel edge-aware detail restoration) — never quantizing 10-bit masters to 8-bit.
- **Precision:** `CraftyMediaLoader` decodes 10-bit sources (`yuv420p10le`/`p010le`) via PyAV `rgb48le -> float32`. Refine keeps float32 frames in `[T, H, W, 3]`. Flat Field uses wider temporal sums on CPU and CUDA. On MPS it uses float32 sums and delegates fractional area resizing to CPU for the calibration image and cut thumbnails. Device placement follows the input tensor. `RTXVideoSuperResolution` is invoked in `10-bit RGB (RGB10A2)` mode. Audio stays completely untouched and separate until final mux.
- **Zero-RAM 4K/5K Protection:** Never allocate a full decoded 4K/5K float32 tensor in RAM (360 frames @ 4K float32 = ~36 GB). When `RelayVSR 2x` or `StreamRIFE` is active, `CraftyRefineDesk` streams directly to a 10-bit NVENC master via `CraftyStreamVSRDecode` / `CraftyStreamRIFE` and hands `streamed_video_path` into `CraftyVideoCombine.passthrough_video_path`, skipping re-encoding entirely while still displaying the finished video in the Save Video inline player.
- **Graceful Portability:** `detect_refine_capabilities()` checks `nodes.NODE_CLASS_MAPPINGS` dynamically. Zero-RAM `CraftyStreamVSRDecode` & `CraftyStreamRIFE` are built right in (`nodes/stream_rife.py`); optional external packs (`comfyui_nvidia_rtx_nodes`, `ComfyUI-MAINodes`, `comfyui-h3-facerefine`) are only required when their specific toggle is switched ON.

### E. Nodes 2.0 DOM Sizing Pattern (`web/showrunner_ext.js`)
- In ComfyUI v0.49 Nodes 2.0, `node.inputs` includes widget-backed slots (`inp.widget != null`). Always count true socket rows with `countRealPorts(list)` (`!inp?.widget`).
- Always provide a low `getMinHeight` floor to `addDOMWidget` and `installExactDomComputeSize` (never set `getMinHeight` to full measured height!) so users can freely resize nodes both horizontally and vertically.

---

## 3. Running Verification Suites

```powershell
# 1. Python + JS syntax checks
Get-ChildItem -Recurse -Filter *.py | ForEach-Object { python -m py_compile $_.FullName }
Get-Content -Raw web\showrunner_ext.js | node --input-type=module --check

# 2. Crafty Refine float32 DSP, 10-bit round-trip & passthrough unit tests
python tests\test_refine.py

# 3. Offline Showrunner regression & probe suites (if present)
python checks\regression.py .
python checks\probes.py .
```
