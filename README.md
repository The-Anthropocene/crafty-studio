<p align="center">
  <img src="assets/crafty_studio_banner.png" alt="Crafty Studio" width="100%" />
</p>

# Crafty Studio

**Self-contained, minimal-dependency ComfyUI suite for MiniMax H3 video generation, multi-take Vision-LLM directing, lossless AV latent continuity, live TAEH3 step previews, ringing-free 1080p/2K Hi-Res Regen, and 10-bit float32 video finishing.**

Built from the ground up for **12 GB & 16 GB consumer GPUs** (RTX 3060 / 4060 Ti / 5060 Ti and up), with native **Apple Silicon MLX draft handoff** and unified dark-glass ComfyUI nodes featuring hover quick-tips on every control.

---

## Why Crafty?

- **Zero Hidden Subgraphs:** Clean 5-column left-to-right box canvas (`Notes & Links → Models / VAE / TE / LoRAs / Seed → Showrunner Director → Engine & Live Preview → 10-bit Save`). Nothing buried inside mystery subgraphs.
- **Native Live TAEH3 Video + Audio Preview:** Self-contained live step preview (`taeh3.safetensors` / Latent2RGB) with real-time **Video Noise-ogram** and **Audio Spectrogram** across Pass 1, Pure Clean Finish, and Pass 2 Hi-Res Regen — zero third-party preview pack required.
- **Ringing-Free 1080p / 2K Hi-Res Regen:** Bundled pure-PyTorch MiniMax H3 learned latent upscaler (`2d_conv_v1` / `3d_conv_v1`, `bf16` & `fp16`) feeding an unshifted 2-step `Open-H3-Regenerate-2K` Euler pass with bit-exact Pass-1 audio preservation.
- **Built-In Showrunner Studio (Left Sidebar `🎬`):** Label your cast once, plan multi-take continuations with any local OpenAI-compatible Vision LLM (on-demand `llama-server` with 0-GB VRAM standby, Unsloth Studio, Ollama, vLLM), run First/Mid/Last Vision QC, and stitch winners seamlessly.
- **Float32 10-bit Finishing Desk (`02 Refine`):** Interactive split-viewer **Flat Field & Strong Weave FFT** repair, cut-aware **Temporal Deflicker**, in-memory 10-bit **RTX Denoise → Deblur → VSR** chaining, Zero-RAM **RelayVSR 2×** 4K/5K streaming, and exact `0.0 ms` drift 10-bit HEVC/AV1 NVENC & VideoToolbox export.

---

## The Engineering Edge — How Full 1080p/2K H3 Fits on 12 GB & 16 GB GPUs

Stock MiniMax H3 pipelines assume 48–80 GB datacenter cards and regularly spike past 64 GB of system RAM. Crafty Studio stacks seven coordinated optimizations so a single RTX 3060 (12 GB) or RTX 5060 Ti (16 GB) runs full Ref2VA + Audio + Hi-Res Regen + 10-bit 4K finishing without OOMing:

| Stage | Stock / Naive H3 Setup | Crafty Studio Stack | Real-World Win |
|---|---|---|---|
| **Text Encoder** | Stock `Qwen3-VL-32B` (`15–32 GB`) | **`Qwen3.5-9B INT8` + Plato's Key Vision (`9.1 GB + 606 MB`)** | ~1/3 the memory & faster prompt/vision encoding mapped cleanly into H3's 32B space *(auto-skips PK if you drop in stock 32B)* |
| **Diffusion Checkpoint** | Base H3 BF16 (`~60 GB`) or INT8 + separate Turbo/Realism LoRAs (`20+ GB` + patch overhead) | **Fused `w6a8_g32` TriPRISM TurboFusion (`14.97 GB`, 0 required LoRAs)** | Fits dynamic VRAM streaming with minimal PCIe churn, converges in **7–8 steps** (`euler/simple`) or **4–6 steps** (`lcm/beta57`), and pairs with optional **Pure Clean Finish** |
| **Video VAE** | Full H3 Video VAE FP16 (`~5+ GB`) every run | **Sol Video VAE INT8 (`1.85 GB`)** for generation · **FP16 Video VAE** reserved for one-time `03 RefMod Maker` | ~3× smaller VRAM/RAM footprint during daily runs without sacrificing RefMod master fidelity |
| **1080p / 2K Latent Upscale** | `3d_conv_v1` (`690 MB`, slower) or bicubic resize *(causes ±16 px ringing halos on 24-ch H3 latents!)* | **Bundled MIT `2d_conv_v1` (`364 MB`, sharpness tier 1)** + non-ringing bilinear fallback | ~2× lighter & faster than 3D Conv, zero bicubic ringing/ghosting, and strict context-manager VRAM unload right before Pass 2 |
| **Attention & Long-Token Chunking** | Dense PyTorch attention *(OOMs past ~30k tokens on 12–16 GB cards)* | **`ComfyKitchen INT8` + `HeadGroupQKV` auto-chunking + `Spark-Attn (exact_kv_and_rows)` + `Context Windows`** | Automatically slices 50k–120k+ token Ref2VA runs to fit live VRAM while keeping prompt text, audio & visual ref sinks 100% dense |
| **Lifecycle & Model Offloading** | Text Encoder, LLM, Upscaler, and Video buffers pile up in RAM/VRAM | **Staged offloading + 0-GB Vision-LLM standby** | Vision LLM auto-unloads before ComfyUI queues; `soft_empty_cache()` clears between Pass 1 → Learned Upscaler → Pass 2; optional post-save full VRAM/RAM flush |
| **4K / 5K & 60 fps Output** | Full-clip float32 RAM buffer *(50+ GB RAM crash at 4K)* | **Zero-RAM streaming RelayVSR 2×, StreamRIFE 60 fps & 10-bit NVENC pipe** | Encodes frame-by-frame straight to 10-bit HEVC/AV1 with exact `0.0 ms` AAC sync at <2 GB RAM |

---

## Recommended ComfyUI Startup Flags

Add these to your ComfyUI launch script (or ComfyUI Desktop → Settings → Extra Server Arguments) for the smoothest 12–16 GB experience:

| Flag | Priority | Why It Helps |
|---|---|---|
| `--enable-dynamic-vram` | **Strongly Recommended** | Enables ComfyUI's dynamic weight streaming — essential for running ~15 GB H3 checkpoints + 9 GB TE smoothly on 12–16 GB GPUs |
| `--use-ck-attention` | **Strongly Recommended** | Activates ComfyKitchen INT8 attention kernels (used by `CraftyH3SamplerEngine`'s default `ComfyKitchen INT8` backend) |
| `--reserve-vram 0.3` | **Recommended** | Leaves ~300 MB headroom for Windows/desktop compositor & live TAEH3 preview decoding without triggering OOM |
| `--cache-ram 8` | **Recommended** | Caps ComfyUI's node RAM cache (e.g. `8` GB on a 32 GB system) so model offloading & dynamic VRAM never thrash the pagefile |
| `--enable-triton-backend` | Optional (Windows/Linux) | Accelerates fused Triton/ComfyKitchen kernels on RTX 30/40/50-series GPUs |
| `--listen` | Optional | Lets you open ComfyUI / Showrunner Studio from another device on your LAN *(not required for localhost)* |
| `--cuda-device 0` | Optional (Dual-GPU) | Pins ComfyUI to your primary GPU (e.g. RTX 5060 Ti) while Showrunner Studio's managed `llama-server` strips `CUDA_VISIBLE_DEVICES` automatically so your Vision LLM can run on `CUDA1` (e.g. RTX 3060) |

Example Windows launch line:
```bash
python main.py --enable-dynamic-vram --use-ck-attention --reserve-vram 0.3 --cache-ram 8 --enable-triton-backend
```

---

## 5-Minute Quick Start

### 1. Install the Custom Node Pack

**Option A — ComfyUI Manager (once published to Comfy Registry):**
Search for **`Crafty Studio`** in ComfyUI Manager → **Install** → Restart ComfyUI.

**Option B — Manual Git Clone:**
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/The-Anthropocene/crafty-studio.git crafty-studio
pip install -r crafty-studio/requirements.txt
```

### 2. Minimal Companion Node Packs
| Pack | Required? | Purpose |
|---|---|---|
| `crafty-studio` *(this pack)* | **Required** | All 14 Director, Engine, Preview, LoRA, TE, Refine, Zero-RAM Stream VSR/RIFE & Save nodes + Showrunner Studio |
| `ComfyUI-H3-HeadGroupQKV` | **Recommended** | Automatic VRAM activation chunking for 12–16 GB GPUs |
| `comfyui-h3-text-encoders` | Optional | Only if using Qwen3.5-9B + Plato's Key *(skip if using stock Qwen3-VL-32B)* |
| `ComfyUI-MiniMaxH3Mod` | Optional | For `.safetensors` RefMod identity/style bundles |
| `comfyui_nvidia_rtx_nodes` | Optional (Windows RTX) | Native 10-bit `RGB10A2` RTX Denoise, Deblur & VSR in `02 Refine` |

### 3. Download the Core Models (1-Click Links Included Inside Workflow `01`)
| Folder (`ComfyUI/models/...`) | Recommended File | Size |
|---|---|---|
| `diffusion_models/` | Any MiniMax H3 Ref2VA checkpoint *(e.g. Olivia Rossi TriPRISM TurboFusion `w6a8_g32`)* | ~15 GB |
| `text_encoders/` | `qwen3.5_9b_ultra_uncensored_heretic_int8_convrot.safetensors` *(or stock Qwen3-VL-32B)* | 9.1 GB |
| `clip_projections/` | `minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors` *(Plato's Key for 9B; skip for 32B)* | 606 MB |
| `vae/` | `minimax_h3_sol_vae_int8_convrot.safetensors` + `minimax_h3_audio_vae_fp32.safetensors` | 1.85 GB + 577 MB |
| `vae_approx/` | `taeh3.safetensors` *(live video preview)* | 22 MB |
| `loras/` *(optional Regen)* | `open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors` | 2.35 GB |
| `latent_upscale_models/` *(optional 1080p/2K)* | `minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors` | 364 MB |

### 4. Load `01` & Press Run
Drag **`workflows/01 - Crafty H3 Video (Pure Crafty v3.1).json`** into ComfyUI, set your prompt/refs/duration in **Showrunner Director**, and press **Run**.

---

## Included Workflows

### Core Suite (`workflows/`)
| Workflow | What It Does |
|---|---|
| **`01 - Crafty H3 Video (Pure Crafty v3.1).json`** | Main 5-column T2VA / REF2VA / FL2VA video workflow — Plato's Key auto-guard, 6-slot LoRA stacker, live TAEH3 + Noise-ogram preview, Spark-Attn (`exact_kv_and_rows`), Pure Clean Finish, learned-upscaler 1080p/2K Hi-Res Regen, and 10-bit NVENC export |
| **`02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json`** | Unified 4-stage float32 finishing desk — live Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, in-memory 10-bit RTX Denoise → Deblur → VSR chain, Zero-RAM RelayVSR 2× streaming, and 10-bit NVENC export |
| **`03 - Crafty RefMod Maker (Pure Crafty v3.1).json`** | Clean 4-column character/style `.safetensors` RefMod extractor using full FP16 Video VAE + Frame-1 sanity preview |
| **`04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json`** | Zero-crop float32 aspect-preserving H3 reference clip prepper with causal `17k + 5` frame snapping and H3 token cost reporting |

### Optional Workflows (`workflows/optional/`)
| Workflow | What It Does |
|---|---|
| **`05 - Crafty P-H3 Image (T2I + Multi-Edit).json`** | Fast 8-step distilled `p-image-oss` Text-to-Image & Multi-Edit workflow (up to 4 refs) for opening stills |
| **`06 - Crafty H3 Still Maker (1-Frame Opening Still).json`** | True 1-frame MiniMax H3 still generator reusing your `01` models to feed FL2VA and Mac MLX drafts |

---

## Native ComfyUI Nodes (14 Nodes)

### `Crafty/Showrunner`
1. **`CraftyShowrunnerDirector`** — Interactive Director node (`T2VA / REF2VA / FL2VA`, 32× canvas snap, native `24.0 fps` H3 sync lock, per-reference shrink + zero-crop preview, live H3 Token Meter, `💾/📂` preset export/import, Canvas → Full Studio sync, RefMod injection, Continuity Vault).
2. **`CraftyH3SamplerEngine`** — All-in-one H3 sampler (`Steps / Sampler / Scheduler / Video & Audio Shift`, Spark-Attn per-pass routing with `exact_kv_and_rows`, `Pure Clean Finish` with automatic `lcm` safety guard, unshifted `Open-H3-Regenerate-2K` with bundled learned H3 latent upscaler, and collapsible `HeadGroupQKV` / `ContextWindows` drawer).
3. **`CraftyLivePreview`** — Self-contained TAEH3 / Latent2RGB live looping video + audio preview with Video Noise-ogram and Audio Spectrogram.
4. **`CraftyTextEncoderLoader`** — Unified Text Encoder + Plato's Key loader with automatic `AUTO-OFF` guard for stock Qwen3-VL-32B.
5. **`CraftyLoraStacker`** — Compact 6-slot 1-row-per-LoRA stacker preserving Plato's Key & TE wrappers untouched on UNET-only LoRAs.
6. **`CraftyVideoCombine`** — Zero-RAM streaming 10-bit encoder (`av1_nvenc` / `hevc_nvenc` / `hevc_videotoolbox` / `libx265`) with exact `0.0 ms` drift AAC muxing (`apad` + `atrim`), optional first/last PNG keyframes, optional VRAM flush, and zero-re-encode passthrough for streamed Refine masters.
7. **`CraftySeedControl`** — Sleek 1-row deterministic (`Fixed`) or `Random` seed control with instant roll.
8. **`CraftyContinuityVault`** — Standalone pass-through AV latent checkpoint saver & causal overlap trimmer.
9. **`CraftyHiResRegen`** — Standalone optional latent Hi-Res Regen node.

### `Crafty/Refine`
10. **`CraftyMediaLoader`** — 10-bit-preserving float32 video/audio loader & Continuity Vault loader with 1-click **A/B Test Range Trim** (`Full / 2s Test / 4s Test`).
11. **`CraftyRefineDesk`** — Unified 4-stage float32 finishing desk (`Repair → Stabilise → Enhance → Finish`) with `0.000s` bypass when OFF and live interactive Flat Field / Strong Weave split-viewer tuner.
12. **`CraftyRefNormalizer`** — Zero-crop float32 aspect-preserving H3 reference normalizer (`0.25 MP`, `0.50 MP`, `1.0 MP`, 32 px snap, causal `17k + 5` frame-grid trimming).
13. **`CraftyStreamVSRDecode`** — Built-in Zero-RAM frame-by-frame RelayVSR Flash VAE decoder streaming 4K/5K directly into 10-bit NVENC with lossless audio muxing.
14. **`CraftyStreamRIFE`** — Built-in Zero-RAM streaming 4K/5K 48/60 fps+ RIFE 4.26 frame interpolator writing straight to 10-bit NVENC.

---

## Tuning Flat Field & Strong Weave in `02 Refine`

1. Pick a video and switch to **2s Test**. Open **Repair → Preview flat field**, then press **Run** (pauses before saving while capturing calibration stats on full range).
2. Start with **Guided** (`0.35`) for uneven shading, **Fine weave** for repeating diagonal lines, or click **Strong weave** (`1.15`, `width=2.25`, `depth=0.95`, `detail=0.10`, `3–24 px` fine band) for stubborn fine mesh.
3. Drag the split divider, hold `Space` for original, and inspect **Changes ×6** at 100% on faces and text.
4. Click **Use settings** → switch back to **Full** → press **Run** for a full float32 10-bit export.

---

## Showrunner Studio & On-Demand Local Vision LLM (0-GB Standby)

Open the **🎬 Showrunner** tab in ComfyUI's left sidebar (or run `python standalone.py` for standalone mode). Configure via the Studio Settings modal or `data/config.json` (copy from `data/config.example.json`):

| Config Key | Env Var | Purpose |
|---|---|---|
| `llama_server_path` | `CRAFTY_LLAMA_SERVER` | Path to `llama-server` binary |
| `llama_model_dir` | `CRAFTY_LLAMA_MODEL_DIR` | Directory containing `.gguf` + optional `mmproj*.gguf` + `chat_template.jinja` |
| `llama_device` | `CRAFTY_LLAMA_DEVICE` | GPU selector (e.g. `CUDA0`, `CUDA1`, or Metal on macOS; strips parent `CUDA_VISIBLE_DEVICES` automatically) |
| `cuda_lib_dir` | `CRAFTY_CUDA_LIB_DIR` | Optional CUDA shared library directory prepended to `PATH` |
| `llama_port` | `CRAFTY_LLAMA_PORT` | Local port (default `8190`) |

Also connects cleanly to **Unsloth Studio** (`:8888`), **Ollama** (`:11434`), **vLLM**, **LM Studio**, or any OpenAI-compatible Vision endpoint.

---

## Apple Silicon MLX Draft Handoff

Choose **Mac draft** on a new shot or cut in Showrunner Studio, download the clean JSON + opening still, and open it on macOS with `Crafty-Metal-Nodes`. Install **`Crafty-Metal-Nodes`** on macOS to run exported MLX drafts natively on Apple Silicon.

---

## Verification & Release Audit

```bash
python -m unittest discover -s tests -v
node --test tests/metal_draft.test.mjs tests/refine_desk.test.mjs
python scripts/release_audit.py
```

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the full engineering invariants and module map.

## License & Attribution

Released under the **[MIT License](LICENSE)**.
- Built-in float32 Flat Field kernels & split-view tuner: MIT — see [`docs/FLAT_FIELD_LICENSE.txt`](docs/FLAT_FIELD_LICENSE.txt).
- Bundled pure-PyTorch MiniMax H3 learned latent upscaler: MIT — see [`docs/H3_LATENT_UPSCALER_LICENSE.txt`](docs/H3_LATENT_UPSCALER_LICENSE.txt).
