<p align="center">
  <img src="assets/crafty_studio_banner.png" alt="Crafty Studio" width="100%" />
</p>

# Crafty Studio

**Self-contained, minimal-dependency ComfyUI suite for MiniMax H3 video generation, multi-take Vision-LLM directing, lossless AV latent continuity, live TAEH3 step previews, ringing-free 1080p/2K Hi-Res Regen, and 10-bit float32 video finishing.**

Built from the ground up for **12 GB & 16 GB consumer GPUs** (RTX 3060 / 4060 Ti / 5060 Ti and up), with native **Apple Silicon MLX draft handoff** and unified dark-glass ComfyUI nodes featuring hover quick-tips on every control.

---

## Why Crafty?

- **Zero Hidden Subgraphs:** Clean 5-column left-to-right box canvas (`Notes & Links → Models / VAE / TE / LoRAs / Seed → Showrunner Director → Engine & Live Preview → 10-bit Save`). Nothing buried inside mystery subgraphs.
- **Native Live TAEH3 Video + Audio Preview:** Self-contained live step preview (`taeh3.safetensors` / Latent2RGB) with real-time **Video Noise-ogram** and **Audio Spectrogram** across Pass 1, Pure Clean Finish, and Pass 2 Hi-Res Regen. No third-party preview pack required.
- **Ringing-Free 1080p / 2K Hi-Res Regen:** Bundled pure-PyTorch MiniMax H3 learned latent upscaler (`2d_conv_v1` / `3d_conv_v1`, `bf16` & `fp16`) feeding an unshifted 2-step `Open-H3-Regenerate-2K` Euler pass with bit-exact Pass-1 audio preservation.
- **Built-In Showrunner Studio (Left Sidebar):** Label your cast once, plan multi-take continuations with any local OpenAI-compatible Vision LLM (on-demand `llama-server` with 0-GB VRAM standby, Unsloth Studio, Ollama, vLLM), shoot hands-free with First/Mid/Last Vision QC and automatic re-rolls, go back to any earlier attempt, and stitch winners seamlessly.
- **Float32 10-bit Finishing Desk (`02 Refine`):** Interactive split-viewer **Flat Field & Strong Weave FFT** repair, cut-aware **Temporal Deflicker**, in-memory 10-bit **RTX Denoise → Deblur → VSR** chaining, Zero-RAM **RelayVSR 2×** 4K/5K streaming, and exact `0.0 ms` drift 10-bit HEVC/AV1 NVENC & VideoToolbox export.

---

## The Engineering Edge: How Full 1080p/2K H3 Fits on 12 GB & 16 GB GPUs

Stock MiniMax H3 pipelines assume 48–80 GB datacenter cards and regularly spike past 64 GB of system RAM. Crafty Studio stacks eight coordinated optimizations so a single RTX 3060 (12 GB) or RTX 5060 Ti (16 GB) runs full Ref2VA + Audio + Hi-Res Regen + 10-bit 4K finishing without OOMing:

| Stage | Stock / Naive H3 Setup | Crafty Studio Stack | Real-World Win |
|---|---|---|---|
| **Text Encoder** | Stock `Qwen3-VL-32B` (`15–32 GB`, stays pinned in RAM) | **Stock `Qwen3-VL-32B NVFP4` (with `Evict TE from RAM`)** for highest consistency, or **`Qwen3.5-9B INT8` + Plato's Key (`9.1 GB + 606 MB`)** for speed / 16–24 GB RAM | In head-to-head A/B tests, stock 32B wins ~75% of the time on likeness & prompt adherence, and v3.6 TE eviction keeps 32 GB systems flat at ~10–12 GB committed RAM (1% pagefile). 9B + PK stays the lightweight champion *(auto-skips PK when 32B is loaded)* |
| **Diffusion Checkpoint** | Base H3 BF16 (`~60 GB`) | **Plain `Ref2VA` (`int8_convrot` or `w6a8`) + LightX2V TurboFusion 8-step LoRA (`1.00`)** for peak likeness (up to **0.77**), or **Fused `TriPRISM TurboFusion` (`w6a8_g32` / `int8_convrot`, 0 required LoRAs)** | `int8_convrot` runs slightly faster than `w6a8` on Blackwell when RAM fits (no 6-bit unpack overhead); `w6a8` saves ~20% disk/RAM. Converges in **8 steps** (`euler / simple`, `video_shift=12`, `audio_shift=3`) |
| **Video VAE** | Full H3 Video VAE FP16 (`~5+ GB`) every run | **Sol Video VAE INT8 (`1.85 GB`)** for drafts, **Video VAE INT8 (`2.62 GB`)** for finals · **FP16 Video VAE** reserved for one-time `03 RefMod Maker` | Sol is about 2.5× faster and leaves [faint lines every 128 px](https://github.com/Comfy-Org/ComfyUI/issues/17429) on smooth skin. The standard INT8 has none |
| **1080p / 2K Latent Upscale** | `3d_conv_v1` (`690 MB`, slower) or bicubic resize *(causes ±16 px ringing halos on 24-ch H3 latents!)* | **Bundled MIT `2d_conv_v1` (`364 MB`, sharpness tier 1)** + non-ringing bilinear fallback | ~2× lighter & faster than 3D Conv, zero bicubic ringing/ghosting, and strict context-manager VRAM unload right before Pass 2 |
| **Attention & Long-Token Chunking** | Dense PyTorch attention *(OOMs past ~30k tokens on 12–16 GB cards)* | **`ComfyKitchen INT8` + `HeadGroupQKV` auto-chunking + `Spark-Attn (exact_kv_and_rows)` + `Context Windows`** | Automatically slices 50k–120k+ token Ref2VA runs to fit live VRAM while keeping prompt text and audio 100% dense, and references too unless they are larger than a quarter of the video |
| **2K Hi-Res Pass** | The whole clip at 2K in one go *(8 s are about 205,000 tokens, next to which the model no longer fits on the card)* | **Tiles and time windows no bigger than the draft (`regen_pieces: Auto`)** | 32,000 to 62,000 video tokens at once. Tiles blend in every step and windows start on finished frames, so nothing gets glued together afterwards |
| **One Model at a Time** | Text Encoder, LLM, Upscaler, and Video buffers pile up in RAM/VRAM | **Staged unloading + 0-GB Vision-LLM standby** | The Vision LLM unloads before a render, the text encoder leaves RAM before the draft, and H3 leaves before decoding. With up to 48 GB of RAM, weights stream from the disk without copies in RAM. Reading a model again takes seconds, a full pagefile takes hours |
| **4K / 5K & 60 fps Output** | Full-clip float32 RAM buffer *(50+ GB RAM crash at 4K)* | **Zero-RAM streaming RelayVSR 2×, StreamRIFE 60 fps & 10-bit NVENC pipe** | Encodes frame-by-frame straight to 10-bit HEVC/AV1 with exact `0.0 ms` AAC sync at <2 GB RAM. `01` sends its frames to the encoder as they are decoded, too |

---

## Recommended ComfyUI Startup Flags

Add these to your ComfyUI launch script (or ComfyUI Desktop → Settings → Extra Server Arguments) for the smoothest 12–16 GB experience:

| Flag | Priority | Why It Helps |
|---|---|---|
| `--enable-dynamic-vram` | **Strongly Recommended** | Enables ComfyUI's dynamic weight streaming, essential for running ~15 GB H3 checkpoints + 9 GB TE smoothly on 12–16 GB GPUs |
| `--use-ck-attention` | **Strongly Recommended** | Activates ComfyKitchen INT8 attention kernels (used by `CraftyH3SamplerEngine`'s default `ComfyKitchen INT8` backend) |
| `--reserve-vram 0.3` | **Recommended** | Leaves ~300 MB headroom for Windows/desktop compositor & live TAEH3 preview decoding without triggering OOM |
| `--cache-ram 8` | **Recommended** | Caps ComfyUI's node RAM cache (e.g. `8` GB on a 32 GB system) so model offloading & dynamic VRAM never thrash the pagefile |
| `--disable-pinned-memory` | Not needed | With up to 48 GB of RAM, `CraftyH3SamplerEngine` does the same by itself while it samples, and only then. `--high-ram` switches that off |
| `--enable-triton-backend` | Optional (Windows/Linux) | Accelerates fused Triton/ComfyKitchen kernels on RTX 30/40/50-series GPUs |
| `--listen` | Optional | Lets you open ComfyUI / Showrunner Studio from another device on your LAN *(not required for localhost)* |
| `--cuda-device 0` | Only with two GPUs | Keeps ComfyUI on the first one. Showrunner Studio's built-in `llama-server` is not bound by it, so your Vision LLM can run on the other (`CUDA1`) |

Example Windows launch line:
```bash
python main.py --enable-dynamic-vram --use-ck-attention --reserve-vram 0.3 --cache-ram 8 --enable-triton-backend
```

---

## 5-Minute Quick Start

### 1. Install the Custom Node Pack

**Option A: ComfyUI Manager (once published to Comfy Registry):**
Search for **`Crafty Studio`** in ComfyUI Manager → **Install** → Restart ComfyUI.

**Option B: Manual Git Clone:**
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
| [`ComfyUI-H3-Text-Encoders`](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders) | Optional | Only if using Qwen3.5-9B + Plato's Key *(skip if using stock Qwen3-VL-32B)* |
| `ComfyUI-MiniMaxH3Mod` | Optional | For `.safetensors` RefMod identity/style bundles |
| `comfyui_nvidia_rtx_nodes` | Optional (Windows RTX) | Native 10-bit `RGB10A2` RTX Denoise, Deblur & VSR in `02 Refine` |

### 3. Download the Core Models (1-Click Links Included Inside Workflow `01`)
| Folder (`ComfyUI/models/...`) | Recommended File | Size |
|---|---|---|
| `diffusion_models/` | **Best likeness (up to 0.77):** Plain [Ref2VA w6a8](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors) or `int8_convrot` + [LightX2V TurboFusion 8-step LoRA](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/resolve/main/pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors) (`1.00`, `euler / simple`, `video_shift=12`, `audio_shift=3`). **Zero-LoRA creative alternative:** Olivia Rossi TriPRISM TurboFusion (`w6a8_g32` or `int8_convrot`, peak 0.70 likeness). **Runner-up:** SenseNova Realita (`lcm / beta57`, `shift=5`). | ~15–20 GB |
| `text_encoders/` | **Best consistency (~75% A/B win rate, fits 32 GB RAM with TE eviction):** stock `Qwen3-VL-32B NVFP4` *(Plato's Key auto-off)*. **Lightweight / 16–24 GB RAM:** `qwen3.5_9b_ultra_uncensored_heretic_int8_convrot.safetensors` (+ Plato's Key ON) | 9.1–15 GB |
| `clip_projections/` | `minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors` *(Plato's Key for 9B; auto-skipped for 32B)* | 606 MB |
| `vae/` | `minimax_h3_sol_vae_int8_convrot.safetensors` (drafts) or standard `Video VAE INT8` (finals) + `minimax_h3_audio_vae_fp32.safetensors` | 1.85 GB + 577 MB |
| `vae_approx/` | `taeh3.safetensors` *(live video preview)* | 22 MB |
| `loras/` *(optional Regen)* | `open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors` *(tested 2K sweet spot: **strength `0.50`**, **noise `0.70`** with `regen_pieces: Auto`)* | 2.35 GB |
| `latent_upscale_models/` *(optional 1080p/2K)* | `minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors` | 364 MB |
| `face_check/` *(optional)* | Two files from OpenCV that compare faces. The Studio fetches them when you press **Check faces** or **Fix faces** | 39 MB |

### 4. Load `01` & Press Run
Drag **`workflows/01 - Crafty H3 Video (Pure Crafty v3.1).json`** into ComfyUI, set your prompt/refs/duration in **Showrunner Director**, and press **Run**.

---

## Included Workflows

### Core Suite (`workflows/`)
| Workflow | What It Does |
|---|---|
| **`01 - Crafty H3 Video (Pure Crafty v3.1).json`** | Main 5-column T2VA / REF2VA / FL2VA video workflow: Plato's Key auto-guard, 6-slot LoRA stacker, live TAEH3 + Noise-ogram preview, Spark-Attn (`exact_kv_and_rows`), Pure Clean Finish, learned-upscaler 1080p/2K Hi-Res Regen, and 10-bit NVENC export |
| **`02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json`** | Unified 4-stage float32 finishing desk: live Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, in-memory 10-bit RTX Denoise → Deblur → VSR chain, Zero-RAM RelayVSR 2× streaming, and 10-bit NVENC export |
| **`03 - Crafty RefMod Maker (Pure Crafty v3.1).json`** | Clean 4-column character/style `.safetensors` RefMod extractor using full FP16 Video VAE + Frame-1 sanity preview |
| **`04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json`** | Zero-crop float32 aspect-preserving H3 reference clip prepper with causal `17k + 5` frame snapping and H3 token cost reporting |

### Optional Workflows (`workflows/optional/`)
| Workflow | What It Does |
|---|---|
| **`05 - Crafty P-H3 Image (T2I + Multi-Edit).json`** | Fast 8-step distilled `p-image-oss` Text-to-Image & Multi-Edit workflow (up to 4 refs) for opening stills |
| **`06 - Crafty H3 Still Maker (1-Frame Opening Still).json`** | True 1-frame MiniMax H3 still generator reusing your `01` models to feed FL2VA and Mac MLX drafts |

---

## Native ComfyUI Nodes (15 Nodes)

### `Crafty/Showrunner`
1. **`CraftyShowrunnerDirector`**: Interactive Director node (`T2VA / REF2VA / FL2VA`, 32× canvas snap, native `24.0 fps` H3 sync lock, per-reference shrink + zero-crop preview, live H3 Token Meter, `💾/📂` preset export/import, Canvas → Full Studio sync, RefMod injection, Continuity Vault).
2. **`CraftyH3SamplerEngine`**: All-in-one H3 sampler (`Steps / Sampler / Scheduler / Video & Audio Shift`, Spark-Attn on `Auto` (first pass only, because the pieces of a Hi-Res pass are small enough to read exactly) that keeps text, audio and small references exact, NVIDIA's `Regenerate-2K` refiner or its reference-aware IC version (experimental), `Pure Clean Finish` with automatic `lcm` safety guard, unshifted `Open-H3-Regenerate-2K` with bundled learned H3 latent upscaler, and collapsible `HeadGroupQKV` / `ContextWindows` drawer).
3. **`CraftyLivePreview`**: Self-contained TAEH3 / Latent2RGB live looping video + audio preview with Video Noise-ogram and Audio Spectrogram.
4. **`CraftyTextEncoderLoader`**: Unified Text Encoder + Plato's Key loader with automatic `AUTO-OFF` guard for stock Qwen3-VL-32B.
5. **`CraftyLoraStacker`**: Compact 6-slot 1-row-per-LoRA stacker preserving Plato's Key & TE wrappers untouched on UNET-only LoRAs.
6. **`CraftyVideoCombine`**: Zero-RAM streaming 10-bit encoder (`av1_nvenc` / `hevc_nvenc` / `hevc_videotoolbox` / `libx265`) with exact `0.0 ms` drift AAC muxing (`apad` + `atrim`), optional first/last PNG keyframes, optional VRAM flush, and zero-re-encode passthrough for streamed Refine masters.
7. **`CraftySeedControl`**: Sleek 1-row deterministic (`Fixed`) or `Random` seed control with instant roll. After a `Random` run it shows the seed that was used, so you can lock in a lucky one.
8. **`CraftyContinuityVault`**: Standalone pass-through AV latent checkpoint saver.
9. **`CraftyHiResRegen`**: Standalone optional latent Hi-Res Regen node.

### `Crafty/Refine`
10. **`CraftyMediaLoader`**: 10-bit-preserving float32 video/audio loader & Continuity Vault loader with 1-click **A/B Test Range Trim** (`Full / 2s Test / 4s Test`).
11. **`CraftyRefineDesk`**: Unified 4-stage float32 finishing desk (`Repair → Stabilise → Enhance → Finish`) with `0.000s` bypass when OFF and live interactive Flat Field / Strong Weave split-viewer tuner.
12. **`CraftyRefNormalizer`**: Zero-crop float32 aspect-preserving H3 reference normalizer (`0.25 MP`, `0.50 MP`, `1.0 MP`, 32 px snap, causal `17k + 5` frame-grid trimming).
13. **`CraftyStreamVSRDecode`**: Built-in Zero-RAM frame-by-frame RelayVSR Flash VAE decoder streaming 4K/5K directly into 10-bit NVENC with lossless audio muxing.
14. **`CraftyStreamRIFE`**: Built-in Zero-RAM streaming 4K/5K 48/60 fps+ RIFE 4.26 frame interpolator writing straight to 10-bit NVENC.
15. **`CraftyFacePass`**: H3 draws a face badly when the head is small. This finds everybody in a finished film by their photos, follows them, cuts out their heads, lets H3 draw them again large with those photos as references, and lays the faces back. Everything around them and the sound stay as they are. It needs no other node pack, only the two files of the face check. Connect it between **Crafty Media Loader** and **Crafty Video Combine**, with the loaders of workflow `01`.

---

## Tuning Flat Field & Strong Weave in `02 Refine`

1. Pick a video and switch to **2s Test**. Open **Repair → Preview flat field**, then press **Run** (pauses before saving while capturing calibration stats on full range).
2. Start with **Guided** (`0.35`) for uneven shading, **Fine weave** for repeating diagonal lines, or click **Strong weave** (`1.15`, `width=2.25`, `depth=0.95`, `detail=0.10`, `3–24 px` fine band) for stubborn fine mesh.
3. Drag the split divider, hold `Space` for original, and inspect **Changes ×6** at 100% on faces and text.
4. Click **Use settings** → switch back to **Full** → press **Run** for a full float32 10-bit export.

---

## Showrunner Studio & On-Demand Local Vision LLM (0-GB Standby)

<img src="assets/crafty_showrunner_mark.svg" alt="" width="40" align="right" />

Open **Showrunner** in ComfyUI's left sidebar, press **Open Full Studio ↗** on the Director node, or run `python standalone.py` for standalone mode. One page takes you from top to bottom:

1. **Cast** · Add pictures, clips, sounds and RefMods from your PC or from ComfyUI's `input` folder. Each gets a tag such as `<Picture 1>`. New clips start at 512 px, which is enough for movement; for a face or clothes add a picture too. H3 gives every picture the same area, so on a full-length photo a face is only about 100 pixels high: **Add face close-up** under such a photo cuts head and shoulders out of the full file as a second picture of that person (it needs the two files of the face check). A RefMod with several photos goes to H3 as separate pictures, and less strength makes them smaller, not blurrier. Switch one off, remove it or swap it, and the tags in your prompts follow. When a voice changes from take to take, open the menu of a take in which only that person speaks and choose **Use this voice**: its sound goes into the cast, and one click tells the other takes whose voice it is. If a face gets worse with a voice in the cast, switch the voice off: [one user measured that](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/91), another did not see it.
2. **Brief** · Say what happens across the whole sequence and press **Plan**. The vision model looks at your cast and writes every shot. You can also write them yourself.
3. **Shoot settings** · Canvas, second pass, model, LoRAs, and whether each take is reviewed and shot again when it fails. A take that goes on from the last one starts on its final frames (**Overlap**, the default). For steadier faces, clothes and light in a long chain, H3 can also be shown its first frame every time. With **FL2VA Bridge** every take is shot on its own, and a clip of about a second leads from the last frame of one to the first frame of the next. **Match canvas** copies the whole workflow from your canvas for this scene: size, length, engine settings, models and LoRAs.
4. **Takes** · Shoot everything that is still missing with one button, or a single take. Every attempt is kept, so an earlier one is one click away. Shot again with **Keep the ending**, a take ends on the same 22 frames as before, so the takes after it still fit. A take that starts a new shot can begin with a picture (**First frame**): let H3 make four and pick one, or use one of your own. A still takes a small part of the time of a video, so this is the cheap place to get faces and framing right. **Rewrite** changes one take from your note. Each take can switch the scene's LoRAs on and off and give them another strength. **Hi-Res** does the second pass later, from the saved draft, and **Add your own clip** makes a take of a video you already have. **Check faces** gives every attempt a number for how much the people in it look like their cast photos, and **Side by side** plays attempts in step. **Fix faces**, in the menu of a take, lets H3 draw the small faces in it again, large and by the cast photos. That becomes one more attempt. Do the Hi-Res pass before it, and in a chain begin with the first take. **Fix small faces at the end**, in the shoot settings, does that after every shoot, in the right order. **Try other models**, in the menu of a take, shoots it with up to eight checkpoints, text encoders and LoRAs of your choice, with the same words and seeds, one after the other, for example overnight. That tells you which model keeps your cast best, or whether Qwen3-VL-32B follows your prompt better than Qwen3.5-9B with Plato's Key, and one click shoots the scene with it. **Compare Hi-Res LoRAs** does the same for the second pass, always from the same draft, and **Look closer** shows one spot of all versions pixel by pixel. A new take is checked by itself, and with reviews on, one that clearly shows somebody else is shot again with the same prompt. Between two takes you can check the join, say what happens in a bridge and make it again, or cut hard.
5. **Final cut** · Stitch the takes you like, then smooth to 48 or 60 fps. Going bigger? Upscale in `02 Refine` first and smooth last.

The monitor beside it shows the live preview, the time left, memory and the log, and has the **Stop** button.

**Plan a night.** Whatever you start while something is running waits in the **Queue**: more takes, another scene, a comparison of models or Hi-Res LoRAs. Each begins when the one before has ended, also when that one failed, and in the morning the list says how every one went. Stop ends the one that is running and leaves the others waiting until you press **Start**. The queue belongs to the Showrunner: closing ComfyUI empties it, but with `standalone.py` it waits until ComfyUI is back. Windows does not go to sleep by itself while something runs.

Everything stays on your PC, as long as your language model runs there too. Scenes and settings live in `data/`, which git ignores. A scene exported **to share** holds your brief, prompts, settings and cast list, but no files, folders, model names, seeds or renders.

### The language model

Pick a connection under **Settings**, choose a model and press **Test it**. The test loads the model, shows it a picture and tells you what it can do. A model that can see pictures looks at your cast and reviews takes; one that cannot still writes plans.

**One graphics card is enough.** The language model and ComfyUI take turns on it: ComfyUI lets go of what it rendered last before the language model writes, and the language model leaves before a render. If your model runs elsewhere or has a card of its own, switch off **Free the graphics card before each render**, and both work at the same time.

| Connection | What Showrunner takes care of |
|---|---|
| **Built-in llama-server** | Starts it when it is needed and closes it before a render, so it takes no memory in between. Enter the program and the folder with your `.gguf` files; the model, its `mmproj` and its chat template are found there. If it crashes in the middle of an answer, it is started again and asked once more. |
| **Unsloth Studio** | Loads the model with the settings you saved there, and unloads it before a render. Needs an API key from Unsloth's Settings, API. |
| **Ollama**, **LM Studio** | Opens the model with enough context for a plan. By default they give it 4,096 tokens, which our instructions alone nearly fill. Unloaded before a render. |
| Your own | Anything that speaks the OpenAI API: vLLM, llama-server, OpenRouter, Gemini. What a service does not understand is left out. |

These can also be set in `data/config.json` (copy from `data/config.example.json`) or in the environment:

| Config Key | Env Var | Purpose |
|---|---|---|
| `llama_server_path` | `CRAFTY_LLAMA_SERVER` | The `llama-server` program |
| `llama_model_dir` | `CRAFTY_LLAMA_MODEL_DIR` | Folder with your models. Every `.gguf` in it, and in the folders in it, can be chosen |
| `llama_ctx_size` | `CRAFTY_LLAMA_CTX` | Context size in tokens (default `32768`, for a plan of six takes or a review of eight frames). Also used for Ollama and LM Studio |
| `llama_device` | `CRAFTY_LLAMA_DEVICE` | Graphics card, such as `CUDA1` for a second one. Empty is automatic |
| `cuda_lib_dir` | `CRAFTY_CUDA_LIB_DIR` | Folder with CUDA libraries, if `llama-server` cannot find them |
| `llama_port` | `CRAFTY_LLAMA_PORT` | Its port (default `8190`) |
| `llama_extra_options` | `CRAFTY_LLAMA_OPTIONS` | More options for `llama-server`, added to its command line as they are. They replace ours. Put a path with spaces in quotes |

Good models for the built-in server. Give each a folder of its own, because the `mmproj` files have the same name:

| For | Files |
|---|---|
| 12 or 16 GB of VRAM and 32 GB of RAM | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` and `mmproj-BF16.gguf` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). What does not fit on the card goes to RAM |
| Only if you have one to spare: a second card with 12 GB, always loaded | `Qwen3.5-9B-Q5_K_M.gguf` and `mmproj-BF16.gguf` from [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF). Set the graphics card to `CUDA1` and switch off **Free the graphics card before each render** |

---

## Apple Silicon MLX Draft Handoff

Choose **Mac draft** in the menu of a take that starts a new shot or a cut in Showrunner Studio, download the clean JSON + opening still, and open it on macOS with `Crafty-Metal-Nodes`. Install **`Crafty-Metal-Nodes`** on macOS to run exported MLX drafts natively on Apple Silicon.

---

## Verification & Release Audit

```bash
python -m unittest discover -s tests -v
node --test tests/metal_draft.test.mjs tests/refine_desk.test.mjs tests/studio_ui.test.mjs
python scripts/release_audit.py
```

The audit refuses anything personal: paths, tokens, e-mail addresses, media, picture metadata, and every text in a bundled workflow that is not ours. It cannot know your own names, so list people, LoRAs, RefMods and projects in `data/private_words.txt`, one per line. Git ignores that file.

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the full engineering invariants and module map.

## License & Attribution

Released under the **[MIT License](LICENSE)**.
- Built-in float32 Flat Field kernels & split-view tuner: MIT, see [`docs/FLAT_FIELD_LICENSE.txt`](docs/FLAT_FIELD_LICENSE.txt).
- Bundled pure-PyTorch MiniMax H3 learned latent upscaler: MIT, see [`docs/H3_LATENT_UPSCALER_LICENSE.txt`](docs/H3_LATENT_UPSCALER_LICENSE.txt).
- The face pass follows the idea and the starting numbers of [ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine) by Carasibana (MIT).
