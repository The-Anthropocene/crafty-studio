# Crafty LLM Showrunner & Refine: Architecture Reference

Living technical documentation for maintaining, debugging, and extending **`crafty-studio`** (`01` Showrunner + `02` Refine).

---

## 1. Repository Map

| Path | Responsibility |
|---|---|
| `__init__.py` | ComfyUI entrypoint: exports `NODE_CLASS_MAPPINGS`, `NODE_DISPLAY_NAME_MAPPINGS`, `WEB_DIRECTORY = "./web"`, and mounts `/crafty_showrunner/*` routes onto `PromptServer.instance.routes`. |
| `adapters/base.py` | Model-agnostic `DirectorRequest`, `DirectorResult`, `BaseModelAdapter` contract. |
| `adapters/minimax_h3.py` | Pure-native MiniMax H3 driver: `snap_resolution_32`, native `24.0 fps` `snap_frame_count`, exact zero-crop `compute_effective_ref_dims`, RefMod `.safetensors` loader + header token prober (photos inside a RefMod are sent one by one as pictures, `_load_refmods`), overlaps held in place (`_hold_in_place`) or sent as guide frames (`minimax_keyframes`), bridges between two videos (`_end_of_bridge`), going on from any video file (`_piece_of_video`), reference tags (`filter_and_remap_refs_for_prompt`), reference videos that are shrunk while they load, and calibrated H3 token estimator. |
| `adapters/generic_i2v.py` | Lightweight model-agnostic fallback adapter for non-H3 video models. |
| `continuity_vault.py` | Portable on-disk AV latent checkpoint vault (`data/continuity/<session>/<clip_id>.safetensors + .json`). |
| `compiler.py` | Flattens ComfyUI canvas workflows (including subgraphs, bypass/mute modes) into API prompts, injecting take prompt, seed (preserving `seed == 0`), cast/RefMod state, FL2VA anchors, bridges, and continuity source IDs. |
| `orchestrator.py` | Hands-free multi-take shoot loop: LLM scene planning -> VRAM handoff -> ComfyUI WebSocket execution -> exact `ui.crafty_clip_id` history binding -> three frames for the page -> strict Vision QC (`PASS`/`FAIL`) -> bridges -> FFmpeg 10-bit stitch + optional StreamRIFE 60fps. One failed take holds back only the takes that go on from it, and the Hi-Res pass waits until a draft is accepted. Keeps every attempt of a take, puts the last good one back after a failed retake, shoots one take with several models and the same seeds (`_compare_models`, drafts only, and the take keeps what it had) or does the Hi-Res pass of its draft in several ways, and cancels only its own ComfyUI job. |
| `llm_client.py` | The one client for every language model server. Knows how llama-server (single and router), Unsloth Studio, LM Studio, Ollama and plain OpenAI-compatible services differ: context size, switching thinking off, tying an answer to a JSON schema, loading and unloading. Leaves out what a server refuses and remembers it, makes pictures smaller until the question fits, lets a model think only when it writes shots, and streams answers so that **Stop** also stops the model. Starts and closes a llama-server of our own, and starts it again once if it dies in the middle of an answer. That one runs without flash attention, which makes llama.cpp crash on CUDA. The vision part then needs memory by the square of the picture, so Qwen gets at most 1,040 tokens per picture (`_llama_options`). |
| `llm_engine.py` | What to ask and how to read the answer: the H3 system prompt (after MiniMax's own reference guide). Whoever sees rendered frames also sees the cast: faces come from the photos, place and pose from the frames. Pictures come first, each under its name, and the task after them. A review sees eight frames from all over the take, says what it sees and judges last. Also the forms for plans, takes and reviews, and the frame extractor (works even without `ffprobe`). |
| `face_check.py` | How much the people in a take look like the cast photos that its prompt mentions: OpenCV's YuNet finds the faces and SFace compares them, on the CPU. Optional: without `cv2` or the two files (fetched on request from a fixed address, checked by SHA-256, kept in `models/face_check`) everything works as before. Its bounds were measured, so measure again before you change one. A face that is clearly somebody else fails the review, and then only the seed changes, not the prompt. If the check itself breaks, the take is fine. Photos inside a RefMod are latents and are not compared. |
| `server_routes.py` | All `/crafty_showrunner/*` REST endpoints (see `ROUTE_TABLE`): Studio UI, config/presets, scenes and takes saved field by field, tags that follow the cast, videos of your own as takes (`/takes/import`), the sound of a take as a voice sample for the cast (`/voice`), head and shoulders out of a cast photo whose face is small (`/faces/size`, `/faces/close-up`), small pictures for the file dialog (`/thumb`), export to share or as a backup, canvas-to-Studio handoff (`/sync-canvas`), zero-crop ref preview (`/ref-preview`), live token estimation (`/token-estimate`), Continuity Vault, and Refine capability/video discovery (`/refine/capabilities`, `/refine/videos`). |
| `nodes/director_node.py` | `CraftyShowrunnerDirector`: interactive canvas node outputting `(positive, latent, continuity_ctx, token_report, fps)`. |
| `nodes/sampler_engine.py` | `CraftyH3SamplerEngine`: Pass 1 + Pure Clean Finish (clean base UNET) + Spark-Attn + optional unshifted Open-H3-Regenerate-2K (reads the pictures of the cast, no clips; an IC refiner reads the draft instead, `_for_hires`) + Continuity Vault save + AV VAE decode. Emits `ui.crafty_clip_id`. With `small_first_steps`, the first steps of Pass 1 run at 5/8 of the size, with the same noise and with the model still loaded (`_first_steps_small`). |
| `nodes/h3_pieces.py` | The Hi-Res pass in tiles and time windows that are no bigger than the draft (`plan`, `in_tiles`, `sample_windows`). |
| `nodes/stage_memory.py` | What leaves VRAM and RAM between the stages of the engine, and the `[Crafty memory]` line that is logged before each. |
| `nodes/frame_stream.py` | `FramesToDecode`: an IMAGE that knows its size and is decoded only when a node wants it, so that Crafty Video Combine can encode 17 frames at a time. |
| `nodes/live_preview_node.py` | `CraftyLivePreview`: self-contained TAEH3 (`_FlatTAEDecoder`) / TAEHV / Latent2RGB live looping MP4 + audio spectrogram + Video Noise-ogram previewer. Unpacks packed AV `x0` via `comfy.utils.unpack_latents(x0, latent_shapes)`, decodes one picture at a time, and broadcasts `crafty_live_preview` (`sid=None`). |
| `nodes/text_encoder_node.py` | `CraftyTextEncoderLoader`: unified Text Encoder + optional Plato's Key (`PlatosKeyPatchCLIP`, auto-skips on native 32B Qwen3-VL). Keeps only the hidden layers the key reads (6 of 33, 0.1 instead of 0.54 MB of RAM per token), and shows it pictures as large as H3 reads them (`encoder_view`). |
| `nodes/lora_stacker.py` | `CraftyLoraStacker`: 6-slot compact LoRA stacker that passes `clip=None` for UNET-only H3 LoRAs so `PlatosKeyPatchCLIP` projection patches are never stripped by `clip.clone()`. |
| `nodes/video_combine.py` | `CraftyVideoCombine`: zero-RAM streaming 10-bit NVENC PyAV encoder with ordered fallback (`av1_nvenc -> hevc_nvenc -> libx265 -> libx264`), strict FFmpeg AAC 192k muxing (never publishes silent `_audio.mp4`), optional `unload_after_save`, and zero-re-encode `passthrough_video_path` handoff for Refine streaming masters. |
| `nodes/seed_node.py` | `CraftySeedControl`: compact Fixed / Random seed generator that reports the seed it used (`ui.crafty_seed`). |
| `nodes/continuity_node.py` | `CraftyContinuityVault`: standalone AV latent checkpoint saver. |
| `nodes/refine_kernels.py` | Pure float32 PyTorch DSP kernels: `apply_flat_field_float32` (pure-float32 zero-cv2 port of `The-Anthropocene/flat-field-corrector`: `Guided`, off-axis 2D rFFT `Fine Weave FFT` + 2nd harmonic notch + Sobel detail preserve, and `Hybrid Mesh`), `new_scene`, `apply_temporal_deflicker_float32`, `apply_finish_float32`, 10-bit-preserving PyAV `load_video_range_float32`, and `FramesInParts`, a clip that is read a few frames at a time. |
| `nodes/face_pass.py` | `CraftyFacePass`: finds the cast in a finished film with the two models of the face check, follows everybody through it, and lets H3 draw the small faces again, large and by the photos. It only finds and plans. The drawing is done by two nodes that it calls (`expand`), and that are not in the menu. In the Studio it is **Fix faces** (`finish: "faces"` in `/shoot`, `_fix_faces`, `_draw_faces` in `compiler.py`). |
| `nodes/refine_nodes.py` | `CraftyMediaLoader` (10-bit float32 file/Vault loader + A/B test range trim) and `CraftyRefineDesk` (4-stage `Repair -> Stabilise -> Enhance -> Finish` finishing desk). |
| `nodes/ref_normalizer.py` | `CraftyRefNormalizer`: zero-crop float32 aspect-preserving pixel-budget normalizer (`0.25 MP / 0.50 MP / 1.0 MP`, 32px snap) + H3 `17k + 5` causal frame-grid trimmer with synced audio trim + H3 token cost readout. |
| `web/showrunner_ext.js` | Unified Dark-Glass House Style DOM panels for all Crafty nodes + the frame around the Studio page (sidebar and full-screen `<dialog>`) + live WebSocket preview routing (with leaf-ID / single-node fallback for duplicated workflows). |
| `web/studio.html` | The Showrunner Studio page: cast, brief, shoot settings, takes, final cut and a live monitor. One self-contained file that runs in the sidebar, in the full-screen window and in a browser tab. |
| `standalone.py` | Runs the Studio without ComfyUI's web server. Refuses requests from other sites. |
| `scripts/release_audit.py` | The leak gate. Run it before every push. |

---

## 2. Key Engineering Invariants (Do Not Break!)

### A. MiniMax H3 Timing & Causal Frame Grid
- MiniMax H3 is trained natively at **24.0 fps** with a **40 Hz** audio latent clock.
- `adapters/minimax_h3.py` locks both `snap_frame_count` (`17k + 5` frames, `5k + 2` latent video tokens) and `continuity_ctx["fps"]` to `24.0 fps` so audio and lip-sync never drift.
- A take that continues starts with the last frames of the one before, marked as finished in a `noise_mask` (`_hold_in_place`). That costs no tokens and the join is exact. With `overlap_anchor: "guide"` they go in as `minimax_keyframes` instead, so H3 reads them twice. After a Hi-Res pass the vault also keeps the draft (`load_draft`), to do the pass again from there, and because the next take starts at that size. Others found that a pose held at the join becomes a freeze of about two seconds, so the writer ends such a take inside a slow movement and begins the next one by carrying it on.
- A take that is shot again can keep its ending (`keep_ending`, and `ending_clip_id` for the Director), so that the take after it still fits. Its last 22 frames and their sound are held in place as well, from the clip that the next take was made from. They fit at the end of a take of any length: the last 22 frames of a `17k + 5` clip start with a chunk of their own. The attempt remembers that clip as `ending`, and `ending_to_keep` in `orchestrator.py` and `endingToKeep` in the page must agree on it. Held frames get no Hi-Res pass. If that clip never had one, `_finish_take` holds nothing at the end, so those frames get it with the rest, and the next take then starts with this one. A version from a comparison of Hi-Res passes has an `ending` too, the clip it shares its draft with, and is marked `same_draft`: nobody asked to keep those frames, so a later pass goes over all of it.
- One run at a time is on the GPU. What is started meanwhile waits in `up_next`, with its takes as uids, because their numbers can change. Each job is looked up and checked again when its turn comes, so it is shot with what the scene says then, and one that no longer fits is left out with a reason. The queue lives in memory only.
- A bridge (FL2VA) holds 5 frames of real film at each end in place, not two stills: from those H3 can tell how things move. 5 frames at either end of a `17k + 5` clip are whole chunks, so it works at both. `cut_of` in `orchestrator.py` and `cutOf` in the page must agree on what is in the film. Stitching drops the outer shared frame on each side and blends the 3 in the middle.
- **Fix faces** works on the saved video, not on the latent. The fixed attempt keeps the `checkpoint_id` of the old one, so the take after it still goes on from the draft, with the old faces, and a later Hi-Res pass starts without the fix. The pass of a take that goes on begins on the last 22 frames of the film before it and holds them, so in a chain fix the first take first. The sound is copied from the old file (`with_the_sound_of`).
- A take can start with a picture (`opening`), next to its cast. It is pinned at frame 0 as a `minimax_keyframes` guide, which is what ComfyUI's Add Guide node does, and it is also the last reference picture, because the text encoder does not see guides. The prompt says so in the words of MiniMax's own guide. Without a cast it is plain FL2VA. The Hi-Res pass gets the picture encoded at its own size. Whoever rewrites the prompt of the take sees the picture too.
- With `chain_picture` on, every take that goes on from the one before is also shown the first frame of its chain (`first_frame_of_chain`): the picture that its first take began with, or else the video that this has in the cut. The Director gets the file and reads the frame itself, so a clip of your own works too. The frame is the last reference picture, so no number in a prompt moves, and it is not pinned. `_looks_like` adds what to take from it: the faces, hair, clothes, light and colors, and not the pose, the framing or the camera. That is not written into the prompt of the scene. When the cast and the RefMods fill all nine places, it is left out. The attempt remembers the file, so a later Hi-Res pass sees the same picture.
- Pictures to choose from (`stills`) are real one-frame latents at the area of 2560x1440, because H3 makes weaker stills below 3 megapixels. They go through the same Director and engine as a take, and `compiler.py` swaps the save node for ComfyUI's `SaveImage`.
- A bridge belongs to two video files. When one of its takes shows another video, the bridge no longer counts and the film cuts there.
- Reference videos play at their own speed: H3 takes every picture for 1/24 s, so of a 60 fps clip only the pictures that are due are used.
- Higher delivery frame rates (`48 fps`, `60 fps`) belong strictly in **`02 - Crafty Refine`** (`StreamRIFE`).

### B. Exact Reference Scaling & Zero-Crop Guarantee
- `compute_effective_ref_dims()` in `adapters/minimax_h3.py` mirrors `_load_image_tensor` (per-ref `cap_short_edge`, 16px snap) followed by ComfyUI's exact `MiniMaxH3ReferenceToVideo` scaling (`match` = canvas pixel area, `max` = 2048px short edge, 32px snap, `crop="disabled"`).
- `/crafty_showrunner/token-estimate` and `/crafty_showrunner/ref-preview` both call `compute_effective_ref_dims()`, so token counts and preview pixels match H3's actual VAE/Qwen-VL inputs 1:1 with **0% cropping**.
- Reference videos follow another rule: H3 reads them at ComfyUI's `adapt_canvas` size (about the area of 1376×768; smaller clips keep their size, snapped to 32 px) and only as long as the take. `_video_ref_size()` is the one place that knows it.

### C. Packed AV Latents in `CraftyLivePreview`
- Inside ComfyUI's `CFGGuider.sample()`, 2-tensor AV `NestedTensor`s are flat-packed via `comfy.utils.pack_latents` before entering `WrappersMP.OUTER_SAMPLE`.
- `_CraftyPreviewWrapper` MUST unpack `x0` using `comfy.utils.unpack_latents(x0, latent_shapes)` before decoding video/audio frames, and MUST broadcast with `PromptServer.instance.send_sync("crafty_live_preview", payload)` (`sid=None`) so batched runs and refreshed tabs never drop frames.

### D. `Crafty Refine` Float32 Precision & Zero-RAM 4K/60fps Streaming
- **Stage order** · Repair → Stabilise → native RTX denoise → native RTX deblur → one resize → Finish. Each cleanup strength defaults to zero. The older standalone RTX choices override their matching pass once. RTX passes exchange IMAGE frames in memory. With RelayVSR or StreamRIFE, Finish runs inside the streamed export, on the pictures at their last size and rate. StreamRIFE consumes an encoded intermediate, which is deleted afterwards.
- **Tuner** · Strong weave selects a 3–24 px detector, width 2.25, depth 0.95, strength 1.15 and detail 0.10. Standard detection stays at 4–48 px. Preview computes both peak lists from one temporal mean. Apply computes only the selected band. Notch centre suppression is capped at 1.0 before edge recovery.
- **Flat-Field Parity with `flat-field-corrector`:** `nodes/refine_kernels.py` implements a zero-OpenCV pure-PyTorch float32 port of `The-Anthropocene/flat-field-corrector` (log-space luma + chroma flat-field gain, off-axis 2D rFFT periodic weave peak detector with `axis_guard_bins=3` + 2nd harmonic soft Gaussian notch on `delta_Y`, and Sobel edge-aware detail restoration), and never quantizes 10-bit masters to 8-bit.
- **Precision:** `CraftyMediaLoader` decodes 10-bit sources (`yuv420p10le`/`p010le`) via PyAV `rgb48le -> float32`. Refine keeps float32 frames in `[T, H, W, 3]`. Flat Field uses wider temporal sums on CPU and CUDA. On MPS it uses float32 sums and delegates fractional area resizing to CPU for the calibration image and cut thumbnails. Each part of a clip is worked on by the CUDA card, if there is one, and comes back. `RTXVideoSuperResolution` is invoked in `10-bit RGB (RGB10A2)` mode. Audio stays completely untouched and separate until final mux.
- **Zero-RAM 4K/5K Protection:** Never allocate a full decoded 4K/5K float32 tensor in RAM (360 frames @ 4K float32 = ~36 GB). A film from `CraftyMediaLoader` is an IMAGE that has not been read yet (`FramesInParts`, a `FramesToDecode`). `CraftyRefineDesk` hangs its steps on it, and `CraftyVideoCombine` pulls the pictures through a few at a time. Any other node that touches it gets the whole clip. Flat Field and Deflicker first read the film once to measure it. De-Rope and FaceRefine need the whole clip in RAM. When `RelayVSR 2x` or `StreamRIFE` is active, `CraftyRefineDesk` streams directly to a 10-bit NVENC master via `CraftyStreamVSRDecode` / `CraftyStreamRIFE` and hands `streamed_video_path` into `CraftyVideoCombine.passthrough_video_path`, skipping re-encoding entirely while still displaying the finished video in the Save Video inline player.
- **Graceful Portability:** `detect_refine_capabilities()` checks `nodes.NODE_CLASS_MAPPINGS` dynamically. Zero-RAM `CraftyStreamVSRDecode` & `CraftyStreamRIFE` are built right in (`nodes/stream_rife.py`); optional external packs (`comfyui_nvidia_rtx_nodes`, `ComfyUI-MAINodes`, `comfyui-h3-facerefine`) are only required when their specific toggle is switched ON.

### E. Size of the Panel Nodes (`addPanel()` in `web/showrunner_ext.js`)
- `addPanel()` puts a panel on a node and is the only place that sets its size. The rule: **height = the larger of what you set and what the content needs.** So a size survives a reload, a node cannot be dragged smaller than its panel, and a closed drawer gives its space back. Call what it returns after a change to the content, and with `true` once a workflow has set the values.
- The height of the content is measured with the panel at its natural height, never stretched to the node. Reporting the stretched height would let a node only ever grow. A node that is off screen has no place on the page, so its panel is measured in a hidden corner. Do not guess heights in code.
- Every widget of the node belongs into its panel. One that is left out takes a row that the panel does not know of.
- `crafty_fit` in a node's properties says that it was only as tall as its content when the workflow was saved.
- The classic canvas and Nodes 2.0 leave different room around a panel. Try both (`Comfy.VueNodes.Enabled`).

### F. System RAM (16 to 32 GB machines)
- **Unload rather than page.** Reading a model from disk again takes seconds. A 32 GB PC that starts paging needs hours for the same take. ComfyUI tidies up when a node ends, and our engine does draft, Hi-Res pass and decode in one node, so it tidies up between them itself (`nodes/stage_memory.py`): the text encoder goes before the draft (`evict_te_from_ram`, on by default), all models before the Hi-Res pass and before decoding.
- **No stage may be bigger than the draft.** The draft has just shown what the card can do. `plan()` cuts the Hi-Res pass into pieces of that size. 2K for 8 s in one go is 205,000 tokens, and next to that the weights travel through RAM in every step.
- With up to 48 GB of RAM, `without_ram_copies()` stops ComfyUI from pinning weights, or copies of them, while we sample. That is `--disable-pinned-memory`, only for that time. `--high-ram` keeps the copies.
- ComfyUI holds on to what a node was given until that node is done, so a node that needs the text encoder and then H3 cannot give the first one back in between. That is why `CraftyFacePass` takes its loaders as raw links (`rawLink`) and calls one node for the photos and one for the drawing. The second takes H3 first and drops the text encoder then: a LoRA stacker often holds both, and would read them again.
- Between draft and Hi-Res the draft is already in the vault. So a cancelled or crashed Hi-Res pass can be done later from there (`draft_clip_id`, `finish` in `/shoot`). It then holds the frames that the take before has by that time, which may be finished ones (`_put_back_held`).
- **Never hold a whole clip as float32 at its own size.** One 1080p picture takes 25 MB, six seconds take 3.5 GB, and stacking them takes more than twice that. The engine hands out its frames undecoded (`FramesToDecode`). Do not touch them on the way: any function that reads their pixels decodes them all.
- The live preview runs on every step, while the model already fills the RAM. `_FlatTAEDecoder.pictures()` yields one small picture after the other.
- `_load_video_and_audio()` shrinks each picture with ComfyUI's own `adapt_canvas` and `_resize` as it is read, and writes it straight into one preallocated clip. H3 gets the same pixels as before. If a ComfyUI version lacks these helpers, the clip is loaded at its own size.
- Between takes, `_free_comfy_memory()` unloads the text encoder and H3. `keep_models_in_ram` stays off by default. A render that fails or is stopped frees them too (`_run_comfy`). What you rendered on the canvas goes before a run starts, and before you ask the language model for something (`_make_room`), if both share a graphics card.

| Extra RAM, measured on Linux on the CPU | Whole clip at once | Picture by picture |
|---|---|---|
| Live preview, per step, 10 s at 1376×768 | 2.6 GB | 245 MB |
| Reference video, 6 s of 1080p, peak | 7.9 GB | 1.9 GB |

- Plato's Key asks ComfyUI for all 33 hidden layers of the text encoder, stacked in RAM in one piece, and reads 6. `_only_the_layers_it_reads` makes ComfyUI return just those. Without it one reference video takes over 6 GB.
- `/free` with `unload_models` clears the graphics card, and only `free_memory` also drops models and finished frames from RAM.

### G. Reference Tags
- `<Picture N>`, `<Video N>` and `<Audio N>` count from 1, and only rows that are switched on and have a file. The photos inside a RefMod count on after the cast, as `<Picture 3-5>`, one tag for all of them. `<Image N>` and `<Picture N:Name>` are sent as `<Picture N>`. A bare `<Video>` or `<Audio>` is the first one. Words without a number, such as `<Audio: waves on rocks>`, describe something.
- Older scenes and workflows may still have `<RefMod N:Name>`. The Studio replaces it with numbers when it opens the scene, and the Director does so for the canvas. There the **name** decides, not the number. Do not write new ones.
- The text encoder sees pictures as large as H3 reads them, also with Plato's Key and also the photos in a RefMod. With the key it sees clips at 512 px. Everything at 512 px was tried: it saved tokens, and after that faces came out worse, also after a Hi-Res pass.
- A prompt that mentions no reference gets all of them. H3 reads at most 9 pictures, 3 videos and 3 sounds per take. The rest is left out, and the page says which.
- When the cast changes, `_set_cast()` rewrites the tags in the brief, in every take and in every attempt, so that they keep meaning the same person. Changing the cast back must give the same words back.
- Three places know these rules and must agree: `filter_and_remap_refs_for_prompt()` (what H3 gets), `_moved_tags()` in `server_routes.py`, and `references()` / `mentions()` in the page.

### H. The Studio Page (`web/studio.html`)
- **The server owns the scene.** The page sends only what changed (`PUT /scenes/{id}`, `PATCH /scenes/{id}/takes/{uid}`) and shows what comes back. Never send a whole scene: three windows can show the same one, and a shoot writes to it too. Address takes by `uid`, because numbers change when they move.
- On the server, a route that changes a scene reads the request first, then loads, changes and saves without waiting in between.
- **Whatever you are typing in is left alone.** `paint()` touches only what differs, and never the field that has the focus.
- **Nothing heavy until it is wanted.** Players have `preload="none"` and let go of their film when they scroll out of sight, the file dialog shows small pictures from `/thumb`, and the page asks for `/status` less often when nothing happens.
- One file: no build step, no CDN, no fonts. No `prompt()`, `confirm()` or `alert()`, which ComfyUI Desktop blocks inside frames. Use `<dialog>` and `toast()`. Everything that becomes HTML goes through the `html` template, which escapes it.
- The logic without a screen is in `<script id="studioCore">` and is tested in `tests/studio_ui.test.mjs`. The main script stays the only one in a plain script tag.
- Page and ComfyUI window talk through `postMessage({crafty: "ready" | "fullscreen" | "close"})`, same origin only. The page draws its own header, and a plain bar with **Close** stands in until it says it is ready.
- **One look for all Crafty panels.** The *Tokens* and *Controls* blocks at the top of its styles speak the language of `web/refine_tuner.css`. To bring another panel under this roof, copy those two blocks. Cyan is yours to use or good, amber means look at this, coral means broken. Colour never says it alone: there is always a word or an icon with it.

### I. The Leak Gate (`scripts/release_audit.py`)
- **It fails closed.** A bundled workflow may only hold texts that we ship: options and defaults in `nodes/*.py`, models that our docs or a download link name, and the short list `SHIPPED_TEXTS`. Prompts, attached files, LoRAs, sessions and anything it does not know are refused, by field name and by position.
- If it refuses a text that really is ours, read it once more, then add it to `SHIPPED_TEXTS` letter for letter.
- Only known text files may be in the repo, and pictures without metadata in `assets/`. From `data/`, only the example config. No file is exempt, tests included, so tests build their planted leaks in pieces.
- It cannot know your own names. List people, LoRAs, RefMods and projects in `data/private_words.txt`, one per line. Git ignores that file.
- Standard library only, because the release check runs it before anything is installed.

---

## 3. Running Verification Suites

```powershell
# 1. Python + JS syntax checks
python -m compileall -q .
Get-Content -Raw web\showrunner_ext.js | node --input-type=module --check

# 2. Everything that needs no GPU: engine rules, Refine kernels, the leak gate, and the Showrunner server
#    against a stand-in for ComfyUI and one for the vision model
python -m unittest discover -s tests
node --test tests/metal_draft.test.mjs tests/refine_desk.test.mjs tests/studio_ui.test.mjs

# 3. The leak gate, before every push
python scripts\release_audit.py
```

What these cannot see needs a PC with a GPU: shoot two takes that continue, stop a third in its Hi-Res pass and finish it from the draft, let one be reviewed, make a bridge, then stitch and smooth. Watch the `[Crafty memory]` lines.
