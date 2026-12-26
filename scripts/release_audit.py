"""Zero-leak release audit & sterile Civitai workflow pack builder for Crafty Suite.

Run before pushing to any public release repo or publishing to Comfy Registry / Civitai:
    python scripts/release_audit.py
    python scripts/release_audit.py --build-civitai-zip
    python scripts/release_audit.py --strict-registry
    python scripts/release_audit.py --repo-root /path/to/repo --forbid-substring owner/private-repo

The audit knows what personal data looks like, but not the names in your life. List those in
data/private_words.txt, one per line: people, LoRAs, RefMods, projects, model folders. Git ignores
that file, and the audit fails when one of the words is in a file that would be published.
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import struct
import subprocess
import sys
import zipfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Patterns that must NEVER appear in any tracked file or public release archive. No file is exempt, this one included.
_SEP = r"(?:\\{1,4}|/)"  # JSON writes a backslash as two, and JSON inside JSON as four
FORBIDDEN_PATTERNS = [
    (rf"(?<![A-Z])[A-Z]:{_SEP}Users{_SEP}", "Windows user directory path"),
    (rf"(?<![A-Z])[A-Z]:{_SEP}(?!Users{_SEP})\w", "Path on a Windows drive"),
    (rf"AppData{_SEP}(?:Local|Roaming)", "Windows AppData path"),
    (r"/Users/[A-Za-z0-9._-]+/", "macOS user directory path"),
    (r"/home/[A-Za-z0-9._-]+/", "Linux user directory path"),
    (r"(?<![\w.])/(?:mnt|Volumes)/[\w.-]+/", "Path on a mounted drive"),
    (r"(?-i:(?<!\w)(?:DESKTOP|LAPTOP)-[A-Z0-9]{5,})", "Windows PC name"),
    (r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b", "Address in a home network"),
    (r"(?<![\w.+-])(?!(?:git|noreply)@)[\w.+-]+@(?!(?:users\.)?noreply\.|example\.)[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", "E-mail address"),
    (
        r"\b(?:gh[pousr]_[a-z0-9]{20,}|github_pat_\w{20,}|hf_[a-z0-9]{20,}|sk-[\w-]{20,}|AIza[\w-]{30,}"
        r"|xox[a-z]-[\w-]{10,}|AKIA[0-9A-Z]{16}|r8_[a-z0-9]{30,}|eyJ[\w-]{10,}\.eyJ[\w-]{10,})",
        "Secret API token",
    ),
    (r"[?&](?:api_?key|key|token)=[\w-]{16,}", "Secret API token in a link"),
    (r"://[^/\s:@\"'`]+:[^/\s@\"'`]+@", "Password in a link"),
    (r"discord(?:app)?\.com/api/webhooks/\d", "Discord webhook"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY", "Private key"),
    (r"data:[\w.+-]+/[\w.+-]+;base64,[\w+/]{100,}", "File packed into the text"),
]

# Only these belong in the repo. Anything else (media, weights, databases, logs, documents) is refused.
TEXT_EXTENSIONS = {".py", ".js", ".mjs", ".html", ".css", ".svg", ".json", ".md", ".txt", ".toml", ".yml", ".yaml"}
TEXT_NAMES = {"LICENSE", ".comfyignore", ".gitignore", ".gitattributes"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}  # in assets/, and with nothing in them but the picture

# The blocks a PNG needs to be shown. ComfyUI saves whole workflows in the others, and cameras a place and a time.
PNG_PICTURE_BLOCKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT", b"bKGD", b"pHYs"}

# A bundled workflow may hold the options of our own nodes, models that our docs, notes or links name, and these texts.
# Any other text in there may be yours: a prompt, a picture, a LoRA, a folder, a session. So the audit refuses it.
SHIPPED_TEXTS = {
    "Cinematic golden-hour 35mm tracking shot of a lone traveler walking along a misty coastal cliffside, warm directional"
    " sunlight cutting through low sea fog, gentle wind rustling their dark wool coat, crisp natural skin and fabric texture,"
    " ambient ocean waves and soft footsteps on damp gravel.",
    "Editorial 35mm cinematic portrait of a traveler standing on a windswept coastal cliffside at golden hour, warm directional"
    " sunlight, crisp natural skin and wool coat texture, shallow depth of field.",
    "example.png",  # comes with ComfyUI
    "example_subject",
    "Crafty/RefPrep/PhotoRef",
    "Crafty/RefPrep/VideoRef",
    "Crafty/image/H3-Still",
    "Crafty/image/P-H3",
    # Options of nodes from other packs
    "Full Reference",
    "manual",
    "truncate",
    "separate",
    "identity",
    "stored",
    "er_sde",
    # Written by ComfyUI itself
    "LG",
    "Vue",
}

_MEDIA_NAME = re.compile(r"\.(?:png|jpe?g|webp|gif|bmp|tiff?|heic|avif|mp4|m4v|mov|mkv|webm|avi|wav|mp3|flac|m4a|ogg|opus)$", re.I)
_MODEL_NAME = re.compile(r"\.(?:safetensors|sft|gguf|ckpt|pth?|bin)$", re.I)
_NOTES = ("Note", "MarkdownNote")


def _list_repo_files(root: pathlib.Path) -> list[pathlib.Path]:
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "-C", str(root), "-c", "core.quotepath=false", "ls-files", "-co", "--exclude-standard"],
                text=True,
                encoding="utf-8",
            )
            return [root / line for line in out.splitlines() if line.strip() and (root / line).is_file()]
        except Exception:
            pass
    return [
        p for p in root.rglob("*")
        if p.is_file()
        and ".git" not in p.parts
        and "dist" not in p.parts
        and "__pycache__" not in p.parts
    ]


def _picture_extras(data: bytes) -> list[str]:
    """What a PNG or JPEG holds besides the picture: a workflow, a prompt, camera data, a comment."""
    extras: list[str] = []
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        at, kind = 8, b""
        while at + 8 <= len(data) and kind != b"IEND":
            size, kind = struct.unpack(">I4s", data[at : at + 8])
            at += 12 + size
            if kind not in PNG_PICTURE_BLOCKS:
                extras.append(kind.decode("latin-1"))
        if at < len(data):
            extras.append("more data after its end")
    elif data.startswith(b"\xff\xd8"):
        at = 2
        while at + 4 <= len(data) and data[at + 1] != 0xDA:  # up to where the picture starts
            marker, size = data[at + 1], int.from_bytes(data[at + 2 : at + 4], "big")
            at += 2 + size
            if marker == 0xFE or (0xE1 <= marker <= 0xEF and marker not in (0xE2, 0xEE)):  # those two are about colour
                extras.append("a comment" if marker == 0xFE else f"APP{marker - 0xE0}")
        if len(data) > data.find(b"\xff\xd9", at) + 2:  # phones put a short video there
            extras.append("more data after its end")
    else:
        extras.append("something that is no PNG or JPEG")
    return extras


def _texts(value: Any, keys: bool = False) -> list[str]:
    """Every text in a saved value, also inside the JSON that some widgets keep as text."""
    if isinstance(value, dict):
        value = [*(value if keys else ()), *value.values()]
    if isinstance(value, list):
        return [text for item in value for text in _texts(item, keys)]
    if not isinstance(value, str):
        return []
    if value[:1] in ("{", "["):
        try:
            return _texts(json.loads(value), keys=True)
        except ValueError:
            pass
    return [value]


def _nodes(data: dict) -> list[dict]:
    """The nodes of a workflow, also those inside its subgraphs."""
    subgraphs = (data.get("definitions") or {}).get("subgraphs") or []
    return [n for graph in (data, *subgraphs) for n in graph.get("nodes") or []]


def _texts_in_node_code(root: pathlib.Path) -> set[str]:
    """Every text in the code of our own nodes. Their options and defaults are among them."""
    trees = [ast.parse(p.read_text(encoding="utf-8")) for p in sorted((root / "nodes").glob("*.py"))]
    return {n.value for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _notes_and_links(data: dict) -> str:
    """What a workflow tells people about its models: the text of its notes, and the models it links to."""
    notes = [n.get("widgets_values") for n in _nodes(data) if n.get("type") in _NOTES]
    links = [m for n in _nodes(data) for m in (n.get("properties") or {}).get("models") or []]
    return "\n".join(_texts(notes) + [str(m.get("name")) for m in links if str(m.get("url")).startswith("https://")])


def _audit_workflow_sterility(rel: str, data: dict, shipped: set[str], documented: str) -> list[str]:
    """Verify a workflow JSON has no broken links, and no text that is not ours to ship."""
    errs: list[str] = []
    node_ids = {n.get("id") for n in data.get("nodes", [])}
    for link in data.get("links", []):
        if link[1] not in node_ids or link[3] not in node_ids:
            errs.append(f"Broken link {link} in {rel}")

    saved = [("", "", "extra", data.get("extra"))]
    for n in _nodes(data):
        if (n.get("properties") or {}).get("_craftyLastVideo"):  # Save Video remembers what it showed last
            errs.append(f"Non-sterile file name of your last render in {rel} node {n.get('id')}")
        if n.get("type") not in _NOTES:  # those are written for everyone
            # Widgets are saved twice, by name and by position, and either copy can leak.
            for widgets in (n.get("widgets_values_named") or {}, n.get("widgets_values") or []):
                items = widgets.items() if isinstance(widgets, dict) else ((f"widget {i}", v) for i, v in enumerate(widgets, 1))
                saved.extend((n.get("type"), f" node {n.get('id')}", widget, value) for widget, value in items)

    found: dict[tuple[str, str], str] = {}
    for ntype, where, widget, value in saved:
        lora = ntype == "CraftyLoraStacker"  # its slots must be empty, whatever the docs name
        for text in _texts(value):
            fine = text in (("", "None") if lora else shipped) or not re.search(r"[^\W\d_]", text)
            if not fine and (lora or not (_MODEL_NAME.search(text) and text in documented)):
                what = "LoRA" if lora else "media path" if _MEDIA_NAME.search(text) else widget
                found.setdefault((where, text), f"Non-sterile {what} '{text[:60]}' in {rel}{where}")
    return errs + list(found.values())


def _private_words(path: pathlib.Path) -> list[re.Pattern]:
    """The user's own list. A word of up to four letters has to stand on its own, so that Ana is not found in canvas."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()] if path.is_file() else []
    alone = r"(?<![^\W\d_]){}(?![^\W\d_])"
    return [
        re.compile(re.escape(w) if len(w) > 4 else alone.format(re.escape(w)), re.IGNORECASE)
        for w in lines if w and not w.startswith("#")
    ]


def audit_repo(
    repo_root: pathlib.Path | None = None,
    *,
    strict_registry: bool = False,
    forbid_substrings: list[str] | None = None,
    private_words: pathlib.Path | None = None,
) -> list[str]:
    root = (repo_root or REPO_ROOT).resolve()
    errors: list[str] = []
    files = _list_repo_files(root)
    words = _private_words(private_words or root / "data" / "private_words.txt")
    docs = ""

    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel.startswith("data/") and rel != "data/config.example.json":
            errors.append(f"Forbidden runtime file tracked/present: {rel}")
            continue
        ext = p.suffix.lower()
        text = rel  # a file name can give something away too
        if ext in IMAGE_EXTENSIONS:
            if not rel.startswith("assets/"):
                errors.append(f"Stray image file outside assets/: {rel}")
            errors.extend(f"Picture {rel} also contains: {what}. Export it again without metadata" for what in _picture_extras(p.read_bytes()))
        elif ext in TEXT_EXTENSIONS or p.name in TEXT_NAMES:
            text += "\n" + p.read_text(encoding="utf-8", errors="ignore")
            docs += text if ext == ".md" else ""
        else:
            errors.append(f"Forbidden file type in repo: {rel}")
        # In JSON, a new line inside a text is \n. A path right behind it would look like "nC:", so read it as a blank too.
        readings = (text, re.sub(r"\\\\[nrt]|\\[nrt]", "  ", text))
        for pattern, label in FORBIDDEN_PATTERNS:
            lines = {reading.count("\n", 0, m.start()) for reading in readings for m in re.finditer(pattern, reading, flags=re.IGNORECASE)}
            errors.extend(f"Privacy leak ({label}) in {rel}:{line}" for line in sorted(lines))
        for needle in (forbid_substrings or ()):
            if needle and needle in text:
                errors.append(f"Forbidden substring '{needle}' leaked in {rel}")
        for i, word in enumerate(words, 1):
            if m := word.search(text):  # say which one without repeating it, for a log may be public
                errors.append(f"Private word no. {i} from your list in {rel}:{text.count(chr(10), 0, m.start())}")

    wf_dir = root / "workflows"
    wf_files = sorted(wf_dir.rglob("*.json")) if wf_dir.is_dir() else []
    if len(wf_files) < 6:
        errors.append(f"Expected at least 6 bundled workflows, found {len(wf_files)}")
    workflows: dict[str, dict] = {}
    for wf in wf_files:
        rel = wf.relative_to(root).as_posix()
        try:
            workflows[rel] = json.loads(wf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
    shipped = SHIPPED_TEXTS | _texts_in_node_code(root)
    docs += "\n".join(map(_notes_and_links, workflows.values()))
    for rel, data in workflows.items():
        errors.extend(_audit_workflow_sterility(rel, data, shipped, docs))

    if strict_registry:
        pyproject_path = root / "pyproject.toml"
        if not pyproject_path.is_file():
            errors.append("Missing pyproject.toml file.")
        else:
            pyproject = pyproject_path.read_text(encoding="utf-8")
            if "REPLACE_WITH_COMFY_REGISTRY_PUBLISHER_ID" in pyproject:
                errors.append("pyproject.toml still has placeholder PublisherId. Set your Comfy Registry PublisherId before publishing.")
        if not (root / "LICENSE").is_file():
            errors.append("Missing LICENSE file.")

    return errors


def build_civitai_pack(repo_root: pathlib.Path | None = None, version: str = "v3.6") -> tuple[pathlib.Path, pathlib.Path]:
    root = (repo_root or REPO_ROOT).resolve()
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dist_dir / f"Crafty-H3-Suite-Workflows-{version}.zip"
    desc_path = dist_dir / "CIVITAI_DESCRIPTION.md"

    wf_files = sorted((root / "workflows").rglob("*.json"))
    quickstart = (
        "# Crafty Studio: Sterile Workflow Pack (Pure Crafty v3.1)\n\n"
        "## 1. Install the Custom Node Pack\n"
        "Install **Crafty Studio** (`crafty-studio`) via ComfyUI Manager "
        "or git clone into `ComfyUI/custom_nodes/`:\n\n"
        "```bash\n"
        "cd ComfyUI/custom_nodes\n"
        "git clone https://github.com/The-Anthropocene/crafty-studio.git crafty-studio\n"
        "pip install -r crafty-studio/requirements.txt\n"
        "```\n\n"
        "Recommended companion node packs:\n"
        "- `ComfyUI-H3-HeadGroupQKV` (automatic VRAM activation chunking for 12–16 GB GPUs)\n"
        "- `comfyui-h3-text-encoders` (only if using Qwen3.5-9B + Plato's Key; skip for stock Qwen3-VL-32B)\n"
        "- Optional: `ComfyUI-MiniMaxH3Mod` (for `.safetensors` RefMod bundles)\n"
        "- Optional: `comfyui_nvidia_rtx_nodes` (for 10-bit RTX Denoise/Deblur/VSR in `02 Refine`)\n\n"
        "## 2. Included Workflows\n"
        "- `01 - Crafty H3 Video (Pure Crafty v3.6).json`: Main 5-column AV video workflow (T2VA / REF2VA / FL2VA, live TAEH3 preview, Pure Clean Finish, Open-H3-Regenerate-2K with learned H3 latent upscaler, 10-bit NVENC)\n"
        "- `02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json`: Float32 4-stage finishing desk with live Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, 10-bit RTX chain, RelayVSR 2x streaming, and 10-bit NVENC export\n"
        "- `03 - Crafty RefMod Maker (Pure Crafty v3.1).json`: Character & style `.safetensors` RefMod extractor (FP16 Video VAE + sanity Frame-1 preview)\n"
        "- `04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json`: Zero-crop aspect-preserving H3 reference clip prepper with causal `17k + 5` frame snapping\n"
        "- `optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json`: Fast 8-step `p-image-oss` opening still & multi-edit workflow\n"
        "- `optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json`: 1-frame MiniMax H3 opening still generator\n\n"
        "## 3. Quick Start\n"
        "1. Drag `01 - Crafty H3 Video (Pure Crafty v3.6).json` into ComfyUI.\n"
        "2. Download the core models listed in the green **Model Links** note (1-click Hugging Face links included in workflow metadata).\n"
        "3. Pick your duration & canvas in **Showrunner Director** and hit **Run**.\n"
    )

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("QUICKSTART.md", quickstart)
        zf.write(root / "LICENSE", arcname="LICENSE")
        for wf in wf_files:
            rel = wf.relative_to(root / "workflows").as_posix()
            zf.write(wf, arcname=f"workflows/{rel}")

    civitai_md = (
        "# Crafty Studio v3.6: MiniMax H3 Video, Showrunner Studio & 10-bit Float32 Refine\n\n"
        "A self-contained, minimal-dependency ComfyUI suite (15 native nodes + 6 sterile workflows) engineered to run **full 1080p/2K MiniMax H3 Ref2VA + Audio + Vision-LLM Directing + Face Pass + 10-bit 4K Finishing** "
        "comfortably on **12 GB & 16 GB consumer GPUs** (RTX 3060 / 4060 Ti / 5060 Ti and up) with **32 GB RAM and ~1% pagefile**, plus Apple Silicon MLX draft handoff.\n\n"
        "## What's New in v3.6\n"
        "- **Massive Model Deloading & Zero-Pagefile Overhaul (~70 GB → ~11 GB RAM):** Staged unloading between every phase (Vision LLM unloads before render, **Evict TE from RAM** drops Qwen before sampling, unpinned dynamic VRAM during sampling, H3 releases before streaming VAE decode straight to 10-bit NVENC). Overnight 1024p/2K multi-take shoots on a 16 GB RTX 5060 Ti + 32 GB RAM drop from ~70 GB peak/pagefile hell down to a flat **~10-12 GB committed RAM (1% pagefile)** even with the stock 32B Qwen NVFP4 text encoder.\n"
        "- **Complete Showrunner Studio Redesign:** Ground-up UI & workflow overhaul with **First frame (Make 4)** opening still picker, **Try other models...** (live ComfyUI samplers, scheduler & video shift) and **Compare Hi-Res LoRAs...** side-by-side tournaments with pixel-peep **Look closer**, **FL2VA Bridges**, **Keep the ending** retakes, **Night Queue** (failed takes no longer stall overnight runs), **One-GPU auto-handoff**, and `llama-server` 12 GB vision headroom (`--fit-target 1600`).\n"
        "- **Zero-OOM 2K Hi-Res Regen (`regen_pieces: Auto`):** Automatically tiles and time-windows 2K Hi-Res Regen to draft-sized token budgets so 8-10s 2K passes finish cleanly on 16 GB cards without pagefile thrashing.\n"
        "- **New `CraftyFacePass` Node (15 Native Nodes) + Studio Face Tools:** Measure cast face likeness (**Check faces**) and redraw small/distant faces up close using your cast photos (**Fix faces**), keeping background and audio untouched.\n"
        "- **Community Bug Fixes:**\n"
        "  - Fixed **Plato's Key (`clip_projections`) not found** even when the file is in `models/clip_projections/` (Crafty now registers `clip_projections` in `folder_paths` automatically and checks Desktop shared & `extra_model_paths` folders).\n"
        "  - Fixed **Continue + 1080p/2K Hi-Res Regen + Spark-Attn shape mismatch** (`value tensor cannot be broadcast` crash after Pass 1 when continuing a clip with Hi-Res Regen enabled).\n"
        "  - Fixed **`WARNING, memory leak with model MiniMaxH3` spam** and silenced the scary false warning when optional `ComfyUI-H3-HeadGroupQKV` is not installed.\n"
        "  - Fixed **face likeness drift & RefMod loading:** Continued takes keep your cast photos during Vision LLM rewrites, and `.safetensors` RefMods created with Workflow `03` load at full fidelity.\n\n"
        "## Tested 5060 Ti Model & Hi-Res Sweet Spots\n"
        "- **#1 Face Likeness & Consistency (up to 0.77 likeness):** Plain **Ref2VA** (`int8_convrot` or `w6a8`) + **LightX2V TurboFusion 8-step LoRA** (`1.00`, `euler / simple`, `video_shift=12`, `audio_shift=3`). `int8_convrot` runs slightly faster than `w6a8` when RAM fits; `w6a8` saves ~20% RAM/disk.\n"
        "- **#2 Runner-Up:** **SenseNova Realita** (`lcm / beta57`, `video_shift=5`): persistent 0.60s likeness.\n"
        "- **#3 Zero-LoRA Creative Punch (up to 0.70 likeness):** **Olivia Rossi TriPRISM TurboFusion** (`w6a8_g32` or `int8_convrot`): 0 required LoRAs, high cinematic ceiling.\n"
        "- **Text Encoder:** With v3.6's TE eviction, stock **Qwen3-VL-32B NVFP4** fits comfortably on 32 GB RAM and wins ~75% of head-to-head likeness/prompt tests. **Qwen3.5-9B INT8 + Plato's Key** (`9.1 GB + 606 MB`) remains the speed/low-RAM pick for 12 GB VRAM or 16–24 GB RAM rigs.\n"
        "- **Best 2K Hi-Res Regen Recipe:** `open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors` at **strength `0.50`**, **noise (`refine_start`) `0.70`** + `minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors` (`364 MB`, no bicubic ringing) + `regen_pieces: Auto` (sharp detail without over-saturating).\n\n"
        "## Installation (ComfyUI Manager / Registry)\n"
        "1. Open **ComfyUI Manager** → search **`Crafty Studio`** (`crafty-studio` by `the-anthropocene`) → **Install** → Restart ComfyUI.\n"
        "   - *Or clone manually:* `git clone https://github.com/The-Anthropocene/crafty-studio.git custom_nodes/crafty-studio`\n"
        "2. **Recommended Companion Packs:**\n"
        "   - `ComfyUI-H3-HeadGroupQKV` *(auto VRAM chunking for 12–16 GB GPUs)*\n"
        "   - `ComfyUI-H3-Text-Encoders` *(only if using Qwen3.5-9B + Plato's Key; skip for stock Qwen3-VL-32B)*\n"
        "   - *(Optional)* `ComfyUI-MiniMaxH3Mod` *(for `.safetensors` RefMod bundles)*\n"
        "   - *(Optional, Windows RTX)* `comfyui_nvidia_rtx_nodes` *(10-bit RTX Denoise → Deblur → VSR chain in `02 Refine`)*\n"
        "   - *Built right into `crafty-studio` (no extra pack needed!):* Zero-RAM RelayVSR 2× streaming (`CraftyStreamVSRDecode`), 48/60 fps RIFE interpolation (`CraftyStreamRIFE`), and `CraftyFacePass`!\n\n"
        "## Recommended ComfyUI Startup Flags (12–16 GB GPUs)\n"
        "```bash\n"
        "python main.py --enable-dynamic-vram --use-ck-attention --reserve-vram 0.3 --cache-ram 8 --enable-triton-backend\n"
        "```\n"
        "- `--enable-dynamic-vram` + `--use-ck-attention`: **Strongly recommended** for smooth ~15–20 GB checkpoint streaming & ComfyKitchen INT8 attention.\n"
        "- `--reserve-vram 0.3` + `--cache-ram 8`: Prevents Windows desktop / live preview OOMs and system RAM thrashing.\n"
        "- `--cuda-device 0` *(only with two GPUs)*: Keeps ComfyUI on the first card; Showrunner Studio's built-in `llama-server` strips `CUDA_VISIBLE_DEVICES` automatically so your Vision LLM can run on `CUDA1`.\n\n"
        "## Included in This ZIP (6 Sterile Workflows)\n"
        "1. `01 - Crafty H3 Video (Pure Crafty v3.6).json`: Primary 5-column T2VA / REF2VA / FL2VA video workflow\n"
        "2. `02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json`: Float32 10-bit finishing desk (live Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, 10-bit RTX chain, Zero-RAM RelayVSR 2× & StreamRIFE, 10-bit NVENC)\n"
        "3. `03 - Crafty RefMod Maker (Pure Crafty v3.1).json`: Character/style `.safetensors` RefMod extractor (FP16 Video VAE)\n"
        "4. `04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json`: Zero-crop aspect-preserving H3 reference clip prepper (`17k + 5` causal frame grid)\n"
        "5. `optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json`: Fast 8-step `p-image-oss` opening still & multi-edit\n"
        "6. `optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json`: 1-frame H3 opening still generator\n\n"
        "**GitHub & Full Docs:** https://github.com/The-Anthropocene/crafty-studio\n"
    )
    desc_path.write_text(civitai_md, encoding="utf-8")
    return zip_path, desc_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Crafty Suite for zero-leak release readiness.")
    parser.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT, help="Repository root to audit.")
    parser.add_argument("--strict-registry", action="store_true", help="Require real Comfy Registry PublisherId.")
    parser.add_argument("--forbid-substring", action="append", default=[], help="Fail if this literal substring appears in any audited text file.")
    parser.add_argument("--private-words", type=pathlib.Path, help="Your own list of names that must stay private (default: data/private_words.txt).")
    parser.add_argument("--build-civitai-zip", action="store_true", help="Build sterile Civitai workflow pack in dist/.")
    args = parser.parse_args()

    errors = audit_repo(
        args.repo_root,
        strict_registry=args.strict_registry,
        forbid_substrings=args.forbid_substring,
        private_words=args.private_words,
    )
    if errors:
        print("RELEASE AUDIT FAILED:")
        for err in errors:
            print(f"  - {err}")
        if any(err.startswith("Non-sterile") for err in errors):
            print("Take your own texts out of the workflows. If everyone may see one, add it to SHIPPED_TEXTS in this script,")
            print("or for a model: say in the workflow's notes where to get it.")
        return 1

    print("RELEASE AUDIT PASSED (0 privacy leaks, all workflows sterile & valid).")
    if args.build_civitai_zip:
        zp, dp = build_civitai_pack(args.repo_root)
        print(f"Built sterile Civitai pack: {zp}")
        print(f"Built Civitai description : {dp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
