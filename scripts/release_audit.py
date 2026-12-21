"""Zero-leak release audit & sterile Civitai workflow pack builder for Crafty Suite.

Run before pushing to any public release repo or publishing to Comfy Registry / Civitai:
    python scripts/release_audit.py
    python scripts/release_audit.py --build-civitai-zip
    python scripts/release_audit.py --strict-registry
    python scripts/release_audit.py --repo-root /path/to/repo --forbid-dev-url
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Patterns that must NEVER appear in any tracked file or public release archive
# Note: JSON escapes backslashes as `\\`, so match single OR double backslashes AND forward slashes!
FORBIDDEN_PATTERNS = [
    (r"[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)", "Windows user directory path"),
    (r"/Users/[A-Za-z0-9._-]+/", "macOS user directory path"),
    (r"AppData(?:\\{1,2}|/)Local", "Windows AppData path"),
    (r"\.unsloth(?:\\{1,2}|/)", "Local Unsloth binary path"),
    (r"Arete-27B-Heretic-GSQ-RCO", "Local model folder reference"),
    (r"studio\.sqlite3", "Local Studio SQLite reference"),
    (r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b", "Secret API token"),
]

FORBIDDEN_FILES = {
    "data/config.json",
    "data/cast_profiles.json",
}

FORBIDDEN_EXTENSIONS = {
    ".sqlite", ".sqlite3", ".safetensors", ".gguf",
    ".mp4", ".mkv", ".webm", ".wav", ".pt", ".pth", ".ckpt",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}

TEXT_EXTENSIONS = {
    ".py", ".js", ".mjs", ".html", ".css", ".json", ".md", ".txt", ".toml", ".yml", ".yaml", ".gitignore",
}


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


def _audit_workflow_sterility(rel: str, data: dict) -> list[str]:
    """Verify a workflow JSON has zero personal refs, LoRAs, local media paths, or broken links."""
    errs: list[str] = []
    node_ids = {n.get("id") for n in data.get("nodes", [])}
    for link in data.get("links", []):
        if link[1] not in node_ids or link[3] not in node_ids:
            errs.append(f"Broken link {link} in {rel}")

    for n in data.get("nodes", []):
        ntype = str(n.get("type") or "")
        nid = n.get("id")
        named = n.get("widgets_values_named") if isinstance(n.get("widgets_values_named"), dict) else {}
        vals = n.get("widgets_values") if isinstance(n.get("widgets_values"), list) else []

        # 1. CraftyLoraStacker slots MUST all be "None" in sterile workflows
        if ntype == "CraftyLoraStacker":
            for i in range(1, 7):
                v = named.get(f"lora_{i}")
                if v is None and (i - 1) * 3 < len(vals):
                    v = vals[(i - 1) * 3]
                if v not in (None, "", "None"):
                    errs.append(f"Non-sterile LoRA '{v}' in {rel} node {nid} (slot {i})")

        # 2. CraftyShowrunnerDirector MUST have empty refs / refmods / source clip
        if ntype == "CraftyShowrunnerDirector":
            for key in ("refs_json", "refmods_json", "visual_refs_json"):
                raw = named.get(key)
                if raw is None:
                    continue
                try:
                    parsed = json.loads(raw) if isinstance(raw, str) else raw
                    if parsed:
                        errs.append(f"Non-sterile {key} ({len(parsed)} items) in {rel} node {nid}")
                except Exception:
                    if str(raw).strip() not in ("", "[]", "{}"):
                        errs.append(f"Non-sterile {key} in {rel} node {nid}")
            for key in ("source_clip_id", "continue_from_clip"):
                val = str(named.get(key) or "").strip()
                if val and val.lower() not in ("none", "(none)"):
                    errs.append(f"Non-sterile {key}='{val}' in {rel} node {nid}")

        # 3. CraftyMediaLoader MUST not carry a personal video/image file path
        if ntype == "CraftyMediaLoader":
            mp = str(named.get("media_path") or named.get("video_path") or "").strip()
            if not mp and len(vals) > 1 and isinstance(vals[1], str):
                mp = vals[1].strip()
            if mp and mp.lower() not in ("none", "(none)", ""):
                errs.append(f"Non-sterile media path '{mp}' in {rel} node {nid}")

    return errs


def audit_repo(
    repo_root: pathlib.Path | None = None,
    *,
    strict_registry: bool = False,
    forbid_substrings: list[str] | None = None,
) -> list[str]:
    root = (repo_root or REPO_ROOT).resolve()
    errors: list[str] = []
    files = _list_repo_files(root)

    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in FORBIDDEN_FILES or rel.startswith(("data/scenes/", "data/frames/", "data/continuity/")):
            errors.append(f"Forbidden runtime file tracked/present: {rel}")
            continue
        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            errors.append(f"Forbidden binary/media file in repo: {rel}")
            continue
        if ext in IMAGE_EXTENSIONS and not rel.startswith("assets/"):
            errors.append(f"Stray image file outside assets/: {rel}")
            continue
        if rel in ("scripts/release_audit.py", "tests/test_engine_invariants.py", "tests/test_release_audit_mutants.py"):
            # Skip self-matching tripwire/regex definitions in audit & mutant test files
            continue
        if ext in TEXT_EXTENSIONS or p.name in ("LICENSE", ".comfyignore", ".gitignore"):
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pattern, label in FORBIDDEN_PATTERNS:
                for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                    line_no = text.count("\n", 0, m.start()) + 1
                    errors.append(f"Privacy leak ({label}) in {rel}:{line_no}")
            for needle in (forbid_substrings or ()):
                if needle and needle in text:
                    errors.append(f"Forbidden substring '{needle}' leaked in {rel}")

    wf_dir = root / "workflows"
    wf_files = sorted(wf_dir.rglob("*.json")) if wf_dir.is_dir() else []
    if len(wf_files) < 6:
        errors.append(f"Expected at least 6 bundled workflows, found {len(wf_files)}")
    for wf in wf_files:
        rel = wf.relative_to(root).as_posix()
        try:
            data = json.loads(wf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
            continue
        errors.extend(_audit_workflow_sterility(rel, data))

    if strict_registry:
        pyproject_path = root / "pyproject.toml"
        if not pyproject_path.is_file():
            errors.append("Missing pyproject.toml file.")
        else:
            pyproject = pyproject_path.read_text(encoding="utf-8")
            if "REPLACE_WITH_COMFY_REGISTRY_PUBLISHER_ID" in pyproject:
                errors.append("pyproject.toml still has placeholder PublisherId — set your Comfy Registry PublisherId before publishing.")
        if not (root / "LICENSE").is_file():
            errors.append("Missing LICENSE file.")

    return errors


def build_civitai_pack(repo_root: pathlib.Path | None = None, version: str = "v3.1") -> tuple[pathlib.Path, pathlib.Path]:
    root = (repo_root or REPO_ROOT).resolve()
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dist_dir / f"Crafty-H3-Suite-Workflows-{version}.zip"
    desc_path = dist_dir / "CIVITAI_DESCRIPTION.md"

    wf_files = sorted((root / "workflows").rglob("*.json"))
    quickstart = (
        "# Crafty Studio — Sterile Workflow Pack (Pure Crafty v3.1)\n\n"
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
        "- `01 - Crafty H3 Video (Pure Crafty v3.1).json` — Main 5-column AV video workflow (T2VA / REF2VA / FL2VA, live TAEH3 preview, Pure Clean Finish, Open-H3-Regenerate-2K with learned H3 latent upscaler, 10-bit NVENC)\n"
        "- `02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json` — Float32 4-stage finishing desk with live Flat Field & Strong Weave split-viewer tuner, Temporal Deflicker, 10-bit RTX chain, RelayVSR 2x streaming, and 10-bit NVENC export\n"
        "- `03 - Crafty RefMod Maker (Pure Crafty v3.1).json` — Character & style `.safetensors` RefMod extractor (FP16 Video VAE + sanity Frame-1 preview)\n"
        "- `04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json` — Zero-crop aspect-preserving H3 reference clip prepper with causal `17k + 5` frame snapping\n"
        "- `optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json` — Fast 8-step `p-image-oss` opening still & multi-edit workflow\n"
        "- `optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json` — 1-frame MiniMax H3 opening still generator\n\n"
        "## 3. Quick Start\n"
        "1. Drag `01 - Crafty H3 Video (Pure Crafty v3.1).json` into ComfyUI.\n"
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
        "# Crafty Studio (Pure Crafty v3.1) — MiniMax H3 Video, Showrunner Studio & 10-bit Float32 Refine\n\n"
        "A clean, self-contained, minimal-dependency ComfyUI suite built for **12 GB & 16 GB GPUs** "
        "(RTX 3060 / 4060 Ti / 5060 Ti and up) with Apple Silicon MLX draft handoff.\n\n"
        "### Why Crafty Studio?\n"
        "- **Zero Hidden Subgraphs:** Clean 5-column left-to-right box canvas (`Notes → Models/TE/LoRAs/Seed → Showrunner Director → Engine & Live Preview → 10-bit Save`). Hover over any dial for instant quick-tips.\n"
        "- **Live TAEH3 Video + Audio Preview:** Native self-contained live step preview with real-time **Video Noise-ogram** and **Audio Spectrogram** across Pass 1, Pure Clean Finish, and Pass 2 Hi-Res Regen.\n"
        "- **Ringing-Free 1080p / 2K Hi-Res Regen:** Built-in MIT pure-PyTorch MiniMax H3 learned latent upscaler (`2d_conv_v1` / `3d_conv_v1`, `bf16` & `fp16`) + unshifted Open-H3-Regenerate-2K Euler pass with bit-exact Pass-1 audio preservation.\n"
        "- **Lossless AV Continuity & Vision-LLM Showrunner Studio:** Built right into ComfyUI's left sidebar for multi-take scene planning, First/Mid/Last Vision QC, and winner stitching.\n"
        "- **Float32 10-bit Refine Desk (`02 Refine`):** Live split-viewer Flat Field & Strong Weave FFT repair, cut-aware Temporal Deflicker, in-memory 10-bit RTX Denoise → Deblur → VSR chain, Zero-RAM RelayVSR 2×, and `0.0 ms` drift 10-bit HEVC/AV1 NVENC export.\n\n"
        "### Required Custom Node Pack\n"
        "Install **`crafty-studio`** via ComfyUI Manager (or clone `https://github.com/The-Anthropocene/crafty-studio`) before loading the workflows.\n\n"
        "### Included in This ZIP (6 Sterile Workflows)\n"
        "1. `01 - Crafty H3 Video (Pure Crafty v3.1).json` — Primary T2VA / REF2VA / FL2VA video workflow\n"
        "2. `02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json` — Float32 10-bit finishing & upscaling desk\n"
        "3. `03 - Crafty RefMod Maker (Pure Crafty v3.1).json` — Character/style RefMod extractor\n"
        "4. `04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json` — Zero-crop causal reference prepper\n"
        "5. `optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json` — 8-step opening still & multi-edit\n"
        "6. `optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json` — 1-frame H3 still generator\n\n"
        "### Recommended Models (1-Click Links Built Into Workflow Notes)\n"
        "- **Diffusion Model:** Olivia Rossi's MiniMax H3 TriPRISM TurboFusion (`w6a8_g32`) or any MiniMax H3 Ref2VA checkpoint\n"
        "- **Text Encoder:** Qwen3.5-9B INT8 + Plato's Key Vision (`minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors`) *or* stock Qwen3-VL-32B\n"
        "- **VAEs:** `minimax_h3_sol_vae_int8_convrot.safetensors` + `minimax_h3_audio_vae_fp32.safetensors` + `taeh3.safetensors` (live preview)\n"
        "- **Optional Hi-Res Regen:** `open_h3_regenerate_2k_native_svd_e0999_comfyui.safetensors` (for `Original`, `1080p`, or `2K`) + `minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors` *(recommended for crisp `1080p`/`2K` neural latent upscaling; not required for `Original`, and cleanly falls back to non-ringing bilinear if omitted)*\n"
    )
    desc_path.write_text(civitai_md, encoding="utf-8")
    return zip_path, desc_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Crafty Suite for zero-leak release readiness.")
    parser.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT, help="Repository root to audit.")
    parser.add_argument("--strict-registry", action="store_true", help="Require real Comfy Registry PublisherId.")
    parser.add_argument("--forbid-substring", action="append", default=[], help="Fail if this literal substring appears in any audited text file.")
    parser.add_argument("--build-civitai-zip", action="store_true", help="Build sterile Civitai workflow pack in dist/.")
    args = parser.parse_args()

    errors = audit_repo(
        args.repo_root,
        strict_registry=args.strict_registry,
        forbid_substrings=args.forbid_substring,
    )
    if errors:
        print("RELEASE AUDIT FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("RELEASE AUDIT PASSED (0 privacy leaks, all workflows sterile & valid).")
    if args.build_civitai_zip:
        zp, dp = build_civitai_pack(args.repo_root)
        print(f"Built sterile Civitai pack: {zp}")
        print(f"Built Civitai description : {dp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
