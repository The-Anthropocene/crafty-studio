"""Mutation / tripwire test suite for scripts/release_audit.py.

Clones a clean minimal repo fixture into a temporary directory and injects
realistic leak/corruption mutants to prove the zero-leak release gate FAILS LOUDLY
on every single one, while passing cleanly on an unmutated sterile tree.

The audit reads this file too, like every other file. So the made-up leaks in here are
put together from pieces, and only exist while a test runs.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import struct
import tempfile
import unittest
import zlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("crafty_release_audit", str(REPO_ROOT / "scripts" / "release_audit.py"))
release_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_audit)

WF_01 = "workflows/01 - Crafty H3 Video (Pure Crafty v3.1).json"
WF_03 = "workflows/03 - Crafty RefMod Maker (Pure Crafty v3.1).json"


def _png(*extra: tuple[bytes, bytes]) -> bytes:
    """A real 1x1 PNG, with extra blocks such as the ones ComfyUI saves its workflow in."""
    header = (b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    blocks = [header, *extra, (b"IDAT", zlib.compress(b"\0\0\0\0")), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data)) for kind, data in blocks
    )


def _write(rel: str, content: str | bytes):
    def plant(root: pathlib.Path) -> None:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))

    return plant


def _in_workflow(workflow: str, change):
    def plant(root: pathlib.Path) -> None:
        data = json.loads((root / workflow).read_text(encoding="utf-8"))
        change(data)
        (root / workflow).write_text(json.dumps(data), encoding="utf-8")

    return plant


def _in_node(workflow: str, node_type: str, change):
    return _in_workflow(workflow, lambda data: change(next(n for n in data["nodes"] if n["type"] == node_type)))


def _director(state: dict, *, named: bool = True, positional: bool = True):
    def change(node: dict) -> None:
        if named:
            node["widgets_values_named"]["state_json"] = json.dumps(state)
        if positional:
            node["widgets_values"][-1] = json.dumps(state)

    return _in_node(WF_01, "CraftyShowrunnerDirector", change)


def _make_clean_sandbox(tmpdir: pathlib.Path) -> pathlib.Path:
    """Create a sterile mini-copy of the repo's workflows, the nodes they use + config metadata."""
    root = tmpdir / "repo"
    for folder in ("workflows", "nodes"):
        shutil.copytree(REPO_ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(REPO_ROOT / "LICENSE", root / "LICENSE")
    shutil.copy2(REPO_ROOT / "pyproject.toml", root / "pyproject.toml")
    (root / "README.md").write_text("# Crafty Studio\nClean public readme.\n", encoding="utf-8")
    (root / "data").mkdir(exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "config.example.json", root / "data" / "config.example.json")
    return root


class TestReleaseAuditMutants(unittest.TestCase):
    """Every mutant MUST trigger a loud failure from audit_repo()."""

    def test_00_clean_control_passes_with_zero_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            errs = release_audit.audit_repo(root, strict_registry=True, forbid_substrings=["example-private/internal-dev-repo"])
            self.assertEqual(errs, [], f"Clean control unexpectedly failed: {errs}")

    def test_01_mutant_windows_user_path_in_workflow_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            wf = root / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
            d = json.loads(wf.read_text(encoding="utf-8"))
            d["nodes"][0]["widgets_values"][0] += " C:" + "\\Users\\alice\\Desktop\\secret.png"
            wf.write_text(json.dumps(d), encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Windows user directory path" in e for e in errs), errs)

    def test_02_mutant_macos_user_path_in_readme_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "README.md").write_text("Loaded from /Users" + "/alice/Movies/clip.mov\n", encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("macOS user directory path" in e for e in errs), errs)

    def test_03_mutant_tracked_runtime_config_or_scene_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "data" / "config.json").write_text('{"llm_url": "http://127.0.0.1:8190/v1"}', encoding="utf-8")
            (root / "data" / "scenes").mkdir(parents=True, exist_ok=True)
            (root / "data" / "scenes" / "my_scene.json").write_text("{}", encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("data/config.json" in e for e in errs), errs)
            self.assertTrue(any("data/scenes/my_scene.json" in e for e in errs), errs)

    def test_04_mutant_stray_image_or_video_or_weights_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "leaked_ref.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (root / "preview.mp4").write_bytes(b"ftypmp42")
            (root / "secret.safetensors").write_bytes(b"{}")
            (root / "studio.sqlite3").write_bytes(b"SQLite format 3")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Stray image file outside assets/" in e for e in errs), errs)
            self.assertTrue(any("preview.mp4" in e for e in errs), errs)
            self.assertTrue(any("secret.safetensors" in e for e in errs), errs)
            self.assertTrue(any("studio.sqlite3" in e for e in errs), errs)

    def test_05_mutant_non_sterile_lora_slot_in_workflow_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            wf = root / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
            d = json.loads(wf.read_text(encoding="utf-8"))
            lora_node = next(n for n in d["nodes"] if n["type"] == "CraftyLoraStacker")
            lora_node["widgets_values_named"]["lora_2"] = "private_custom_style_v2.safetensors"
            wf.write_text(json.dumps(d), encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Non-sterile LoRA" in e for e in errs), errs)

    def test_06_mutant_attached_ref_in_director_or_media_loader_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            wf1 = root / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
            d1 = json.loads(wf1.read_text(encoding="utf-8"))
            dir_node = next(n for n in d1["nodes"] if n["type"] == "CraftyShowrunnerDirector")
            dir_node["widgets_values_named"]["refs_json"] = json.dumps([{"label": "Cast 1", "file": "private_photo.jpg"}])
            wf1.write_text(json.dumps(d1), encoding="utf-8")

            wf2 = root / "workflows" / "02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json"
            d2 = json.loads(wf2.read_text(encoding="utf-8"))
            ml = next(n for n in d2["nodes"] if n["type"] == "CraftyMediaLoader")
            ml.setdefault("widgets_values_named", {})["media_path"] = "personal_clip_0001.mp4"
            wf2.write_text(json.dumps(d2), encoding="utf-8")

            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Non-sterile refs_json" in e for e in errs), errs)
            self.assertTrue(any("Non-sterile media path" in e for e in errs), errs)

    def test_07_mutant_secret_api_token_in_code_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "leak.py").write_text('TOKEN = "hf_' + 'AbCdEfGhIjKlMnOpQrStUvWxYz123456"\n', encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Secret API token" in e for e in errs), errs)

    def test_08_mutant_broken_workflow_link_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            wf = root / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
            d = json.loads(wf.read_text(encoding="utf-8"))
            d["links"].append([999, 1, 0, 9999, 0, "IMAGE"])
            wf.write_text(json.dumps(d), encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Broken link" in e for e in errs), errs)

    def test_09_mutant_placeholder_publisher_id_fails_strict_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            pp = root / "pyproject.toml"
            pp.write_text(
                pp.read_text(encoding="utf-8").replace('PublisherId = "the-anthropocene"', 'PublisherId = "REPLACE_WITH_COMFY_REGISTRY_PUBLISHER_ID"'),
                encoding="utf-8",
            )
            errs = release_audit.audit_repo(root, strict_registry=True)
            self.assertTrue(any("placeholder PublisherId" in e for e in errs), errs)

    def test_10_mutant_forbidden_private_substring_fails_public_check(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "README.md").write_text("Clone https://github.com/example-private/internal-dev-repo\n", encoding="utf-8")
            errs = release_audit.audit_repo(root, forbid_substrings=["example-private/internal-dev-repo"])
            self.assertTrue(any("Forbidden substring" in e for e in errs), errs)

    def _errors_after(self, *plants, **options) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            for plant in plants:
                plant(root)
            return release_audit.audit_repo(root, **options)

    def test_11_mutant_anything_left_attached_in_a_workflow_fails(self):
        """The likeliest leak of all: saving a bundled workflow while your own work is still in it."""
        cast = {"cast_items": [{"type": "image", "filename": "ShowrunnerRefs/someone.png", "label": "Someone"}]}
        for what, plant in {
            "cast": _director(cast),
            "cast, by position only": _director(cast, named=False),
            "cast, by name only": _director(cast, positional=False),
            "RefMod": _director({"refmods": [{"name": "someone"}]}),
            "session": _director({"continuity": {"session_id": "holiday film"}}),
            "clip to continue from": _director({"continuity": {"source_clip_id": "clip_0001"}}),
            "state nobody can read": _in_node(
                WF_01, "CraftyShowrunnerDirector", lambda n: n["widgets_values_named"].update(state_json='{"cast_items": [')),
            "LoRA, by position only": _in_node(WF_01, "CraftyLoraStacker", lambda n: n["widgets_values"].__setitem__(3, "someone")),
            "model nobody documented": _in_node(WF_01, "UNETLoader", lambda n: n.update(widgets_values=["my_own_merge.safetensors", "default"])),
            "model in a folder of your own": _in_node(WF_01, "VAELoader", lambda n: n.update(widgets_values=["someone\\" + n["widgets_values"][0]])),
            "prompt": _in_node(WF_01, "CraftyShowrunnerDirector", lambda n: n["widgets_values_named"].update(prompt="Someone on the beach")),
            "prompt, by position only": _in_node(WF_01, "CraftyShowrunnerDirector", lambda n: n["widgets_values"].__setitem__(-2, "Someone on the beach")),
            "folder with photos": _in_node(WF_03, "MiniMaxH3RefModFolderLoader", lambda n: n["widgets_values"].__setitem__(0, "someone")),
            "node inside a subgraph": _in_workflow(WF_01, lambda d: d.update(
                definitions={"subgraphs": [{"nodes": [{"id": 1, "type": "LoadImage", "widgets_values": ["someone", "image"]}]}]})),
            "author": _in_workflow(WF_01, lambda d: d["extra"].update(info={"author": "Someone"})),
            "last render": _in_node(WF_01, "CraftyVideoCombine", lambda n: n.setdefault("properties", {}).update(
                _craftyLastVideo={"filename": "someone_00007_.mp4", "subfolder": "Holiday film"})),
            "path on a new line of a note": _in_node(WF_01, "MarkdownNote", lambda n: n.update(
                widgets_values=[n["widgets_values"][0] + "\nC:" + "\\Users\\alice\\Films"])),
            "picture in any other node": _in_node(WF_01, "UNETLoader", lambda n: n.update(widgets_values=["someone.jpg"])),
            "name of a RefMod to make": _in_node(WF_03, "MiniMaxH3RefModExtract", lambda n: n["widgets_values"].__setitem__(0, "someone")),
            "folder to save in": _in_node(WF_01, "CraftyVideoCombine", lambda n: n["widgets_values_named"].update(filename_prefix="Holiday film/shot")),
        }.items():
            with self.subTest(what):
                self.assertNotEqual(self._errors_after(plant), [])

    def test_12_mutant_other_personal_data_fails(self):
        leaks = {
            "drive": "The renders are in D:" + "\\Films\\holiday",
            "main drive": "Start C:" + "/ComfyUI/run.bat",
            "mounted drive": "The renders are in /mnt" + "/films/holiday",
            "Linux home": "See /home" + "/alice/films",
            "PC name": "Tested on DESKTOP" + "-AB12CD3",
            "address at home": "The language model runs on 192.168" + ".1.23:8190",
            "e-mail": "Ask alice.smith" + "@somewhere.org",
            "Google key": "AIza" + "SyA1234567890abcdefghijklmnopqrstuv",
            "GitHub Actions token": "ghs_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
            "link with a token": "https://civitai.com/api/download/models/1?token" + "=0123456789abcdef0123456789abcdef",
            "link with a password": "http://alice:" + "hunter2@example.com/",
            "private key": "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
            "path in JSON in JSON": "D:" + "\\" * 4 + "Films" + "\\" * 4 + "holiday",
            "picture packed into a page": "<img src=data:image/jpeg;base64" + "," + "Qk1n" * 40,
        }
        files = ("docs/notes.md", "web/page.html", "assets/mark.svg", "scripts/release_audit.py", "tests/test_engine_invariants.py", "tests/test_release_audit_mutants.py")
        errs = self._errors_after(*(_write(rel, "\n".join(leaks.values())) for rel in files))
        for rel in files:  # no file is exempt, the audit and its tests included
            for line, what in enumerate(leaks, 1):
                with self.subTest(what, file=rel):
                    self.assertTrue(any(e.endswith(f" in {rel}:{line}") for e in errs), errs)

    def test_13_mutant_files_that_do_not_belong_fail(self):
        for rel in ("comfyui.log", "notes.docx", "voice.mp3", "me.heic", "clip.mov", "assets/clip.gif", ".env", "id_rsa", "data/scenes.json", "data/private_words.txt"):
            with self.subTest(rel):
                self.assertNotEqual(self._errors_after(_write(rel, "x")), [])

    def test_14_mutant_pictures_that_carry_more_than_a_picture_fail(self):
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\0\x01\x01\0\0\x01\0\x01\0\0"
        for what, rel, data, fine in (
            ("plain PNG", "assets/a.png", _png((b"pHYs", bytes(9))), True),
            ("plain JPEG", "assets/a.jpg", jpeg + b"\xff\xda\x00\x02..\xff\xd9", True),
            ("ComfyUI workflow", "assets/a.png", _png((b"tEXt", b"workflow\0{}")), False),
            ("compressed text", "assets/a.png", _png((b"iTXt", b"parameters\0")), False),
            ("camera data in a PNG", "assets/a.png", _png((b"eXIf", b"MM\0*")), False),
            ("something behind the PNG", "assets/a.png", _png() + b"PK\x03\x04", False),
            ("camera data in a JPEG", "assets/a.jpg", jpeg + b"\xff\xe1\x00\x08Exif\0\0\xff\xda\x00\x02..\xff\xd9", False),
            ("video behind a phone's JPEG", "assets/a.jpg", jpeg + b"\xff\xda\x00\x02..\xff\xd9" + b"ftypmp42", False),
            ("comment in a JPEG", "assets/a.jpg", jpeg + b"\xff\xfe\x00\x07alice\xff\xda\x00\x02..\xff\xd9", False),
            ("not a picture at all", "assets/a.png", b"PK\x03\x04", False),
        ):
            with self.subTest(what):
                self.assertEqual(self._errors_after(_write(rel, data)) == [], fine)

    def test_15_words_only_you_know_are_private_fail_without_being_repeated(self):
        with tempfile.TemporaryDirectory() as td:
            words = pathlib.Path(td) / "private_words.txt"
            words.write_text("\ufeff# people\r\nAlice Example\r\n\r\nholiday-film\r\n", encoding="utf-8")
            self.assertEqual(self._errors_after(private_words=words), [])
            for plant in (_write("docs/notes.md", "one\nSeen by alice example."), _write("docs/Holiday-Film.md", "x")):
                errs = self._errors_after(plant, private_words=words)
                self.assertEqual(len(errs), 1, errs)
                self.assertNotIn("alice", errs[0].lower())

    def test_16_what_everyone_may_see_is_fine(self):
        fine = "git clone git@github.com:The-Anthropocene/crafty-studio.git, http://127.0.0.1:8188, noreply@github.com, 17:30/18:30"
        self.assertEqual(self._errors_after(_write("docs/notes.md", fine)), [])

    def test_17_saving_a_bundled_workflow_with_nothing_attached_is_fine(self):
        empty = {"cast_items": [], "refmods": [], "continuity": {
            "session_id": "default", "operation": "new", "source_clip_id": "", "overlap_frames": 39, "save_checkpoint": True}}
        dials = _in_node(WF_01, "CraftyH3SamplerEngine", lambda n: n["widgets_values_named"].update(spark_mode="Both Passes", steps=6))
        by_comfy = _in_workflow(WF_01, lambda d: d["extra"].update(frontendVersion="1.62.3", workflowRendererVersion="Vue"))
        self.assertEqual(self._errors_after(_director(empty), dials, by_comfy), [])

    def test_18_a_short_private_word_only_counts_on_its_own(self):
        with tempfile.TemporaryDirectory() as td:
            words = pathlib.Path(td) / "words.txt"
            words.write_text("Ana\n", encoding="utf-8")
            self.assertEqual(self._errors_after(_write("docs/notes.md", "The canvas and its analysis"), private_words=words), [])
            for text in ("with Ana.", "ana_v2"):
                self.assertEqual(len(self._errors_after(_write("docs/notes.md", text), private_words=words)), 1, text)


if __name__ == "__main__":
    unittest.main()
