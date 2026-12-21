"""Mutation / tripwire test suite for scripts/release_audit.py.

Clones a clean minimal repo fixture into a temporary directory and injects 10
realistic leak/corruption mutants to prove the zero-leak release gate FAILS LOUDLY
on every single one — while passing cleanly on an unmutated sterile tree.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("crafty_release_audit", str(REPO_ROOT / "scripts" / "release_audit.py"))
release_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_audit)


def _make_clean_sandbox(tmpdir: pathlib.Path) -> pathlib.Path:
    """Create a sterile mini-copy of the repo's workflows + config metadata."""
    root = tmpdir / "repo"
    shutil.copytree(REPO_ROOT / "workflows", root / "workflows")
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
            wf.write_text(wf.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            d = json.loads(wf.read_text(encoding="utf-8"))
            d["nodes"][0]["widgets_values"][0] += " C:\\Users\\alice\\Desktop\\secret.png"
            wf.write_text(json.dumps(d), encoding="utf-8")
            errs = release_audit.audit_repo(root)
            self.assertTrue(any("Windows user directory path" in e for e in errs), errs)

    def test_02_mutant_macos_user_path_in_readme_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_clean_sandbox(pathlib.Path(td))
            (root / "README.md").write_text("Loaded from /Users/alice/Movies/clip.mov\n", encoding="utf-8")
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
            (root / "leak.py").write_text('TOKEN = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456"\n', encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
