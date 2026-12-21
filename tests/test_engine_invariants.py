"""Invariant and variation regression suite for Crafty LLM Showrunner.

Protects against regressions across:
  1. 24-ch MiniMax H3 latent upscaling (zero ringing / zero bicubic overshoot,
     auto-discovery of 2D/3D bf16/fp16 learned H3 upscalers, real GPU smoke test).
  2. CraftyH3SamplerEngine variation matrix (euler/simple & lcm/beta57 x
     Original/1080p/2K x Spark modes x Pure Clean Finish x Hi-Res Regen):
     - Audio stream freeze noise_mask + bit-exact Pass-1 audio restore
     - Spark-Attn exact_kv_and_rows sink & zero secret keep_percent throttling
     - Pure Clean Finish auto-skip on stochastic LCM
     - Pass-2 unshifted Euler schedule (no double ModelSamplingSD3 shift)
  3. LLM chat URL normalization (never emits bare '/v1/chat/completions').
  4. Bundled workflow sterility, link integrity, box layout & safe defaults.
"""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import sys
import types
import unittest
from unittest import mock

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_PARENT = REPO_ROOT.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

# Ensure package can be imported regardless of repo directory name
_PKG_NAME = "crafty_llm_showrunner_testpkg"
if _PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        _PKG_NAME,
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(REPO_ROOT)]
    sys.modules[_PKG_NAME] = pkg

llm_engine = importlib.import_module(f"{_PKG_NAME}.llm_engine")
hires_regen = importlib.import_module(f"{_PKG_NAME}.nodes.hires_regen")
sampler_engine = importlib.import_module(f"{_PKG_NAME}.nodes.sampler_engine")
h3_latent_upscale = importlib.import_module(f"{_PKG_NAME}.nodes.h3_latent_upscale")


class _FakeNestedTensor:
    """Minimal stand-in for comfy.nested_tensor.NestedTensor."""

    is_nested = True

    def __init__(self, tensors):
        self.tensors = tuple(tensors)


def _make_fake_comfy_modules():
    """Build lightweight fake comfy.* and folder_paths modules for offline matrix tests."""
    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.soft_empty_cache = lambda: None
    mm_mod.get_torch_device = lambda: torch.device("cpu")
    mm_mod.unet_offload_device = lambda: torch.device("cpu")

    nt_mod = types.ModuleType("comfy.nested_tensor")
    nt_mod.NestedTensor = _FakeNestedTensor

    sd_mod = types.ModuleType("comfy.sd")
    sd_mod.load_lora_for_models = lambda m, c, lsd, sm, sc: ({"base": m, "lora_strength": sm}, c)

    fp_mod = types.ModuleType("folder_paths")
    fp_mod.models_dir = ""
    fp_mod.folder_names_and_paths = {"latent_upscale_models": ([], {".safetensors"})}
    fp_mod.add_model_folder_path = lambda *a, **kw: None
    fp_mod.get_filename_list = lambda kind: []
    fp_mod.get_full_path = lambda kind, name: None

    comfy_mod.model_management = mm_mod
    comfy_mod.nested_tensor = nt_mod
    comfy_mod.sd = sd_mod
    return {
        "comfy": comfy_mod,
        "comfy.model_management": mm_mod,
        "comfy.nested_tensor": nt_mod,
        "comfy.sd": sd_mod,
        "folder_paths": fp_mod,
    }


class TestLatentUpscaleInvariants(unittest.TestCase):
    """Prevent bicubic ringing / ±16px ghosting on 24-ch MiniMax H3 latents."""

    def test_resize_fallback_has_zero_overshoot_on_sharp_step_edge(self):
        # Sharp 0 -> 1 step edge in 24-ch H3 latent space; bicubic overshoots to ~-0.08 / +1.08.
        vid = torch.zeros((1, 24, 2, 48, 86), dtype=torch.float32)
        vid[..., :, 43:] = 1.0
        vid[..., 24:, :] = 1.0

        fake_mods = _make_fake_comfy_modules()
        with mock.patch.dict(sys.modules, fake_mods):
            out = sampler_engine._resize_video_latent_if_needed(vid, 68, 120)

        self.assertEqual(tuple(out.shape), (1, 24, 2, 68, 120))
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreaterEqual(float(out.min()), -1e-6, "Negative ringing overshoot detected!")
        self.assertLessEqual(float(out.max()), 1.0 + 1e-6, "Positive ringing overshoot detected!")

    def test_hires_regen_spatial_upscale_has_zero_overshoot(self):
        vid = torch.zeros((1, 24, 2, 32, 48), dtype=torch.float32)
        vid[..., :, 24:] = 1.0
        out = hires_regen._upscale_spatial_latent(vid, 1.5)
        self.assertEqual(tuple(out.shape), (1, 24, 2, 48, 72))
        self.assertGreaterEqual(float(out.min()), -1e-6)
        self.assertLessEqual(float(out.max()), 1.0 + 1e-6)

    def test_original_target_is_strict_identity(self):
        vid = torch.randn((1, 24, 3, 48, 86), dtype=torch.float32)
        th, tw = sampler_engine._compute_regen_target_latent_hw(vid, "Original")
        self.assertEqual((th, tw), (48, 86))
        out = sampler_engine._resize_video_latent_if_needed(vid, th, tw)
        self.assertIs(out, vid)

    def test_target_hw_preserves_landscape_and_portrait_orientation(self):
        land = torch.zeros((1, 24, 2, 48, 86))
        lh, lw = sampler_engine._compute_regen_target_latent_hw(land, "1080p")
        self.assertEqual((lh, lw), (68, 120))  # 1088x1920 / 16

        port = torch.zeros((1, 24, 2, 86, 48))
        ph, pw = sampler_engine._compute_regen_target_latent_hw(port, "1080p")
        self.assertEqual((ph, pw), (120, 68))

        kh, kw = sampler_engine._compute_regen_target_latent_hw(land, "2K")
        self.assertEqual((kh, kw), (90, 160))  # 1440x2560 / 16

    def test_pick_learned_h3_upscaler_prefers_2d_and_matches_bf16_and_fp16(self):
        pick = sampler_engine._pick_learned_h3_upscaler
        self.assertIsNone(pick([]))
        self.assertIsNone(pick(["ltxv-spatial-upscaler-0.9.7.safetensors", "other.safetensors"]))
        self.assertEqual(
            pick(["minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors"]),
            "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors",
        )
        self.assertEqual(
            pick(["sub/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"]),
            "sub/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        )
        self.assertEqual(
            pick(["minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", "ltx_2d_conv.safetensors"]),
            "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        )

    def test_real_installed_h3_latent_upscaler_cuda_if_available(self):
        """Hardware smoke test when CRAFTY_TEST_H3_UPSCALER + CUDA are present."""
        env_path = os.environ.get("CRAFTY_TEST_H3_UPSCALER", "").strip()
        model_path = pathlib.Path(env_path) if env_path else None
        if model_path is None or not model_path.is_file() or not torch.cuda.is_available():
            self.skipTest("Set CRAFTY_TEST_H3_UPSCALER on a CUDA host to run real H3LatentUpscaler smoke test.")

        dev = torch.device("cuda")
        vid = torch.randn((1, 24, 2, 48, 86), dtype=torch.bfloat16) * 0.5
        fake_mods = _make_fake_comfy_modules()
        fake_mods["folder_paths"].get_full_path = lambda kind, name: str(model_path)
        mm = fake_mods["comfy.model_management"]
        mm.get_torch_device = lambda: dev
        mm.should_use_bf16 = lambda device=None: True
        mm.should_use_fp16 = lambda device=None: True
        mm.throw_exception_if_processing_interrupted = lambda: None
        mm.current_loaded_models = []

        class _FakeLoadedModel:
            def __init__(self, patcher):
                self.patcher = patcher
                self.real_model = None
                self.model_finalizer = True
            def model_load(self):
                self.patcher.model.to(self.patcher.load_device)
                self.real_model = self.patcher.model
            def model_unload(self):
                self.patcher.model.to(self.patcher.offload_device)
                self.real_model = None
        mm.LoadedModel = _FakeLoadedModel

        comfy_mp = types.ModuleType("comfy.model_patcher")
        class _FakeMP:
            def __init__(self, model, load_device=None, offload_device=None):
                self.model = model
                self.load_device = load_device
                self.offload_device = offload_device
            def detach(self, *a, **kw):
                self.model.to(self.offload_device)
            def cleanup(self):
                pass
        comfy_mp.ModelPatcher = _FakeMP
        fake_mods["comfy.model_patcher"] = comfy_mp

        from safetensors.torch import load_file as _sf_load_file
        comfy_utils = types.ModuleType("comfy.utils")
        comfy_utils.load_torch_file = lambda p, **kw: _sf_load_file(p)
        fake_mods["comfy.utils"] = comfy_utils
        fake_mods["comfy"].utils = comfy_utils
        fake_mods["comfy"].model_patcher = comfy_mp
        with mock.patch.dict(sys.modules, fake_mods):
            up = h3_latent_upscale.H3LatentUpscaler(model_path.name, dev, precision="auto", sharpness=1)
            with up:
                out = up.upscale(vid, 68, 120)
        self.assertEqual(tuple(out.shape), (1, 24, 2, 68, 120))
        self.assertEqual(out.dtype, vid.dtype)
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float(out.float().std()), 0.05)
        self.assertTrue(up._closed)
        self.assertIsNone(up.model)


class TestSamplerEngineMatrixInvariants(unittest.TestCase):
    """Variation matrix over samplers, targets, Spark modes, Pure Clean, and Regen."""

    def _run_matrix_case(
        self,
        *,
        sampler_name: str,
        scheduler: str,
        steps: int,
        spark_mode: str,
        pure_clean_finish: bool,
        enable_hires_regen: bool,
        regen_target: str,
        regen_clean_finish: bool,
    ):
        calls: list[tuple[str, dict]] = []
        pass1_aud = torch.linspace(-1.0, 1.0, 64).reshape(1, 8, 8)
        pass1_vid = torch.randn((1, 24, 2, 48, 86))

        def fake_invoke(node_name: str, **kwargs):
            calls.append((node_name, kwargs))
            if node_name == "RandomNoise":
                return {"noise_seed": kwargs["noise_seed"]}
            if node_name == "DisableNoise":
                return {"disabled_noise": True}
            if node_name == "KSamplerSelect":
                return {"sampler_name": kwargs["sampler_name"]}
            if node_name == "BasicScheduler":
                return torch.linspace(1.0, 0.0, int(kwargs["steps"]) + 1)
            if node_name == "BasicGuider":
                return {"model": kwargs["model"], "cond": kwargs["conditioning"]}
            if node_name == "SamplerCustomAdvanced":
                lat = kwargs["latent_image"]
                s = lat["samples"]
                # Deliberately perturb audio to verify engine restores Pass-1 audio bit-for-bit after Pass 2!
                if getattr(s, "is_nested", False):
                    v, a = s.tensors[0], s.tensors[1]
                    if "noise_mask" in lat:
                        # Pass 2: simulate sampler corrupting audio if not restored
                        return {"samples": _FakeNestedTensor((v + 0.01, a + 99.0))}
                    return {"samples": _FakeNestedTensor((pass1_vid.clone(), pass1_aud.clone()))}
                return {"samples": s.clone()}
            if node_name == "VAEDecode":
                return kwargs["samples"]
            if node_name == "VAEDecodeAudio":
                return kwargs["samples"]
            # Optional model patchers return a tagged copy
            return {"patched_by": node_name, "prev": kwargs.get("model"), "args": kwargs}

        class FakeSepNode:
            @classmethod
            def execute(cls, av_latent):
                s = av_latent["samples"]
                return ({"samples": s.tensors[0]}, {"samples": s.tensors[1]})

        fake_mods = _make_fake_comfy_modules()
        eng = sampler_engine.CraftyH3SamplerEngine()
        init_lat = {"samples": _FakeNestedTensor((torch.zeros((1, 24, 2, 48, 86)), torch.zeros_like(pass1_aud)))}

        with (
            mock.patch.dict(sys.modules, fake_mods),
            mock.patch.object(sampler_engine, "_invoke_comfy_node", side_effect=fake_invoke),
            mock.patch.object(sampler_engine, "_resolve_comfy_node", side_effect=lambda n: FakeSepNode if n == "LTXVSeparateAVLatent" else object),
            mock.patch.object(sampler_engine, "propagate_live_preview", side_effect=lambda src, dst, **kw: dst),
        ):
            res = eng.run_engine(
                model={"id": "lora_model"},
                clean_model={"id": "clean_base_model"},
                positive=[["pos", {}]],
                latent=init_lat,
                video_vae="vid_vae",
                audio_vae="aud_vae",
                seed=42,
                steps=steps,
                sampler_name=sampler_name,
                scheduler=scheduler,
                spark_mode=spark_mode,
                spark_keep_percent=25.0,
                spark_start_percent=0.2,
                pure_clean_finish=pure_clean_finish,
                pure_finish_steps=2,
                enable_hires_regen=enable_hires_regen,
                regen_target=regen_target,
                regen_clean_finish=regen_clean_finish,
                regen_refiner_lora="None",
                regen_lora_strength=0.0,
                regen_refine_start=0.55,
                regen_refine_strength=0.42,
            )
        return res, calls, pass1_aud

    def test_variation_matrix_all_invariants(self):
        cases = [
            # Classic TriPRISM Euler/Simple variations
            dict(sampler_name="euler", scheduler="simple", steps=8, spark_mode="Pass 1 Only", pure_clean_finish=False, enable_hires_regen=True, regen_target="1080p", regen_clean_finish=True),
            dict(sampler_name="euler", scheduler="simple", steps=8, spark_mode="Both Passes", pure_clean_finish=True, enable_hires_regen=True, regen_target="2K", regen_clean_finish=False),
            dict(sampler_name="euler", scheduler="simple", steps=8, spark_mode="Off", pure_clean_finish=False, enable_hires_regen=True, regen_target="Original", regen_clean_finish=True),
            # Fast SenseNova LCM/Beta57 variations (including trying to turn Pure Clean Finish ON!)
            dict(sampler_name="lcm", scheduler="beta57", steps=4, spark_mode="Pass 1 Only", pure_clean_finish=True, enable_hires_regen=True, regen_target="1080p", regen_clean_finish=True),
            dict(sampler_name="lcm", scheduler="beta57", steps=4, spark_mode="Pass 2 (Regen) Only", pure_clean_finish=False, enable_hires_regen=True, regen_target="Original", regen_clean_finish=False),
            # Regen OFF bypass
            dict(sampler_name="euler", scheduler="simple", steps=6, spark_mode="Pass 1 Only", pure_clean_finish=True, enable_hires_regen=False, regen_target="1080p", regen_clean_finish=True),
        ]

        for kw in cases:
            with self.subTest(**kw):
                res, calls, pass1_aud = self._run_matrix_case(**kw)
                vid_out, aud_out, _ = res["result"]

                # 1. Audio MUST remain bit-exact to Pass 1 even after Pass 2 regen
                self.assertTrue(torch.equal(aud_out["samples"], pass1_aud))

                # 2. Spark-Attn invariants: always exact_kv_and_rows, never throttled below user dial
                spark_calls = [args for name, args in calls if name == "BlockSparseAttention"]
                for sc in spark_calls:
                    self.assertEqual(sc["sink_conditioning"], "exact_kv_and_rows")
                    self.assertEqual(sc["selection"]["selection"], "spark-attn")
                    self.assertAlmostEqual(sc["selection"]["keep_percent"], 25.0)
                    self.assertAlmostEqual(sc["start_percent"], 0.2)

                # 3. Sampler call count & LCM Pure Clean Finish auto-skip
                sampler_calls = [args for name, args in calls if name == "SamplerCustomAdvanced"]
                expected_p1 = 2 if (kw["pure_clean_finish"] and kw["sampler_name"] != "lcm") else 1
                expected_p2 = 1 if kw["enable_hires_regen"] else 0
                self.assertEqual(len(sampler_calls), expected_p1 + expected_p2)

                if kw["sampler_name"] == "lcm":
                    self.assertFalse(any(n == "DisableNoise" for n, _ in calls))

                # 4. Pass 2 invariants: noise_mask freezes audio, unshifted euler, exact target shape
                if kw["enable_hires_regen"]:
                    p2_call = sampler_calls[-1]
                    nm = p2_call["latent_image"].get("noise_mask")
                    self.assertIsNotNone(nm, "Pass 2 MUST attach audio-freeze noise_mask")
                    self.assertTrue(torch.all(nm.tensors[0] == 1.0))
                    self.assertTrue(torch.all(nm.tensors[1] == 0.0))
                    self.assertEqual(p2_call["sampler"]["sampler_name"], "euler")
                    self.assertAlmostEqual(float(p2_call["sigmas"][-1]), 0.0, places=5)

                    # Verify Pass 2 did NOT apply ModelSamplingSD3 shift
                    expected_hw = {"Original": (48, 86), "1080p": (68, 120), "2K": (90, 160)}[kw["regen_target"]]
                    self.assertEqual(tuple(vid_out["samples"].shape[-2:]), expected_hw)
                else:
                    self.assertEqual(tuple(vid_out["samples"].shape[-2:]), (48, 86))


class TestLLMUrlNormalizationInvariants(unittest.TestCase):
    """Never let blank/relative llm_url hit urllib as '/v1/chat/completions'."""

    def test_valid_and_empty_url_variants(self):
        norm = llm_engine.normalize_llm_chat_url
        cfg = {
            "active_preset": "local_llama",
            "llm_presets": {"local_llama": {"llm_url": "http://127.0.0.1:8190/v1"}},
        }
        self.assertEqual(norm("", cfg), "http://127.0.0.1:8190/v1/chat/completions")
        self.assertEqual(norm("   ", cfg), "http://127.0.0.1:8190/v1/chat/completions")
        self.assertEqual(norm("127.0.0.1:8190", {}), "http://127.0.0.1:8190/v1/chat/completions")
        self.assertEqual(norm("http://127.0.0.1:8190", {}), "http://127.0.0.1:8190/v1/chat/completions")
        self.assertEqual(norm("http://127.0.0.1:8190/v1", {}), "http://127.0.0.1:8190/v1/chat/completions")
        self.assertEqual(norm("http://127.0.0.1:8190/v1/chat/completions", {}), "http://127.0.0.1:8190/v1/chat/completions")
        with self.assertRaises(ValueError):
            norm("", {})
        with self.assertRaises(ValueError):
            norm("/v1", {})

    def test_managed_llama_child_env_strips_parent_cuda_mask(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"}):
            env = llm_engine._build_llama_child_env({"server_path": "C:/bin/llama-server.exe", "cuda_lib_dir": "C:/cuda"})
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)
        self.assertIn("C:/cuda", env["PATH"])


class TestBundledWorkflowInvariants(unittest.TestCase):
    """Sterility, link integrity, box layout, and safe defaults across all bundled workflows."""

    def test_all_workflows_sterile_and_valid(self):
        wf_files = sorted((REPO_ROOT / "workflows").rglob("*.json"))
        self.assertGreaterEqual(len(wf_files), 6)
        forbidden = ["C:\\Users\\", "/Users/", "AppData\\Local", "studio.sqlite3"]
        for wf_path in wf_files:
            raw = wf_path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertNotIn(pat, raw, f"Private path '{pat}' leaked in {wf_path.name}")
            data = json.loads(raw)
            node_ids = {n["id"] for n in data.get("nodes", [])}
            for link in data.get("links", []):
                # [link_id, src_id, src_slot, dst_id, dst_slot, type]
                self.assertIn(link[1], node_ids, f"Broken src node {link[1]} in {wf_path.name}")
                self.assertIn(link[3], node_ids, f"Broken dst node {link[3]} in {wf_path.name}")

    def test_v31_primary_workflow_defaults_and_box_shape(self):
        v31 = REPO_ROOT / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
        self.assertTrue(v31.is_file(), "01 v3.1 workflow missing")
        data = json.loads(v31.read_text(encoding="utf-8"))
        for n in data["nodes"]:
            self.assertEqual(n.get("shape"), 1, f"Node {n['id']} ({n['type']}) should use box shape=1")
        engine = next(n for n in data["nodes"] if n["type"] == "CraftyH3SamplerEngine")
        named = engine["widgets_values_named"]
        self.assertIs(named["pure_clean_finish"], False)
        self.assertEqual(named["spark_mode"], "Pass 1 Only")
        self.assertIs(named["enable_hires_regen"], False)


if __name__ == "__main__":
    unittest.main()
