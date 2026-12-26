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

import contextlib
import io
import importlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
import wave
import weakref
from unittest import mock

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_PARENT = REPO_ROOT.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

# Ensure package can be imported regardless of repo directory name
_PKG_NAME = "crafty_studio_testpkg"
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
llm_client = importlib.import_module(f"{_PKG_NAME}.llm_client")
hires_regen = importlib.import_module(f"{_PKG_NAME}.nodes.hires_regen")
sampler_engine = importlib.import_module(f"{_PKG_NAME}.nodes.sampler_engine")
stage_memory = importlib.import_module(f"{_PKG_NAME}.nodes.stage_memory")
h3_latent_upscale = importlib.import_module(f"{_PKG_NAME}.nodes.h3_latent_upscale")
live_preview = importlib.import_module(f"{_PKG_NAME}.nodes.live_preview_node")
seed_node = importlib.import_module(f"{_PKG_NAME}.nodes.seed_node")
minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")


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
        continuity_ctx: dict | None = None,
        held: torch.Tensor | None = None,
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
            if node_name in ("VAEDecode", "VAEDecodeTiled"):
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
            if held is not None:
                init_lat = minimax_h3._hold_in_place(init_lat, held, None)
            res = eng.run_engine(
                model={"id": "lora_model"},
                clean_model={"id": "clean_base_model"},
                positive=[["pos", {}]],
                latent=init_lat,
                video_vae="vid_vae",
                audio_vae=types.SimpleNamespace(decode=lambda z: z, audio_sample_rate=32000),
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
                continuity_ctx=continuity_ctx,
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
                self.assertTrue(torch.equal(aud_out["waveform"], pass1_aud.movedim(-1, 1)))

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

    def test_small_first_steps_and_the_others_are_one_draft(self):
        """With ComfyUI's sampler in a few lines, and a model that looks at each value alone, so that its size does not matter."""
        torch.manual_seed(0)
        nested = _FakeNestedTensor
        clean, masks, noise = ([make(1, c, *size) for c, size in ((24, (3, 48, 86)), (32, (2, 20)))] for make in (torch.rand, torch.ones, torch.randn))
        masks[0][:, :, 0] = masks[1][..., :5] = 0  # held: the end of the take before
        latent = {"samples": nested(clean), "noise_mask": nested(masks)}
        cond = [["p", {"minimax_keyframes": [{"resolved_frame_index": 9, "latent": clean[0][:, :, 1:2]}]}]]
        even = torch.linspace(1, 0, 9)
        parts, counted = [], []

        class Sampler:
            @staticmethod
            def execute(noise, guider, sampler, sigmas, latent_image):
                start, now, seen = latent_image["samples"].tensors, [], []
                self.assertEqual(guider[0][1]["minimax_keyframes"][0]["latent"].shape[-2:], start[0].shape[-2:], "guides are as large as the picture")
                parts.append((*start[0].shape[-2:], len(sigmas) - 1))
                for x0, mask, n in zip(start, latent_image["noise_mask"].tensors, noise.generate_noise(latent_image).tensors):
                    x = sigmas[0] * n + (1 - sigmas[0]) * x0
                    for a, b in zip(sigmas, sigmas[1:]):
                        guess = torch.where(mask < 0.5, x0, torch.tanh(3 * x))
                        x = guess + (x - guess) * b / a
                    now.append(x / (1 - sigmas[-1]))
                    seen.append(guess)
                return {**latent_image, "samples": nested(now)}, {**latent_image, "samples": nested(seen)}

        invoke = {
            "RandomNoise": lambda noise_seed: types.SimpleNamespace(seed=noise_seed, generate_noise=lambda _: nested(noise)),
            "DisableNoise": lambda: types.SimpleNamespace(seed=0, generate_noise=lambda x: nested([t * 0 for t in x["samples"].tensors])),
            "BasicScheduler": lambda **_: 12 * even / (1 + 11 * even),
            "BasicGuider": lambda model, conditioning: conditioning,
            "KSamplerSelect": lambda sampler_name: sampler_name,
            "SamplerCustomAdvanced": lambda **kw: Sampler.execute(**kw)[0],
        }

        def draft(small, finish=0):
            parts.clear(), counted.clear()
            return sampler_engine.CraftyH3SamplerEngine()._draft(
                "model", "clean", cond, latent, 7, {"use_context_windows": False}, steps=8, sampler_name="euler", scheduler="simple", denoise=1.0,
                shifts=(12.0, 3.0), spark=True, spark_keep=25.0, spark_start=0.2, finish_steps=finish, small_steps=small,
            )["samples"].tensors

        helpers = types.SimpleNamespace(conditioning_set_values=lambda c, values: [[c[0][0], {**c[0][1], **values}]])
        with (
            mock.patch.dict(sys.modules, {**_make_fake_comfy_modules(), "node_helpers": helpers}),
            mock.patch.object(sampler_engine, "_invoke_comfy_node", side_effect=lambda name, **kw: invoke[name](**kw)),
            mock.patch.object(sampler_engine, "_resolve_comfy_node", return_value=Sampler),
            mock.patch.object(sampler_engine, "_patch_model_stack", side_effect=lambda model, *a, **kw: model) as patched,
            mock.patch.object(sampler_engine, "propagate_live_preview", side_effect=lambda src, dst, step_offset, total_override, **kw: counted.append((step_offset, total_override))),
        ):
            whole = draft(0)
            self.assertEqual(parts, [(48, 86, 8)])
            with mock.patch.object(sampler_engine, "small_start", side_effect=lambda h, w: (h, w)):
                again = draft(4)  # not smaller at all, so nothing may be lost where the two parts meet
            for one, other in zip(whole, again):
                self.assertLess(float((one - other).abs().max()), 3e-4)
            patched.reset_mock()
            video, sound = draft(4)
            self.assertEqual((parts, counted, patched.call_count), ([(30, 54, 4), (48, 86, 4)], [(0, 8), (4, 8)], 1), "one model for both, so Spark's start counts over all steps")
            self.assertTrue(torch.allclose(video[:, :, 0], clean[0][:, :, 0], atol=1e-6), "held frames")
            self.assertLess(float((sound - whole[1]).abs().max()), 1e-3)
            draft(99, finish=2)
            self.assertEqual((parts, counted), ([(30, 54, 5), (48, 86, 1), (48, 86, 2)], [(0, 8), (5, 8), (6, 8)]))

        fine = dict(latent=latent, steps=4, sampler_name="euler", denoise=1.0, context_windows=False)
        for why, given in {
            "euler_ancestral adds": dict(sampler_name="euler_ancestral"), "Denoise": dict(denoise=0.9), "Context": dict(context_windows=True), "sound": dict(latent={"samples": clean[0]}),
            "608x352 is too small": dict(latent={"samples": nested([torch.zeros(1, 24, 3, 34, 60)])}), "too few": dict(steps=0),
        }.items():
            with self.subTest(why), self.assertLogs(sampler_engine.log, "WARNING") as said:
                self.assertIsNone(sampler_engine._small_size(**{**fine, **given}))
            self.assertRegex("".join(said.output), f"^[^\n]*{why}[^\n]*$")


class TestLowRam(unittest.TestCase):
    """12 GB of VRAM and 32 GB of RAM: no stage may be bigger than the draft, and none may leave its things lying around."""

    def test_the_hires_pass_is_cut_into_pieces_no_bigger_than_the_draft(self):
        pieces = importlib.import_module(f"{_PKG_NAME}.nodes.h3_pieces")
        two_k = dict(t=57, h=90, w=160, draft_tokens=72_000, other_tokens=4_000)  # 8 s
        cut, whole, by_time = (pieces.plan(mode, **two_k) for mode in ("Auto", "Off", "Whole picture"))
        self.assertEqual((len(cut.tiles), cut.windows, len(whole.tiles), whole.windows, len(by_time.tiles)), (4, [(0, 57)], 1, [(0, 57)], 1))
        self.assertLess(max(cut.tokens, by_time.tokens), 72_000)
        self.assertGreater(whole.tokens, 200_000)
        for total, longest in ((57, 20), (72, 39), (107, 17), (42, 39)):
            windows = pieces._windows(total, longest)
            self.assertEqual((windows[0][0], windows[-1][1]), (0, total))
            self.assertTrue(all(a % 5 == 0 and (b - a) % 5 == 2 and b - a <= max(longest, 17) for a, b in windows), windows)
            self.assertTrue(all(before[1] - after[0] == 7 for before, after in zip(windows, windows[1:])), windows)

        # A model that looks at every spot on its own must not notice the tiles
        sizes = []

        class Model:
            model_options: dict = {}
            clone = lambda self: self  # noqa: E731
            add_wrapper_with_key = lambda self, *a: None  # noqa: E731
            def set_model_unet_function_wrapper(self, wrapper):
                self.wrapper = wrapper

        def pack(parts):
            return torch.cat([x.flatten() for x in parts])[None, None], [x.shape for x in parts]

        def unpack(x, shapes):
            return [part.reshape(shape) for part, shape in zip(x.flatten().split([torch.Size(n).numel() for n in shapes]), shapes)]

        def apply(x, _t, latent_shapes, **_c):
            sizes.append(latent_shapes[0][-2:].numel())
            return torch.tanh(x) * 0.7

        fakes = _make_fake_comfy_modules()
        fakes["comfy"].utils = fakes["comfy.utils"] = types.SimpleNamespace(pack_latents=pack, unpack_latents=unpack)
        fakes["comfy"].patcher_extension = fakes["comfy.patcher_extension"] = types.SimpleNamespace(WrappersMP=types.SimpleNamespace(PREPARE_SAMPLING="prepare"))
        fakes["comfy.model_management"].throw_exception_if_processing_interrupted = lambda: None
        x, shapes = pack([torch.randn(1, 24, 3, 90, 160), torch.randn(1, 32, 2, 9)])
        with mock.patch.dict(sys.modules, fakes):
            out = pieces.in_tiles(Model(), cut.tiles).wrapper(apply, {"input": x, "timestep": 0, "c": {"latent_shapes": shapes}})
        self.assertTrue(torch.allclose(out, torch.tanh(x) * 0.7, atol=1e-6))
        self.assertEqual((len(sizes), max(sizes) < 90 * 160 / 3), (4, True))

    def test_a_later_window_goes_on_from_finished_frames(self):
        pieces = importlib.import_module(f"{_PKG_NAME}.nodes.h3_pieces")
        video, sound = torch.zeros(1, 24, 37, 2, 2), torch.rand(1, 32, 2, 207)
        noise = types.SimpleNamespace(seed=1, generate_noise=lambda _: _FakeNestedTensor((torch.arange(37.0)[None, None, :, None, None].expand_as(video), sound)))
        latent = {"samples": _FakeNestedTensor((video, sound)), "noise_mask": _FakeNestedTensor((torch.ones_like(video), torch.zeros_like(sound)))}
        started_on = []

        def sample(number, _positive, noise, part):
            (seen, _), (mask, sound_mask) = part["samples"].tensors, part["noise_mask"].tensors
            started_on.append((seen[0, 0, :, 0, 0] * (1 - mask[0, 0, :, 0, 0])).tolist()[:7])
            self.assertEqual(float(sound_mask.max()), 0.0)
            return {"samples": _FakeNestedTensor((torch.where(mask < 0.5, seen, noise.generate_noise(part).tensors[0] + 100 * (number + 1)), sound))}

        with mock.patch.dict(sys.modules, _make_fake_comfy_modules()):
            out = pieces.sample_windows([(0, 17), (10, 27), (20, 37)], latent, [["text", {}]], noise, sample)["samples"].tensors
        self.assertEqual(started_on, [[0.0] * 7, [110.0 + i for i in range(7)], [220.0 + i for i in range(7)]])
        self.assertEqual(out[0][0, 0, :, 0, 0].tolist(), [100.0 + i for i in range(17)] + [200.0 + i for i in range(17, 27)] + [300.0 + i for i in range(27, 37)])
        self.assertTrue(torch.equal(out[1], sound))

    def test_frames_are_decoded_on_the_way_into_the_encoder(self):
        stream = importlib.import_module(f"{_PKG_NAME}.nodes.frame_stream")
        raw = torch.randint(-4, 5, (39, 8, 12, 3)) / 4  # most VAEs answer in -1..1, and ComfyUI changes that in place
        clip, untouched = (raw + 1) / 2, raw.clone()

        class Decoder:
            comfy_has_chunked_io = True
            decode_output_shape = staticmethod(lambda shape: (1, 3, 39, 8, 12))
            def decode(self, _latent, output_buffer):
                for a, b in ((0, 17), (17, 34), (34, 39)):
                    output_buffer[:, :, a:b].copy_(raw[a:b].movedim(-1, 0)[None])

        vae = types.SimpleNamespace(
            first_stage_model=Decoder(), memory_used_decode=lambda *_: 0, vae_dtype=torch.float32, device="cpu", patcher=None,
            process_output=lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0),
        )
        fakes = _make_fake_comfy_modules()
        fakes["comfy.model_management"].load_models_gpu = lambda *a, **k: None
        fakes["comfy.model_management"].cuda_device_context = lambda _: contextlib.nullcontext()
        fakes["comfy.model_management"].throw_exception_if_processing_interrupted = lambda: None
        whole, got = mock.Mock(return_value=clip), []
        with mock.patch.dict(sys.modules, fakes):
            images = stream.FramesToDecode.of(torch.zeros(1, 24, 12, 1, 1), vae, whole)
            self.assertEqual((tuple(images.shape), len(images), images.device.type, images.untyped_storage().nbytes()), ((39, 8, 12, 3), 39, "cpu", 0))
            stream.each_frame(images, lambda frame: got.append(frame.clone()))
            self.assertTrue(torch.equal(torch.stack(got), clip))
            self.assertTrue(torch.equal(raw, untouched), "the decoder may still need what it handed over")
            whole.assert_not_called()  # never all of them in RAM
            self.assertTrue(torch.equal(images[5:9] * 2, clip[5:9] * 2), "any other node gets a normal IMAGE")
            whole.assert_called_once()
            self.assertIs(stream.FramesToDecode.of(torch.zeros(1, 24, 12, 1, 1), "another vae", whole), clip)

    def test_a_full_card_is_no_reason_to_try_the_next_encoder(self):
        combine, tries = importlib.import_module(f"{_PKG_NAME}.nodes.video_combine"), []

        def encode(*_):
            tries.append("encode")
            if len(tries) == 1:
                raise torch.OutOfMemoryError("full")
            return "written"

        with (
            mock.patch.object(combine, "_stream_encode_pyav", side_effect=encode), contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(combine, "put_everything_away", side_effect=lambda: tries.append("unload")),
            mock.patch.object(combine, "_stream_encode_ffmpeg_pipe", side_effect=AssertionError("another encoder does not help")),
        ):
            self.assertEqual(combine._encode(torch.zeros(1, 2, 2, 3), 0, "x.mp4", "H.264", 10, 24.0), "written")
            self.assertEqual(tries, ["encode", "unload", "encode"])
            numbers = [combine._encoder_options(encoder, quality)["qp"] for encoder, quality in (("hevc_nvenc", 10), ("av1_nvenc", 10), ("av1_nvenc", 40))]
            self.assertEqual(numbers, ["10", "18", "188"], "AV1 has a finer scale")
            for sol in (True, False):  # only this one holds the whole clip at once
                images = types.SimpleNamespace(shape=(192, 1440, 2560, 3), vae=types.SimpleNamespace(first_stage_model=types.SimpleNamespace(noncausal=sol)))
                with mock.patch.object(combine, "_stream_encode_pyav", side_effect=torch.OutOfMemoryError("full")), self.assertRaises(RuntimeError) as failed:
                    combine._encode(images, 0, "x.mp4", "H.264", 10, 24.0)
                self.assertEqual(("Sol VAE" in str(failed.exception), "192 frames of 2560x1440" in str(failed.exception)), (sol, True))

    def test_while_h3_samples_ram_holds_no_text_encoder_and_no_copies(self):
        """ComfyUI keeps it in the cache of its nodes and, when it was there already, in a list for as long as the prompt runs."""
        memory = importlib.import_module(f"{_PKG_NAME}.nodes.stage_memory")

        class BasicCache:
            def __init__(self):
                self.cache, self.timestamps = {}, {}

        class Clip:
            cond_stage_model = patcher = None

        entry = lambda *outputs: types.SimpleNamespace(outputs=[list(outputs)])  # noqa: E731
        cache, clip, picture = BasicCache(), Clip(), torch.zeros(1)
        clip.itself = clip  # what is patched onto it holds on to it
        gone = weakref.ref(clip)
        cache.cache.update(loader=entry(clip, "status"), other=entry(picture))
        cache.timestamps.update(loader=1, other=2)
        at_the_start = [*cache.cache.values(), None]
        del clip
        caching = types.SimpleNamespace(BasicCache=BasicCache)
        with mock.patch.dict(sys.modules, {"comfy_execution": types.SimpleNamespace(caching=caching), "comfy_execution.caching": caching}):
            self.assertEqual(memory.evict_text_encoders_from_ram(), 1)
        self.assertIsNone(gone())
        self.assertEqual((list(cache.cache), list(cache.timestamps), [x is None for x in at_the_start]), (["other"], ["other"], [True, False, True]))

        # With dynamic VRAM ComfyUI asks the switch whether it may copy. Without, it locks weights in RAM and does not ask
        fakes, lock = _make_fake_comfy_modules(), lambda weight, evict_active=True: True
        fakes["comfy.cli_args"] = types.SimpleNamespace(args=types.SimpleNamespace(high_ram=False))
        mm = fakes["comfy.model_management"]
        mm.DISABLE_PINNED_MEMORY, mm.MAX_PINNED_MEMORY, mm.pin_memory, mm.total_ram = False, 12.7, lock, 32 * 1024
        with mock.patch.dict(sys.modules, fakes), self.assertRaises(KeyError), memory.without_ram_copies():
            self.assertEqual((mm.DISABLE_PINNED_MEMORY, mm.pin_memory("weight", evict_active=False)), (True, False))
            self.assertEqual(mm.MAX_PINNED_MEMORY, 12.7, "at 0, a model that loads now gets no copies from any later node either")
            raise KeyError("a render that fails")
        self.assertEqual((mm.DISABLE_PINNED_MEMORY, mm.pin_memory), (False, lock))

    def test_a_saved_draft_gets_its_hires_pass_later(self):
        """Stopping the Hi-Res pass must not cost the take: the draft is in the vault, and the pass can start from there."""
        saved, log = torch.full((1, 24, 2, 48, 86), 0.25), []

        class Vault:
            def saved_draft(self, latent, ctx, clip_id):
                log.append(("load", clip_id))
                return {**latent, "samples": _FakeNestedTensor((saved, latent["samples"].tensors[1]))}
            def save(self, samples, ctx, draft=None, clip_id=""):
                log.append(("save", clip_id, draft is not None))
                return clip_id or "new"

        case = dict(sampler_name="euler", scheduler="simple", steps=8, spark_mode="Off", pure_clean_finish=False, enable_hires_regen=True, regen_target="1080p", regen_clean_finish=True)
        with mock.patch.object(sampler_engine, "CraftyContinuityVault", Vault):
            run = TestSamplerEngineMatrixInvariants()._run_matrix_case
            res, calls, _ = run(**case, continuity_ctx={"session_id": "s"})
            self.assertEqual((len([1 for name, _ in calls if name == "SamplerCustomAdvanced"]), log), (2, [("save", "", False), ("save", "new", True)]), "the draft is safe before the long pass")
            log.clear()
            res, calls, _ = run(**case, continuity_ctx={"session_id": "s", "draft_clip_id": "clip7"})
        (only,) = [args for name, args in calls if name == "SamplerCustomAdvanced"]
        self.assertEqual((tuple(only["latent_image"]["samples"].tensors[0].shape), float(only["latent_image"]["samples"].tensors[0].mean())), ((1, 24, 2, 68, 120), 0.25))
        self.assertEqual((log, res["result"][2]), ([("load", "clip7"), ("save", "clip7", True)], "clip7"))
        log.clear()
        with mock.patch.object(sampler_engine, "CraftyContinuityVault", Vault):
            res, _calls, _ = run(**case, continuity_ctx={"session_id": "s", "draft_clip_id": "clip7", "new_clip": True})
        self.assertEqual((log, res["result"][2]), ([("load", "clip7"), ("save", "", True)], "new"), "one of several to compare, so the draft stays")

        # The take before had its Hi-Res pass at the same size since, and the join is to that
        with mock.patch.object(sampler_engine, "CraftyContinuityVault", Vault):
            ctx = {"session_id": "s", "draft_clip_id": "clip7", "held": (1, 0)}
            log.clear()
            res, calls, _ = run(**{**case, "regen_target": "Original"}, continuity_ctx=ctx, held=torch.full((1, 24, 1, 48, 86), 0.5))
        (only,) = [args for name, args in calls if name == "SamplerCustomAdvanced"]
        self.assertEqual(only["latent_image"]["samples"].tensors[0].mean(dim=(0, 1, 3, 4)).tolist(), [0.5, 0.25])
        self.assertEqual(log, [("load", "clip7"), ("save", "clip7", True)], "a pass at the same size keeps its draft too, to be done again or compared")

        broken = mock.patch.object(sampler_engine.CraftyH3SamplerEngine, "_hires", side_effect=RuntimeError("Stopped."))
        with mock.patch.object(sampler_engine, "CraftyContinuityVault", Vault), broken, mock.patch.object(stage_memory, "put_everything_away") as away:
            self.assertRaisesRegex(RuntimeError, "Stopped", run, **case, continuity_ctx={"session_id": "s"})
        away.assert_called_once()  # the next render begins with the text encoder, which needs the room


class TestLivePreviewInvariants(unittest.TestCase):
    """The preview runs on every step, while the model already fills the RAM of a small machine."""

    def _taeh3(self, events=None):
        def net(x):
            if events is not None:
                events.append("decode")
            return torch.nn.functional.interpolate(x[:, :3], scale_factor=16)

        decoder = live_preview._FlatTAEDecoder.__new__(live_preview._FlatTAEDecoder)
        decoder.net, decoder.device, decoder.dtype = net, torch.device("cpu"), torch.float32
        return decoder

    def test_one_picture_at_a_time_is_kept_at_full_size(self):
        events = []
        shrink = live_preview._resize_pil_max
        with mock.patch.object(live_preview, "_resize_pil_max", side_effect=lambda im, size: events.append("shrink") or shrink(im, size)):
            frames = live_preview._decode_video_frames(torch.rand(1, 4, 5, 6, 8), self._taeh3(events), None, 445, 64)
        self.assertEqual(events, ["decode", "shrink"] * 5, "the whole clip must never be in RAM at full size")
        self.assertEqual([f.size for f in frames], [(64, 48)] * 5)

    def test_colours_survive_and_stay_in_range(self):
        x = torch.zeros(1, 4, 1, 2, 2)
        x[0, 0], x[0, 1], x[0, 2] = 2.0, -1.0, 0.5
        for vae in (self._taeh3(), types.SimpleNamespace(decode=lambda z: z[0, :3].movedim(0, -1))):  # ours, and ComfyUI's
            (frame,) = live_preview._decode_video_frames(x, vae, None, 1, 0)
            self.assertEqual(frame.getpixel((0, 0)), (255, 0, 128))

    def test_a_video_vae_that_returns_more_frames_is_thinned_out(self):
        vae = types.SimpleNamespace(decode=lambda z: torch.linspace(0, 1, 11)[:, None, None, None].expand(11, 4, 4, 3))
        frames = live_preview._decode_video_frames(torch.rand(1, 4, 3, 2, 2), vae, None, 3, 0)
        self.assertEqual([f.getpixel((0, 0))[0] for f in frames], [0, 128, 255])


class TestReferenceVideoInvariants(unittest.TestCase):
    """H3 reads a reference video at about the size of a take. A phone clip must not fill the RAM at its own size."""

    def _load(self, h3, size=(64, 36), count=6, says=0, fps=None, rotation=0, cap=0, **kw):
        """Load a made-up clip that says how many seconds it has (0: it does not).
        Returns (the pictures in the file, what was loaded, most pictures of the file's size in RAM at once)."""
        w, h = size
        pictures = np.random.default_rng(7).integers(0, 256, (count, h, w, 3), dtype=np.uint8)
        alive, most = [], [0]

        def to_ndarray(i):
            picture = pictures[i].copy()
            alive.append(weakref.ref(picture))
            most[0] = max(most[0], sum(ref() is not None for ref in alive))
            return picture

        container = mock.MagicMock()
        container.__enter__.return_value = container
        container.streams.audio = []
        container.duration = says * 1e6
        container.decode = lambda video: (
            types.SimpleNamespace(to_ndarray=lambda format, i=i: to_ndarray(i), time=fps and 0.5 + i / fps, rotation=rotation)
            for i in range(count)
        )
        with mock.patch.dict(sys.modules, {"av": types.SimpleNamespace(open=lambda path: container)}):
            clip, sound = minimax_h3._load_video_and_audio("clip.mp4", fit=minimax_h3._video_fit(h3, cap), **kw)
        self.assertIsNone(sound)
        return torch.from_numpy(pictures.astype(np.float32) / 255.0), clip, most[0]

    @staticmethod
    def _h3(canvas):
        def resize(frames, w, h, crop):
            return torch.nn.functional.interpolate(frames.movedim(-1, 1), size=(h, w), mode="bicubic", antialias=True).movedim(1, -1)

        return types.SimpleNamespace(adapt_canvas=canvas, _resize=resize)

    def test_a_large_clip_is_shrunk_while_it_loads(self):
        h3 = self._h3(lambda w, h: (32, 16))
        whole, clip, most = self._load(h3)
        self.assertLessEqual(most, 1, "only one picture of the file's own size may be in RAM")
        self.assertTrue(torch.equal(clip, h3._resize(whole, 32, 16, "disabled")), "the same pixels that H3 makes of the whole clip")
        self.assertEqual((clip.dtype, clip.is_contiguous()), (torch.float32, True))

    def test_other_clips_stay_as_they_are(self):
        for why, h3 in {
            "it is smaller than H3's canvas": self._h3(lambda w, h: (128, 64)),
            "H3 would pick another canvas for the smaller clip": self._h3(lambda w, h: (w // 2, h // 2)),
            "this ComfyUI has no such helpers": types.SimpleNamespace(),
        }.items():
            with self.subTest(why):
                whole, clip, most = self._load(h3)
                self.assertTrue(torch.equal(clip, whole))
                self.assertLessEqual(most, 1)

    def test_every_picture_is_read_up_to_the_length_of_the_take(self):
        for says in (0, 9 / 24, 0.1, 500):  # some files do not say how long they are, or are wrong about it
            for max_frames, read in ((5, 5), (9, 9), (362, 9)):
                with self.subTest(says=says, max_frames=max_frames):
                    whole, clip, _ = self._load(types.SimpleNamespace(), count=9, says=says, max_frames=max_frames)
                    self.assertTrue(torch.equal(clip, whole[:read]))

    def test_a_clip_plays_at_its_own_speed(self):
        """H3 takes every picture for 1/24 of a second. A phone films 30 or 60."""
        for fps, count, picks in (
            (60, 60, [0, 2, 5, 7, 10, 12, 15, 17, 20]), (30, 30, [0, 1, 2, 4, 5, 6, 7, 9, 10]),
            (12, 12, [0, 0, 1, 1, 2, 2, 3, 3, 4]), (24, 24, list(range(9))),
        ):
            with self.subTest(fps=fps):
                whole, clip, _ = self._load(types.SimpleNamespace(), count=count, fps=fps, max_frames=24)
                self.assertIn(len(clip), (23, 24), "one second")
                used = [next(i for i in range(count) if torch.equal(whole[i], picture)) for picture in clip[:9]]
                self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(used, picks)), used)

    def test_a_clip_can_be_made_smaller_and_shorter_and_stands_upright(self):
        h3 = self._h3(lambda w, h: (w // 32 * 32, h // 32 * 32))
        _, clip, _ = self._load(h3, size=(192, 128), cap=64)
        self.assertEqual(tuple(clip.shape), (6, 64, 96, 3))
        _, clip, _ = self._load(types.SimpleNamespace(), rotation=-90)
        self.assertEqual(tuple(clip.shape), (6, 64, 36, 3))
        self.assertEqual([minimax_h3._frames_to_use({"max_seconds": s}, 141) for s in (None, 0, 2, 60)], [141, 141, 56, 141])

    def test_reference_sound_is_stereo_and_only_as_long_as_h3_takes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(pathlib.Path(tmp) / "song.wav")
            with wave.open(path, "wb") as f:
                f.setparams((2, 2, 8000, 0, "NONE", ""))
                f.writeframes(np.stack([np.full(8000 * 20, 16384), np.full(8000 * 20, -8192)], axis=1).astype("<i2").tobytes())
            sound = minimax_h3._load_audio_file(path)
            self.assertEqual((sound["sample_rate"], tuple(sound["waveform"].shape)), (8000, (1, 2, 8000 * 15)))
            self.assertEqual([round(float(c.mean()), 2) for c in sound["waveform"][0]], [0.5, -0.25], "left and right stay apart")
            self.assertEqual(minimax_h3.ref_tokens({"type": "audio", "abs_path": path})["h3_tokens"], 2 * 40 * 15)

    def _meter(self, width, height, frames, seconds, h3=None, **item):
        """What the token meter says about one reference clip: (size at which H3 reads it, tokens)."""
        modules = {"comfy_extras": types.ModuleType("comfy_extras"), "comfy_extras.nodes_minimax_h3": h3}
        with (
            mock.patch.object(minimax_h3, "media_facts", return_value=(width, height, frames / 24, False)),
            mock.patch.dict(sys.modules, modules),
        ):
            cast = [{"type": "video", "filename": "clip.mp4", "abs_path": __file__, **item}]
            res = minimax_h3.MiniMaxH3Adapter().estimate_tokens(1376, 768, seconds, cast)
        (item,) = res["per_item_details"]
        self.assertEqual((item["orig_w"], item["orig_h"], item["h3_tokens"]), (width, height, res["ref_tokens"]))
        return item["eff_w"], item["eff_h"], item["h3_tokens"]

    def test_the_meter_counts_the_size_and_the_length_that_h3_reads(self):
        hd = self._meter(1920, 1080, 141, 6.0)
        self.assertEqual(hd, (1376, 768, 42 * 43 * 24 + 12 * 16 * 9), "the encoder sees two small pictures a second")
        self.assertEqual(self._meter(3840, 2160, 141, 6.0), hd, "H3 shrinks both to the same size")
        self.assertEqual(self._meter(1920, 1080, 1440, 6.0), hd, "of a clip of a minute, a take of 6 s reads 6 s")
        self.assertEqual(self._meter(1920, 1080, 141, 2.0), (1376, 768, 17 * 43 * 24 + 5 * 16 * 9))
        self.assertEqual(self._meter(640, 360, 100, 6.0), (640, 352, 27 * 20 * 11 + 8 * 16 * 9), "a small clip keeps its size")
        self.assertEqual(self._meter(1920, 1080, 1440, 6.0, max_seconds=2, cap_short_edge=512), (928, 512, 17 * 29 * 16 + 5 * 16 * 9))

    def test_the_meter_uses_the_size_rule_of_this_comfyui(self):
        self.assertEqual(self._meter(1920, 1080, 5, 6.0, self._h3(lambda w, h: (64, 32)))[:2], (64, 32))


class TestWhatGoesIntoEveryStep(unittest.TestCase):
    """RAM and tokens. All of this was measured with ComfyUI's own classes, these tests keep it that way."""

    @staticmethod
    def _keyed_clip(layers):
        """A text encoder with 32 layers, patched the way the Plato's Key pack does it."""
        class Encoder(torch.nn.Module):
            num_layers, layer, options_default = 32, "last", ("last", None)
            asked = []

            def forward(self, tokens):
                self.asked.append(self.layer)
                picked = range(33) if self.layer == "all" else self.layer
                return torch.stack([torch.full((3, 2), float(i)) for i in picked])[None]

        class Clip:
            def __init__(self):
                self.cond_stage_model = torch.nn.Sequential(Encoder())
                self.seen = None

            def tokenize(self, text, **kwargs):
                self.seen = kwargs
                return text

        clip, key = Clip(), types.SimpleNamespace(metadata={"donor_layers": json.dumps(layers)})
        encoder = clip.cond_stage_model[0]

        def encode(tokens):
            encoder.layer = "all"
            try:
                hidden = encoder(tokens)
            finally:
                encoder.layer = "last"
            return [float(hidden[0, i, 0, 0]) for i in json.loads(key.metadata["donor_layers"])]

        clip.encode_from_tokens_scheduled = clip.encode_from_tokens = encode
        return clip, encoder

    def test_platos_key_gets_the_layers_it_reads_and_the_rest_never_fill_the_ram(self):
        te = importlib.import_module(f"{_PKG_NAME}.nodes.text_encoder_node")
        clip, encoder = self._keyed_clip([0, -2, -5, -10, -16, -24])
        before = clip.encode_from_tokens("x")
        self.assertEqual(before, [0, 31, 28, 23, 17, 9])
        self.assertEqual(te._only_the_layers_it_reads(clip), 6)
        encoder.asked.clear()
        self.assertEqual(clip.encode_from_tokens_scheduled("x"), before)
        self.assertEqual((encoder.asked, encoder.layer), ([[0, 9, 17, 23, 28, 31]], "last"))
        self.assertNotIn("forward", vars(encoder), "other clips share this encoder")
        clip, encoder = self._keyed_clip([0, -1])  # the last one is only normalized when ComfyUI returns them all
        self.assertEqual((te._only_the_layers_it_reads(clip), clip.encode_from_tokens("x")), (0, [0, 32]))

    def test_the_encoder_sees_pictures_as_h3_does_and_clips_small(self):
        """Pictures at 512 px cost faces. Only clips are made small for Plato's Key, and everything if you choose a size."""
        te = importlib.import_module(f"{_PKG_NAME}.nodes.text_encoder_node")
        resize = lambda x, w, h, how, crop: torch.nn.functional.interpolate(x, size=(h, w))  # noqa: E731
        clip, _ = self._keyed_clip([0])
        items = [{"type": "image", "data": torch.zeros(1, 768, 1376, 3)}, {"type": "audio"}, {"type": "video", "data": torch.zeros(4, 1344, 768, 3), "timestamps": [0, 0.5, 1, 1.5]}]
        utils = types.SimpleNamespace(common_upscale=resize)
        with mock.patch.dict(sys.modules, {"comfy": types.SimpleNamespace(utils=utils), "comfy.utils": utils}):
            self.assertIs(te._limit_references(clip, minimax_h3.encoder_view("auto", False)), clip)
            self.assertNotIn("tokenize", vars(clip), "at full size nothing changes")
            te._limit_references(clip, minimax_h3.encoder_view("auto", True))
            clip.tokenize("p", minimax_ref_items=items, images=[torch.zeros(1, 768, 1376, 3)])
        self.assertEqual([tuple(i["data"].shape) for i in clip.seen["minimax_ref_items"] if "data" in i], [(1, 768, 1376, 3), (4, 512, 288, 3)])
        self.assertEqual(tuple(clip.seen["images"][0].shape), (1, 768, 1376, 3))
        for choice, key, view in (("auto", True, (0, 512, False)), ("auto", False, (0, 0, True)), ("768 px", True, (768, 768, False)), ("full size", True, (0, 0, False))):
            self.assertEqual(minimax_h3.encoder_view(choice, key), view, (choice, key))

    def test_photos_in_a_refmod_are_pictures_that_the_prompt_can_name(self):
        """The RefMod maker saves photos glued together along time. H3 took them for a clip that ends where the video starts."""
        from safetensors.torch import save_file

        class Vae:
            def decode(self, z):
                return torch.rand(1, 1, z.shape[3] * 16, z.shape[4] * 16, 3)
            decode_tiled = lambda self, z, **_: torch.rand(1, 9, z.shape[3] * 16, z.shape[4] * 16, 3)  # noqa: E731
            encode = lambda self, x: torch.zeros(1, 24, 1, x.shape[1] // 16, x.shape[2] // 16)  # noqa: E731

        h3 = types.SimpleNamespace(_resize=lambda x, w, h, how: torch.zeros(1, h, w, 3))
        photos, clip = torch.randn(1, 24, 4, 44, 58), torch.randn(1, 24, 7, 24, 40)
        photos[:, :, 3] = photos[:, :, 0]  # repeated to weigh more, which as pictures it does not need
        with tempfile.TemporaryDirectory() as tmp:
            files = {"mara": (photos, "stack", " +".join(["1x44x58"] * 4)), "walk": (clip, "video", "7x24x40")}
            for name, (z, source, shape) in files.items():
                save_file({"latent": z}, f"{tmp}/{name}.safetensors", metadata={"refmod_meta": json.dumps({"kind": "video", "source": source, "source_shape": shape})})
            # "separate", as in workflow 03: every photo is a tensor of its own, in its own shape
            apart = {"ref_0": torch.randn(1, 24, 1, 74, 56), "ref_1": photos[:, :, 1:2, :, :40], "ref_2": clip, "ref_3": torch.randn(1, 32, 2, 50)}
            members = [{"kind": "image", "source": "image"}, {"kind": "image", "source": "image"}, {"kind": "video", "source": "video", "source_shape": "7x24x40"}, {"kind": "audio"}]
            save_file({k: z.contiguous() for k, z in apart.items()}, f"{tmp}/apart.safetensors", metadata={"refmod_meta": json.dumps({"kind": "bundle", "_format_version": 5, "members": members})})
            with mock.patch.object(minimax_h3, "find_refmod_file", side_effect=lambda name, *_: f"{tmp}/{name}.safetensors"), contextlib.redirect_stdout(io.StringIO()):
                mods = [{"name": "mara", "label": "Mara"}, {"name": "walk", "label": "Walk"}]
                parts = minimax_h3._load_refmods(mods, Vae(), h3, 9)
                self.assertEqual([(p["slot"], p["kind"], tuple(p["block"]["latent"].shape[2:])) for p in parts], [(1, "image", (1, 44, 58))] * 3 + [(2, "video", (7, 24, 40))])
                self.assertTrue(torch.equal(parts[1]["block"]["latent"], photos[:, :, 1:2]))
                self.assertEqual([p["item"]["type"] for p in parts], ["image"] * 3 + ["video"])
                self.assertEqual(sum(p["kind"] == "image" for p in minimax_h3._load_refmods(mods, Vae(), h3, 2)), 2, "H3 reads nine pictures at most, the cast included")
                parts = minimax_h3._load_refmods([{"name": "apart"}], Vae(), h3, 9)
                sizes = [tuple(p["block"]["audio_latent" if p["kind"] == "audio" else "latent"].shape[2:]) for p in parts]
                self.assertEqual(([p["kind"] for p in parts], sizes), (["image", "image", "video", "audio"], [(1, 74, 56), (1, 44, 40), (7, 24, 40), (2, 50)]))
                self.assertEqual(minimax_h3.refmod_contents("apart"), {"picture": 2, "video": 1, "audio": 1})
                self.assertEqual([minimax_h3.refmod_photo_size(name) for name in ("apart", "walk")], [[640, 704], []], "the smallest photo tells whether it was compressed")
                self.assertEqual(minimax_h3.probe_refmod_tokens("apart"), (37 * 28 + 22 * 20 + 7 * 12 * 20 + 2 * 50, 37 * 28 + 22 * 20 + 2 * 16 * 10))
                self.assertEqual([p["item"]["data"].shape[1:3] for p in parts[:2]], [(1184, 896), (704, 640)], "the encoder sees a photo as large as H3 does")
                half = minimax_h3._load_refmods([{**mods[0], "strength": 0.5}], Vae(), h3, 9)[0]
                self.assertEqual((half["block"]["latent_h"], half["block"]["latent_w"]), (32, 42), "half the strength is half the tokens, not a blur")
                full, less = (minimax_h3.probe_refmod_tokens("mara", None, strength) for strength in (1.0, 0.5))
                self.assertEqual((full[0], less[0]), (4 * 22 * 29, 2 * 22 * 29))
                cast = [{"type": "image", "filename": "hat.png"}, {"type": "video", "filename": "gone.mp4", "label": "the storm"}, {"type": "audio", "filename": "voice.wav"}]
                self.assertEqual([numbers for _, numbers in minimax_h3.number_references(cast, mods)], [
                    {"picture": range(1, 2)}, {"video": range(1, 2)}, {"audio": range(1, 2)}, {"picture": range(2, 5)}, {"video": range(2, 3)}])
                told = minimax_h3.tidy_tags("<RefMod 1:Mara> walks like <RefMod:Walk>. <RefMod 3:Gone>", cast, mods)
                self.assertEqual(told, "<Picture 2-4> walks like <Video 2>. Gone")
                # H3's own numbers: a clip brings its sound as an <Audio>, one file was missing, and one photo did not fit
                native = {("picture", 1): 1, ("picture", 2): 2, ("picture", 3): 3, ("picture", 4): 3, ("video", 2): 1, ("audio", 1): 2}
                self.assertEqual(
                    minimax_h3._as_h3_counts(f"{told} <Picture 1>, <Video 1>, <Audio>, <Picture 9>", minimax_h3.number_references(cast, mods), native),
                    "<Picture 2> and <Picture 3> walks like <Video 1>. Gone <Picture 1>, the storm, <Audio 2>, <Picture 9>")
        for meta, frames, lengths in (({"source_shape": "1x4x4 +1x4x4 +7x4x4"}, 9, [1, 1, 7]), ({"source_shape": "1x4x4 +22x4x4 +7x4x4"}, 24, [1, 16, 7]), ({"source_shape": "1x4x4 +7x4x4"}, 20, [20]), ({"source": "merge 3 refs", "source_shape": "1x4x4 +1x4x4 +1x4x4"}, 2, [2]), ({"source": "image"}, 3, [1, 1, 1]), ({}, 3, [3])):
            self.assertEqual(minimax_h3.refmod_lengths(meta, frames), lengths, meta)

    def test_the_hires_pass_reads_the_pictures_but_no_clips(self):
        picture, clip, sound = {"kind": "image", "latent": torch.zeros(1, 24, 1, 8, 8)}, {"kind": "video", "latent": torch.zeros(1, 24, 7, 8, 8)}, {"kind": "audio"}
        helpers = types.SimpleNamespace(conditioning_set_values=lambda c, values: [[c[0][0], {**c[0][1], **values}]])
        only = [[None, {"minimax_refs": [picture]}]]
        draft = torch.zeros(1, 24, 17, 48, 86)
        with mock.patch.dict(sys.modules, {"node_helpers": helpers}):
            self.assertIs(sampler_engine._for_hires(only, 68, 120), only)
            self.assertEqual(sampler_engine._for_hires([[None, {"minimax_refs": [picture, clip, sound]}]], 68, 120)[0][1]["minimax_refs"], [picture])
            seen = sampler_engine._for_hires(only, 68, 120, draft)[0][1]["minimax_refs"]  # the IC refiner reads the draft instead
        self.assertEqual([(r["kind"], r["latent_t"], r["latent_h"], r["latent_w"]) for r in seen], [("video", 17, 48, 86)])
        self.assertTrue(seen[0]["latent"] is draft)
        names = ("minimax_h3_open_regenerate_2k_ic_comfy.safetensors", "Open-H3-Regenerate-2K-IC.safetensors", sampler_engine.DEFAULT_REGEN_LORA, "None")
        self.assertEqual([sampler_engine._is_ic_refiner(n) for n in names], [True, True, False, False])
        shifted = types.SimpleNamespace(percent_to_sigma=lambda p: 12 * (1 - p) / (1 + 11 * (1 - p)))
        model = types.SimpleNamespace(get_model_object=lambda _: shifted)
        for steps in (sampler_engine._oh3_start_sigmas(0.55), sampler_engine._OH3_SIGMAS_3, sampler_engine._OH3_SIGMAS_IC):
            starts = shifted.percent_to_sigma(sampler_engine._spark_after_first_step(model, steps, 0.2))
            self.assertTrue(steps[1] < starts < steps[0], "only the first step is exact")

    def test_a_saved_video_has_hd_colours(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        combine = importlib.import_module(f"{_PKG_NAME}.nodes.video_combine")
        green = torch.tensor([0.1, 0.8, 0.2]).expand(2, 160, 256, 3)
        with tempfile.TemporaryDirectory() as tmp:
            for codec, name in (("H.264 (libx264 CPU)", "b"), ("H.265 (libx265 CPU)", "a")):  # 8 and 10 bits
                written = combine._stream_encode_pyav(green, 0, f"{tmp}/{name}.mp4", codec, 10, 24.0)
                self.assertFalse(any(isinstance(end, torch.Tensor) for end in (written.first, written.last)), "no frame waits on the card")
                combine._save_png_frame(written.last, f"{tmp}/{name}.png")
                with combine.Image.open(f"{tmp}/{name}.png") as png:
                    self.assertEqual((png.size, png.getpixel((128, 80))), ((256, 160), (26, 204, 51)))
            with av.open(f"{tmp}/a.mp4") as video:
                frame = next(video.decode(video=0))
        self.assertEqual(int(frame.colorspace), 1, "marked as BT.709")
        self.assertLess(abs(frame.to_ndarray(format="rgb24")[80, 128] / 255 - [0.1, 0.8, 0.2]).max(), 0.02)

    def test_the_sound_goes_on_through_a_join(self):
        """90 frames are 150 pieces of sound. The next take holds the last 37, which start 8 ms before the 22 frames they belong to."""
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is not installed")
        combine, orchestrator = (importlib.import_module(f"{_PKG_NAME}.{name}") for name in ("nodes.video_combine", "orchestrator"))
        hum = torch.sin(2 * torch.pi * 100 * torch.arange(800 * 376) / 32000)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(combine, "_next_output_path", side_effect=lambda name, *_: (f"{tmp}/{name}.mp4", "")):
            with contextlib.redirect_stdout(io.StringIO()):
                for n, start in enumerate((0, 113, 226)):
                    sound = {"waveform": hum[start * 800:(start + 150) * 800].expand(1, 2, -1), "sample_rate": 32000}
                    ctx = {"operation": "continue" if n else "new", "residual_pixel_trim_frames": 22 if n else 0}
                    combine.CraftyVideoCombine().combine(torch.zeros(90, 32, 32, 3), 24.0, "H.264 (libx264 CPU)", 40, f"take{n}", False, False, audio=sound, continuity_ctx=ctx)
            orchestrator.stitch_scene_videos([f"{tmp}/take{n}.mp4" for n in range(3)], f"{tmp}/film.mp4")
            with av.open(f"{tmp}/film.mp4") as film:
                heard = [(frame.time, frame.to_ndarray()[0], frame.rate) for frame in film.decode(audio=0)]
            with av.open(f"{tmp}/film.mp4") as film:
                pictures = [frame.time for frame in film.decode(video=0)]
        rate, wave_ = heard[0][2], np.concatenate([samples for _, samples, _ in heard])
        self.assertEqual(len(pictures), 90 + 68 + 68)
        self.assertLess(abs(len(wave_) / rate - len(pictures) / 24), 0.05, "sound and pictures are equally long")
        inside = wave_[rate:-rate]  # 100 Hz moves by at most 2 % of its height from one sample to the next, at 32 or 48 kHz
        self.assertLess(np.abs(np.diff(inside)).max() / np.abs(inside).max(), 0.03, "a jump at a join is a click")

    def test_a_film_is_saved_where_the_player_looks_and_under_a_name_that_windows_takes(self):
        combine, fakes = importlib.import_module(f"{_PKG_NAME}.nodes.video_combine"), _make_fake_comfy_modules()
        paths = fakes["folder_paths"]
        paths.get_output_directory = lambda: "out"
        paths.get_save_image_path = lambda prefix, out, *_: (f"{out}/{os.path.dirname(prefix)}", os.path.basename(prefix), 1, os.path.dirname(prefix), prefix)
        names = {"Crafty/take": "Crafty/take", "D:" + r"\films\take": "films/take", "/films/take": "films/take", "../take": "take", "a/%date:yyyy-MM-dd%/b?": "a/%date_yyyy-MM-dd%/b_", "": "video"}
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(combine.os, "makedirs"):
            for typed, name in names.items():
                path, folder = combine._next_output_path(typed, 64, 64, False)
                self.assertEqual((os.path.normpath(path), folder), (os.path.normpath(f"out/{name}_00001.mp4"), os.path.dirname(name)), typed)

    def test_takes_with_old_and_new_colours_match_in_one_cut(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is not installed")
        combine, orchestrator = (importlib.import_module(f"{_PKG_NAME}.{name}") for name in ("nodes.video_combine", "orchestrator"))
        colour = [0.1, 0.8, 0.2]
        with tempfile.TemporaryDirectory() as tmp:
            old, new, other, cut = (os.path.join(tmp, f"{name}.mp4") for name in ("old", "new", "other", "cut"))
            picture = torch.tensor(colour).expand(6, 160, 256, 3)
            combine._stream_encode_pyav(picture, 0, new, "H.265 (libx265 CPU)", 10, 24.0)
            combine._stream_encode_pyav(picture, 0, other, "H.264 (libx264 CPU)", 10, 24.0)
            with mock.patch.object(combine, "hd_colours", lambda frame, _: frame), mock.patch.dict(combine._OUTPUT_COLORS, colorspace=6):
                combine._stream_encode_pyav(picture, 0, old, "H.265 (libx265 CPU)", 10, 24.0)
            for takes in ([old, new], [new, new], [new, other]):
                orchestrator.stitch_scene_videos(takes, cut)
                with av.open(cut) as video:
                    self.assertEqual(video.streams.video[0].codec_context.codec_tag, "hvc1", "or no iPhone plays it")
                    frames = list(video.decode(video=0))
                self.assertEqual(len(frames), 12)
                for frame in (frames[1], frames[-2]):
                    self.assertLess(abs(frame.to_ndarray(format="rgb24")[80, 128] / 255 - colour).max(), 0.02)

    @staticmethod
    def _take(video_t=17):
        nested = lambda parts: types.SimpleNamespace(tensors=list(parts))  # noqa: E731
        nested_tensor = types.SimpleNamespace(NestedTensor=nested)
        modules = {"comfy": types.SimpleNamespace(nested_tensor=nested_tensor), "comfy.nested_tensor": nested_tensor}
        return {"samples": nested((torch.zeros(1, 24, video_t, 12, 20), torch.zeros(1, 32, 2, 93)))}, modules

    def test_the_overlap_is_held_in_place_and_costs_no_tokens(self):
        latent, modules = self._take()
        tail, sound = torch.randn(1, 24, 7, 12, 20), torch.randn(1, 32, 2, 37)
        with mock.patch.dict(sys.modules, modules):
            held = minimax_h3._hold_in_place(latent, tail, sound)
            half = {**held, "samples": types.SimpleNamespace(tensors=[t + 1 for t in held["samples"].tensors])}
            back = sampler_engine._put_back_held(half, held)["samples"].tensors
        video, audio = held["samples"].tensors
        self.assertTrue(torch.equal(video[:, :, :7], tail) and torch.equal(audio[..., :37], sound))
        self.assertEqual([int((m == 0).sum()) for m in held["noise_mask"].tensors], [tail.numel(), sound.numel()])
        self.assertTrue(torch.equal(back[0][:, :, :7], tail) and float(back[0][:, :, 7:].min()) == 1, "after half a run, only the held frames are put back")

        # A take that is shot again can also keep its ending, for the take after it.
        ending, last_sound = torch.randn(1, 24, 7, 12, 20), torch.randn(1, 32, 2, 37)
        with mock.patch.dict(sys.modules, modules):
            both = minimax_h3._hold_in_place(held, ending, last_sound, at_end=True)
        for made, mask, start, end in zip(both["samples"].tensors, both["noise_mask"].tensors, (tail, sound), (ending, last_sound)):
            n, along = start.shape[-3 if start.ndim == 5 else -1], -3 if start.ndim == 5 else -1
            self.assertTrue(torch.equal(made.narrow(along, 0, n), start) and torch.equal(made.narrow(along, made.shape[along] - n, n), end))
            self.assertEqual((int((mask == 0).sum()), int(mask.narrow(along, n, made.shape[along] - 2 * n).min())), (start.numel() + end.numel(), 1))
        words = [[torch.zeros(1, 30, 8), {"minimax_token_tags": torch.tensor([1] * 20 + [0] * 10)}]]
        guided = [[words[0][0], {**words[0][1], "minimax_keyframes": [{"latent": tail, "audio_latent": sound}], "minimax_refs": [
            {"latent": torch.zeros(1, 24, 1, 8, 8), "latent_h": 8, "latent_w": 8}, {"latent": tail, "latent_h": 12, "latent_w": 20, "refmod": True}]}]]
        self.assertEqual(minimax_h3.count_tokens(words, held), {"video": 1020, "sound": 186, "prompt": 20, "encoder": 10, "references": 0, "refmods": 0, "overlap": 0})
        self.assertEqual({k: v for k, v in minimax_h3.count_tokens(guided, latent).items() if k in ("references", "refmods", "overlap")}, {"references": 16, "refmods": 420, "overlap": 420 + 74})

    def test_spark_attention_stays_fast_with_large_references(self):
        latent, _ = self._take()
        picture = {"latent": torch.zeros(1, 24, 1, 12, 20), "latent_h": 12, "latent_w": 20}
        clip = {"latent": torch.zeros(1, 24, 17, 12, 20), "latent_h": 12, "latent_w": 20}
        for refs, sinks in (([], "exact_kv_and_rows"), ([picture] * 4, "exact_kv_and_rows"), ([picture, clip], "text_and_audio"), ("odd", "exact_kv_and_rows")):
            self.assertEqual(sampler_engine._spark_sinks([[None, {"minimax_refs": refs}]], latent), sinks)

    def test_the_vault_keeps_the_size_that_was_made_first(self):
        vault_mod = importlib.import_module(f"{_PKG_NAME}.continuity_vault")
        with tempfile.TemporaryDirectory() as tmp:
            vault = vault_mod.ContinuityVault(pathlib.Path(tmp))
            large, small = torch.randn(1, 24, 7, 24, 40), torch.randn(1, 24, 7, 12, 20)
            both, _ = vault.save_checkpoint("s", large, torch.randn(1, 32, 2, 37), draft=small)
            one, _ = vault.save_checkpoint("s", small)
            self.assertTrue(torch.equal(vault.load_checkpoint("s", both)[0], large) and torch.equal(vault.load_draft("s", both), small))
            self.assertIsNone(vault.load_draft("s", one))
            with mock.patch.object(minimax_h3, "get_default_vault", return_value=vault):
                end, _sound, refined = minimax_h3._end_of_saved_take("s", both, 5, (12, 20))
                self.assertTrue(torch.equal(end, small[:, :, -2:]) and torch.equal(refined, large[:, :, -2:]))
                same, _ = vault.save_checkpoint("s", small + 1, draft=small)
                end, _sound, refined = minimax_h3._end_of_saved_take("s", same, 5, (12, 20))
                self.assertTrue(torch.equal(end, small[:, :, -2:] + 1) and refined is None, "after a pass at the same size the next take goes on from the film")
        names = [vault_mod.sanitize_id(name) for name in ("Storm night", "", "嵐の夜 1", "灯台 1", "灯台")]
        self.assertEqual((names[:2], len(set(names)), [vault_mod.sanitize_id(name) for name in names]), (["Storm_night", "default"], 5, names))


class TestSeedInvariants(unittest.TestCase):
    def test_the_seed_that_was_used_is_reported(self):
        node = seed_node.CraftySeedControl()
        self.assertEqual(node.get_seed(42, "fixed"), {"ui": {"crafty_seed": [42]}, "result": (42,)})
        runs = [node.get_seed(42, "randomize") for _ in range(5)]
        self.assertEqual([r["ui"]["crafty_seed"][0] for r in runs], [r["result"][0] for r in runs])
        self.assertEqual(len({r["result"][0] for r in runs}), 5)
        self.assertLess(max(r["result"][0] for r in runs), 2**53, "the browser must be able to show it exactly")
        same = []
        for _ in range(2):  # as a pack does that seeds Python's generator for its own use
            seed_node.random.seed(1)
            same.append(node.get_seed(42, "randomize")["result"][0])
        self.assertNotEqual(*same)


class TestLLMUrlNormalizationInvariants(unittest.TestCase):
    """Never let blank/relative llm_url hit urllib as '/v1/chat/completions'."""

    def test_valid_and_empty_url_variants(self):
        norm = llm_client.normalize_llm_chat_url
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
            env = llm_client._build_llama_child_env({"server_path": "/opt/llama/llama-server", "cuda_lib_dir": "/opt/cuda"})
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)
        self.assertIn("/opt/cuda", env["PATH"])


class TestBundledWorkflowInvariants(unittest.TestCase):
    """Sterility, link integrity, box layout, and safe defaults across all bundled workflows."""

    def test_all_workflows_sterile_and_valid(self):
        wf_files = sorted((REPO_ROOT / "workflows").rglob("*.json"))
        self.assertGreaterEqual(len(wf_files), 6)
        forbidden = [":\\Users\\", "/Users/", "AppData", "studio.sqlite3"]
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

    def test_the_refmod_maker_has_settings_that_its_nodes_know(self):
        data = json.loads((REPO_ROOT / "workflows" / "03 - Crafty RefMod Maker (Pure Crafty v3.1).json").read_text(encoding="utf-8"))
        saved = next(n for n in data["nodes"] if n["type"] == "MiniMaxH3RefModExtract")["widgets_values"]
        self.assertEqual((saved[1], saved[15], saved[17:]), ("Full Reference", "manual", ["truncate", "separate"]))

    def test_v31_primary_workflow_defaults_and_box_shape(self):
        v31 = REPO_ROOT / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
        self.assertTrue(v31.is_file(), "01 v3.1 workflow missing")
        data = json.loads(v31.read_text(encoding="utf-8"))
        for n in data["nodes"]:
            self.assertEqual(n.get("shape"), 1, f"Node {n['id']} ({n['type']}) should use box shape=1")
        engine = next(n for n in data["nodes"] if n["type"] == "CraftyH3SamplerEngine")
        named = engine["widgets_values_named"]
        self.assertIs(named["pure_clean_finish"], False)
        self.assertEqual(named["spark_mode"], "Auto")
        self.assertIs(named["enable_hires_regen"], False)
        director = next(n for n in data["nodes"] if n["type"] == "CraftyShowrunnerDirector")
        self.assertEqual(director["widgets_values_named"]["mode"], "REF2VA")
        self.assertEqual(director["widgets_values"][1], "REF2VA")


class TestShowrunnerV36Invariants(unittest.TestCase):
    """Regression tests for v3.6.0 Studio, Vision LLM, and RefMod sorting upgrades."""

    def test_refmods_sorted_newest_modified_first_with_dates(self):
        import tempfile

        minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = pathlib.Path(tmp) / "input"
            in_dir.mkdir()
            rm_dir = pathlib.Path(tmp) / "models" / "refmods"
            rm_dir.mkdir(parents=True)
            old_f = rm_dir / "alpha_old.safetensors"
            mid_f = rm_dir / "zeta_mid.safetensors"
            new_f = rm_dir / "beta_new.safetensors"
            for f in (old_f, mid_f, new_f):
                f.write_bytes(b"stub")
            os.utime(old_f, (1700000000, 1700000000))
            os.utime(mid_f, (1750000000, 1750000000))
            os.utime(new_f, (1790000000, 1790000000))

            detailed = minimax_h3.list_available_refmods_detailed(str(in_dir))
            self.assertEqual([d["name"] for d in detailed], ["beta_new", "zeta_mid", "alpha_old"])
            self.assertTrue(all(d["date"] for d in detailed))
            self.assertEqual(minimax_h3.list_available_refmods(str(in_dir)), ["beta_new", "zeta_mid", "alpha_old"])

    def test_default_system_prompt_has_h3_structure_and_upgrades_stale(self):
        for section in (
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "integrated_multimodal_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
        ):
            self.assertIn(section, llm_engine.DEFAULT_SYSTEM_PROMPT)
        self.assertTrue(llm_engine.is_stale_default_system_prompt(""))
        self.assertTrue(
            llm_engine.is_stale_default_system_prompt(
                "Write vivid, concrete, present-tense cinematography: subject appearance, exact pose/action"
            )
        )
        self.assertTrue(
            llm_engine.is_stale_default_system_prompt(
                "STRICT MINIMAX H3 PROMPT STRUCTURE (use these exact sections inside EVERY prompt):"
            )
        )
        self.assertFalse(llm_engine.is_stale_default_system_prompt(llm_engine.DEFAULT_SYSTEM_PROMPT))
        self.assertFalse(llm_engine.is_stale_default_system_prompt("Custom director style prompt written by user."))

    def test_plan_single_take_appends_next_index_without_touching_prior(self):
        fake_resp = json.dumps({
            "title": "Close Push-In",
            "transition": "continue",
            "duration": 6.0,
            "beat_goal": "Reveal subtle smile as ocean breeze catches hair.",
            "prompt": "Subjects: <Image 1> Maya stands on the cliffside.\nSetting: Misty coast.\nAction: Turns gently.\nCamera: Slow push-in.\nLighting & Style: Golden hour 35mm.\nAudio: Ocean surf and footsteps.",
        })
        prior = [{"index": 1, "title": "Opening", "transition": "new", "duration": 6.0, "prompt": "Opening shot."}]
        with mock.patch.object(llm_engine, "_llm_chat", return_value=fake_resp) as m_chat:
            take = llm_engine.plan_single_take(
                llm_url="http://127.0.0.1:8190/v1",
                api_key="",
                model="test-model",
                system_prompt=llm_engine.DEFAULT_SYSTEM_PROMPT,
                scene_brief="Coastal walk at sunset",
                existing_takes=prior,
                cast_items=[],
                refmods=[],
                default_duration=6.0,
                transition="continue",
                direction_note="Push in closer",
            )
        self.assertTrue(m_chat.called)
        self.assertEqual(take["index"], 2)
        self.assertEqual(take["transition"], "continue")
        self.assertEqual(take["status"], "planned")
        self.assertIn("Subjects:", take["prompt"])
        self.assertEqual(len(prior), 1)

    def test_enhance_single_prompt_returns_clean_structured_text(self):
        fake_out = "```text\nSubjects: <Image 1> Maya in dark wool coat.\nSetting: Coastal cliff.\nAction: Walks steadily.\nCamera: 35mm tracking shot.\nLighting & Style: Warm golden hour.\nAudio: Ocean waves and gravel footsteps.\n```"
        with mock.patch.object(llm_engine, "_llm_chat", return_value=fake_out) as m_chat:
            res = llm_engine.enhance_single_prompt(
                llm_url="http://127.0.0.1:8190/v1",
                api_key="",
                model="test-model",
                draft_prompt="maya walking on cliff at sunset",
                cast_items=[],
                refmods=[],
                duration=6.0,
                mode="REF2VA",
            )
        self.assertTrue(m_chat.called)
        self.assertFalse(res.startswith("```"))
        self.assertIn("Subjects:", res)
        self.assertIn("Audio:", res)

    def test_safe_vae_decode_for_vl_tiles_and_caps_refmod_preview(self):
        minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")
        tiled_calls = []
        untiled_calls = []

        class _FakeVae:
            def decode_tiled(self, samples, **kwargs):
                tiled_calls.append((tuple(samples.shape), kwargs))
                t = max(1, int(samples.shape[2]) * 4)
                h = int(samples.shape[3]) * 16
                w = int(samples.shape[4]) * 16
                return torch.zeros((1, t, h, w, 3), dtype=torch.float32)

            def decode(self, samples):
                untiled_calls.append(tuple(samples.shape))
                return torch.zeros((1, 1, int(samples.shape[3]) * 16, int(samples.shape[4]) * 16, 3), dtype=torch.float32)

        # Long stacked/video RefMod (lt=16, 1088p latent 68x120) MUST slice + tile + cap to <=512px & <=4 frames
        big_z = torch.zeros((1, 24, 16, 68, 120), dtype=torch.float32)
        out = minimax_h3._safe_vae_decode_for_vl(_FakeVae(), big_z, max_frames=4, max_short_edge=512)
        self.assertEqual(len(untiled_calls), 0, "Large RefMod must never call untiled vae.decode()!")
        self.assertEqual(len(tiled_calls), 4)
        self.assertTrue(all(sh[2] == 1 for sh, _ in tiled_calls))
        self.assertEqual(int(out.shape[0]), 4)
        self.assertLessEqual(min(int(out.shape[1]), int(out.shape[2])), 512)

    def test_platos_key_discovers_shared_extra_model_paths_clip_projections(self):
        import tempfile

        te_mod = importlib.import_module(f"{_PKG_NAME}.nodes.text_encoder_node")
        with tempfile.TemporaryDirectory() as tmp:
            install_models = pathlib.Path(tmp) / "install_models"
            shared_models = pathlib.Path(tmp) / "shared_models"
            (install_models / "clip_projections").mkdir(parents=True)
            (shared_models / "text_encoders").mkdir(parents=True)
            shared_cp = shared_models / "clip_projections"
            shared_cp.mkdir(parents=True)
            pk_file = shared_cp / "minimax_h3_32b_pk_lora_vision_qwen3.5_9b.safetensors"
            pk_file.write_bytes(b"stub")

            fp = types.ModuleType("folder_paths")
            fp.models_dir = str(install_models)
            fp.base_path = tmp
            fp.folder_names_and_paths = {
                "clip_projections": ([str(install_models / "clip_projections")], {".safetensors"}),
                "text_encoders": ([str(shared_models / "text_encoders")], {".safetensors"}),
            }
            fp.get_folder_paths = lambda k: list(fp.folder_names_and_paths.get(k, ([], set()))[0])
            fp.get_filename_list = lambda k: []
            fp.get_full_path = lambda k, name: None
            fp.add_model_folder_path = lambda k, p, is_default=False: fp.folder_names_and_paths.setdefault(k, ([], set()))[0].append(p)

            with mock.patch.dict(sys.modules, {"folder_paths": fp}):
                listed = te_mod._list_clip_projections()
                self.assertIn(pk_file.name, listed)
                found, _searched = te_mod._find_clip_projection_file(pk_file.name)
                self.assertEqual(found, str(pk_file.resolve()))

    def test_smart_ref_filter_prunes_and_remaps_tags_without_collision(self):
        minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")
        cast = [
            {"type": "image", "filename": "a.png", "enabled": True},
            {"type": "image", "filename": "b.png", "enabled": True},
            {"type": "image", "filename": "c.png", "enabled": True},
            {"type": "image", "filename": "d.png", "enabled": True},
        ]
        rms = [
            {"slot": 1, "name": "rm_one", "label": "One", "enabled": True, "inside": {"picture": 2}},
            {"slot": 2, "name": "rm_two", "label": "Two", "enabled": True, "inside": {"picture": 3, "audio": 1}},
        ]
        prompt = (
            "subject_definitions:\n"
            "<Subject 1> is from <Picture 2> and <Picture 7-9>.\n"
            "<Subject 2> is from <Picture 4>.\n"
            "detailed_description:\n[Shot 1] <Picture 2> greets <Picture 4>."
        )
        remapped, kept_cast, kept_rm, msg = minimax_h3.filter_and_remap_refs_for_prompt(prompt, cast, rms)
        self.assertEqual([c["filename"] for c in kept_cast], ["b.png", "d.png"])
        self.assertEqual([r["name"] for r in kept_rm], ["rm_two"])
        self.assertIn("<Subject 1> is from <Picture 1> and <Picture 3-5>.\n<Subject 2> is from <Picture 2>.", remapped)
        self.assertIn("[Shot 1] <Picture 1> greets <Picture 2>.", remapped)
        self.assertIn("3 of 6 references", msg)

        # Casual prompt citing ZERO tags MUST keep all refs untouched!
        casual = "A woman smiles and walks toward the window."
        rem2, kept2, kept_rm2, msg2 = minimax_h3.filter_and_remap_refs_for_prompt(casual, cast, rms)
        self.assertEqual(len(kept2), 4)
        self.assertEqual(len(kept_rm2), 2)
        self.assertEqual(msg2, "")

    def test_a_refmod_tag_brings_only_the_refmod_it_names(self):
        """Older scenes say <RefMod 1:Name>. It becomes the numbers of what is inside. Its own number moved, so the name decides."""
        send = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3").filter_and_remap_refs_for_prompt
        mods = [
            {"slot": 1, "name": "coat.safetensors", "label": "Coat", "enabled": False, "inside": {"picture": 5}},
            {"slot": 2, "name": "lamp.safetensors", "label": "Lamp", "enabled": True, "inside": {"picture": 2}},
            {"slot": 3, "name": "sub/squall.safetensors", "label": "Squall light", "enabled": True, "inside": {"picture": 1, "video": 1}},
        ]
        for prompt, name, sent in (
            ("Rain. <RefMod 2:Squall light>", "sub/squall.safetensors", "<Picture 1> and <Video 1>"),
            ("Rain. <RefMod 3:Squall light>", "sub/squall.safetensors", "<Picture 1> and <Video 1>"),  # from before one was off
            ("Rain. <RefMod:squall>", "sub/squall.safetensors", "<Picture 1> and <Video 1>"),
            ("Dusk. <RefMod 1:Lamp>", "lamp.safetensors", "<Picture 1-2>"),
            ("Dusk. <RefMod 1:renamed since>", "lamp.safetensors", "<Picture 1-2>"),  # only the number is left to go by
            ("Dusk. <RefMod 2>", "sub/squall.safetensors", "<Picture 1> and <Video 1>"),
        ):
            with self.subTest(prompt=prompt):
                remapped, _cast, kept, _msg = send(prompt, [], mods)
                self.assertEqual([m["name"] for m in kept], [name])
                self.assertIn(sent, remapped)
        # One that is switched off never pulls in another one that now has its number.
        remapped, _cast, kept, _msg = send("<RefMod 1:Coat> <RefMod 3:Squall light>", [], mods)
        self.assertEqual(([m["label"] for m in kept], remapped), (["Squall light"], "Coat <Picture 1> and <Video 1>"))
        # Two of the same name: the number tells them apart.
        twins = [{"name": "coat", "strength": strength, "inside": {"picture": 1}} for strength in (0.4, 0.9)]
        self.assertEqual([m["strength"] for m in send("<RefMod 2:coat>", [], twins)[2]], [0.9])

    def test_cast_tags_are_written_the_way_h3_reads_them(self):
        """People and language models put names into tags: <Picture 1:Keeper>."""
        minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")
        cast = [{"type": t, "filename": f"{t}{i}", "enabled": True} for t in ("image", "video", "audio") for i in (1, 2)]
        for prompt, sent, files in (
            ("<Picture 2:Light> sweeps", "<Picture 1> sweeps", ["image2"]),
            ("< image 2 > and <VIDEO 2 : the storm>", "<Picture 1> and <Video 1>", ["image2", "video2"]),
            ("<audio 1>, <video>", "<Audio 1>, <Video 1>", ["video1", "audio1"]),
            ("<Audio: waves on rocks>", "<Audio: waves on rocks>", [c["filename"] for c in cast]),  # describes a sound
            ("<Picture 1: she turns to <Picture 2>", "<Picture 1: she turns to <Picture 1>", ["image2"]),  # not closed: the text stays
        ):
            with self.subTest(prompt):
                got, kept, _, _ = minimax_h3.filter_and_remap_refs_for_prompt(prompt, cast, [])
                self.assertEqual((got, [c["filename"] for c in kept]), (sent, files))
                if "turns" not in prompt:
                    self.assertNotRegex(minimax_h3.tidy_tags(prompt, cast, []), r"<\s|\d\s*:|\s>|<[a-z]")

        # The first frame of a chain comes after them, and H3 is told what to take from it
        form = "subject_definitions:\n<Subject 1> is Maya.\n\nretention_analysis:\n<Subject 1> (appears in [Shot 1]): all.\n\ndetailed_description:\n[Shot 1] Rain."
        self.assertRegex(minimax_h3._looks_like(form, 3), (
            r"(?s)^subject_definitions:\n<Subject 1> is Maya\.\n<Subject 2> is the look of [^\n]*<Picture 3>[^\n]*\n\nretention_analysis:\n"
            r"<Subject 1> \(appears in \[Shot 1\]\): all\.\n<Subject 2> \(appears in \[Shot 1\]\): fully_preserved - [^\n]*<Picture 3>[^\n]*\n\ndetailed_description:"
        ))
        self.assertRegex(minimax_h3._looks_like("Rain.", 3), r"^Keep the faces[^\n]*<Picture 3>[^\n]*\n\nRain\.$")

    def test_a_fourth_video_or_sound_is_left_out_and_not_opened_as_a_picture(self):
        minimax_h3 = importlib.import_module(f"{_PKG_NAME}.adapters.minimax_h3")
        cast = [{"type": t, "filename": f"{t}{i}", "cap_short_edge": 512} for t in ("video", "audio") for i in range(1, 5)]
        cast += [{"type": "image", "filename": f"image{i}", "cap_short_edge": 512} for i in range(1, 11)]
        with (
            mock.patch.object(minimax_h3, "_resolve_input_file", side_effect=lambda name: name),
            mock.patch.object(minimax_h3.os.path, "isfile", return_value=True),
            mock.patch.object(minimax_h3, "_load_video_and_audio", side_effect=lambda path, max_frames, fit: (path, f"sound of {path}" if path == "video2" else None)),
            mock.patch.object(minimax_h3, "_load_audio_file", side_effect=lambda path: path),
            mock.patch.object(minimax_h3, "_load_image_tensor", side_effect=lambda path, max_short_edge: (path, max_short_edge)),
        ):
            pictures, videos, video_sounds, sounds, native = minimax_h3._load_cast(cast, frame_count=124, h3=None)
        self.assertEqual([native.get(("audio", n)) for n in (1, 2, 3, 4)], [2, 3, 4, None], "the sound of video 2 is <Audio 1> to H3")
        self.assertEqual(videos, {"ref_video_1": "video1", "ref_video_2": "video2", "ref_video_3": "video3"})
        self.assertEqual(video_sounds, {"ref_video_audio_2": "sound of video2"})
        self.assertEqual(sounds, {"ref_audio_1": "audio1", "ref_audio_2": "audio2", "ref_audio_3": "audio3"})
        self.assertEqual(pictures, {f"ref_image_{i}": (f"image{i}", 512) for i in range(1, 10)})

    def test_rewrite_single_take_updates_only_target_take(self):
        fake_resp = json.dumps({
            "title": "Steady Table Pose",
            "beat_goal": "Keep hands relaxed on table while delivering line cleanly.",
            "prompt": "subject_definitions:\n<Subject 1> is Maya.\ndetailed_description:\n[Shot 1] Hands rest calmly on the wooden table.\noverall_soundscape:\nQuiet room.\nnon_diegetic_music:\nN/A",
        })
        takes = [
            {"index": 1, "title": "Opening", "transition": "new", "duration": 6.0, "prompt": "Take 1 prompt.", "frames": []},
            {"index": 2, "title": "Bad Hands", "transition": "continue", "duration": 6.0, "prompt": "Take 2 broken prompt.", "frames": []},
        ]
        with mock.patch.object(llm_engine, "_llm_chat", return_value=fake_resp) as m_chat:
            res = llm_engine.rewrite_single_take(
                llm_url="http://127.0.0.1:8190/v1",
                api_key="",
                model="test-model",
                system_prompt=llm_engine.DEFAULT_SYSTEM_PROMPT,
                scene_brief="Cafe talk",
                existing_takes=takes,
                target_index=2,
                user_feedback="Hands are mangling, keep hands flat on table.",
            )
        self.assertTrue(m_chat.called)
        self.assertEqual(res["title"], "Steady Table Pose")
        self.assertIn("detailed_description:", res["prompt"])
        self.assertEqual(takes[0]["prompt"], "Take 1 prompt.")

    def test_compiler_honors_engine_overrides_and_cap_short_edge(self):
        compiler_mod = importlib.import_module(f"{_PKG_NAME}.compiler")
        wf_path = REPO_ROOT / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json"
        fake_oi = {
            "CraftyShowrunnerDirector": {"input": {"required": {"mode": [["REF2VA"]], "prompt": ["STRING"], "duration": ["FLOAT"], "width": ["INT"], "height": ["INT"], "state_json": ["STRING"]}}},
            "CraftyH3SamplerEngine": {"input": {"required": {"enable_hires_regen": ["BOOLEAN"], "regen_target": [["Original", "1080p", "2K"]], "steps": ["INT"]}}},
            "CraftySeedControl": {"input": {"required": {"seed": ["INT"], "mode": [["fixed", "randomize"]]}}},
            "CraftyVideoCombine": {"output_node": True, "input": {"required": {"filename_prefix": ["STRING"], "save_first_frame": ["BOOLEAN"], "save_last_frame": ["BOOLEAN"]}}},
        }
        api, meta = compiler_mod.build_director_take_prompt(
            str(wf_path),
            fake_oi,
            scene_id="test_regen",
            take_index=1,
            retry_index=0,
            prompt_text="Test prompt",
            duration=6.0,
            seed=123,
            cast_items=[{"type": "image", "filename": "hero.png", "label": "Hero", "cap_short_edge": 768, "enabled": True}],
            engine_overrides={"enable_hires_regen": True, "regen_target": "1080p", "steps": 6, "small_first_steps": 3},
            smart_ref_filter=True,
        )
        eng = next(v for v in api.values() if v["class_type"] == "CraftyH3SamplerEngine")
        self.assertIs(eng["inputs"]["enable_hires_regen"], True)
        self.assertEqual(eng["inputs"]["regen_target"], "1080p")
        self.assertEqual((eng["inputs"]["steps"], eng["inputs"]["small_first_steps"]), (6, 3))
        self.assertEqual(meta["hires_regen"], "1080p")
        dir_node = next(v for v in api.values() if v["class_type"] == "CraftyShowrunnerDirector")
        st = json.loads(dir_node["inputs"]["state_json"])
        self.assertEqual(st["cast_items"][0]["cap_short_edge"], 768)
        self.assertIs(st["smart_ref_filter"], True)

        # In a workflow from before the newest setting, the empty value of the panel is in its place. ComfyUI would refuse the take.
        info = {"input": sampler_engine.CraftyH3SamplerEngine.INPUT_TYPES()}
        names = [name for name, _spec, is_widget in compiler_mod._widget_specs(info) if is_widget]
        old = compiler_mod._extract_node_widgets({"widgets_values": [*range(len(names) - 1), ""]}, info)
        self.assertEqual(old, dict(zip(names[:-1], range(len(names)))))

        # Pictures to start with come from the same workflow: the engine hands its pictures to Save Image, and no video is saved.
        api, meta = compiler_mod.build_director_take_prompt(
            str(wf_path), fake_oi, scene_id="s", take_index=2, retry_index=0, prompt_text="She looks up.", duration=1.0, opening="a.png", stills=4,
        )
        engine = next(k for k, v in api.items() if v["class_type"] == "CraftyH3SamplerEngine")
        director = next(v for v in api.values() if v["class_type"] == "CraftyShowrunnerDirector")["inputs"]
        self.assertEqual(api[meta["combine_node"]]["inputs"], {"images": [engine, 0], "filename_prefix": "Crafty/Showrunner/s/Stills/Take02"})
        self.assertNotIn("CraftyVideoCombine", [v["class_type"] for v in api.values()])
        self.assertEqual((json.loads(director["state_json"])["stills"], "opening" in director["state_json"]), (4, False))
        self.assertRegex(director["prompt"], "single still frame.*\n\nShe looks up")

        # The faces of a finished take: that goes in, with the loaders of the workflow, and what saves a take saves this too.
        cast = [{"type": kind, "filename": f"{name}.x", "label": name} for kind, name in (("image", "Mara"), ("image", "Tom"), ("video", "Mara walks"))]
        api, meta = compiler_mod.build_director_take_prompt(
            str(wf_path), {**fake_oi, "CraftyFacePass": {"input": {"required": {"steps": ["INT", {"default": 8}]}}}}, scene_id="s", take_index=2, retry_index=0,
            prompt_text="<Picture 1> <Video 1>", duration=6.0, seed=5, cast_items=cast, faces={"film": "Crafty/a.mp4 [output]", "before": ""},
        )
        self.assertEqual({v["class_type"] for v in api.values()}, {"CraftyMediaLoader", "CraftyFacePass", "CraftyVideoCombine"}, "nothing is shot")
        faces, save = api["crafty_faces"]["inputs"], api[meta["combine_node"]]["inputs"]
        self.assertEqual((api[faces["images"][0]]["inputs"], json.loads(faces["people"])), ({"video_path": "Crafty/a.mp4"}, [{"label": "Mara", "filename": "Mara.x"}]))
        self.assertEqual((faces["steps"], faces["seed"], "before" in faces, json.loads(faces["engine_settings"])["steps"]), (8, 5, False, 8))
        self.assertEqual((save["images"], "audio" in save, save["filename_prefix"]), (["crafty_faces", 0], False, "Crafty/Showrunner/s/Take02_faces"))

    def test_a_take_gets_its_own_loras_and_nothing_else_from_the_canvas(self):
        compiler_mod = importlib.import_module(f"{_PKG_NAME}.compiler")
        names = ["None", "film.safetensors", "sub\\coat.safetensors", *(f"{i}.safetensors" for i in range(9))]
        info = {"CraftyLoraStacker": {"input": {"required": {"lora_1": [names]}}}, "CraftyVideoCombine": {"output_node": True}, "PreviewImage": {"output_node": True}}
        api = {
            "1": {"class_type": "CraftyShowrunnerDirector", "inputs": {"state_json": "{}"}},
            "2": {"class_type": "CraftyLoraStacker", "inputs": {"lora_1": "film.safetensors", "strength_1": 0.7, "enabled_1": True}},
            "3": {"class_type": "CraftyVideoCombine", "inputs": {"images": ["1", 0], "x": ["2", 0]}},
            "4": {"class_type": "LoadImage", "inputs": {"image": "something else.png"}},
            "5": {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}},
        }

        def compile_with(workflow, loras):
            with tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "api.json"
                path.write_text(json.dumps(workflow), encoding="utf-8")
                got, meta = compiler_mod.build_director_take_prompt(
                    str(path), info, scene_id="s", take_index=1, retry_index=0, prompt_text="p", duration=6.0, loras=loras, overlap_anchor="guide"
                )
            return got, [(lora["name"], lora["strength"]) for lora in meta["loras"]]

        got, used = compile_with(api, None)
        self.assertEqual((sorted(got), used), (["1", "2", "3"], [("film.safetensors", 0.7)]), "another preview on the canvas is not part of the take")
        self.assertEqual(json.loads(got["1"]["inputs"]["state_json"])["continuity"]["anchor"], "guide")
        lora = lambda name, strength=1.0, enabled=True: {"name": name, "strength": strength, "enabled": enabled}  # noqa: E731
        got, used = compile_with(api, [lora("film.safetensors", 0.7, False), lora("sub/coat.safetensors", 0.4)])
        self.assertEqual(used, [("sub/coat.safetensors", 0.4)])
        self.assertEqual([got["2"]["inputs"][f"lora_{i}"] for i in (1, 2, 6)], ["sub\\coat.safetensors", "None", "None"])
        for loras, why in (([lora("gone.safetensors")], "gone.safetensors is not in"), ([lora(f"{i}.safetensors") for i in range(8)], "Switch 2 of them off")):
            with self.assertRaisesRegex(ValueError, why):
                compile_with(api, loras)
        plain = {**api, "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "film.safetensors", "strength_model": 0.7}}}
        self.assertEqual(compile_with(plain, [lora("film.safetensors", 0.7, False)])[0]["2"]["inputs"]["strength_model"], 0)
        with self.assertRaisesRegex(ValueError, "no Crafty LoRA Stacker"):
            compile_with(plain, [lora("0.safetensors")])

    def test_the_studio_reads_a_saved_workflow_like_the_canvas(self):
        parts = importlib.import_module(f"{_PKG_NAME}.compiler").workflow_parts(json.loads(
            (REPO_ROOT / "workflows" / "01 - Crafty H3 Video (Pure Crafty v3.1).json").read_text(encoding="utf-8")))
        self.assertEqual((parts["loras"], parts["takes_loras"], parts["canvas"], parts["platos_key"], len(parts["files"])), ([], True, (1376, 768), True, 6), parts)
        self.assertEqual((parts["engine"]["steps"], parts["engine"]["sampler_name"]), (8, "euler"))

    def test_switched_off_refmods_do_not_use_up_the_eight_places(self):
        compiler_mod = importlib.import_module(f"{_PKG_NAME}.compiler")
        mods = [{"name": f"mod{i}", "label": f"Mod {i}", "enabled": i not in (1, 4), "inside": {"picture": i}} for i in range(1, 12)]
        api = {"1": {"class_type": "CraftyShowrunnerDirector", "inputs": {"state_json": "{}"}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "api.json"
            path.write_text(json.dumps(api), encoding="utf-8")
            api, _meta = compiler_mod.build_director_take_prompt(
                str(path), {}, scene_id="s", take_index=1, retry_index=0, prompt_text="<Picture 1-2>", duration=6.0, refmods=mods
            )
        inputs = api["1"]["inputs"]
        sent = [(m["slot"], m["name"], m["inside"]["picture"]) for m in json.loads(inputs["state_json"])["refmods"] if m["enabled"]]
        self.assertEqual(sent, [(slot, f"mod{i}", i) for slot, i in enumerate((2, 3, 5, 6, 7, 8, 9, 10), 1)])
        self.assertEqual(inputs["prompt"], "<Picture 1-2>")
        # The Director of the older workflows counts RefMods apart
        self.assertEqual(compiler_mod._refmods_by_slot("<Picture 1> meets <Picture 2-3> and <Picture 5>", [{"filename": "a.png"}], mods), "<Picture 1> meets <RefMod 1:Mod 2> and <RefMod 2:Mod 3>")

    def test_keep_models_in_ram_defaults_off_for_low_ram_safety(self):
        sr_mod = importlib.import_module(f"{_PKG_NAME}.server_routes")
        src = (REPO_ROOT / "orchestrator.py").read_text(encoding="utf-8")
        self.assertIn('keep_models_in_ram = bool(scene.get("keep_models_in_ram", False))', src)
        self.assertIn('json={"unload_models": True, "free_memory": not keep_in_ram}', src, "free_memory is what drops the models from RAM")
        self.assertTrue(hasattr(sr_mod, "handle_rewrite_take"))


if __name__ == "__main__":
    unittest.main()
