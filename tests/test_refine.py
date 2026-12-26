"""Offline unit & media tests for Crafty Refine (float32 kernels, 10-bit I/O, bypass, passthrough)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "crafty_refine_test_pkg"
if PKG_NAME not in sys.modules:
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(ROOT)]
    sys.modules[PKG_NAME] = pkg

kernels = importlib.import_module(f"{PKG_NAME}.nodes.refine_kernels")
refine_nodes = importlib.import_module(f"{PKG_NAME}.nodes.refine_nodes")
ref_norm = importlib.import_module(f"{PKG_NAME}.nodes.ref_normalizer")
video_combine = importlib.import_module(f"{PKG_NAME}.nodes.video_combine")
stream_rife = importlib.import_module(f"{PKG_NAME}.nodes.stream_rife")
face_pass = importlib.import_module(f"{PKG_NAME}.nodes.face_pass")


def _media(path, *args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args, path], check=True)


class _Blend:
    """Stands in for RIFE: a picture between two others is a mix of them."""

    pad_align = 1

    def memory_used_forward(self, *_):
        return 0

    def extract_features(self, picture):
        return picture

    def __call__(self, a, b, timestep, cache=None):
        return a * (1 - timestep) + b * timestep


def _smooth(path, folder, fps=60.0, cancelled=lambda: None, **options):
    """CraftyStreamRIFE on a file, without ComfyUI. Returns the new file."""
    model = types.SimpleNamespace(model=_Blend(), load_device="cpu", model_dtype=lambda: torch.float32)
    nothing = lambda *_, **__: None  # noqa: E731
    memory = types.SimpleNamespace(
        load_models_gpu=nothing, soft_empty_cache=nothing, get_free_memory=lambda _: 1, throw_exception_if_processing_interrupted=cancelled,
    )
    bar = types.SimpleNamespace(utils=types.SimpleNamespace(ProgressBar=lambda _: types.SimpleNamespace(update=nothing)))
    folders = types.SimpleNamespace(
        get_output_directory=lambda: folder, get_input_directory=lambda: folder,
        get_save_image_path=lambda name, out, *_: (out, name, 1, "", name),
    )
    with patch.multiple(stream_rife, model_management=memory, comfy=bar, folder_paths=folders), patch.dict(sys.modules, folder_paths=folders), \
            patch.object(stream_rife, "_pick_encoder", return_value=("libx264", 8, "")), contextlib.redirect_stdout(io.StringIO()):
        return stream_rife.CraftyStreamRIFE().stream_interpolate(
            model, "Target FPS (Exact · e.g. 60fps)", fps, 2, "H.264", 10, "smooth", True, "off (full frame)", False,
            direct_video_path=path, **options,
        )["result"][0]


class TestCraftyRefine(unittest.TestCase):
    def test_flat_field_reduces_vignette_and_stays_float32(self):
        # Synthetic clip with a smooth radial vignette bias
        t, h, w = 8, 64, 64
        yy = torch.linspace(-1, 1, h).view(1, h, 1, 1)
        xx = torch.linspace(-1, 1, w).view(1, 1, w, 1)
        vig = (1.0 - 0.35 * (xx * xx + yy * yy) * 0.5).clamp(0.4, 1.0)
        imgs = (torch.full((t, h, w, 3), 0.6, dtype=torch.float32) * vig).contiguous()

        # Strength 0 -> exact no-op
        noop = kernels.apply_flat_field_float32(imgs, strength=0.0)
        self.assertTrue(torch.equal(noop, imgs))

        # Active flat-field flattens spatial variance cleanly while staying float32 in [0, 1]
        fixed = kernels.apply_flat_field_float32(imgs, strength=0.8, blur_radius=24)
        self.assertEqual(fixed.dtype, torch.float32)
        self.assertGreaterEqual(float(fixed.min()), 0.0)
        self.assertLessEqual(float(fixed.max()), 1.0)
        self.assertLess(float(fixed.std()), float(imgs.std()) * 0.5)

    def test_flat_field_fft_weave_notch_float32(self):
        # Synthetic clip with an off-axis periodic diagonal weave pattern (period ~8px)
        t, h, w = 4, 128, 128
        yy = torch.arange(h, dtype=torch.float32).view(1, h, 1, 1)
        xx = torch.arange(w, dtype=torch.float32).view(1, 1, w, 1)
        weave = 0.09 * torch.sin(2.0 * 3.14159265 * (xx / 8.0 + yy / 8.0))
        imgs = (torch.full((t, h, w, 3), 0.5, dtype=torch.float32) + weave).clamp(0.0, 1.0).contiguous()

        cleaned = kernels.apply_flat_field_float32(
            imgs, strength=1.0, mode="Fine Weave FFT", detail_preserve=0.25
        )
        self.assertEqual(cleaned.dtype, torch.float32)
        self.assertGreaterEqual(float(cleaned.min()), 0.0)
        self.assertLessEqual(float(cleaned.max()), 1.0)
        self.assertLess(float(cleaned.std()), float(imgs.std()) * 0.5)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple GPU required")
    def test_flat_field_mps_matches_cpu(self):
        # Odd dimensions trigger fractional area pooling. Five frames also
        # exercise the last partial chunk and sub-8-bit brightness differences.
        for h, w in ((96, 128), (173, 257)):
            y = torch.arange(h)[:, None]
            x = torch.arange(w)[None, :]
            pattern = 0.6 + 0.09 * torch.sin(2 * torch.pi * (x / 8 + y / 8))
            field = pattern - 0.15 * ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2)
            rgb = field[None, :, :, None] + torch.arange(5)[:, None, None, None] / 1023
            frames = rgb.expand(-1, -1, -1, 3).contiguous()
            device_frames = frames.to("mps")
            for mode in ("Guided", "Fine Weave FFT", "Hybrid Mesh"):
                with self.subTest(mode=mode, shape=(h, w)):
                    settings = dict(mode=mode, strength=0.85, chunk_size=2)
                    cpu = kernels.apply_flat_field_float32(frames, **settings)
                    result = kernels.apply_flat_field_float32(device_frames, **settings)
                    self.assertEqual(result.device.type, "mps")
                    torch.testing.assert_close(result.cpu(), cpu, rtol=0, atol=5e-5)
            self.assertTrue(torch.equal(device_frames.cpu(), frames))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple GPU required")
    def test_mps_deflicker_fractional_cut_thumbnails(self):
        levels = torch.tensor([0.12, 0.15, 0.13, 0.87, 0.85, 0.88])
        frames = levels.view(-1, 1, 1, 1).expand(-1, 173, 257, 3).contiguous()
        cpu, count = kernels.apply_temporal_deflicker_float32(frames)
        result, cuts = kernels.apply_temporal_deflicker_float32(frames.to("mps"))
        self.assertEqual(cuts, count)
        self.assertEqual(cuts, 1)
        self.assertEqual(result.device.type, "mps")
        torch.testing.assert_close(result.cpu(), cpu, rtol=0, atol=5e-5)

    def test_temporal_deflicker_smooths_flicker_and_preserves_hard_cuts(self):
        # 12 frames: scene A (frames 0-5) flickering around 0.40, hard cut at frame 6 to bright scene B (0.85)
        h, w = 32, 32
        vals_a = [0.36, 0.44, 0.37, 0.43, 0.38, 0.42]
        vals_b = [0.85, 0.85, 0.85, 0.85, 0.85, 0.85]
        frames = [torch.full((h, w, 3), v, dtype=torch.float32) for v in (vals_a + vals_b)]
        imgs = torch.stack(frames, dim=0)

        out, cuts = kernels.apply_temporal_deflicker_float32(imgs, strength=0.85, window=5, cut_threshold=0.20)
        self.assertEqual(cuts, 1, "Should detect exact 1 hard cut between scene A and scene B")
        self.assertEqual(out.dtype, torch.float32)

        # Scene A temporal std should drop substantially
        orig_a_std = float(imgs[:6].mean(dim=(1, 2, 3)).std())
        new_a_std = float(out[:6].mean(dim=(1, 2, 3)).std())
        self.assertLess(new_a_std, orig_a_std * 0.5)

        # Scene B brightness should remain untouched (no bleed across the hard cut!)
        b_mean = float(out[6:].mean())
        self.assertAlmostEqual(b_mean, 0.85, places=2)

    def test_deflicker_sees_a_cut_between_two_scenes_in_the_same_light(self):
        shots = [torch.rand(1, 6, 8, 3, generator=torch.Generator().manual_seed(i)).repeat_interleave(12, 1).repeat_interleave(12, 2) for i in (1, 2)]
        clip = torch.cat([(shots[0] * 0.3).expand(8, -1, -1, -1), (shots[1] * 0.4).expand(8, -1, -1, -1)])
        out, cuts = kernels.apply_temporal_deflicker_float32(clip, strength=1.0)
        self.assertEqual(cuts, 1)
        torch.testing.assert_close(out, clip)  # neither scene flickers, so there is nothing to do
        flash = clip[:8].clone()
        flash[3] *= 1.8
        self.assertEqual(kernels.apply_temporal_deflicker_float32(flash)[1], 0, "a brighter picture is not a cut")

    def test_finish_noop_and_deterministic_grain(self):
        imgs = torch.linspace(0.1, 0.9, 4 * 32 * 32 * 3).reshape(4, 32, 32, 3)
        noop = kernels.apply_finish_float32(imgs, sharpen=0.0, exposure_ev=0.0, contrast=1.0, saturation=1.0, film_grain=0.0)
        self.assertTrue(torch.equal(noop, imgs))

        a = kernels.apply_finish_float32(imgs, sharpen=0.3, exposure_ev=0.1, contrast=1.05, saturation=1.1, film_grain=0.04, grain_seed=123)
        b = kernels.apply_finish_float32(imgs, sharpen=0.3, exposure_ev=0.1, contrast=1.05, saturation=1.1, film_grain=0.04, grain_seed=123)
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(torch.allclose(a, b))
        self.assertGreaterEqual(float(a.min()), 0.0)
        self.assertLessEqual(float(a.max()), 1.0)

    def test_refine_desk_bypass_and_float32_chain(self):
        desk = refine_nodes.CraftyRefineDesk()
        imgs = torch.rand(6, 64, 96, 3, dtype=torch.float32)
        aud = {"waveform": torch.zeros(1, 2, 8000), "sample_rate": 32000}

        # All stages OFF -> 0.000s bypass
        out_img, out_aud, out_fps, st_path, rep = desk.refine(images=imgs, fps=24.0, audio=aud)
        self.assertTrue(torch.allclose(out_img, imgs))
        self.assertIs(out_aud, aud)
        self.assertEqual(out_fps, 24.0)
        self.assertEqual(st_path, "")
        self.assertIn("Bypass", rep)

        # Active float32 Repair + Stabilise + Lanczos 1.5x + Finish
        out2, out_aud2, out_fps2, st_path2, rep2 = desk.refine(
            images=imgs,
            fps=24.0,
            enable_flat_field=True,
            enable_deflicker=True,
            upscaler="Lanczos",
            upscale_factor=1.5,
            enable_finish=True,
            sharpen=0.2,
            film_grain=0.02,
            audio=aud,
        )
        self.assertEqual(tuple(out2.shape), (6, 96, 144, 3))
        self.assertEqual(out2.dtype, torch.float32)
        self.assertIs(out_aud2, aud)
        self.assertEqual(out_fps2, 24.0)
        self.assertEqual(st_path2, "")
        for tok in ("FlatField", "Deflicker", "BicubicAA", "Finish"):
            self.assertIn(tok, rep2)

    def test_refine_workflow_positional_settings_match_named(self):
        compiler = importlib.import_module(f"{PKG_NAME}.compiler")
        path = next((ROOT / "workflows").glob("02 - Crafty Refine*.json"))
        graph = json.loads(path.read_text(encoding="utf-8"))
        node = next(n for n in graph["nodes"] if n["type"] == "CraftyRefineDesk")
        expected = node.pop("widgets_values_named")
        info = {"input": refine_nodes.CraftyRefineDesk.INPUT_TYPES()}
        self.assertEqual(compiler._extract_node_widgets(node, info), expected)
        self.assertEqual(node["widgets_values"][list(expected).index("seed") + 1], "fixed")
        self.assertFalse(expected["rtx_denoise"] or expected["rtx_deblur"] or expected["flat_field_preview"])

    def test_invoke_binds_stream_instance_and_v3_class(self):
        class Stream:
            FUNCTION = "execute"

            def execute(self, samples):
                return {"result": (samples,)}

        class Conditioner:
            @classmethod
            def execute(cls, images):
                return types.SimpleNamespace(result=(images,))

        with patch.object(refine_nodes, "_resolve_node", side_effect=[Stream, Conditioner]):
            self.assertEqual(refine_nodes._invoke_node("CraftyStreamVSRDecode", samples=1), (1,))
            self.assertEqual(refine_nodes._invoke_node("RelayVSRConditioning", images=2), (2,))

    def test_rtx_stack_passes_frames_directly_and_keeps_audio(self):
        desk = refine_nodes.CraftyRefineDesk()
        frames = torch.zeros(3, 16, 32, 3)
        audio = {"sample_rate": 32000}
        calls = []

        def effect(name, **kwargs):
            self.assertEqual(name, "RTXVideoSuperResolution")
            self.assertEqual(kwargs["image_encoding"], "10-bit RGB (RGB10A2)")
            self.assertAlmostEqual(kwargs["images"][0, 0, 0, 0].item(), 0.1 * len(calls))
            factor = kwargs["resize_type"]["scale"]
            calls.append((kwargs["quality"], factor, kwargs["strength"]))
            return (kwargs["images"].repeat_interleave(int(factor), 1).repeat_interleave(int(factor), 2) + 0.1,)

        with patch.object(refine_nodes, "_resolve_node", return_value=object()), \
                patch.object(refine_nodes, "_invoke_node", side_effect=effect), \
                patch.object(video_combine.CraftyVideoCombine, "combine", side_effect=AssertionError("intermediate")):
            result = desk.refine(frames, fps=25, audio=audio, upscaler="RTX VSR (10-bit)", upscale_factor=2,
                                 rtx_quality="DEBLUR_HIGH", rtx_denoise=0.2, rtx_deblur=0.15)
            stack = [("DENOISE_ULTRA", 1, 0.2), ("DEBLUR_ULTRA", 1, 0.15), ("HIGHBITRATE_ULTRA", 2, 0.85)]
            self.assertEqual(calls, stack, "the first frame goes ahead and shows the size")
            self.assertEqual(result[0].shape, (3, 32, 64, 3))
            calls.clear()
            torch.testing.assert_close(result[0] + 0, torch.full((3, 32, 64, 3), 0.3))
            self.assertEqual(calls, stack)
            self.assertIs(result[1], audio)
            self.assertEqual(result[2:4], (25, ""))
            calls.clear()
            desk.refine(frames, upscaler="RTX Denoise (1.0x)", rtx_strength=0.4,
                        rtx_quality="DENOISE_HIGH", rtx_denoise=0.1, rtx_deblur=0.2)
            self.assertEqual(calls, [("DENOISE_HIGH", 1, 0.4), ("DEBLUR_ULTRA", 1, 0.2)])
            calls.clear()
            desk.refine(frames, rtx_deblur=0.2)
            self.assertEqual(calls, [("DEBLUR_ULTRA", 1, 0.2)])
        with patch.object(refine_nodes, "_resolve_node", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "RTXVideoSuperResolution"):
                desk.refine(frames, rtx_denoise=0.2)
            self.assertTrue(torch.equal(desk.refine(frames)[0], frames))

    def test_desk_works_on_a_few_frames_at_a_time_and_gives_the_same_picture(self):
        clip = torch.rand(30, 24, 32, 3, generator=torch.Generator().manual_seed(4))
        clip[::2] *= 0.9
        most = []

        def frame_by_frame():
            for frame in clip.split(1):
                yield frame.clone()

        settings = dict(enable_flat_field=True, flat_field_mode=refine_nodes.FLAT_FIELD_MODES[2], enable_deflicker=True,
                        upscaler="Lanczos", upscale_factor=1.5, enable_finish=True, film_grain=0.05)
        desk = refine_nodes.CraftyRefineDesk()
        source = kernels.FramesInParts.of(30, 24, 32, frame_by_frame)
        whole = desk.refine(clip, **settings)[0].whole()
        with patch.object(refine_nodes, "few", return_value=7), patch.object(kernels, "few", return_value=7):
            made = desk.refine(source, **settings)[0]
            for part in made.parts():
                most.append(len(part))
        self.assertEqual(made.shape, (30, 36, 48, 3))
        self.assertEqual(most, [7, 7, 7, 7, 2])
        self.assertIsNone(source.pictures, "nobody may read the whole clip into RAM")
        torch.testing.assert_close(torch.cat(list(made.parts())), whole, atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(desk.refine(source)[0][[0, 15, 29]], clip[[0, 15, 29]]))
        self.assertIsNone(source.pictures)

    def test_a_face_goes_back_to_where_it_was_cut_out_and_nothing_else_changes(self):
        down, across = torch.meshgrid(torch.arange(120.0), torch.arange(200.0), indexing="ij")
        film = torch.stack([torch.stack([0.5 + 0.2 * torch.sin((across - 1.3 * n) / 4 + c) * torch.cos((down - 0.4 * n) / 5) for c in range(3)], -1) for n in range(30)])
        seen = [face_pass.Seen(n, 60 + 1.3 * n, 55 + 0.4 * n, 28.0, None, True) for n in range(30)]
        kept = []
        vae = types.SimpleNamespace(first_stage_model=None, encode=lambda pictures: (kept.append(pictures), torch.zeros(1, 24, 12, 12, 12))[1])
        with patch.object(face_pass, "CANVAS", 192):
            run = face_pass._run(0, seen, [[face] for face in seen], 0, 29, 120, 200, 3.0, 0.5, None, 0)
        cut = face_pass._cut_out(film, [run], vae)[0]
        self.assertEqual(kept[0].shape, (39, 192, 192, 3), "17k + 5 frames")
        darker = kept[0] * 0.9 + torch.tensor([0.05, 0.0, -0.02])  # what comes back never has quite the same light
        with patch.object(face_pass, "_decode_all", return_value=darker):
            layers = face_pass._lay_back(cut, vae, 120, 200)
        with patch.object(face_pass, "few", return_value=7):
            made = torch.cat(list(face_pass._with_layers(film, layers).parts()))
        for n in range(30):
            top, left, shows = face_pass._mask(run, n, 120, 200)
            here = torch.zeros(120, 200)
            here[top:top + shows.shape[0], left:left + shows.shape[1]] = shows
            self.assertTrue(torch.equal(made[n][here == 0], film[n][here == 0]))
            self.assertGreater(float(here[round(seen[n].y), round(seen[n].x)]), 0.99)
        off = [float((made - other).abs().max()) for other in (film, film.roll(1, 2), film.roll(1, 0))]
        self.assertLess(off[0], 0.035, "only the contrast stays a little lower")
        self.assertGreater(min(off[1:]), 0.08, "a pixel or a frame beside it would show")

    def test_relay_uses_model_when_required_and_never_uses_rtx_scale(self):
        frames = torch.zeros(3, 16, 32, 3)
        model, vae = object(), object()
        args = dict(upscaler="RelayVSR 2x (Zero-RAM 4K/5K)", upscale_factor=1.5,
                    relayvsr_model=model, relayvsr_vae=vae)
        desk = refine_nodes.CraftyRefineDesk()
        calls = {}

        def invoke(name, **kwargs):
            calls[name] = kwargs
            if name == "RelayVSRConditioning":
                return ("positive", "latent")
            return ("stream.mp4" if name == "CraftyStreamVSRDecode" else name,)

        for fn in (lambda model, images: None, lambda images: None):
            fake = types.SimpleNamespace(execute=fn)
            with patch.object(refine_nodes, "_resolve_node", return_value=fake), \
                    patch.object(refine_nodes, "_invoke_node", side_effect=invoke):
                self.assertEqual(desk.refine(frames, **args)[3], "stream.mp4")
                self.assertIs(calls["RelayVSRConditioning"]["images"], frames)
                self.assertIs(calls["RelayVSRConditioning"].get("model"), model if fn.__code__.co_argcount == 2 else None)
                self.assertIs(calls["CraftyStreamVSRDecode"]["vae"], vae)
                self.assertIs(calls["CraftyStreamVSRDecode"]["images"], frames)
                self.assertNotIn("finish", calls["CraftyStreamVSRDecode"])
                desk.refine(frames, **args, enable_finish=True, exposure_ev=1.0)
                self.assertIs(calls["CraftyStreamVSRDecode"]["images"], frames, "grain and grade must not go into RelayVSR")
                done = calls["CraftyStreamVSRDecode"]["finish"](torch.full((1, 8, 8, 3), 0.2), 0)
                self.assertGreater(float(done.mean()), 0.25)
                self.assertNotIn("RTXVideoSuperResolution", calls)
                with self.assertRaisesRegex(RuntimeError, r"Ctrl\+M"):
                    desk.refine(frames, **dict(args, relayvsr_model=None))
                bad = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(upscale_factor=4))
                with self.assertRaisesRegex(ValueError, "matching x2"):
                    desk.refine(frames, **dict(args, relayvsr_vae=bad))
        with patch.object(refine_nodes, "_resolve_node", side_effect=lambda n: None if n == "CraftyStreamVSRDecode" else fake), \
                patch.object(refine_nodes, "_invoke_node", side_effect=AssertionError("sampled too soon")):
            self.assertFalse(refine_nodes.detect_refine_capabilities()["relayvsr"])
            with self.assertRaisesRegex(RuntimeError, "CraftyStreamVSRDecode"):
                desk.refine(frames, **args)

    def test_10bit_roundtrip_range_trim_and_passthrough(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg required for audio mux round-trip test")
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                # 48 frames @ 24fps = 2.0s clip, 10-bit HEVC + stereo audio
                imgs = torch.linspace(0.05, 0.95, 96)[None, None, :, None].expand(48, 64, 96, 3).contiguous()
                aud = {
                    "waveform": (torch.sin(torch.arange(64000).float() * 0.08) * 0.2).reshape(1, 1, -1).repeat(1, 2, 1),
                    "sample_rate": 32000,
                }
                vc = video_combine.CraftyVideoCombine()
                res = vc.combine(imgs, 24.0, "H.265 (libx265 CPU)", 10, "master10", False, False, audio=aud)
                mp4_path = res["result"][0]
                self.assertTrue(os.path.isfile(mp4_path))

                # Load middle 1.0s slice via CraftyMediaLoader -> must preserve 10-bit -> float32 + 1s audio
                ml = refine_nodes.CraftyMediaLoader()
                loaded_imgs, loaded_aud, eff_fps, src_p, info = ml.load_media(
                    source_mode="Video File (.mp4 / .mkv)",
                    video_path=mp4_path,
                    start_seconds=0.5,
                    duration_seconds=1.0,
                )
                self.assertEqual(loaded_imgs.dtype, torch.float32)
                self.assertEqual(int(loaded_imgs.shape[0]), 24)
                self.assertAlmostEqual(eff_fps, 24.0, places=2)
                self.assertIn("10-bit", info)
                self.assertIsNotNone(loaded_aud)
                self.assertAlmostEqual(loaded_aud["waveform"].shape[-1] / loaded_aud["sample_rate"], 1.0, delta=0.1)

                # Asked for 24 a second, a clip of 60 must not play in slow motion
                ramp = torch.linspace(0.0, 1.0, 96)[:, None, None, None].expand(96, 64, 96, 3).contiguous()
                fast = vc.combine(ramp, 60.0, "H.264 (libx264 CPU)", 10, "fast", False, False)["result"][0]
                clip, _, eff_fps, _, _ = ml.load_media(video_path=fast, duration_seconds=1.0, force_fps=24.0)
                self.assertEqual((len(clip), eff_fps), (24, 24.0))
                self.assertAlmostEqual(float(clip[-1].mean()), 23 / 24 * 60 / 95, delta=0.03)

                # Verify CraftyVideoCombine passthrough skips re-encoding and returns exact path
                pt_res = vc.combine(
                    loaded_imgs[:1], 24.0, "H.265 (HEVC 10-bit NVENC)", 10, "ignored", False, False,
                    passthrough_video_path=mp4_path,
                )
                self.assertEqual(pt_res["result"][0], mp4_path)
            finally:
                os.chdir(orig_cwd)

    def test_02_workflow_json_links_valid(self):
        for wf_name in (
            "02 - Crafty Refine (Repair · Stabilise · Enhance · Finish).json",
            "03 - Crafty RefMod Maker (Pure Crafty v3.1).json",
            "04 - Crafty Video Ref Prep (Trim · Restore · Normalize).json",
            "optional/05 - Crafty P-H3 Image (T2I + Multi-Edit).json",
            "optional/06 - Crafty H3 Still Maker (1-Frame Opening Still).json",
        ):
            wf_path = ROOT / "workflows" / wf_name
            self.assertTrue(wf_path.is_file(), f"Missing workflow: {wf_path}")
            wf = json.loads(wf_path.read_text(encoding="utf-8"))
            nmap = {n["id"]: n for n in wf["nodes"]}
            for lid, src, sslot, tgt, tslot, ltype in wf["links"]:
                a, b = nmap[src], nmap[tgt]
                self.assertIn(lid, a["outputs"][sslot]["links"])
                self.assertEqual(b["inputs"][tslot]["link"], lid)
                self.assertEqual(a["outputs"][sslot]["type"], ltype)
                self.assertEqual(b["inputs"][tslot]["type"], ltype)

    def test_ref_normalizer_video_and_image_presets(self):
        norm = ref_norm.CraftyRefNormalizer()
        # 64 frames @ 1280x720 + 2.67s audio -> Cap 56f + 0.25 MP (~640x384) + synced audio trim
        vid = torch.rand(64, 720, 1280, 3, dtype=torch.float32)
        aud = {"waveform": torch.zeros(1, 2, int(round(64 / 24.0 * 32000))), "sample_rate": 32000}
        out_v, out_a, rep, nw, nh = norm.normalize(
            images=vid,
            preset="H3 Video Ref · Fast (0.25 MP ≈ 640×384)",
            h3_frame_grid="Cap 56f (~2.3s Fast)",
            audio=aud,
            fps=24.0,
        )
        self.assertEqual(out_v.shape[0], 56)
        self.assertEqual(nw % 32, 0)
        self.assertEqual(nh % 32, 0)
        self.assertLessEqual(nw * nh, 320000)
        self.assertEqual(out_v.dtype, torch.float32)
        self.assertAlmostEqual(out_a["waveform"].shape[-1] / 32000.0, 56 / 24.0, delta=0.05)
        self.assertIn("0% crop", rep)
        self.assertIn("5,190 tok (VAE 4,470 + VL 720)", rep, "as the Director counts it: 17 x 21 x 12, 186 for the sound, and 5 small looks")

        # Single oversized portrait 1536x2048 -> 1.0 MP identity cap (0% crop, 32px snap)
        photo = torch.rand(1, 2048, 1536, 3, dtype=torch.float32)
        out_p, _, rep_p, pw, ph = norm.normalize(
            images=photo,
            preset="H3 Image Ref · Identity (1.0 MP ≈ 1024px)",
            h3_frame_grid="Cap 56f (~2.3s Fast)",
        )
        self.assertEqual(out_p.shape[0], 1)
        self.assertEqual(pw % 32, 0)
        self.assertEqual(ph % 32, 0)
        self.assertLess(pw, 1536)
        self.assertIn("Image Ref", rep_p)
        self.assertIn("1,944 tok (VAE 972 + VL 972)", rep_p)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_loader_keeps_the_speed_at_another_frame_rate_and_finds_the_range(self):
        with tempfile.TemporaryDirectory() as folder:
            path, cut = (os.path.join(folder, n) for n in ("take.mp4", "cut.mp4"))
            # Picture n is n * 2 steps of grey
            _media(path, "-f", "lavfi", "-i", "nullsrc=s=64x48:r=24:d=4,format=gray,geq=lum='16+N*2',format=yuv420p",
                   "-f", "lavfi", "-i", "sine=r=48000:d=4", "-c:v", "libx264", "-qp", "0", "-g", "24", "-c:a", "aac")
            _media(cut, "-ss", "2.5", "-i", path, "-c", "copy")  # still holds pictures 48 to 59, hidden
            for name, args, count, first, last in (
                (path, (0, 0, 0), 96, 0, 95), (path, (0, 0, 30), 120, 0, 95), (path, (0, 0, 12), 48, 0, 94),
                (path, (3, 0.5, 0), 12, 72, 83), (path, (3, 0.5, 48), 24, 72, 83), (cut, (0, 0, 0), 36, 60, 95),
            ):
                with self.subTest(file=os.path.basename(name), args=args):
                    images, sound, fps, _ = kernels.load_video_range_float32(name, *args)
                    shown = [(float(p.mean()) * 255 - 16) / 2 for p in (images[0], images[-1])]
                    self.assertEqual(len(images), count)
                    self.assertAlmostEqual(shown[0], first, delta=0.6)
                    self.assertAlmostEqual(shown[1], last, delta=1.1)  # between two pictures either will do
                    self.assertAlmostEqual(sound["waveform"].shape[-1] / sound["sample_rate"], count / fps, delta=0.03)
            with self.assertRaises(ValueError):
                kernels.load_video_range_float32(path, 9.0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_loader_reads_hd_without_a_colour_tag_and_clips_on_their_side(self):
        with tempfile.TemporaryDirectory() as folder:
            path, turned = (os.path.join(folder, n) for n in ("hd.mp4", "phone.mp4"))
            # Red on top, green below, stored the way HD is and not tagged
            _media(path, "-f", "lavfi", "-i", "color=0xE61A1A:s=1280x720:r=24:d=0.1,drawbox=y=360:w=1280:h=360:c=0x339940:t=fill",
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-qp", "4")
            _media(turned, "-display_rotation", "90", "-i", path, "-c", "copy")
            for name, red, green in ((path, (100, 640), (600, 640)), (turned, (640, 100), (640, 600))):
                images = kernels.load_video_range_float32(name)[0]
                for (y, x), colour in ((red, (230, 26, 26)), (green, (51, 153, 64))):
                    self.assertLess((images[0, y, x] * 255 - torch.tensor(colour)).abs().max(), 6.0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_loader_keeps_both_channels_the_pitch_and_the_place_of_the_sound(self):
        # 440 Hz left and 880 Hz right, both from 1.0 s on, once stored from the start and once as a track that starts late
        tones = "aevalsrc=exprs='gte(t,{0})*sin(440*2*PI*t)|gte(t,{0})*sin(880*2*PI*t)':s=48000:d={1}"
        with tempfile.TemporaryDirectory() as folder:
            for name, codec, late in (("a.mov", "pcm_s16le", 0), ("b.mkv", "flac", 0), ("c.mp4", "aac", 0), ("d.mov", "pcm_s24le", 1), ("e.avi", "pcm_u8", 0)):
                path = os.path.join(folder, name)
                _media(path, "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=3", "-itsoffset", str(late), "-f", "lavfi",
                       "-i", tones.format(1 - late, 3 - late), "-c:v", "libx264", "-c:a", codec)
                for start, seconds in ((0.0, 0.0), (0.5, 1.5)):
                    with self.subTest(file=name, start=start):
                        _, sound, _, _ = kernels.load_video_range_float32(path, start, seconds)
                        wave, rate = sound["waveform"][0], sound["sample_rate"]
                        self.assertEqual(len(wave), 2)
                        self.assertAlmostEqual(wave.shape[1] / rate, seconds or 3.0, delta=0.03)
                        self.assertLess(abs(float(wave.mean())), 0.01)
                        begins = int((wave.abs().amax(0) > 0.1).nonzero()[0]) / rate
                        self.assertAlmostEqual(begins, 1.0 - start, delta=0.01)
                        second = wave[:, -rate:] * torch.hann_window(rate)
                        self.assertEqual(torch.fft.rfft(second).abs().argmax(1).tolist(), [440, 880])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_smoothing_keeps_every_picture_and_all_of_the_sound(self):
        with tempfile.TemporaryDirectory() as folder:
            for seconds, codec, ending in ((2.0, "aac", "mp4"), (1.2, "aac", "mp4"), (2.0, "pcm_s16le", "mov")):
                with self.subTest(sound=seconds, codec=codec):
                    path = os.path.join(folder, f"take.{ending}")
                    _media(path, "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=2", "-f", "lavfi", "-i", f"sine=r=48000:d={seconds}",
                           "-c:v", "libx264", "-c:a", codec)
                    finished = []
                    with av.open(_smooth(path, folder, finish=lambda p, n: finished.append((n, *p.shape)) or p)) as film:
                        self.assertEqual(sum(1 for _ in film.decode(video=0)), 120, "2 s at 60 fps, whatever the sound does")
                        self.assertEqual(finished, [(n, 1, 48, 64, 3) for n in range(120)], "each new picture gets its own grain")
                        self.assertEqual(film.streams.audio[0].codec_context.name, "aac", "MP4 players cannot read PCM")
                        self.assertAlmostEqual(float(film.streams.audio[0].duration * film.streams.audio[0].time_base), seconds, delta=0.005)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_smoothing_does_not_mix_two_scenes_at_a_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "cut.mp4")
            _media(path, "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=1", "-f", "lavfi", "-i", "smptebars=s=64x48:r=24:d=1",
                   "-filter_complex", "concat=n=2:v=1", "-c:v", "libx264", "-qp", "4")
            with av.open(path) as film:
                before, after = [f.to_ndarray(format="rgb24").astype(float) for f in film.decode(video=0)][23:25]
            with av.open(_smooth(path, folder)) as film:
                smooth = [f.to_ndarray(format="rgb24").astype(float) for f in film.decode(video=0)]
        for i, scene in ((58, before), (59, before), (60, after)):
            self.assertLess(np.abs(smooth[i] - scene).mean(), 6.0, f"picture {i} is a mix")
        self.assertGreater(np.abs(before - after).mean(), 40.0)

    def test_loader_leaves_out_what_a_continued_take_shares_with_the_one_before(self):
        pictures = torch.arange(60.0)[:, None, None, None].expand(60, 8, 8, 3)
        sound = {"waveform": (torch.arange(60 * 1000) // 1000).float()[None, None], "sample_rate": 24000}
        meta = {"operation": "continue", "overlap_frames": 22, "fps": 24.0}
        vault = types.SimpleNamespace(load_checkpoint=lambda *_, **__: ("video", "audio", meta), get_latest_clip_id=lambda _: "b")
        with patch.object(refine_nodes, "get_default_vault", return_value=vault), \
                patch.object(refine_nodes, "_invoke_node", side_effect=lambda name, **_: ({"VAEDecode": pictures}.get(name, sound),)):
            def load(**options):
                images, audio, fps, _, _ = refine_nodes.CraftyMediaLoader().load_media(
                    source_mode="Continuity Vault Clip (Lossless AV)", video_vae=1, audio_vae=1, **options)
                return images[:, 0, 0, 0].tolist(), audio["waveform"][0, 0], fps

            shown, wave, _ = load()
            self.assertEqual(shown, list(range(22, 60)))
            self.assertEqual((float(wave[0]), len(wave)), (22, 38000), "the sound starts with the same frame")
            shown, wave, _ = load(start_seconds=0.5, duration_seconds=0.25)
            self.assertEqual((shown, float(wave[0]), len(wave)), (list(range(34, 40)), 34, 6000))
            shown, wave, fps = load(duration_seconds=1.0, force_fps=12.0)
            self.assertEqual((shown, len(wave), fps), (list(range(22, 46, 2)), 24000, 12))
            meta["operation"] = "new"
            self.assertEqual(load()[0], list(range(60)))

    def test_desk_names_the_frame_rate_that_comes_out(self):
        desk = refine_nodes.CraftyRefineDesk()
        with patch.object(refine_nodes, "_invoke_node", return_value=("film.mp4",)):
            for fps, mode, expected in ((24, "60fps", 60), (30, "2x", 60), (25, "2x", 50), (120, "60fps", 120)):
                got = desk._run_stream_rife("in.mp4", fps, f"StreamRIFE {mode}", "H.264", 10, "x", object(), False, None)
                self.assertEqual(got[:2], ("film.mp4", expected))

    def test_encoder_that_does_not_open_is_passed_over(self):
        real = av.CodecContext.create

        def without_nvenc(name, mode):
            if name.endswith("_nvenc"):
                raise av.error.ExternalError(1, "no card for this")
            return real(name, mode)

        with patch.object(stream_rife.av, "CodecContext", types.SimpleNamespace(create=without_nvenc)):
            self.assertEqual(stream_rife._pick_encoder("AV1 (10-bit NVENC)", 3840, 2160)[:2], ("libx265", 10))
            self.assertEqual(stream_rife._pick_encoder("H.264 (8-bit NVENC)", 1280, 720)[:2], ("libx264", 8))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_cancelled_smoothing_leaves_no_half_film(self):
        class Cancelled(Exception):
            pass

        asked = iter(range(40))

        def cancelled():
            if next(asked, None) is None:
                raise Cancelled

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "take.mp4")
            _media(path, "-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=2", "-c:v", "libx264")
            with self.assertRaises(Cancelled):
                _smooth(path, folder, cancelled=cancelled)
            self.assertEqual(os.listdir(folder), ["take.mp4"])

    def test_audio_mux_preserves_exact_video_frame_count(self):
        import av

        with tempfile.TemporaryDirectory() as td:
            for n_f, sr in ((25, 32000), (48, 48000)):
                imgs = torch.linspace(0.05, 0.95, n_f)[:, None, None, None].expand(n_f, 128, 192, 3).contiguous()
                dur = n_f / 24.0
                # Intentionally slightly shorter audio (~90% of clip duration) to verify zero frame drop & 0ms AAC drift
                n_smp = int(round(sr * dur * 0.90))
                aud = {
                    "waveform": (torch.sin(torch.arange(n_smp).float() * 0.08) * 0.2).reshape(1, 1, -1).repeat(1, 2, 1),
                    "sample_rate": sr,
                }
                raw_p = os.path.join(td, f"raw_{n_f}_{sr}.mp4")
                fin_p = os.path.join(td, f"fin_{n_f}_{sr}.mp4")
                video_combine._stream_encode_pyav(imgs, 0, raw_p, "H.265 (libx265 CPU)", 10, 24.0)
                has_aud = video_combine._mux_audio_tensor(raw_p, aud, fin_p, video_duration=dur)
                self.assertTrue(has_aud)
                with av.open(fin_p) as c:
                    vs = c.streams.video[0]
                    as_ = c.streams.audio[0]
                    self.assertEqual(sum(1 for _ in c.decode(video=0)), n_f)
                    self.assertEqual(as_.codec_context.name, "aac")
                    v_dur = float(vs.duration * vs.time_base)
                    a_dur = float(as_.duration * as_.time_base)
                    self.assertAlmostEqual(a_dur, v_dur, delta=0.005)


if __name__ == "__main__":
    unittest.main()
