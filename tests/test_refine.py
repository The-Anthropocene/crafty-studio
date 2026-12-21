"""Offline unit & media tests for Crafty Refine (float32 kernels, 10-bit I/O, bypass, passthrough)."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import av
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
            self.assertEqual(calls, [("DENOISE_ULTRA", 1, 0.2), ("DEBLUR_ULTRA", 1, 0.15),
                                     ("HIGHBITRATE_ULTRA", 2, 0.85)])
            self.assertEqual(result[0].shape, (3, 32, 64, 3))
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
