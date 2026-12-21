"""Preview parity, cache bounds and local ticket checks. No ComfyUI or GPU required."""
import base64
import importlib
import io
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

pkg = types.ModuleType("crafty_tuner_tests")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
tuner = importlib.import_module(f"{pkg.__name__}.nodes.refine_tuner")
nodes = importlib.import_module(f"{pkg.__name__}.nodes.refine_nodes")
MODES = nodes.FLAT_FIELD_MODES
OPTIONS = dict(strength=0.65, blur_radius=48, detail_preserve=0.35, mode=MODES[2])


def source():
    y, x = torch.meshgrid(torch.arange(73), torch.arange(97), indexing="ij")
    field = 0.4 + 0.08 * torch.sin(2 * torch.pi * (x / 8 + y / 9)) + x / 1023
    rgb = (field + torch.arange(17)[:, None, None] / 1023)[..., None].repeat(1, 1, 1, 3)
    rgb[1::2, :, :30] += 0.24  # deliberately absent from the nine evenly spaced samples
    return rgb


def clear():
    with tuner._lock:
        for _, timer, *_ in tuner._cache.values():
            timer.cancel()
        tuner._cache.clear()


class TunerTest(unittest.TestCase):
    def tearDown(self):
        clear()

    def test_full_shot_matches_each_mode_including_unsampled_motion(self):
        original = source()
        clip = original.clone()
        meta = tuner.capture(clip, 24)
        self.assertEqual(meta["indices"], list(range(0, 17, 2)))
        self.assertGreater(meta["peaks"], 0)
        _, _, frames, calibration = tuner._cache[meta["ticket"]]
        clip.zero_()
        self.assertEqual(frames.dtype, torch.float32)
        self.assertEqual(frames.untyped_storage().nbytes(), frames.nbytes)
        self.assertTrue(torch.equal(frames, original[::2]))
        for mode in MODES:
            with self.subTest(mode=mode):
                options = dict(OPTIONS, mode=mode)
                full = tuner.apply_flat_field_float32(original, **options)
                preview = tuner.apply_flat_field_float32(frames, _calibration=calibration, **options)
                torch.testing.assert_close(preview, full[::2], atol=5e-6, rtol=0)
        self.assertFalse(torch.equal(frames, frames.mul(255).round().div(255)))

    @unittest.skipUnless(torch.cuda.is_available() or torch.backends.mps.is_available(), "GPU required")
    def test_device_calibration_and_cpu_preview(self):
        device = "cuda" if torch.cuda.is_available() else "mps"
        clip = source().to(device)
        meta = tuner.capture(clip, 24)
        _, _, frames, calibration = tuner._cache[meta["ticket"]]
        self.assertEqual(frames.device.type, "cpu")
        self.assertEqual(calibration[0].device.type, "cpu")
        for mode in MODES:
            with self.subTest(device=device, mode=mode):
                options = dict(OPTIONS, mode=mode)
                expected = tuner.apply_flat_field_float32(clip, **options)[::2].cpu()
                result = tuner.apply_flat_field_float32(frames, _calibration=calibration, **options)
                torch.testing.assert_close(result, expected, atol=5e-5, rtol=0)

    def test_fine_mesh_suppression_and_preview_parity(self):
        y, x = torch.meshgrid(torch.arange(256), torch.arange(320), indexing="ij")
        wave = torch.sin(2 * torch.pi * (x / 4 + 3 * y / 16))  # period 3.2 px
        frames = (0.4 + 0.1 * wave)[None, ..., None].repeat(2, 1, 1, 3)
        options = dict(mode=MODES[1], strength=1.15, notch_width=2.25, notch_depth=0.95,
                       detail_preserve=0.10, fine_mesh=True, blur_radius=48)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else ["mps"] if torch.backends.mps.is_available() else []):
            with self.subTest(device=device):
                clip = frames.to(device)
                meta = tuner.capture(clip, 24)
                self.assertGreater(meta["fine_peaks"], 0)
                _, _, samples, calibration = tuner._cache[meta["ticket"]]
                preview = tuner.apply_flat_field_float32(samples, _calibration=calibration, **tuner._settings(options))
                result = nodes.CraftyRefineDesk().refine(
                    clip, enable_flat_field=True, flat_field_mode=MODES[1], flat_field_strength=1.15,
                    flat_field_notch_width=2.25, flat_field_notch_depth=0.95,
                    flat_field_detail_preserve=0.10, flat_field_fine_mesh=True,
                )[0].cpu()
                torch.testing.assert_close(preview, result, atol=5e-5, rtol=0)
                old = tuner.apply_flat_field_float32(clip, mode=MODES[1], strength=1.0).cpu()
                self.assertLess(((result - 0.4) * wave[..., None]).mean().abs().item(), 0.0075)
                self.assertGreater(((old - 0.4) * wave[..., None]).mean().item(), 0.045)
                zero = tuner.apply_flat_field_float32(samples, **dict(options, strength=2, notch_depth=0))
                self.assertTrue(torch.equal(samples, zero))
                self.assertAlmostEqual(result.mean().item(), 0.4, places=4)

    def test_sampling_budget_eviction_and_expired_ticket(self):
        clip = source()
        with patch.object(tuner, "_SHOT_BYTES", clip[0].nbytes):
            first = tuner.capture(clip, 24)
            self.assertEqual(first["indices"], [8])
            for _ in range(3):
                tuner.capture(clip, 24)
            self.assertEqual(len(tuner._cache), 3)
            with self.assertRaises(KeyError):
                tuner.render(first["ticket"], 0, OPTIONS, False)
        with patch.object(tuner, "_SHOT_BYTES", 1), self.assertRaises(ValueError):
            tuner.capture(clip, 24)

    def test_preview_blocks_all_savers_and_normal_run_keeps_audio(self):
        desk = nodes.CraftyRefineDesk()
        self.assertTrue(math.isnan(desk.IS_CHANGED(flat_field_preview=True)))
        self.assertFalse(desk.INPUT_TYPES()["optional"]["flat_field_preview"][1]["default"])
        frames, audio = source(), {"sample_rate": 48000}
        shim = types.ModuleType("comfy_execution.graph_utils")
        shim.ExecutionBlocker = type("Blocker", (), {"__init__": lambda self, reason: None})
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": shim}):
            preview = desk.refine(frames, audio=audio, flat_field_preview=True, enable_derope=True)
        self.assertEqual(len(preview["result"]), len(desk.RETURN_TYPES))
        self.assertTrue(all(isinstance(x, shim.ExecutionBlocker) for x in preview["result"]))
        self.assertEqual(preview["ui"]["crafty_refine_preview"][0]["count"], len(frames))
        result = desk.refine(frames, audio=audio)
        self.assertIs(result[1], audio)
        self.assertTrue(torch.equal(result[0], frames))


class PreviewRouteTest(unittest.IsolatedAsyncioTestCase):
    async def test_endpoint(self):
        self.addCleanup(clear)
        app = web.Application()
        app.router.add_post("/preview", tuner.preview)
        meta = tuner.capture(source(), 24)
        headers = {"X-Crafty-Tuner": "1"}
        body = dict(ticket=meta["ticket"], index=2, settings=OPTIONS, original=True)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            r = await client.post("/preview", json=body, headers=headers)
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers["Cache-Control"], "no-store")
            data = await r.json()
            for key in ("before", "after", "difference"):
                im = Image.open(io.BytesIO(base64.b64decode(data[key])))
                self.assertEqual(im.size, (97, 73))
            self.assertGreater(data["delta"], 0)
            for bad in ({}, {**headers, "Origin": "https://example.com"}, {**headers, "Forwarded": "for=localhost"}):
                self.assertEqual((await client.post("/preview", json=body, headers=bad)).status, 403)
            for change in (dict(index=-1), dict(index=True), dict(settings={}),
                           dict(settings=dict(OPTIONS, strength=2.1)), dict(path="anything"),
                           dict(settings=dict(OPTIONS, fine_mesh=1)), dict(settings=dict(OPTIONS, notch_width=4.1)),
                           dict(settings=dict(OPTIONS, notch_depth=-0.1)), dict(settings=dict(OPTIONS, extra=True))):
                self.assertEqual((await client.post("/preview", json={**body, **change}, headers=headers)).status, 400)
            tuner._discard(meta["ticket"])
            self.assertEqual((await client.post("/preview", json=body, headers=headers)).status, 410)
