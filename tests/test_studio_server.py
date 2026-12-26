"""Studio server behaviour: planning, editing during a shoot, Stop, retakes, uploads and sharing.

Runs the real routes and the real shoot loop against a tiny in-process ComfyUI and a stubbed LLM.
No GPU, ffmpeg, ComfyUI or network needed. Everything is written to a temporary folder.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import importlib.util
import io
import json
import pathlib
import shutil
import sys
import tempfile
import time
import types
import unittest
import uuid
from unittest import mock

import aiohttp
import av
import numpy as np
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parent.parent
PKG = "crafty_studio_server_tests"
if PKG not in sys.modules:
    _mod = types.ModuleType(PKG)
    _mod.__path__ = [str(REPO)]
    sys.modules[PKG] = _mod

routes = importlib.import_module(f"{PKG}.server_routes")
orchestrator = importlib.import_module(f"{PKG}.orchestrator")
compiler = importlib.import_module(f"{PKG}.compiler")
llm = importlib.import_module(f"{PKG}.llm_engine")
llm_client = importlib.import_module(f"{PKG}.llm_client")
face_check = importlib.import_module(f"{PKG}.face_check")
ContinuityVault = importlib.import_module(f"{PKG}.continuity_vault").ContinuityVault

API = "/crafty_showrunner"


def reply(obj) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj)


def images_in(messages) -> list[Image.Image]:
    """Decode every picture attached to the last chat message, exactly as a vision server would."""
    content = messages[-1]["content"]
    if isinstance(content, str):
        return []
    found = []
    for part in content:
        if part["type"] == "image_url":
            head, data = part["image_url"]["url"].split(",", 1)
            im = Image.open(io.BytesIO(base64.b64decode(data)))
            im.load()
            assert head == f"data:{Image.MIME[im.format]};base64", (head, im.format)
            found.append(im)
    return found


def texts_in(messages) -> list[str]:
    content = messages[-1]["content"]
    return [content] if isinstance(content, str) else [p["text"] for p in content if p["type"] == "text"]


class LlmReplyTests(unittest.TestCase):
    """What we send to the LLM, and how we cope with what comes back."""

    BASE = dict(llm_url="http://127.0.0.1:1/v1", api_key="", model="m", system_prompt="", scene_brief="A keeper waits.")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def picture(self, name, size=(1600, 900), mode="RGB", **save):
        path = self.dir / name
        Image.new(mode, size, (200, 120, 40, 128) if mode == "RGBA" else (200, 120, 40)).save(path, **save)
        return str(path)

    def chat(self, answer):
        sent = []

        def fake(**kw):
            sent.append(kw["messages"])
            return reply(answer)

        patch = mock.patch.object(llm, "_llm_chat", side_effect=fake)
        patch.start()
        self.addCleanup(patch.stop)
        return sent

    def plan(self, **kw):
        args = dict(self.BASE, cast_items=[], refmods=[], num_takes=4, default_duration=6.0)
        return llm.plan_scene(**{**args, **kw})

    def test_planning_shows_the_llm_every_cast_picture(self):
        cast = [
            {"type": "image", "filename": "a.png", "label": "Keeper", "abs_path": self.picture("a.png", mode="RGBA")},
            {"type": "image", "filename": "b.webp", "label": "Tower", "abs_path": self.picture("b.webp", (900, 1600))},
        ]
        sent = self.chat({"takes": [{"title": "One", "prompt": "p"}]})
        self.plan(cast_items=cast, refmods=[{"name": "mara", "label": "Mara", "notes": "red scarf", "inside": {"picture": 3}}])
        pictures = images_in(sent[0])
        self.assertEqual(len(pictures), 2, "labels were sent without the pictures they describe")
        self.assertEqual(max(pictures[1].size), 768, "at 512 a face in a full-length picture is a few pixels")
        sheet = [line for line in texts_in(sent[0])[-1].splitlines() if line.startswith("- <Picture")]  # the task comes after the pictures
        self.assertEqual(sheet[:2], ["- <Picture 1> = Keeper", "- <Picture 2> = Tower"])
        self.assertTrue(sheet[2].startswith("- <Picture 3-5> = Mara, 3 pictures of the same subject: red scarf (You cannot see "), "or it makes up her hair and clothes")
        self.assertTrue(all(p.format == "JPEG" for p in pictures), "llama.cpp cannot decode WebP")
        self.assertAlmostEqual(pictures[1].size[0] / pictures[1].size[1], 900 / 1600, places=2)
        labels = [t for t in texts_in(sent[0]) if t.startswith("[REFERENCE IMAGE")]
        self.assertEqual(labels, ["[REFERENCE IMAGE <Picture 1> = Keeper]", "[REFERENCE IMAGE <Picture 2> = Tower]"])

    def test_a_review_shows_who_should_be_in_the_take(self):
        cast = [{"type": "image", "filename": f"{n}.png", "label": n, "abs_path": self.picture(f"{n}.png")} for n in ("Keeper", "Tower", "Cat")]
        frames = [{"label": n, "path": self.picture(f"{n}.jpg", (768, 432)), "time_s": 1} for n in ("first", "middle", "last")]
        sent = self.chat({"verdict": "PASS", "score": 8, "summary": "Same coat.", "fix_prompt": ""})
        for prompt, shown in (("<Picture 3> jumps past <Picture 1>.", ["<Picture 1> = Keeper", "<Picture 3> = Cat"]), ("<Picture 2-3> wait.", ["<Picture 2> = Tower", "<Picture 3> = Cat"]), ("No tags.", ["<Picture 1> = Keeper", "<Picture 2> = Tower", "<Picture 3> = Cat"]), ("<Audio 1> over the sea.", [])):
            llm.qc_take(**{k: v for k, v in self.BASE.items() if k != "system_prompt"}, take={"index": 1, "prompt": prompt}, frames=frames, cast_items=cast, refmods=[])
            self.assertEqual([t for t in texts_in(sent[-1]) if t.startswith("[REFERENCE IMAGE")], [f"[REFERENCE IMAGE {s}]" for s in shown])
            self.assertEqual(len(images_in(sent[-1])), len(shown) + 3)
        self.chat('{"seen": "It melts.", "summary": "A paw melts.", "score": "3/10", "verdict": "FAIL", "fix_prompt": "subject_definitions:\\n<Subject 1> is')
        got = llm.qc_take(**{k: v for k, v in self.BASE.items() if k != "system_prompt"}, take={"index": 1, "prompt": "p"}, frames=frames, cast_items=[], refmods=[])
        self.assertEqual(got, {"verdict": "FAIL", "score": 3, "summary": "A paw melts.", "fix_prompt": ""}, "the verdict counts, only the corrected prompt broke off")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_a_review_looks_at_the_whole_take(self):
        """Three frames miss most of what happens. In this take, every frame is a little brighter than the one before."""
        video = str(self.dir / "take.mp4")
        with av.open(video, "w") as film:
            stream = film.add_stream("mpeg4", rate=24)
            stream.width, stream.height = 320, 192
            for i in range(48):
                film.mux(stream.encode(av.VideoFrame.from_image(Image.new("RGB", (320, 192), (i * 5,) * 3))))
            film.mux(stream.encode())
        sent = self.chat({"seen": "It grows light.", "score": 3, "verdict": "FAIL", "fix_prompt": "better"})
        got = llm.qc_take(
            **{k: v for k, v in self.BASE.items() if k != "system_prompt"}, take={"index": 1, "prompt": "p", "video_path": video}, frames=[],
            cast_items=[], refmods=[], facts="The face is that of Keeper in 2 of 8 frames.",
        )
        self.assertEqual(got, {"verdict": "FAIL", "score": 3, "summary": "It grows light.", "fix_prompt": "better"})
        pictures, (*names, task) = images_in(sent[0]), texts_in(sent[0])
        light = [p.convert("L").getpixel((160, 96)) for p in pictures]
        self.assertEqual((len(light), light, {p.size for p in pictures}), (8, sorted(set(light)), {(320, 192)}))
        self.assertEqual((names[0], names[-1]), ("[FRAME 1 of 8, the FIRST one, at 0.08 s]", "[FRAME 8 of 8, the LAST one, at 1.92 s]"))
        self.assertIn("The face is that of Keeper in 2 of 8 frames.", task)

    def test_an_unreadable_picture_is_not_described_to_the_llm(self):
        broken = self.dir / "broken.png"
        broken.write_bytes(b"not a picture")
        sent = self.chat({"takes": [{"title": "One", "prompt": "p"}]})
        self.plan(cast_items=[{"type": "image", "filename": "broken.png", "label": "X", "abs_path": str(broken)}])
        self.assertEqual(images_in(sent[0]), [])
        self.assertFalse([t for t in texts_in(sent[0]) if t.startswith("[REFERENCE IMAGE")])
        self.plan(num_takes=1, cast_items=[{"type": "image", "filename": f"{n}.png", "label": f"No. {n}", "abs_path": self.picture(f"{n}.png", (64, 64))} for n in range(1, 12)])
        unseen = [t.split(" =")[0] for t in texts_in(sent[-1]) if t.startswith("[You cannot see")]
        self.assertEqual((len(images_in(sent[-1])), unseen), (9, ["[You cannot see <Picture 10>", "[You cannot see <Picture 11>"]), "or it makes up their looks")

    def test_a_face_comes_from_the_cast_and_not_from_the_last_render(self):
        """Every rewrite used to see the frames of the last take, but no photo of the person: a drifted face was described and handed on."""
        frames = [{"label": n, "path": self.picture(f"{n}.jpg", (768, 432)), "time_s": 1} for n in ("first", "middle", "last")]
        takes = [{"index": i, "title": f"T{i}", "transition": "new", "duration": 6, "prompt": "p", "frames": frames} for i in (1, 2)]
        cast = [{"type": "image", "filename": "a.png", "label": "Keeper", "abs_path": self.picture("a.png")}]
        sent = self.chat({"title": "New", "beat_goal": "g", "prompt": "better"})
        got = llm.rewrite_single_take(**self.BASE, existing_takes=takes, target_index=2, user_feedback="calmer", cast_items=cast, opening=self.picture("start.png"))
        self.assertEqual((got["prompt"], len(images_in(sent[-1]))), ("better", 7))
        parts = sent[-1][-1]["content"]
        starts = next(i for i, p in enumerate(parts) if "FIRST FRAME OF TAKE #2" in p.get("text", ""))
        self.assertEqual((parts[starts + 1]["type"], parts[-1]["type"]), ("image_url", "text"), "each picture comes right after its name, and the task after all of them")
        got = llm.plan_single_take(**self.BASE, existing_takes=takes, cast_items=cast, refmods=[])
        self.assertEqual((got["index"], got["prompt"], len(images_in(sent[-1]))), (3, "better", 4))
        planned = {"index": 3, "transition": "continue", "prompt": "subject_definitions:\n<Subject 1> is the man in <Picture 1>.\nsummary:\nHe waits."}
        kept = llm.refine_next_prompt(**self.BASE, prev_take=takes[1], next_take=planned, prev_frames=frames, cast_items=cast, refmods=[])
        self.assertEqual(kept, planned["prompt"], "a rewrite without the sections of the plan is no prompt for H3")
        planned["prompt"] = "<Picture 1> waits at the window until the lamp goes out."
        for half in ("Let him wait a little longer, and keep his face in the light.", "<Picture 1> waits."):
            self.chat({"prompt": half})
            kept = llm.refine_next_prompt(**self.BASE, prev_take=takes[1], next_take=planned, prev_frames=frames, cast_items=cast, refmods=[])
            self.assertEqual(kept, planned["prompt"], "nor is one that has lost a person or most of its words")
        for messages in sent:
            self.assertIn("[REFERENCE IMAGE <Picture 1> = Keeper]", texts_in(messages))
            self.assertTrue(any("a face in them may have drifted" in t for t in texts_in(messages)))

    def test_a_cut_off_plan_keeps_every_finished_take(self):
        whole = json.dumps({"takes": [
            {"title": f"Beat {i}", "transition": "continue", "duration": 6, "prompt": f"a {{brace}} and a \"quote\" {i}"} for i in range(1, 5)
        ]})
        self.chat(whole[: whole.index("Beat 4") + 30])
        takes = self.plan()
        self.assertEqual([t["title"] for t in takes], ["Beat 1", "Beat 2", "Beat 3"])
        self.assertEqual(takes[2]["prompt"], 'a {brace} and a "quote" 3')

    def test_a_plan_that_runs_out_of_room_is_finished_in_a_second_call(self):
        def take(i):
            return {"title": f"Beat {i}", "transition": "cut", "duration": 6, "beat_goal": f"goal {i}", "prompt": f"prompt {i}"}

        whole = json.dumps({"takes": [take(i) for i in range(1, 7)]})
        answers = [whole[: whole.index("Beat 5") + 4], json.dumps({"takes": [take(4), take(5), take(6)]})]
        sent, news = [], []
        with mock.patch.object(llm, "_llm_chat", side_effect=lambda **kw: (sent.append(kw["messages"]), answers.pop(0))[1]):
            takes = self.plan(num_takes=6, on_progress=news.append,
                              cast_items=[{"type": "image", "filename": "a.png", "label": "Keeper", "abs_path": self.picture("a.png")}])
        self.assertEqual([(t["index"], t["title"]) for t in takes], [(i, f"Beat {i}") for i in range(1, 7)])
        second = texts_in(sent[1])[0]
        self.assertIn("takes 5 to 6", second)
        self.assertIn("prompt 4", second, "the last finished take is the style guide for the rest")
        self.assertEqual(images_in(sent[1]), [], "pictures would use the room we are short of")
        self.assertIn("4 of 6", news[0])

    def test_a_plan_keeps_what_it_has_when_the_follow_up_fails(self):
        one = json.dumps({"takes": [{"title": "A", "prompt": "p"}]})
        for trouble in (RuntimeError("LLM HTTP 500"), "I have already written all of the takes you asked for."):
            with mock.patch.object(llm, "_llm_chat", side_effect=[one, trouble]):
                self.assertEqual([t["title"] for t in self.plan()], ["A"])

        class Stopped(Exception):
            pass

        with mock.patch.object(llm, "_llm_chat", return_value=one) as chat:
            with self.assertRaises(Stopped):
                self.plan(on_progress=mock.Mock(side_effect=Stopped))
        self.assertEqual(chat.call_count, 1, "a stopped plan must not wake the LLM up again")

    def test_a_plan_cut_off_inside_the_first_take_is_an_error_not_a_junk_prompt(self):
        self.chat('{"takes": [{"title": "Beat 1", "transition": "new", "prompt": "subject_definitions:\\n<Subject 1> is')
        with self.assertRaisesRegex(ValueError, "cut off"):
            self.plan()

    def test_odd_values_from_the_llm_do_not_break_planning(self):
        self.chat({"takes": [
            {"title": "A", "duration": "7s", "prompt": "p"}, {"title": "B", "duration": None, "prompt": "p"},
            "not a take", {"title": "C", "duration": 99, "transition": None, "prompt": "p"},
            {"title": "D", "prompt": {"summary": "He waits.", "detailed_description": ["[Shot 1] Rain.", "[Shot 2] Sun."]}},
        ]})
        takes = self.plan()
        self.assertEqual([(t["index"], t["title"], t["duration"], t["transition"]) for t in takes],
                         [(1, "A", 7.0, "new"), (2, "B", 6.0, "continue"), (3, "C", 15.0, "continue"), (4, "D", 6.0, "continue")])
        self.assertEqual(takes[3]["prompt"], "summary:\nHe waits.\n\ndetailed_description:\n[Shot 1] Rain.\n[Shot 2] Sun.")

    def test_a_plain_text_answer_is_still_accepted(self):
        self.chat("[Shot 1] The keeper trims the lamp.")
        got = llm.enhance_single_prompt(llm_url="http://x/v1", api_key="", model="m", draft_prompt="d", cast_items=[], refmods=[])
        self.assertEqual(got, "[Shot 1] The keeper trims the lamp.")

    def test_half_finished_json_is_never_sent_to_the_video_model(self):
        self.chat('{"prompt": "subject_definitions:\\n<Subject 1> is the keeper.\\nsummary:\\nShe')
        take = {"index": 2, "title": "T", "transition": "continue", "prompt": "the planned prompt"}
        kept = llm.refine_next_prompt(**self.BASE, prev_take={"index": 1}, next_take=take, prev_frames=[], cast_items=[], refmods=[])
        self.assertEqual(kept, "the planned prompt")
        for call in (
            lambda: llm.rewrite_single_take(**self.BASE, existing_takes=[dict(take, index=1)], target_index=1),
            lambda: llm.plan_single_take(**self.BASE, existing_takes=[], cast_items=[], refmods=[]),
            lambda: llm.enhance_single_prompt(llm_url="http://x/v1", api_key="", model="m", draft_prompt="d", cast_items=[], refmods=[]),
        ):
            with self.assertRaisesRegex(ValueError, "cut off"):
                call()


class FakeComfy:
    """Just enough ComfyUI: one job runs at a time, the rest wait, and only its own job can be cancelled."""

    def __init__(self, output: pathlib.Path):
        self.output = output
        self.prompts: list[dict] = []
        self.sockets: dict[str, web.WebSocketResponse] = {}
        self.history: dict[str, dict] = {}
        self.queue: list[str] = []
        self.interrupted: list[str] = []
        self.freed: list[dict] = []
        self.open = asyncio.Event()  # clear() holds every render at step 1 of 2
        self.open.set()
        self.error = ""
        self.drop_socket = ""  # "dead": ComfyUI crashes; "alive": only the live connection is lost
        self.faces = {"faces": 1, "report": "Mara: drawn again."}  # what the face pass says
        self.tasks: set[asyncio.Task] = set()

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/ws", self.ws)
        app.router.add_post("/prompt", self.prompt)
        app.router.add_get("/queue", self.get_queue)
        app.router.add_post("/queue", self.edit_queue)
        app.router.add_post("/interrupt", self.interrupt)
        app.router.add_post("/free", self.free)
        app.router.add_get("/history/{id}", self.get_history)
        app.router.add_get("/system_stats", self.system_stats)
        return app

    async def system_stats(self, _request):
        gb = 1024 ** 3
        return web.json_response({
            "system": {"ram_total": 32 * gb, "ram_free": 9 * gb, "argv": ["/private/path/main.py"]},
            "devices": [{"name": "cuda:0", "vram_total": 12 * gb, "vram_free": 2 * gb}],
        })

    async def ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.sockets[request.query["clientId"]] = ws
        async for _ in ws:
            pass
        return ws

    async def prompt(self, request):
        body = await request.json()
        self.prompts.append(body["prompt"])
        pid = uuid.uuid4().hex
        self.queue.append(pid)
        task = asyncio.create_task(self.render(pid, body["client_id"], body["prompt"]))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return web.json_response({"prompt_id": pid})

    async def render(self, pid, client, prompt):
        while self.queue and self.queue[0] != pid:
            if pid not in self.queue:
                return  # deleted while waiting
            await asyncio.sleep(0.005)
        ws = self.sockets.get(client)

        async def send(kind, **data):
            if ws is not None and not ws.closed:
                await ws.send_json({"type": kind, "data": {"prompt_id": pid, **data}})

        await send("executing", node="1")
        await send("progress", value=1, max=2)
        if self.drop_socket:
            await ws.close()
        if self.drop_socket == "dead":
            self.queue.remove(pid)
            return
        while not self.open.is_set():
            if pid in self.interrupted:
                self.queue.remove(pid)
                await send("execution_interrupted")
                return
            await asyncio.sleep(0.005)
        if self.error:
            self.queue.remove(pid)
            await send("execution_error", node_type="CraftyH3SamplerEngine", exception_message=self.error)
            return
        stills = "stills" in prompt
        files = [self.output / "Crafty" / (f"{pid}_{i}.png" if stills else f"{pid}.mp4") for i in range(4 if stills else 1)]
        files[0].parent.mkdir(parents=True, exist_ok=True)
        for file in files:
            file.write_bytes(pid.encode())
        made = [{"filename": file.name, "subfolder": "Crafty", "type": "output"} for file in files]
        clip = prompt.get("1", {}).get("inputs", {}).get("clip") or f"ckpt_{pid[:8]}"  # a saved draft that is finished keeps its id
        self.history[pid] = {"outputs": {"stills": {"images": made}} if stills else {"1": {"gifs": made, "crafty_clip_id": [clip]}}}
        if "faces" in prompt:  # what is said comes from a node that this one has called
            self.history[pid]["outputs"] = {"faces.0.0.2": {"crafty_faces": [self.faces]}, "1": {"gifs": made} if self.faces["faces"] else None}
        self.queue.remove(pid)
        await send("executing", node=None)

    async def get_queue(self, _request):
        rows = [[i, pid, {}, {}, []] for i, pid in enumerate(self.queue)]
        return web.json_response({"queue_running": rows[:1], "queue_pending": rows[1:]})

    async def edit_queue(self, request):
        gone = (await request.json()).get("delete") or []
        self.queue = self.queue[:1] + [p for p in self.queue[1:] if p not in gone]
        return web.Response()

    async def interrupt(self, _request):
        self.interrupted.extend(self.queue[:1])  # like older ComfyUI builds: whatever is running
        return web.Response()

    async def free(self, request):
        self.freed.append(await request.json())
        return web.Response()

    async def get_history(self, request):
        pid = request.match_info["id"]
        return web.json_response({pid: self.history[pid]} if pid in self.history else {})


class FaceReader:
    """Stands in for the two OpenCV models. A square is a face, its colour says whose, and the darker it is the less it looks like them."""

    def __init__(self, _folder):
        pass

    def faces(self, picture):
        found = []
        for i in range(3):
            where = np.argwhere(picture[..., i].astype(int) - np.delete(picture, i, axis=2).max(axis=2) > 20)
            if len(where):
                (top, left), (bottom, right) = where.min(axis=0), where.max(axis=0) + 1
                look = np.zeros(4)
                look[i] = np.median(picture[top:bottom, left:right, i]) / 255
                look[3] = (1 - look[i] ** 2) ** 0.5
                found.append(face_check.Face((left, top, right - left, bottom - top), look))
        return sorted(found, key=lambda face: -face.height)


class StudioServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        self.data, self.input, self.output = root / "data", root / "input", root / "output"
        for folder in (self.data, self.input, self.output):
            folder.mkdir()

        self.comfy = FakeComfy(self.output)
        server = TestServer(self.comfy.app())
        await server.start_server()
        self.addAsyncCleanup(server.close)

        self.runner = orchestrator.SceneOrchestrator(str(self.data), routes.save_scene)
        self.compiled: list[dict] = []
        self.patch(routes, DATA_DIR=self.data, SCENES_DIR=self.data / "scenes", CONFIG_PATH=self.data / "config.json",
                   PROFILES_PATH=self.data / "cast_profiles.json", scene_runner=self.runner)
        self.patch(compiler, fetch_object_info=lambda _url: {}, validate_compiled_prompt=lambda *_: [],
                   build_director_take_prompt=self.compile)
        self.qc = mock.Mock(return_value={"verdict": "PASS", "score": 8, "summary": "Good.", "fix_prompt": ""})
        self.unload = mock.Mock(return_value=(True, "unloaded"))
        self.patch(llm, extract_review_frames=self.frames, qc_take=self.qc)
        self.patch(llm_client, unload=self.unload)
        self.patch(orchestrator, print=lambda *a, **k: None, SETTLE_S=0.001)
        routes.save_config({"comfy_url": str(server.make_url("")).rstrip("/"), "llm_url": "http://127.0.0.1:1/v1",
                            "comfy_input_dir": str(self.input), "comfy_output_dir": str(self.output)})

        app = web.Application(client_max_size=64 * 1024 * 1024)
        routes.register_routes(app)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.addAsyncCleanup(self.settle)

    async def settle(self):
        self.comfy.open.set()
        if self.runner.active_task:
            self.runner.stop_event.set()
            await asyncio.wait({self.runner.active_task}, timeout=5)

    def patch(self, target, **names):
        for name, value in names.items():
            p = mock.patch.object(target, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)

    def compile(self, _workflow, _info, **kw):
        self.compiled.append(kw)
        last = "stills" if kw.get("stills") else "1"
        faces = {"faces": {"class_type": "CraftyFacePass", "inputs": {}}} if kw.get("faces") else {}
        return {last: {"class_type": "SaveImage" if kw.get("stills") else "CraftyVideoCombine", "inputs": {"clip": not kw.get("new_clip") and kw.get("draft_clip_id")}}, **faces}, {
            "width": 960, "height": 544, "duration": kw["duration"], "combine_node": last, "vault_node": "1",
            "hires_regen": "2K" if (kw.get("engine_overrides") or {}).get("enable_hires_regen") else "Off"}

    def frames(self, video, out_dir, prefix):
        folder = pathlib.Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for label in ("first", "middle", "last"):
            path = folder / f"{prefix}_{label}.jpg"
            path.write_text(f"{pathlib.Path(video).name} {label}")
            rows.append({"label": label, "path": str(path), "time_s": 0})
        return rows

    async def call(self, method, path, body=None, status=200, **kw):
        if body is not None:
            kw["json"] = body
        async with self.client.request(method, API + path, **kw) as r:
            text = await r.text()
            self.assertEqual(r.status, status, text[:400])
            return json.loads(text) if "json" in r.content_type else text

    async def until(self, test, seconds=5):
        for _ in range(int(seconds / 0.005)):
            if test(self.runner.status):
                return
            await asyncio.sleep(0.005)
        self.fail(f"timed out; status = {self.runner.status}")

    async def idle(self):
        await self.until(lambda s: not s["running"])

    async def scene(self, takes=2, **extra):
        made = await self.call("POST", "/scenes", {"name": "Lighthouse", "auto_qc": False, "auto_refine_continuity": False, **extra})
        for i in range(takes):
            await self.call("POST", f"/scenes/{made['id']}/takes", {"take": {
                "title": f"Take {i + 1}", "prompt": f"prompt {i + 1}", "transition": "continue" if i else "new"}})
        return made["id"]

    async def get(self, sid):
        return await self.call("GET", f"/scenes/{sid}")

    async def shoot(self, sid, wait=True, **body):
        await self.call("POST", f"/scenes/{sid}/shoot", body)
        if wait:
            await self.idle()
        return await self.get(sid)

    async def hold_render(self, sid, take=1, **body):
        """Start a shoot and freeze it halfway through the given take."""
        self.comfy.open.clear()
        await self.shoot(sid, wait=False, **body)
        await self.until(lambda s: s["take_index"] == take and s["progress"] == 0.5)

    # ── Editing while a shoot is running ────────────────────────────────────────

    async def test_edits_made_during_a_shoot_are_kept_and_used(self):
        sid = await self.scene(2)
        await self.hold_render(sid)
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"prompt": "my edit", "duration": 8})
        await self.call("PUT", f"/scenes/{sid}", {"brief": "a new brief"})
        self.comfy.open.set()
        await self.idle()
        end = await self.get(sid)
        self.assertEqual((end["brief"], end["takes"][1]["prompt"], end["takes"][1]["status"]), ("a new brief", "my edit", "done"))
        self.assertEqual((self.compiled[1]["prompt_text"], self.compiled[1]["duration"]), ("my edit", 8.0))

    async def test_a_queue_runs_one_shoot_after_the_other_and_stop_leaves_the_rest_waiting(self):
        self.patch(orchestrator, stay_awake=mock.Mock())
        a, b = await self.scene(1), await self.scene(3)
        await self.hold_render(a)
        await self.call("POST", f"/scenes/{b}/shoot", {}, status=409)
        await self.call("POST", f"/scenes/{b}/shoot", {"only_take_index": 7, "queue": True}, status=400)
        for sid, body in ((b, {"only_take_index": 3, "seconds": 60}), (b, {"take_indices": [2]}), (b, {"take_indices": [1, 3]}), (a, {"only_take_index": 1, "recipes": [{}, {"steps": 4}]})):
            await self.call("POST", f"/scenes/{sid}/shoot", {**body, "queue": True})
        self.assertEqual([(job["what"], job["seconds"]) for job in self.runner.status["up_next"]], [("take 3", 60), ("take 2", 0), ("takes 1 and 3", 0), ("take 1 with 2 models", 0)])
        await self.call("PATCH", f"/scenes/{b}/takes/3", {"transition": "new"})
        await self.call("DELETE", f"/scenes/{b}/takes/2")  # so take 3 is take 2 now, and nothing is left of the second job
        self.comfy.open.set()
        await self.until(lambda s: not s["up_next"] and not s["running"])
        ran = [(run["scene_id"], run["what"], run["phase"]) for run in self.runner.status["ran"]]
        self.assertEqual(ran, [(a, "take 1", "done"), (b, "take 2", "done"), (b, "take 2", "error"), (b, "takes 1 and 2", "done"), (a, "take 1 with 2 models", "done")])
        self.assertEqual([call["prompt_text"] for call in self.compiled], ["prompt 1", "prompt 3", "prompt 1", "prompt 3", "prompt 1", "prompt 1"])
        self.assertEqual([call.args[0] for call in orchestrator.stay_awake.call_args_list], [True, False] * 4, "one had nothing left to shoot, and Windows may sleep when all is done")

        await self.hold_render(a)
        waiting = [(await self.call("POST", f"/scenes/{b}/shoot", {"only_take_index": n, "queue": True}))["queued"] for n in (1, 2)]
        await self.call("POST", "/stop")
        await self.idle()
        self.assertEqual((self.runner.status["message"], self.runner.status["up_next"]), ("Shoot stopped.", waiting))
        await self.call("DELETE", f"/queue/{waiting[1]['id']}")
        self.comfy.open.set()
        self.patch(orchestrator, QUEUE_PAUSE=0.05)
        self.patch(routes, _comfy_memory=mock.Mock(side_effect=[OSError(), {}]))
        await self.call("POST", "/queue/start")
        await self.until(lambda s: "goes on as soon as it is back" in s["message"])  # ComfyUI restarts, and nothing is lost by that
        await self.until(lambda s: not s["up_next"] and not s["running"])
        self.assertEqual([(run["what"], run["phase"]) for run in self.runner.status["ran"]], [("take 1", "cancelled"), ("take 1", "done")])

    async def test_an_out_of_date_save_cannot_wipe_a_finished_take(self):
        sid = await self.scene(2)
        stale = await self.get(sid)
        await self.shoot(sid, only_take_index=1)
        await self.hold_render(sid, 2, only_take_index=2)
        stale["takes"][1]["prompt"] = "typed into the old copy"
        await self.call("PUT", f"/scenes/{sid}", stale)
        first = (await self.get(sid))["takes"][0]
        self.assertEqual(first["status"], "done")
        self.assertTrue(first["video_path"])
        self.comfy.open.set()
        await self.idle()
        self.assertEqual([t["status"] for t in (await self.get(sid))["takes"]], ["done", "done"])

    async def test_a_slow_request_cannot_undo_a_quick_save(self):
        """The sidebar, the full-screen window and a browser tab can all have the same scene open."""
        sid = await self.scene(2)
        await self.shoot(sid)
        for method, path, body in (
            ("PUT", "", {"name": "Renamed"}), ("POST", "/takes/2/move", {"to": 1}), ("POST", "/takes/1/use-attempt", {"attempt": 0}),
            ("POST", "/reset", {"mode": "partial"}), ("POST", "/shoot", {"only_take_index": 1}),
        ):
            with self.subTest(path or "save"):
                rest = asyncio.Event()

                async def slowly(text=json.dumps(body).encode()):
                    yield text[:3]
                    await rest.wait()
                    yield text[3:]

                slow = asyncio.create_task(self.client.request(method, f"{API}/scenes/{sid}{path}", data=slowly(), headers={"Content-Type": "application/json"}))
                await asyncio.sleep(0.03)
                await self.call("PUT", f"/scenes/{sid}", {"brief": f"typed during {path}"})
                rest.set()
                self.assertEqual((await slow).status, 200, await (await slow).text())
                await self.idle()
                self.assertEqual((await self.get(sid))["brief"], f"typed during {path}")

    async def test_restructuring_is_refused_during_a_shoot(self):
        sid = await self.scene(2)
        await self.hold_render(sid)
        for method, path, body in (("DELETE", "", None), ("POST", "/reset", {}), ("POST", "/plan", {}), ("DELETE", "/takes/2", None),
                                   ("POST", "/takes/2/move", {"to": 1}), ("POST", "/shoot", {}), ("PUT", "/workflow", {"workflow": None})):
            got = await self.call(method, f"/scenes/{sid}{path}", body, status=409)
            self.assertTrue(got["error"])
        self.comfy.open.set()
        await self.idle()
        self.assertEqual([t["status"] for t in (await self.get(sid))["takes"]], ["done", "done"])
        await self.call("DELETE", f"/scenes/{sid}")
        await self.call("GET", f"/scenes/{sid}", status=404)

    async def test_edits_made_while_the_llm_is_writing_are_kept(self):
        sid = await self.scene(1)
        await self.call("POST", "/config", {"auto_unload_llm": False})  # then the LLM and ComfyUI may work at the same time
        release = asyncio.Event()
        loop = asyncio.get_running_loop()

        def slow_plan(**_kw):
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result(5)
            return [{"index": 1, "title": "Planned", "transition": "new", "duration": 6.0, "beat_goal": "", "prompt": "p"}]

        self.patch(llm, plan_scene=slow_plan)
        planning = asyncio.create_task(self.call("POST", f"/scenes/{sid}/plan", {}))
        await self.until(lambda s: s["llm_job"])
        self.assertEqual(self.runner.status["llm_job"]["kind"], "plan")
        await self.call("PUT", f"/scenes/{sid}", {"brief": "typed while waiting"})
        refused = await self.call("POST", f"/scenes/{sid}/shoot", {}, status=409)  # its takes are about to be replaced
        self.assertIn("planned", refused["error"])
        release.set()
        await planning
        end = await self.get(sid)
        self.assertEqual((end["brief"], [t["title"] for t in end["takes"]]), ("typed while waiting", ["Planned"]))
        self.assertIsNone(self.runner.status["llm_job"])

    async def test_the_llm_waits_for_the_gpu_and_always_gives_it_back(self):
        sid = await self.scene(1)
        await self.hold_render(sid)
        got = await self.call("POST", f"/scenes/{sid}/takes/1/rewrite", {}, status=409)
        self.assertIn("shoot", got["error"].lower())
        self.comfy.open.set()
        await self.idle()
        self.unload.reset_mock()
        freed = len(self.comfy.freed)
        self.patch(llm, plan_scene=mock.Mock(side_effect=ValueError("bad reply")))
        got = await self.call("POST", f"/scenes/{sid}/plan", {}, status=500)
        self.assertEqual(got["error"], "bad reply")
        self.unload.assert_called_once()  # a failed plan used to leave the LLM sitting in VRAM
        self.assertEqual(self.comfy.freed[freed:], [{"unload_models": True, "free_memory": True}], "what was rendered on the canvas makes room for it")

        self.comfy.queue.append("a render started from the canvas")
        got = await self.call("POST", f"/scenes/{sid}/plan", {}, status=409)
        self.assertIn("the same graphics card", got["error"])
        for change in ({"llm_url": "http://192.0.2.7:1234/v1"}, {"llm_url": "http://127.0.0.1:1/v1", "auto_unload_llm": False}):
            with self.subTest("the model runs on another PC, or on a card of its own", **change):
                await self.call("POST", "/config", change)
                await self.call("POST", f"/scenes/{sid}/plan", {}, status=500)
                self.assertEqual(len(self.comfy.freed), freed + 1)

    # ── Stop ────────────────────────────────────────────────────────────────────

    async def test_stop_with_nothing_running_changes_nothing(self):
        self.comfy.queue.append("a render started from the canvas")
        got = await self.call("POST", "/stop", {})
        self.assertFalse(got["stopped"])
        self.assertEqual(self.runner.status["phase"], "idle")
        self.assertEqual(self.comfy.interrupted, [])

    async def test_stop_cancels_only_our_own_job(self):
        sid = await self.scene(1)
        self.comfy.queue.append("canvas")
        self.comfy.open.clear()
        await self.shoot(sid, wait=False)
        await self.until(lambda s: "queue" in s["message"])
        await self.call("POST", "/stop", {})
        await self.idle()
        self.assertEqual((self.comfy.queue, self.comfy.interrupted), (["canvas"], []))
        self.comfy.queue.clear()
        await self.hold_render(sid)
        ours = self.comfy.queue[0]
        await self.call("POST", "/stop", {})
        await self.idle()
        self.assertEqual(self.comfy.interrupted, [ours])
        self.assertEqual((await self.get(sid))["takes"][0]["status"], "cancelled")

    async def test_stop_does_not_wait_for_a_slow_llm(self):
        sid = await self.scene(1, auto_qc=True)
        release = asyncio.Event()
        loop = asyncio.get_running_loop()
        self.qc.side_effect = lambda **_kw: asyncio.run_coroutine_threadsafe(release.wait(), loop).result(5)
        await self.shoot(sid, wait=False)
        await self.until(lambda s: self.qc.called)
        await self.call("POST", "/stop", {})
        await asyncio.wait_for(self.idle(), 1)
        release.set()
        take = (await self.get(sid))["takes"][0]
        self.assertEqual((take["status"], take["selected"], bool(take["video_path"])), ("review", False, True))
        self.assertIn("before", take["error"])

    async def test_smoothing_still_works_after_a_stop(self):
        sid = await self.scene(1)
        await self.hold_render(sid)
        await self.call("POST", "/stop", {})
        await self.idle()
        self.comfy.open.set()
        master = self.output / "Crafty" / "final.mp4"
        master.parent.mkdir(exist_ok=True)
        master.write_text("x")
        await self.call("PUT", f"/scenes/{sid}", {"stitched_path": str(master)})
        got = await self.call("POST", f"/scenes/{sid}/rife60", {"target_fps": 48})
        self.assertTrue(got["stitched_60fps_path"])
        self.assertEqual((self.runner.status["running"], self.runner.status["phase"]), (False, "done"))

    async def test_stopping_a_smoothing_run_gets_an_answer(self):
        sid = await self.scene(0)
        await self.call("PUT", f"/scenes/{sid}", {"stitched_path": __file__})
        self.comfy.open.clear()
        smoothing = asyncio.create_task(self.call("POST", f"/scenes/{sid}/rife60", {"target_fps": 48}, status=409))
        await self.until(lambda s: s["running"] and s["progress"] == 0.5)
        self.assertEqual(self.runner.status["kind"], "rife")
        await self.call("POST", f"/scenes/{sid}/shoot", {}, status=409)
        await self.call("POST", "/stop", {})
        self.assertIn("stopped", (await smoothing)["error"].lower())
        self.assertFalse((await self.get(sid)).get("stitched_60fps_path"))

    # ── Retakes and earlier attempts ────────────────────────────────────────────

    async def test_a_stopped_or_failed_retake_keeps_the_good_one(self):
        sid = await self.scene(1)
        good = (await self.shoot(sid))["takes"][0]
        await self.hold_render(sid, only_take_index=1)
        await self.call("POST", "/stop", {})
        await self.idle()
        kept = (await self.get(sid))["takes"][0]
        for key in ("status", "selected", "video_path", "checkpoint_id", "seed", "frames"):
            self.assertEqual(kept[key], good[key], key)
        self.comfy.open.set()
        self.comfy.error = "CUDA out of memory."
        kept = (await self.shoot(sid, only_take_index=1))["takes"][0]
        self.assertEqual((kept["status"], kept["selected"], kept["video_path"]), ("done", True, good["video_path"]))
        self.assertIn("out of memory", kept["error"])

    async def test_a_render_stopped_in_its_hires_pass_is_finished_from_its_draft(self):
        vault = ContinuityVault(self.data)
        self.patch(orchestrator, get_default_vault=lambda: vault)
        sid = await self.scene(1)
        self.assertIn("no saved draft", (await self.call("POST", f"/scenes/{sid}/shoot", {"take_indices": [1], "finish": "hires"}, status=400))["error"])
        await self.hold_render(sid)
        made_with = {"width": 960, "height": 544, "frame_count": 141, "fps": 24.0, "overlap_frames": 22, "source_clip_id": "clip_before"}
        clip, _ = vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), metadata=made_with)  # what the engine does before the Hi-Res pass
        await self.call("POST", "/stop", {})
        await self.idle()
        take, first = (await self.get(sid))["takes"][0], self.compiled[0]
        self.assertEqual((take["status"], take["draft"]["checkpoint_id"], take["draft"]["seed"]), ("cancelled", clip, first["seed"]))

        # Another size, prompt and seed by now. The draft is finished with the ones it was made with.
        self.comfy.open.set()
        await self.call("PUT", f"/scenes/{sid}", {"width_override": 1280, "height_override": 736, "engine_overrides": {"steps": 4}})
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"prompt": "something else", "seed": 5})
        take, again = (await self.shoot(sid, take_indices=[1], finish="hires"))["takes"][0], self.compiled[-1]
        self.assertEqual({k: again[k] for k in ("draft_clip_id", "seed", "prompt_text", "duration", "width_override", "overlap_frames", "continuation_source_id")},
                         {"draft_clip_id": clip, "seed": first["seed"], "prompt_text": "prompt 1", "duration": 141 / 24, "width_override": 960,
                          "overlap_frames": 22, "continuation_source_id": "clip_before"})
        self.assertEqual(again["engine_overrides"], {"steps": 4, "enable_hires_regen": True})
        self.assertEqual((take["status"], len(take["history"]), take.get("draft")), ("review", 1, None))

        # The pass once more, stopped when the engine has saved it. That is no draft left over: it belongs to the video that the take shows.
        await self.hold_render(sid, take_indices=[1], finish="hires")
        vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=clip, metadata=made_with)
        await self.call("POST", "/stop", {})
        await self.idle()
        self.assertIsNone((await self.get(sid))["takes"][0].get("draft"))

    async def test_a_take_shot_again_can_keep_its_ending(self):
        """The take after it was made from those frames, so that one still fits, and so does everything behind it."""
        vault = ContinuityVault(self.data)
        self.patch(orchestrator, get_default_vault=lambda: vault)
        sid = await self.scene(3, width_override=960, height_override=544, engine_overrides={"enable_hires_regen": False})

        async def shots(*what, **body):
            """Shoot, put into the vault what the engine puts there, and say what each render was asked for."""
            self.compiled.clear()
            for take in (await self.shoot(sid, **body))["takes"]:
                if not vault.has(sid, take["checkpoint_id"]):
                    made_with = {"width": 960, "height": 544, "source_clip_id": take["continued_from"]}
                    vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=take["checkpoint_id"], metadata=made_with)
            return [tuple(c[key] for key in what) for c in self.compiled]

        async def clips():
            return [t["checkpoint_id"] for t in (await self.get(sid))["takes"]]

        async def refused():
            return (await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 2}, status=400))["error"]

        await shots()
        one, old, _three = await clips()
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"keep_ending": True, "duration": 8})
        await self.call("PUT", f"/scenes/{sid}", {"auto_qc": True})
        self.qc.side_effect = [{**self.qc.return_value, "verdict": "FAIL"}, self.qc.return_value]
        self.assertEqual(await shots("ending_clip_id", only_take_index=2), [(old,)] * 2, "also the second time, after a failed review")
        self.qc.side_effect = None
        self.assertEqual(await shots("ending_clip_id", only_take_index=2), [(old,)], "and when that one is shot again")
        new, takes = (await clips())[1], (await self.get(sid))["takes"]
        self.assertEqual((takes[1]["history"][-1]["ending"], takes[2]["continued_from"]), (old, old), "so the page knows that they fit")

        # Held frames get no Hi-Res pass. These have had none, so they get it with the new take, and take 3 starts with that.
        both = {"take_indices": [2, 3], "finish": "hires"}
        self.assertEqual(await shots("ending_clip_id", "continuation_source_id", **both), [("", one), ("", new)])
        self.assertEqual((await self.get(sid))["takes"][1]["history"][-1]["ending"], old, "it still ends on the same frames")
        await self.call("POST", f"/scenes/{sid}/takes/2/use-attempt", {"attempt": 0})
        await shots(take_indices=[2], finish="hires")
        await shots(only_take_index=2)
        again = (await clips())[1]
        self.assertEqual(await shots("ending_clip_id", "continuation_source_id", **both), [(old, one), ("", again)], "now they are finished, and held")

        await self.call("PUT", f"/scenes/{sid}", {"width_override": 1280, "height_override": 736})
        self.assertIn("it was shot at 960x544, and this scene is now 1280x736", await refused())
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"duration": 1})
        await self.call("PUT", f"/scenes/{sid}", {"width_override": 960, "height_override": 544})
        self.assertIn("at least 2 seconds", await refused())
        (self.data / "continuity" / sid / f"{old}.safetensors").unlink()
        self.assertIn("frames are gone", await refused())
        self.assertEqual(await shots("ending_clip_id", take_indices=[2, 3]), [("",)] * 2, "with take 3 there is nothing to keep it for")

    async def test_a_clip_of_your_own_becomes_a_take_that_the_next_one_goes_on_from(self):
        self.patch(routes, media_facts=lambda path, _kind: (960, 544, 7.5 if "mine" in path.name else 0.0, True))
        mine, broken = self.output / "Canvas" / "mine.mp4", self.input / "broken.mp4"
        mine.parent.mkdir()
        for file in (mine, broken):
            file.write_bytes(b"film")
        sid = await self.scene(1)
        shot = (await self.shoot(sid))["takes"][0]
        self.assertEqual([f["filename"] for f in (await self.call("GET", "/input-files?folder=output"))["files"] if "mine" in f["filename"]], ["Canvas/mine.mp4"])
        take = (await self.call("POST", f"/scenes/{sid}/takes/import", {"path": str(mine)}))["take"]
        self.assertEqual((take["index"], take["status"], take["selected"], take["duration"], take["transition"]), (2, "done", True, 7.5, "cut"))
        await self.call("GET", "/media", params={"path": take["video_path"]})  # it got a place among our renders, where the page may play it
        name = f"Crafty/Showrunner/{sid}/mine.mp4"
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "goes on", "transition": "continue"}})
        after = (await self.shoot(sid, only_take_index=3))["takes"][2]
        self.assertEqual((self.compiled[-1]["continuation_source_id"], self.compiled[-1]["continuation_video"]), ("", f"{name} [output]"))
        self.assertEqual(after["continued_from"], take["video_path"], "so the page can say when that clip is replaced")
        vault = ContinuityVault(self.data)
        self.patch(orchestrator, get_default_vault=lambda: vault)
        vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=after["checkpoint_id"])
        await self.shoot(sid, take_indices=[3], finish="hires")
        self.assertEqual(self.compiled[-1]["continuation_video"], f"{name} [output]", "its Hi-Res pass starts on that clip as well")

        took = (await self.call("POST", f"/scenes/{sid}/takes/import", {"path": take["video_path"], "take": shot["uid"]}))["take"]
        self.assertEqual((took["video_path"], took["prompt"], len(took["history"])), (take["video_path"], "prompt 1", 2))
        back = await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": 0})
        self.assertEqual(back["take"]["checkpoint_id"], shot["checkpoint_id"])
        for path in (__file__, str(broken), str(self.data / "config.json")):
            await self.call("POST", f"/scenes/{sid}/takes/import", {"path": path}, status=400 if path == str(broken) else 404)

        self.patch(routes.subprocess, run=lambda cut, **_kw: shutil.copyfile(cut[cut.index("-i") + 1], cut[-1]))
        voice = await self.call("POST", f"/scenes/{sid}/takes/2/voice", {})  # for the cast, so that other takes sound the same
        self.assertEqual((voice["type"], voice["filename"], (self.input / voice["filename"]).read_bytes()), ("audio", "ShowrunnerRefs/voice_take_2.flac", b"film"))

        # Put into a take that is still waiting to be shot, it stays, and the next take goes on from it.
        sid = await self.scene(3)
        await self.hold_render(sid)
        clip = (await self.call("POST", f"/scenes/{sid}/takes/import", {"path": str(mine), "take": "2"}))["take"]["video_path"]
        self.comfy.open.set()
        await self.idle()
        takes = (await self.get(sid))["takes"]
        self.assertEqual((takes[1]["video_path"], len(takes[1]["history"]), takes[2]["continued_from"]), (clip, 1, clip))

    async def test_a_first_render_that_fails_is_marked_as_an_error(self):
        sid = await self.scene(1)
        self.comfy.error = "CUDA out of memory."
        take = (await self.shoot(sid))["takes"][0]
        self.assertEqual((take["status"], take["selected"]), ("error", False))
        self.assertEqual(self.runner.status["phase"], "error")
        self.assertEqual(len(self.comfy.freed), 2, "what was on the canvas before, and its own models: the language model may be next")

    async def test_every_attempt_is_kept_and_any_can_be_used(self):
        sid = await self.scene(1, auto_qc=True, max_retries=1)
        self.qc.side_effect = [
            {"verdict": "FAIL", "score": 4, "summary": "Hand fused.", "fix_prompt": "hands apart"},
            {"verdict": "PASS", "score": 7, "summary": "Better.", "fix_prompt": ""},
        ]
        take = (await self.shoot(sid))["takes"][0]
        first, second = take["history"]
        self.assertEqual([first["prompt"], second["prompt"]], ["prompt 1", "hands apart"])
        self.assertEqual([first["qc"]["score"], second["qc"]["score"]], [4, 7])
        self.assertNotEqual(first["frames"][0]["path"], second["frames"][0]["path"])
        self.assertEqual(take["video_path"], second["video_path"])
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"duration": first["duration"] + 2})
        got = await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": 0})
        used = got["take"]
        self.assertEqual(used["duration"], first["duration"], "the take is as long as the video it now shows")
        self.assertEqual((used["video_path"], used["checkpoint_id"], used["prompt"], used["seed"], used["status"], used["selected"]),
                         (first["video_path"], first["checkpoint_id"], "prompt 1", first["seed"], "done", True))
        await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": 9}, status=404)

        # One that breaks off does not cost those before it
        def breaks_next(**_kw):
            self.comfy.error = "CUDA out of memory."
            return {"verdict": "PASS", "score": 8, "summary": "Good.", "fix_prompt": ""}

        self.qc.side_effect = breaks_next
        await self.call("PUT", f"/scenes/{sid}", {"variations_per_take": 3})
        take = (await self.shoot(sid, only_take_index=1))["takes"][0]
        self.assertEqual((take["status"], take["selected"], take["error"], len(take["history"]), take["video_path"]), ("done", True, "", 3, take["history"][2]["video_path"]))
        self.assertNotIn("rendering", take)

    async def test_a_failed_take_holds_back_only_the_takes_that_go_on_from_it(self):
        self.patch(orchestrator, get_default_vault=lambda: mock.Mock(has=lambda *_: True, about=lambda *_: {}, list_clips=lambda *_: []))
        sid = await self.scene(5, auto_qc=True, max_retries=0, engine_overrides={"enable_hires_regen": True, "regen_target": "2K"})
        await self.call("PATCH", f"/scenes/{sid}/takes/4", {"transition": "cut"})
        passes, fails = {"verdict": "PASS", "score": 8, "summary": "Good.", "fix_prompt": ""}, {"verdict": "FAIL", "score": 3, "summary": "Frozen.", "fix_prompt": "she runs"}

        async def shots(verdict, **body):
            self.qc.side_effect = lambda take, **_kw: verdict(take["index"], sum(c["take_index"] == take["index"] for c in self.compiled))
            self.compiled.clear()
            takes = (await self.shoot(sid, **body))["takes"]
            return [f"{c['take_index']}{'+' * c['engine_overrides']['enable_hires_regen']}" for c in self.compiled], [t["status"] for t in takes]

        got = await shots(lambda index, _try: fails if index == 2 else passes)
        self.assertEqual(got, (["1", "2", "4", "5", "1+", "4+", "5+"], ["done", "review", "planned", "done", "done"]), "+ is the Hi-Res pass")
        self.assertEqual(self.runner.status["message"], "Shoot finished. Take 2 needs your review. Take 3 waits for the one before it.")

        await self.call("PUT", f"/scenes/{sid}", {"continue_on_review": True})
        got = await shots(lambda index, times: fails if index == 2 and times == 1 else passes, take_indices=[2, 3])
        self.assertEqual((got, self.compiled[1]["prompt_text"]), ((["2", "2", "3", "2+", "3+"], ["done"] * 5), "she runs"), "a second round, with the corrected prompt")
        got = await shots(lambda *_: fails, take_indices=[2, 3])
        self.assertEqual(got, (["2", "2", "3", "3"], ["done", "review", "review", "done", "done"]), "then take 3 goes on from the clip there is")
        await self.call("PUT", f"/scenes/{sid}", {"auto_qc": False})
        got = await shots(lambda *_: passes, take_indices=[4, 5])
        self.assertEqual(got[0], ["4", "5", "4+", "5+"], "without reviews too: a pass that fails at night costs neither the draft nor the takes behind it")
        await self.call("PUT", f"/scenes/{sid}", {"auto_qc": True})
        self.comfy.error = "CUDA out of memory."
        await shots(lambda *_: passes, take_indices=[1, 4])
        self.assertEqual(self.runner.status["message"], "Shoot finished. Takes 2 and 3 need your review. Takes 1 and 4 could not be shot again and keep the videos they had.")
        await self.call("POST", f"/scenes/{sid}/reset", {})
        self.assertEqual(await shots(lambda *_: passes), (["1", "4", "1", "4"], ["error", "planned", "planned", "error", "planned"]))
        self.assertEqual(self.runner.status["message"], "Shoot finished. Takes 1 and 4 failed. Takes 2, 3 and 5 wait for the ones before them.")

    # ── Faces ───────────────────────────────────────────────────────────────────

    async def test_faces_are_compared_with_the_photo_of_each_person(self):
        self.patch(face_check, Reader=FaceReader, missing=lambda _folder: {})
        red, green, blue = (255, 0, 0), (0, 255, 0), (0, 0, 255)

        def draw(*squares):
            im = Image.new("RGB", (320, 240))
            for i, colour in enumerate(squares):
                im.paste(colour, (20 + 100 * i, 40, 100 + 100 * i, 140))
            return im

        cast = []
        for name, squares in (("Mara", [red]), ("Tom", [green]), ("Harbour", []), ("Crowd", [red, blue])):
            draw(*squares).save(self.input / f"{name}.png")
            cast.append({"type": "image", "filename": f"{name}.png", "label": name, "abs_path": str(self.input / f"{name}.png"), "enabled": True})
        sid = await self.scene(0, cast_items=cast)
        take = (await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "<Picture 1> and <Picture 2> at <Picture 3>, before <Picture 4>"}}))["take"]

        async def clip(name, *parts, prompt=""):
            """A second of video for each part, as one more attempt of the take."""
            with av.open(str(self.input / name), "w") as film:
                stream = film.add_stream("mpeg4", rate=24, width=320, height=240, pix_fmt="yuv420p", bit_rate=4_000_000)
                for part in parts:
                    for _ in range(24):
                        film.mux(stream.encode(av.VideoFrame.from_image(draw(*part))))
                film.mux(stream.encode())
            if prompt:
                await self.call("PATCH", f"/scenes/{sid}/takes/1", {"prompt": prompt})
            await self.call("POST", f"/scenes/{sid}/takes/import", {"path": str(self.input / name), "take": take["uid"]})

        mara, tom = (160, 0, 0), (0, 130, 0)
        await clip("both.mp4", [tom, mara])
        await clip("wrong.mp4", [blue, tom])
        await clip("drifts.mp4", [mara], [mara], [(50, 0, 0)])
        await clip("leaves.mp4", [mara, blue], [mara, blue], [blue], prompt="<Picture 1> meets a stranger")
        await clip("cut.mp4", [mara], [blue], [blue])
        await self.call("PUT", f"/scenes/{sid}", {"refmods": [{"name": "Ida", "enabled": True, "inside": {"picture": 2}}]})
        await clip("ida.mp4", [blue], prompt="<Picture 1> listens to <Picture 5>")
        history = (await self.call("POST", f"/scenes/{sid}/takes/1/faces"))["take"]["history"]
        got = [[(p["name"], p["verdict"], p["drifts"], p["frames"]) for p in attempt["faces"]] for attempt in history]
        self.assertEqual(got, [
            [("Mara", "same", False, 12), ("Tom", "same", False, 12)],
            [("Mara", "other", False, 12), ("Tom", "same", False, 12)],
            [("Mara", "same", True, 12), ("Tom", "unseen", False, 0)],
            [("Mara", "same", False, 8)],
            [("Mara", "unsure", True, 12)],
            [("Mara", "unsure", False, 12)],
        ], "a place and a crowd are nobody, whoever stood beside Mara is not her when she has left, nobody takes her place by having a shot of their own, and it may be Ida that we see")
        self.assertAlmostEqual(history[0]["faces"][0]["score"], 160 / 255, delta=0.03)
        self.assertAlmostEqual(history[2]["faces"][0]["worst_score"], 50 / 255, delta=0.03)
        for key in ("photo", "worst"):
            async with self.client.get(API + "/media", params={"path": history[0]["faces"][0][key]}) as picture:
                self.assertEqual((picture.status, picture.content_type), (200, "image/jpeg"), "the page shows them side by side")
        small = Image.new("RGB", (320, 240))
        small.paste(red, (20, 40, 60, 90))
        small.save(self.input / "Mara.png")
        history = (await self.call("POST", f"/scenes/{sid}/takes/1/faces"))["take"]["history"]
        self.assertEqual([p["verdict"] for p in history[1]["faces"]], ["unsure", "same"], "a face of 50 pixels on the photo cannot rule anybody out")
        await self.call("PUT", f"/scenes/{sid}", {"use_workflow_refs": True})
        history = (await self.call("POST", f"/scenes/{sid}/takes/1/faces"))["take"]["history"]
        self.assertFalse(any(attempt["faces"] for attempt in history), "H3 gets the people in the workflow file then, not this cast")

    async def test_a_close_up_of_a_face_comes_out_of_the_full_photo(self):
        photo = Image.new("RGB", (3000, 4000), (90, 90, 90))
        photo.paste((255, 0, 0), (1400, 600, 1600, 860))
        turned = photo.getexif()
        turned[0x0112] = 6  # a phone lays the picture on its side and says so
        photo.rotate(90, expand=True).save(self.input / "keeper.png", exif=turned)
        crowd = photo.copy()
        crowd.paste((0, 0, 255), (400, 600, 600, 860))
        crowd.save(self.input / "crowd.png")
        keeper, crowd = str(self.input / "keeper.png"), str(self.input / "crowd.png")
        self.patch(face_check, Reader=FaceReader, missing=lambda _folder: {"why": "no models"})
        self.assertEqual(await self.call("GET", "/faces/size", params={"path": keeper}), {"high": 0})
        self.patch(face_check, missing=lambda _folder: {})
        self.assertAlmostEqual((await self.call("GET", "/faces/size", params={"path": keeper}))["high"], 260, delta=3)
        self.assertEqual(await self.call("GET", "/faces/size", params={"path": crowd}), {"high": 0})
        got = await self.call("POST", "/faces/close-up", {"path": keeper})
        self.assertEqual((got["filename"], got["type"]), ("ShowrunnerRefs/keeper_face.png", "image"))
        with Image.open(got["abs_path"]) as cut:
            self.assertEqual(cut.size, (got["width"], got["height"]))
            self.assertAlmostEqual(cut.width, 650, delta=8)
            box = Image.fromarray(np.asarray(cut)[..., 0] > 200).getbbox()
            self.assertAlmostEqual(box[3] - box[1], 260, delta=3, msg="every pixel of the photo, not of a smaller copy")
        await self.call("POST", "/faces/close-up", {"path": crowd}, status=400)
        await self.call("POST", "/faces/close-up", {"path": str(self.data / "config.json")}, status=404)

    async def test_a_take_with_the_wrong_face_is_shot_again_with_the_same_prompt(self):
        def mara(score, verdict):
            return [{"name": "Mara", "score": score, "verdict": verdict, "drifts": False, "frames": 9}]

        look = mock.Mock(side_effect=[mara(0.1, "other"), mara(0.62, "same")])
        self.patch(face_check, missing=lambda _folder: {})
        self.patch(orchestrator, compare_faces=look)
        sid = await self.scene(1, auto_qc=True, max_retries=1)
        take = (await self.shoot(sid))["takes"][0]
        first, second = take["history"]
        self.assertEqual([(a["prompt"], a["qc"]["verdict"]) for a in take["history"]], [("prompt 1", "FAIL"), ("prompt 1", "PASS")])
        self.assertNotEqual(first["seed"], second["seed"])
        self.assertEqual((take["status"], take["video_path"], self.qc.call_count), ("done", second["video_path"], 1), "a measured face needs no opinion")
        self.assertIn("Mara is the person on the photo (0.62", self.qc.call_args.kwargs["facts"])

        # A locked seed counts for the first try. In the second round of a night it would give the same wrong face once more.
        look.side_effect = [mara(0.1, "other"), mara(0.62, "same")]
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"lock_seed": True, "seed": 42})
        await self.call("PUT", f"/scenes/{sid}", {"max_retries": 0, "continue_on_review": True})
        first, second = (await self.shoot(sid))["takes"][0]["history"][-2:]
        self.assertEqual((first["seed"], second["seed"] == 42, second["prompt"]), (42, False, "prompt 1"))

        # Without reviews it only informs, and the most alike of several attempts is used. A check that fails harms nothing.
        look.side_effect = [mara(0.3, "unsure"), mara(0.1, "other"), RuntimeError("no such codec")]
        await self.call("PUT", f"/scenes/{sid}", {"auto_qc": False, "variations_per_take": 3})
        take = (await self.shoot(sid, only_take_index=1))["takes"][0]
        self.assertEqual((take["status"], take["video_path"], len(take["history"])), ("done", take["history"][4]["video_path"], 7))
        await self.call("PUT", f"/scenes/{sid}", {"check_faces": False, "variations_per_take": 1})
        await self.shoot(sid, only_take_index=1)
        self.assertEqual(look.call_count, 7)

    async def test_fixed_faces_are_a_new_attempt_of_the_same_draft(self):
        lacks, sound = {"why": "Two small files are missing.", "fetch": True}, mock.Mock(side_effect=lambda _old, new: new)
        self.patch(face_check, missing=lambda _folder: lacks)
        self.patch(orchestrator, with_the_sound_of=sound, compare_faces=lambda *_: [])
        sid = await self.scene(3)
        one, two, _ = (await self.shoot(sid, take_indices=[1, 2]))["takes"]

        async def refused(status, *takes):
            return (await self.call("POST", f"/scenes/{sid}/shoot", {"take_indices": takes, "finish": "faces"}, status=status))["error"]

        self.assertEqual(await refused(409, 2), lacks["why"])
        lacks.clear()
        self.assertIn("no video of take 3", await refused(400, 2, 3))
        take = (await self.shoot(sid, take_indices=[2], finish="faces"))["takes"][1]
        old, new = take["history"]
        name = {t["index"]: f"Crafty/{pathlib.Path(t['video_path']).name} [output]" for t in (one, two)}
        self.assertEqual(self.compiled[-1]["faces"], {"film": name[2], "before": name[1]}, "it goes on from take 1, so the faces do too")
        self.assertEqual((take["video_path"], take["status"], take["selected"]), (new["video_path"], "done", True))
        self.assertEqual([new[key] == old[key] for key in ("video_path", "checkpoint_id", "continued_from", "prompt", "seed")], [False, True, True, True, True])
        self.assertEqual((new["fixed"]["report"], self.runner.status["message"]), ("Mara: drawn again.", "Take 2: Mara: drawn again."))
        self.assertEqual((new["fixed"]["of"], new["draft_seconds"]), (old["video_path"], old["render_seconds"]))
        sound.assert_called_once_with(old["video_path"], new["video_path"])

        self.comfy.faces = {"faces": 0, "report": "Nothing to fix."}
        take = (await self.shoot(sid, take_indices=[1], finish="faces"))["takes"][0]
        self.assertEqual((take["video_path"], take["status"], len(take["history"])), (one["video_path"], "done", 1))
        self.assertEqual((take["history"][0]["fixed"]["report"], self.runner.status["phase"]), ("Nothing to fix.", "done"))

        self.comfy.faces = {"faces": 1, "report": "Mara: drawn again."}
        Image.new("RGB", (64, 64)).save(self.input / "mara.png")
        await self.call("PUT", f"/scenes/{sid}", {"fix_faces": True, "cast_items": [{"type": "image", "filename": "mara.png", "label": "Mara"}]})
        takes = (await self.shoot(sid, take_indices=[2, 3]))["takes"]
        self.assertEqual([[bool(a.get("fixed")) for a in t["history"]][-2:] for t in takes[1:]], [[False, True]] * 2, "then every shoot does it by itself")
        self.assertEqual([bool(c.get("faces")) for c in self.compiled[-4:]], [False, False, True, True], "after all of them are shot")

    async def test_the_face_models_come_on_request_and_only_if_they_are_the_right_files(self):
        right = {"finder.onnx": b"finds faces", "reader.onnx": b"tells them apart"}
        sent = {**right, "reader.onnx": b"something else"}
        self.patch(face_check, _has_opencv=lambda: True, MODELS=tuple((n, len(d), hashlib.sha256(d).hexdigest(), "https://example.invalid/") for n, d in right.items()),
                   urllib=mock.Mock(**{"request.urlopen": lambda url, timeout: io.BytesIO(sent[url.rsplit("/")[-1]])}))
        self.assertTrue((await self.call("GET", "/health"))["faces"]["fetch"])
        await self.call("POST", "/faces/models", status=409)
        models = self.input.parent / "models"
        models.mkdir()
        self.assertIn("thrown away", (await self.call("POST", "/faces/models", status=502))["error"])
        self.assertEqual([f.name for f in (models / "face_check").iterdir()], ["finder.onnx"])
        sent.update(right)
        await self.call("POST", "/faces/models")
        self.assertEqual((await self.call("GET", "/health"))["faces"], {})

    async def test_a_rewrite_keeps_the_render_you_already_have(self):
        sid = await self.scene(1)
        good = (await self.shoot(sid))["takes"][0]
        self.patch(llm, rewrite_single_take=lambda **_kw: {"title": "Calmer", "beat_goal": "g", "prompt": "calm hands"})
        take = (await self.call("POST", f"/scenes/{sid}/takes/{good['uid']}/rewrite", {"feedback": "calmer"}))["take"]
        self.assertEqual((take["title"], take["prompt"]), ("Calmer", "calm hands"))
        self.assertEqual((take["video_path"], take["status"], take["selected"]), (good["video_path"], "done", True))
        self.assertEqual(take["history"][0]["prompt"], "prompt 1", "the UI compares these to say the prompt has changed")

    async def test_accepting_a_take_settles_its_review(self):
        sid = await self.scene(1, auto_qc=True, max_retries=0)
        self.qc.return_value = {"verdict": "FAIL", "score": 3, "summary": "Frozen.", "fix_prompt": ""}
        take = (await self.shoot(sid))["takes"][0]
        self.assertEqual((take["status"], take["selected"]), ("review", False))
        take = (await self.call("PATCH", f"/scenes/{sid}/takes/1", {"selected": True}))["take"]
        self.assertEqual((take["status"], take["selected"], take["error"]), ("done", True, ""))

    async def test_shooting_the_rest_leaves_finished_takes_alone(self):
        sid = await self.scene(3)
        done = (await self.shoot(sid, only_take_index=1))["takes"][0]["video_path"]
        end = await self.shoot(sid, take_indices=[2, 3])
        self.assertEqual([c["take_index"] for c in self.compiled], [1, 2, 3])
        self.assertEqual(end["takes"][0]["video_path"], done)
        self.assertEqual(self.compiled[1]["continuation_source_id"], end["takes"][0]["checkpoint_id"])
        self.assertEqual(end["takes"][1]["continued_from"], end["takes"][0]["checkpoint_id"])
        await self.call("POST", f"/scenes/{sid}/shoot", {"take_indices": []}, status=400)

    async def test_a_shoot_that_cannot_work_is_refused_up_front(self):
        empty = await self.scene(0)
        self.assertIn("Plan", (await self.call("POST", f"/scenes/{empty}/shoot", {}, status=400))["error"])
        sid = await self.scene(2)
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"prompt": "   "})
        self.assertIn("Take 2", (await self.call("POST", f"/scenes/{sid}/shoot", {}, status=400))["error"])
        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 7}, status=400)

    async def test_a_shoot_with_a_missing_picture_is_refused_up_front(self):
        """H3 skips a file it cannot find, and then every later <Picture N> means the next person along."""
        (self.input / "here.png").write_bytes(b"x")
        (self.output / "render.png").write_bytes(b"x")
        cast = [{"type": "image", "filename": f, "enabled": True} for f in ("here.png", "render.png", "gone.png", "")]
        sid = await self.scene(1, cast_items=cast)
        self.assertIn("gone.png is no longer in", (await self.call("POST", f"/scenes/{sid}/shoot", {}, status=400))["error"])
        cast[2]["enabled"] = False
        await self.call("PUT", f"/scenes/{sid}", {"cast_items": cast})
        self.assertEqual((await self.shoot(sid))["takes"][0]["status"], "done")

    async def test_losing_comfyui_mid_render_says_so(self):
        sid = await self.scene(1)
        self.patch(orchestrator, _QUEUE_POLL_S=0.01)
        self.comfy.drop_socket = "dead"
        take = (await self.shoot(sid))["takes"][0]
        self.assertIn("Lost the connection to ComfyUI", take["error"])

    async def test_a_render_survives_a_dropped_live_connection(self):
        sid = await self.scene(1)
        self.patch(orchestrator, _QUEUE_POLL_S=0.01)
        self.comfy.drop_socket = "alive"
        self.comfy.open.clear()
        await self.shoot(sid, wait=False)
        await self.until(lambda s: "Still waiting" in s["message"])
        self.comfy.open.set()
        await self.idle()
        self.assertEqual((await self.get(sid))["takes"][0]["status"], "done")

    # ── Takes: add, edit, move, remove ──────────────────────────────────────────

    async def test_takes_can_be_added_edited_moved_and_removed(self):
        sid = await self.scene(3)
        await self.shoot(sid)
        before = (await self.get(sid))["takes"]
        third = before[2]
        kept = pathlib.Path(third["frames"][0]["path"])
        content = kept.read_text()
        got = await self.call("DELETE", f"/scenes/{sid}/takes/{before[1]['uid']}")
        self.assertEqual(got["removed"]["title"], "Take 2")
        self.assertEqual([(t["index"], t["title"]) for t in got["scene"]["takes"]], [(1, "Take 1"), (2, "Take 3")])
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "fresh", "transition": "cut"}})
        await self.shoot(sid, only_take_index=3)
        self.assertEqual(kept.read_text(), content, "a new take overwrote another take's review frames")
        got = await self.call("POST", f"/scenes/{sid}/takes", {"take": before[1], "at": 2})
        self.assertEqual([t["title"] for t in got["scene"]["takes"]], ["Take 1", "Take 2", "Take 3", "Take 3"])
        self.assertEqual(len({t["uid"] for t in got["scene"]["takes"]}), 4)
        got = await self.call("POST", f"/scenes/{sid}/takes/{third['uid']}/move", {"to": 1})
        self.assertEqual([(t["index"], t["title"]) for t in got["scene"]["takes"]][:2], [(1, "Take 3"), (2, "Take 1")])
        self.assertEqual(got["scene"]["takes"][0]["transition"], "new", "nothing comes before the first take")

    async def test_only_editable_take_fields_can_be_edited(self):
        sid = await self.scene(1)
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"video_path": "/anything.mp4"}, status=400)
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"transition": "wipe"}, status=400)
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"duration": "long"}, status=400)
        await self.call("PATCH", f"/scenes/{sid}/takes/9", {"title": "x"}, status=404)
        take = (await self.call("PATCH", f"/scenes/{sid}/takes/1", {"seed": 42, "lock_seed": True, "duration": 500}))["take"]
        self.assertEqual((take["seed"], take["lock_seed"], take["duration"]), (42, True, 60.0))
        self.assertEqual((await self.shoot(sid))["takes"][0]["seed"], 42)

    # ── What a render will cost ─────────────────────────────────────────────────

    async def test_each_take_is_priced_by_what_it_really_sends(self):
        cast = [{"type": "audio", "filename": name, "label": name, "enabled": on, "h3_tokens": 1000 * (i + 1)}
                for i, (name, on) in enumerate([("a.wav", True), ("off.wav", False), ("b.wav", True)])]
        body = {"width": 960, "height": 544, "duration": 6, "overlap_frames": 22, "cast_items": cast, "takes": [
            {"uid": "one", "duration": 6, "transition": "new", "prompt": "Hears <Audio 2>."},
            {"uid": "all", "duration": 6, "transition": "continue", "prompt": "No tags, so everything is sent."},
            {"uid": "long", "duration": 12, "transition": "cut", "prompt": "Hears <Audio 1>."},
        ]}
        got = (await self.call("POST", "/token-estimate", {**body, "smart_ref_filter": True}))["per_take"]
        everything = (await self.call("POST", "/token-estimate", {**body, "smart_ref_filter": False}))["per_take"]
        self.assertEqual({uid: take["refs_sent"] for uid, take in got.items()}, {"one": 1, "all": 2, "long": 1})
        self.assertEqual({take["refs_sent"] for take in everything.values()}, {2})
        self.assertEqual(everything["one"]["total_tokens"] - got["one"]["total_tokens"], 1000, "a.wav is not mentioned")
        self.assertEqual(got["all"]["total_tokens"], everything["one"]["total_tokens"], "the overlap is held in place, so it is free")
        guided = (await self.call("POST", "/token-estimate", {**body, "overlap_anchor": "guide"}))["per_take"]
        self.assertGreater(guided["all"]["total_tokens"], everything["one"]["total_tokens"], "guide frames are not")
        self.assertGreater(got["long"]["total_tokens"], got["one"]["total_tokens"], "a longer take costs more")
        self.assertEqual(got["one"]["level"], "fast")

    async def test_a_take_that_mentions_a_refmod_is_priced_too(self):
        mods = [{"name": f"{n}.safetensors", "label": n, "enabled": True, "inside": {"picture": 2}} for n in ("Coat", "Lamp")]
        takes = [{"uid": "one", "duration": 6, "prompt": "She holds <Picture 3-4>."}, {"uid": "none", "duration": 6, "prompt": "No tags."}]
        got = (await self.call("POST", "/token-estimate", {"width": 960, "height": 544, "refmods": mods, "takes": takes}))["per_take"]
        self.assertEqual({uid: take["refs_sent"] for uid, take in got.items()}, {"one": 1, "none": 2})
        self.assertGreater(got["none"]["total_tokens"], got["one"]["total_tokens"])

    async def test_a_bug_in_the_server_is_reported_as_one(self):
        self.patch(routes, _scene_workflow_parts=lambda *_: {}["width"])
        said = (await self.call("POST", "/token-estimate", {}, status=500))["error"]
        self.assertEqual(said, "Something went wrong inside Showrunner (KeyError: 'width'). The ComfyUI console has the details.")

    async def test_a_scene_without_its_own_canvas_is_priced_at_the_workflows_size(self):
        workflow = self.data / "mine.json"
        workflow.write_text(json.dumps({"nodes": [{"type": "CraftyShowrunnerDirector", "widgets_values": ["minimax_h3", "REF2VA", 960, 544]}]}))
        routes.save_config({"workflow_path": str(workflow)})
        got = await self.call("POST", "/token-estimate", {"duration": 6})
        self.assertEqual((got["width"], got["height"]), (960, 544))

    async def test_a_scene_is_shot_with_the_workflow_and_the_loras_from_the_canvas(self):
        used = []
        self.patch(compiler, build_director_take_prompt=lambda path, info, **kw: (used.append((path, kw["loras"])), self.compile(path, info, **kw))[1])
        stack = {f"{k}_{i}": v for i, name in enumerate(["film.safetensors", "sub\\coat.safetensors", "None"], 1) for k, v in (("lora", name), ("strength", 0.8), ("enabled", i < 3))}
        canvas = {"1": {"class_type": "CraftyShowrunnerDirector", "inputs": {"width": 832, "height": 480}},
                  "2": {"class_type": "CraftyLoraStacker", "inputs": stack},
                  "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "mine.safetensors"}}}
        sid = await self.scene(3)
        file = routes.load_config()["workflow_path"]
        before = await self.call("GET", f"/scenes/{sid}/loras")
        self.assertEqual((before["loras"], before["from_canvas"], before["file"]), ([], False, pathlib.Path(file).name))
        await self.call("PUT", f"/scenes/{sid}/workflow", {"workflow": {"1": {"class_type": "Note", "inputs": {}}}}, status=400)
        await self.call("PUT", f"/scenes/{sid}/workflow", {"workflow": canvas})
        got = await self.call("GET", f"/scenes/{sid}/loras")
        self.assertEqual([(lora["name"], lora["strength"]) for lora in got["loras"]], [("film.safetensors", 0.8), ("sub\\coat.safetensors", 0.8)])
        self.assertEqual((got["files"], got["takes_loras"], got["from_canvas"]), (["mine.safetensors"], True, True))
        self.assertEqual((await self.call("POST", "/token-estimate", {"scene_id": sid}))["width"], 832)

        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"loras": {"film.safetensors": 0, "sub/coat.safetensors": 0.5}})
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"loras": {"film.safetensors": "loud"}}, status=400)
        await self.call("POST", f"/scenes/{sid}/shoot", {})
        await self.idle()
        self.assertTrue(all(path == str(self.data / "workflows" / f"{sid}.json") for path, _ in used), used)
        self.assertEqual([loras and [(lora["enabled"], lora["strength"]) for lora in loras] for _, loras in used], [None, [(False, 0.8), (True, 0.5)], None])

        await self.call("PUT", f"/scenes/{sid}", {"loras": [{"name": "other.safetensors", "strength": 1, "enabled": True}]})
        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 1})
        await self.idle()
        self.assertEqual([lora["name"] for lora in used[-1][1]], ["other.safetensors"])
        self.assertNotIn("other.safetensors", json.dumps(await self.call("GET", f"/scenes/{sid}/export?mode=share")))
        await self.call("PUT", f"/scenes/{sid}/workflow", {"workflow": None})
        self.assertEqual((routes.scene_workflow(sid, routes.load_config()), (await self.get(sid))["loras"]), (pathlib.Path(file), None))

    async def test_several_models_shoot_the_same_take_and_it_keeps_its_video(self):
        canvas = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "h3\\plain.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "upscaler.safetensors"}},
            "3": {"class_type": "CraftyLoraStacker", "inputs": {"model": ["1", 0]}},
            "4": {"class_type": "CraftyH3SamplerEngine", "inputs": {"model": ["3", 0]}},
        }
        info = {"UNETLoader": {"input": {"required": {"unet_name": [["h3\\plain.safetensors", "merge.safetensors"]]}}}}
        self.assertEqual(compiler._set_model(canvas, "", info), "h3\\plain.safetensors")
        self.assertEqual(compiler._set_model(canvas, "Merge.safetensors", info), "merge.safetensors")
        self.assertEqual([canvas[k]["inputs"]["unet_name"] for k in "12"], ["merge.safetensors", "upscaler.safetensors"])
        with self.assertRaisesRegex(ValueError, "no Crafty Text Encoder"):
            compiler._set_text_encoder(canvas, "qwen_32b.safetensors", info)
        canvas["5"] = {"class_type": "CraftyTextEncoderLoader", "inputs": {"clip_name": "qwen_9b.safetensors", "enable_platos_key": True, "enable_vision_key": True}}
        for name, key in (("", True), ("qwen_32b.safetensors", False), ("qwen_9b.safetensors", True)):
            compiler._set_text_encoder(canvas, name, info)
            self.assertEqual({canvas["5"]["inputs"][k] for k in ("enable_platos_key", "enable_vision_key")}, {key}, "only the 32B does without Plato's Key")

        used = []

        def shot(path, info, **kw):
            if kw["model"] == "gone.safetensors":
                raise ValueError("gone.safetensors is not among the models that ComfyUI finds.")
            used.append((kw["model"], kw["seed"], kw["loras"], kw["engine_overrides"]))
            api, meta = self.compile(path, info, **kw)
            return api, {**meta, "model": kw["model"] or "plain.safetensors", "text_encoder": kw["text_encoder"], "engine": {"steps": kw["engine_overrides"].get("steps", 8)}}

        self.patch(compiler, build_director_take_prompt=shot)
        sid = await self.scene(2, engine_overrides={"enable_hires_regen": True, "sampler_name": "euler"})
        await self.shoot(sid, only_take_index=1)
        before, used[:] = (await self.get(sid))["takes"][0], []
        rows = [{}, {"model": "gone.safetensors"}, {"model": "merge.safetensors", "text_encoder": "qwen_32b.safetensors", "loras": [{"name": "turbo.safetensors", "strength": 1}], "steps": 12}]
        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 1, "recipes": []}, status=400)
        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 1, "recipes": rows, "seeds": 2})
        await self.idle()
        self.assertIn("2 of 3 models", self.runner.status["message"])
        self.assertIn("Take 1, draft 6 of 6: ", " ".join(self.runner.status["logs"]))
        seeds = [before["seed"], used[1][1]]
        turbo = [{"name": "turbo.safetensors", "strength": 1.0}]
        self.assertEqual([(m, s, l) for m, s, l, _ in used], [("", seeds[0], None), ("", seeds[1], None), ("merge.safetensors", seeds[0], turbo), ("merge.safetensors", seeds[1], turbo)])
        self.assertTrue(all(e["enable_hires_regen"] is False and e["sampler_name"] == "euler" for *_, e in used), "only drafts, and the rest as in the scene")
        take = (await self.get(sid))["takes"][0]
        self.assertEqual({k: take[k] for k in before if k != "history"}, {k: before[k] for k in before if k != "history"})
        tried = take["history"][len(before["history"]):]
        self.assertEqual([(a["model"], a["text_encoder"], a["engine"]["steps"]) for a in tried], [("plain.safetensors", "", 8)] * 2 + [("merge.safetensors", "qwen_32b.safetensors", 12)] * 2)
        self.assertEqual(len({a["compared"] for a in tried}), 1)

        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 2, "recipes": rows[2:]})
        await self.idle()
        take = (await self.get(sid))["takes"][1]
        self.assertEqual((take["status"], take["selected"], bool(take["video_path"])), ("review", False, True), "nobody has chosen it yet")

    async def test_several_refiners_finish_the_same_draft(self):
        """Every pass is a clip of its own. Whichever you choose, the take after it still fits, and goes on from that one."""
        vault = ContinuityVault(self.data)
        self.patch(orchestrator, get_default_vault=lambda: vault)
        sid = await self.scene(2, engine_overrides={"enable_hires_regen": False, "regen_lora_strength": 0.5})
        for take in (await self.shoot(sid))["takes"]:
            vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=take["checkpoint_id"], metadata={"source_clip_id": take["continued_from"]})
        vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id="stopped")  # of a retake: not what the take shows, and nobody has forgotten it
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"draft": {"checkpoint_id": "stopped"}})
        one, two = (await self.get(sid))["takes"]
        self.compiled.clear()
        rows = [{"regen_refiner_lora": "a.safetensors"}, {"regen_refiner_lora": "b.safetensors", "regen_lora_strength": 1, "regen_clean_finish": False}]
        await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 1, "finish": "hires", "recipes": rows, "seeds": 3})
        await self.idle()
        now = {"enable_hires_regen": True, "regen_lora_strength": 0.5, "regen_refiner_lora": "a.safetensors"}
        self.assertEqual([c["engine_overrides"] for c in self.compiled], [now, {**now, "regen_lora_strength": 1.0, "regen_refiner_lora": "b.safetensors", "regen_clean_finish": False}])
        self.assertEqual({(c["draft_clip_id"], c["seed"]) for c in self.compiled}, {(one["checkpoint_id"], one["seed"])}, "the same draft and noise")
        take = (await self.get(sid))["takes"][0]
        self.assertEqual({k: take[k] for k in one if k != "history"}, {k: one[k] for k in one if k != "history"}, "it keeps what it shows")

        await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": 2})
        used = (await self.get(sid))["takes"][0]
        self.assertEqual((used["history"][2]["ending"], used["checkpoint_id"] in (one["checkpoint_id"], take["history"][1]["checkpoint_id"])), (two["continued_from"], False))
        for attempt in (2, 1):
            used = (await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": attempt}))["take"]
            await self.shoot(sid, take_indices=[2], finish="hires")
            self.assertEqual(self.compiled[-1]["continuation_source_id"], used["checkpoint_id"], "also when take 2 was finished on the other one before")
            vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=two["checkpoint_id"], metadata={"source_clip_id": used["checkpoint_id"]})

        # Compared once more from the version you chose: again the whole draft, also the end that an earlier pass has finished.
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"draft": None})
        await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": 0})
        for body in ({"take_indices": [1]}, {"only_take_index": 1, "recipes": rows[:1]}, {"only_take_index": 1, "recipes": rows[1:]}):
            made = (await self.shoot(sid, finish="hires", **body))["takes"][0]["history"]
            vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=made[-1]["checkpoint_id"])
            await self.call("POST", f"/scenes/{sid}/takes/1/use-attempt", {"attempt": len(made) - 1})
        self.assertEqual((self.compiled[-1]["ending_clip_id"], made[-1]["ending"]), ("", two["continued_from"]))

    async def test_a_connection_is_tested_as_it_is_in_the_dialog_and_keeps_its_key_to_itself(self):
        seen = []
        self.patch(llm_client, check=lambda config: seen.append(config) or {"model": "m", "sees": True}, status=lambda config: seen.append(config) or {"ok": True, "models": []})
        await self.call("POST", "/config", {"active_preset": "unsloth_studio", "llm_api_key": "sk-made-up", "llm_model": "eyes"})
        shown = await self.call("POST", "/config", {"active_preset": "own_1", "llm_presets": {"own_1": {"label": "Cloud"}}, "llm_url": "https://example.com/v1"})
        self.assertNotIn("sk-made-up", json.dumps(shown))
        self.assertEqual((shown["llm_api_key_set"], shown["llm_model"], shown["llm_presets"]["unsloth_studio"]["llm_api_key_set"]), (False, "", True))
        for change, url, key in (
            ({"active_preset": "unsloth_studio"}, "http://127.0.0.1:8888/v1", "sk-made-up"),
            ({"active_preset": "unsloth_studio", "llm_url": "http://localhost.example.com/v1"}, "http://localhost.example.com/v1", ""),
            ({"active_preset": "unsloth_studio", "llm_url": "http://127.0.0.1:9999/v1"}, "http://127.0.0.1:9999/v1", "sk-made-up"),
        ):
            await self.call("POST", "/llm/models", change)
            self.assertEqual((seen[-1]["llm_url"], seen[-1]["llm_api_key"]), (url, key), "a key belongs to one service")
        self.assertTrue((await self.call("POST", "/llm/test", {"active_preset": "unsloth_studio"}))["ok"])
        self.assertEqual((routes.load_config()["active_preset"], self.unload.call_args.args[0]["llm_model"]), ("own_1", "eyes"), "a test saves nothing, and frees what it loaded")
        self.patch(llm_client, check=mock.Mock(side_effect=llm_client.LLMError("No model is loaded.")))
        self.assertEqual(await self.call("POST", "/llm/test", {}), {"ok": False, "error": "No model is loaded."})
        await self.call("DELETE", "/preset?id=ollama", status=400)
        self.assertEqual((await self.call("DELETE", "/preset?id=own_1"))["active_preset"], "local_llama")
        self.assertNotIn("own_1", routes.CONFIG_PATH.read_text())

    async def test_old_settings_get_room_for_a_whole_plan(self):
        old = {"llama_ctx_size": 8192, "llm_model": "local-vision-model", "llm_presets": {"ollama": {"label": "Ollama Local (:11434 · Auto-Unload)", "llm_model": "mine"}}}
        routes.CONFIG_PATH.write_text(json.dumps(old))
        cfg = routes.load_config()
        self.assertEqual((cfg["llama_ctx_size"], cfg["llm_model"], cfg["llm_presets"]["ollama"]["label"], cfg["llm_presets"]["ollama"]["llm_model"]), (llm_client.CONTEXT, "", "Ollama", "mine"))
        self.assertEqual(routes.save_config({"llama_ctx_size": 8192})["llama_ctx_size"], 8192)
        self.assertEqual(routes.load_config()["llama_ctx_size"], 8192, "chosen since, so it stays")
        for saved, now in ((12288, 12288), (16384, llm_client.CONTEXT)):  # what version 2 had by itself was 16,384
            routes.CONFIG_PATH.write_text(json.dumps({"settings_version": 2, "llama_ctx_size": saved}))
            self.assertEqual(routes.load_config()["llama_ctx_size"], now)
        routes.save_config({"llama_ctx_size": 16384})
        self.assertEqual(routes.load_config()["llama_ctx_size"], 16384, "chosen since, so it stays")

    async def test_health_reports_memory_and_nothing_else_about_the_pc(self):
        self.patch(llm_client, status=lambda _cfg: {"ok": True, "standby": False, "models": [{"id": "model", "loaded": True}]})
        health = await self.call("GET", "/health")
        gb = 1024 ** 3
        self.assertEqual(health["memory"], {"ram_total": 32 * gb, "ram_free": 9 * gb, "vram_total": 12 * gb, "vram_free": 2 * gb})
        self.assertNotIn("private", json.dumps(health))

    async def test_status_carries_the_servers_clock(self):
        self.assertAlmostEqual((await self.call("GET", "/status"))["now"], time.time(), delta=5)

    # ── Who the tags in a prompt mean ───────────────────────────────────────────

    async def test_tags_follow_the_cast_when_it_changes(self):
        """<Picture 2> counts the pictures that are switched on. Switching one off must not hand its lines to someone else."""
        keeper, light, boat = ({"type": "image", "filename": f"{n}.png", "label": n, "enabled": True} for n in ("Keeper", "Light", "Boat"))
        surf = {"type": "audio", "filename": "surf.wav", "label": "Surf", "enabled": True}
        cast = [keeper, surf, light]
        sid = await self.scene(takes=0, cast_items=cast, brief="About <Picture 2>")
        failed = {"prompt": "About <Picture 2>", "qc": {"verdict": "FAIL", "fix_prompt": "About <Picture 2>"}}  # the second round is shot with that
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "<Picture 1> waves at <image 2> over <Audio>. <Picture 9>", "history": [failed]}})
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"draft": {"checkpoint_id": "clip", "prompt": "About <Picture 2>"}})  # left by a stopped render
        same = "<Picture 1> waves at <Picture 2> over <Audio>. <Picture 9>"
        traded = "<Picture 2> waves at <Picture 1> over <Audio>. <Picture 9>"
        for what, rows, prompt, brief in (
            ("switched off", [{**keeper, "enabled": False}, surf, light], traded, "About <Picture 1>"),  # nobody is number 2 now
            ("switched on again", cast, same, "About <Picture 2>"),
            ("removed", [surf, light], traded, "About <Picture 1>"),
            ("put back", cast, same, "About <Picture 2>"),
            ("moved", [light, keeper, surf], traded, "About <Picture 1>"),
            ("moved back", cast, same, "About <Picture 2>"),
            ("recast", [boat, light], same, "About <Picture 2>"),  # the new face takes over the lines
            ("renamed", [{**boat, "label": "Ship"}, light], same, "About <Picture 2>"),
        ):
            with self.subTest(what):
                got = await self.call("PUT", f"/scenes/{sid}", {"cast_items": rows})
                self.assertEqual((got["takes"][0]["prompt"].replace("<image", "<Picture"), got["brief"], got["takes"][0]["draft"]["prompt"]), (prompt, brief, brief))
                self.assertEqual(got["takes"][0]["history"][0]["qc"]["fix_prompt"], brief)

    async def test_what_is_inside_a_refmod_counts_on_after_the_cast(self):
        keeper, light = ({"type": "image", "filename": f"{n}.png", "label": n, "enabled": True} for n in ("Keeper", "Light"))
        mara, walk = ({"name": n, "label": n, "enabled": True, "strength": 1} for n in ("Mara", "Walk"))
        files = {"Mara": {"picture": 3, "video": 0, "audio": 1}, "Walk": {"picture": 0, "video": 1, "audio": 0}}
        self.patch(routes, refmod_contents=lambda name: files.get(name))
        sid = await self.scene(takes=0, cast_items=[keeper], refmods=[mara, walk])
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "<Picture 1> meets <RefMod 1:Mara>, like <RefMod:Walk>"}})  # as older scenes have it
        for what, change, prompt in (
            ("opened", {}, "<Picture 1> meets <Picture 2-4> and <Audio 1>, like <Video 1>"),
            ("one more in the cast", {"cast_items": [keeper, light]}, "<Picture 1> meets <Picture 3-5> and <Audio 1>, like <Video 1>"),
            ("one off", {"cast_items": [{**keeper, "enabled": False}, light]}, "<Picture 5> meets <Picture 2-4> and <Audio 1>, like <Video 1>"),
            ("a RefMod in front", {"cast_items": [keeper], "refmods": [walk, mara]}, "<Picture 1> meets <Picture 2-4> and <Audio 1>, like <Video 1>"),
        ):
            with self.subTest(what):
                await self.call("PUT", f"/scenes/{sid}", change)
                got = await self.call("GET", f"/scenes/{sid}")
                self.assertEqual(got["takes"][0]["prompt"], prompt)
        files.clear()  # on a drive that is not there: the numbers hold
        self.assertEqual([rm["inside"]["picture"] for rm in (await self.call("GET", f"/scenes/{sid}"))["refmods"]], [0, 3])

    async def test_a_tag_with_a_name_in_it_moves_too(self):
        cast = [{"type": "image", "filename": f"{n}.png", "label": n, "enabled": True} for n in ("Keeper", "Light")]
        sid = await self.scene(takes=0, cast_items=cast)
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "<picture 2:Light>, < Image 1 : Keeper >, <Audio: waves on rocks>"}})
        take = (await self.call("PUT", f"/scenes/{sid}", {"cast_items": cast[1:]}))["takes"][0]
        self.assertEqual(take["prompt"], "<Picture 1:Light>, <Picture 2: Keeper >, <Audio: waves on rocks>")

    async def test_a_cast_without_files_yet_can_be_filled_in_any_order(self):
        """A shared scene arrives without its pictures. They count from the moment you add them."""
        keeper, light = ({"type": "image", "filename": "", "label": n, "enabled": True} for n in ("Keeper", "Light"))
        sid = await self.scene(takes=0, cast_items=[keeper, light])
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "<Picture 1> waves at <Picture 2>"}})
        for rows, prompt in (
            ([keeper, {**light, "filename": "l.png"}], "<Picture 2> waves at <Picture 1>"),
            ([{**keeper, "filename": "k.png"}, {**light, "filename": "l.png"}], "<Picture 1> waves at <Picture 2>"),
        ):
            self.assertEqual((await self.call("PUT", f"/scenes/{sid}", {"cast_items": rows}))["takes"][0]["prompt"], prompt)

    async def test_a_cast_change_does_not_make_a_finished_take_look_out_of_date(self):
        cast = [{"type": "image", "filename": f"{n}.png", "label": n, "enabled": True} for n in ("Keeper", "Light")]
        for card in cast:
            (self.input / card["filename"]).write_bytes(b"x")
        sid = await self.scene(takes=0, cast_items=cast)
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "Only <Picture 2>"}})
        await self.shoot(sid)
        take = (await self.call("PUT", f"/scenes/{sid}", {"cast_items": cast[1:]}))["takes"][0]
        self.assertEqual((take["prompt"], take["history"][0]["prompt"]), ("Only <Picture 1>", "Only <Picture 1>"))

    async def test_tags_follow_a_cast_change_on_the_canvas(self):
        keeper, light = ({"type": "image", "filename": f"{n}.png", "label": n, "enabled": True} for n in ("Keeper", "Light"))
        body = {"session_id": "default", "prompt": "About <Picture 2>", "width": 960, "height": 544, "cast_items": [keeper, light]}
        sid = (await self.call("POST", "/sync-canvas", body))["scene_id"]
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "Only <Picture 2>"}})
        scene = (await self.call("POST", "/sync-canvas", {**body, "prompt": "About <Picture 1>", "cast_items": [light]}))["scene"]
        self.assertEqual((scene["takes"][0]["prompt"], scene["brief"]), ("Only <Picture 1>", "About <Picture 1>"))

    # ── Canvas sync ─────────────────────────────────────────────────────────────

    async def test_canvas_sync_keeps_notes_caps_and_an_already_built_cast(self):
        card = {"type": "image", "filename": "a.png", "label": "Keeper", "enabled": True}
        lamp = {"name": "lamp.safetensors", "label": "Lamp", "strength": 1, "enabled": True}
        body = {"session_id": "default", "prompt": "p", "width": 960, "height": 544, "duration": 6, "cast_items": [card], "refmods": [lamp]}
        sid = (await self.call("POST", "/sync-canvas", body))["scene_id"]
        await self.call("PUT", f"/scenes/{sid}", {
            "cast_items": [{**card, "notes": "Yellow coat", "cap_short_edge": 768}], "refmods": [{**lamp, "notes": "Always lit"}]})
        scene = (await self.call("POST", "/sync-canvas", body))["scene"]
        cast = scene["cast_items"]
        self.assertEqual((cast[0]["notes"], cast[0]["cap_short_edge"], scene["refmods"][0]["notes"]), ("Yellow coat", 768, "Always lit"))
        got = await self.call("POST", "/sync-canvas", {**body, "cast_items": [], "refmods": []})
        self.assertEqual((len(got["scene"]["cast_items"]), got["kept_cast"]), (1, True))

    async def test_opening_the_studio_mid_shoot_does_not_change_the_shoot(self):
        sid = (await self.call("POST", "/sync-canvas", {"session_id": "default", "prompt": "p", "width": 960, "height": 544}))["scene_id"]
        await self.call("POST", f"/scenes/{sid}/takes", {"take": {"prompt": "p"}})
        await self.call("PUT", f"/scenes/{sid}", {"auto_qc": False})
        await self.hold_render(sid)
        got = await self.call("POST", "/sync-canvas", {"session_id": "default", "prompt": "other", "width": 1920, "height": 1088})
        self.assertEqual((got["scene"]["width_override"], got["scene"]["brief"], got["shooting"]), (960, "p", True))

    # ── Files on disk ───────────────────────────────────────────────────────────

    async def test_long_scene_names_never_overwrite_each_other(self):
        name = "a very long scene name that goes well past the sixty character limit " * 2
        ids = [(await self.call("POST", "/scenes", {"name": name, "brief": str(i)}))["id"] for i in range(3)]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual([(await self.get(i))["brief"] for i in ids], ["0", "1", "2"])

    async def test_takes_left_rendering_by_a_crash_are_settled(self):
        sid = await self.scene(3)
        saved = json.loads(routes.scene_path(sid).read_text(encoding="utf-8"))
        saved["takes"][0].update(status="rendering", video_path=__file__)  # a reshoot had begun, the accepted video is still there
        saved["takes"][1].update(status="rendering", video_path=__file__, selected=False)  # rendered, but nobody has looked at it
        saved["takes"][2].update(status="preparing")
        routes.scene_path(sid).write_text(json.dumps(saved), encoding="utf-8")
        self.assertEqual([t["status"] for t in (await self.get(sid))["takes"]], ["done", "review", "cancelled"])

    async def test_a_scene_file_with_the_wrong_kind_of_values_opens_with_defaults(self):
        odd = {"name": "Sent to me", "num_takes": "six", "cast_items": ["me.png"], "engine_overrides": [],
               "takes": [{"prompt": "p", "duration": "6;background:url(//example.com)", "history": "x"}]}
        got = await self.call("POST", "/scenes/import", odd)
        self.assertEqual((got["num_takes"], got["cast_items"], got["engine_overrides"]), (6, [], {}))
        self.assertEqual((got["takes"][0]["prompt"], got["takes"][0]["duration"], got["takes"][0].get("history") or []), ("p", 6.0, []))

    async def test_a_damaged_settings_file_is_kept_and_not_saved_over(self):
        half = '{"llm_api_key": "typed by hand", "comfy_url": '
        routes.CONFIG_PATH.write_text(half, encoding="utf-8")
        await self.call("POST", "/config", {"auto_unload_llm": False})
        kept = list(routes.CONFIG_PATH.parent.glob("config.damaged*.json"))
        self.assertEqual([p.read_text(encoding="utf-8") for p in kept], [half])
        routes.CONFIG_PATH.write_bytes(b"\xef\xbb\xbf" + b'{"llm_model": "saved by Notepad"}')
        self.assertEqual((await self.call("GET", "/config"))["llm_model"], "saved by Notepad")

    async def test_a_damaged_scene_file_is_reported_and_does_not_hide_the_others(self):
        good, bad = await self.scene(1), await self.scene(1)
        routes.scene_path(bad).write_text('{"id": "half', encoding="utf-8")
        self.assertIn("damaged", (await self.call("GET", f"/scenes/{bad}", status=500))["error"])
        self.assertEqual([s["id"] for s in (await self.call("GET", "/scenes"))["scenes"]], [good])

    async def test_saving_never_leaves_half_a_file(self):
        sid = await self.scene(1)
        before = routes.scene_path(sid).read_text(encoding="utf-8")
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            await self.call("PUT", f"/scenes/{sid}", {"brief": "x"}, status=500)
        self.assertEqual(routes.scene_path(sid).read_text(encoding="utf-8"), before)
        self.assertEqual([p.name for p in routes.SCENES_DIR.iterdir()], [f"{sid}.json"])

    async def test_file_lists_get_small_pictures_and_only_from_comfyui_folders(self):
        Image.effect_noise((3000, 2000), 90).convert("RGB").save(self.input / "photo.jpg", quality=95)
        with av.open(str(self.output / "film.mp4"), "w") as film:
            stream = film.add_stream("mpeg4", rate=24)
            stream.width, stream.height, stream.pix_fmt = 640, 368, "yuv420p"
            for _ in range(48):
                film.mux(stream.encode(av.VideoFrame.from_image(Image.new("RGB", (640, 368), "teal"))))
            film.mux(stream.encode())
        (self.input / "half.png").write_bytes(b"\x89PNG half")
        for file, status in ((self.input / "photo.jpg", 200), (self.output / "film.mp4", 200), (self.input / "half.png", 404), (self.data / "config.json", 403)):
            async with self.client.get(API + "/thumb", params={"path": str(file)}) as r:
                data = await r.read()
                self.assertEqual(r.status, status, file.name)
                if status == 200:
                    self.assertEqual((r.content_type, max(Image.open(io.BytesIO(data)).size)), ("image/jpeg", 240))
                    self.assertLess(len(data), 30_000)

    async def test_the_last_scene_opens_again_after_a_restart(self):
        first, _second = await self.scene(0), await self.scene(0)
        await self.call("GET", f"/scenes/{first}?opened=1")
        self.patch(routes, _open_scene="")  # ComfyUI was started again
        self.assertEqual((await self.call("GET", "/config"))["open_scene"], first)
        self.assertEqual((await self.call("POST", "/config", {"start_with": "new"}))["start_with"], "new")
        self.assertEqual((await self.call("GET", "/config"))["open_scene"], "", "always a new one, if that is what you like")
        await self.call("GET", f"/scenes/{first}?opened=1")
        self.assertEqual((await self.call("GET", "/config"))["open_scene"], first, "but not while you are working on it")
        await self.call("DELETE", f"/scenes/{first}")
        self.assertEqual((await self.call("GET", "/config"))["open_scene"], "")

    async def upload(self, name, data, status=200):
        form = aiohttp.FormData()
        form.add_field("file", data, filename=name)
        return await self.call("POST", "/upload-ref", status=status, data=form)

    async def test_uploads_never_replace_a_different_file(self):
        def png(colour):
            buf = io.BytesIO()
            Image.new("RGB", (64, 32), colour).save(buf, "PNG")
            return buf.getvalue()

        one, two, again = await self.upload("hero.png", png("red")), await self.upload("hero.png", png("blue")), await self.upload("hero.png", png("red"))
        self.assertNotEqual(one["filename"], two["filename"])
        self.assertEqual(one["filename"], again["filename"], "the same picture should not pile up")
        self.assertEqual((one["type"], one["width"], one["height"]), ("image", 64, 32))
        self.assertEqual(pathlib.Path(one["abs_path"]).read_bytes(), png("red"))
        await self.upload("page.html", b"<script>", status=400)
        self.assertEqual({p.suffix for p in (self.input / "ShowrunnerRefs").iterdir()}, {".png"})

    async def test_media_is_served_only_from_its_own_folders(self):
        inside, sibling = self.output / "Crafty" / "ok.mp4", self.output / "CraftyPrivate" / "no.mp4"
        for path in (inside, sibling):
            path.parent.mkdir(exist_ok=True)
            path.write_text("x")
        await self.call("GET", "/media", params={"path": str(inside)})
        for path in (sibling, self.output / "Crafty" / ".." / "CraftyPrivate" / "no.mp4", self.data / "config.json"):
            await self.call("GET", "/media", status=403, params={"path": str(path)})

    async def test_a_missing_render_is_named_instead_of_skipped(self):
        sid = await self.scene(2)
        done = await self.shoot(sid)
        pathlib.Path(done["takes"][1]["video_path"]).unlink()
        self.assertIn("Take 2", (await self.call("POST", f"/scenes/{sid}/stitch", {}, status=400))["error"])

    async def test_a_new_cut_replaces_the_old_smooth_version(self):
        sid = await self.scene(2)
        scene = await self.shoot(sid)
        await self.call("PUT", f"/scenes/{sid}", {"stitched_60fps_path": "old.mp4"})
        self.patch(orchestrator, stitch_scene_videos=lambda clips, out, shared: out)
        cut = (await self.call("POST", f"/scenes/{sid}/stitch", {}))["scene"]
        self.assertEqual((cut["stitched_60fps_path"], cut["stitched_from"]), ("", [t["video_path"] for t in scene["takes"]]))

    async def test_bridges_lead_from_take_to_take(self):
        """Each take is shot on its own. A bridge fits only the two videos it was made for."""
        sid = await self.scene(3, refmods=[{"name": "coat.safetensors", "enabled": True}])
        writer = mock.Mock(return_value="The beam sweeps past the lens.")
        self.patch(llm, write_bridge=writer)
        self.assertEqual([t["transition"] for t in (await self.call("PUT", f"/scenes/{sid}", {"joins": "bridge"}))["takes"]], ["new", "bridge", "bridge"])
        takes = (await self.shoot(sid))["takes"]
        shot, made = self.compiled[:3], self.compiled[3:]
        videos, bridges = [t["video_path"] for t in takes], [t["bridges"][-1]["video_path"] for t in takes[1:]]
        in_output = [pathlib.Path(v).relative_to(self.output).as_posix() + " [output]" for v in videos]
        self.assertFalse(any(c.get("continuation_source_id") or c.get("continuation_video") or c.get("bridge") for c in shot))
        self.assertEqual([c["bridge"] for c in made], [{"from": a, "to": b} for a, b in zip(in_output, in_output[1:])])
        self.assertTrue(all("beam sweeps" in c["prompt_text"] and round(c["duration"] * 24) == 39 for c in made))

        cuts = []
        self.patch(orchestrator, stitch_scene_videos=lambda clips, out, shared: cuts.append((clips, shared)) or out)
        await self.call("POST", f"/scenes/{sid}/stitch", {})
        self.assertEqual(cuts[-1], ([videos[0], bridges[0], videos[1], bridges[1], videos[2]], [0, 5, 5, 5, 5]))

        # Another video for take 3: its bridge no longer fits. Until there is a new one, the film cuts there.
        third = (await self.shoot(sid, only_take_index=3))["takes"][2]["video_path"]
        await self.call("POST", f"/scenes/{sid}/stitch", {})
        self.assertEqual(cuts[-1], ([videos[0], bridges[0], videos[1], third], [0, 5, 5, 0]))
        await self.call("PATCH", f"/scenes/{sid}/takes/3", {"bridge_prompt": "She turns to the door."})
        again = (await self.shoot(sid, take_indices=[3], finish="bridge"))["takes"][2]
        self.assertEqual((again["bridges"][-1]["prompt"], again["bridges"][-1]["to"], again["video_path"]), ("She turns to the door.", third, third))
        self.assertEqual(writer.call_count, 2, "your own words are used as they are")

        # One boundary can be a hard cut, and the scene can go back to the overlap.
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"transition": "cut"})
        await self.call("POST", f"/scenes/{sid}/stitch", {})
        self.assertEqual(cuts[-1][1], [0, 0, 5, 5])
        await self.call("POST", f"/scenes/{sid}/shoot", {"take_indices": [2], "finish": "bridge"}, status=400)
        self.assertEqual([t["transition"] for t in (await self.call("PUT", f"/scenes/{sid}", {"joins": "overlap"}))["takes"]], ["new", "cut", "continue"])

        # One that cannot be made does not hold back the others, and the last line names it.
        for i in (2, 3):
            await self.call("PATCH", f"/scenes/{sid}/takes/{i}", {"transition": "bridge"})
        pathlib.Path(videos[0]).unlink()
        takes = (await self.shoot(sid, take_indices=[2, 3]))["takes"]
        self.assertEqual([t["bridges"][-1]["to"] == t["video_path"] for t in takes[1:]], [False, True])
        self.assertEqual(self.runner.status["message"], "Shoot finished. Take 2 has no bridge yet, because making it failed.")

    async def test_a_new_shot_can_start_with_a_picture(self):
        """H3 makes a few to choose from, or it is one of your own. A take that goes on from the last one starts with its end."""
        sid = await self.scene(3)
        await self.call("PATCH", f"/scenes/{sid}/takes/2", {"transition": "cut"})
        scene = await self.shoot(sid, take_indices=[1, 2, 3], finish="stills")
        self.assertEqual([(c["take_index"], c["stills"]) for c in self.compiled], [(1, 4), (2, 4)])
        self.assertEqual([(len(t.get("stills") or []), t["status"], t["video_path"]) for t in scene["takes"]], [(4, "planned", ""), (4, "planned", ""), (0, "planned", "")])
        await self.call("POST", f"/scenes/{sid}/shoot", {"take_indices": [3], "finish": "stills"}, status=400)

        chosen = scene["takes"][1]["stills"][2]["path"]
        for take in (2, 3):
            await self.call("PATCH", f"/scenes/{sid}/takes/{take}", {"opening": chosen})
        scene = await self.shoot(sid)
        self.assertEqual([c["opening"] for c in self.compiled[2:]], ["", f"Crafty/{pathlib.Path(chosen).name} [output]", ""])
        self.assertEqual([t["history"][-1]["opening"] for t in scene["takes"]], ["", chosen, ""])
        rewrite = mock.Mock(return_value={"title": "T", "beat_goal": "", "prompt": "p"})
        self.patch(llm, rewrite_single_take=rewrite)
        for take in (2, 3):
            await self.call("POST", f"/scenes/{sid}/takes/{take}/rewrite", {})
        self.assertEqual([asked.kwargs["opening"] for asked in rewrite.call_args_list], [chosen, ""], "whoever writes the text has to see how the take starts")

        # One from another workflow gets a second name in the scene's folder, where the page may show it.
        (self.output / "Other").mkdir()
        (self.output / "Other" / "mine.png").write_bytes(b"png")
        self.assertIn("Other/mine.png", [f["filename"] for f in (await self.call("GET", "/input-files?folder=output&type=image"))["files"]])
        own = (await self.call("PATCH", f"/scenes/{sid}/takes/1", {"opening": str(self.output / "Other" / "mine.png")}))["take"]["opening"]
        self.assertEqual(pathlib.Path(own), self.output / "Crafty" / "Showrunner" / sid / "mine.png")
        await self.call("PATCH", f"/scenes/{sid}/takes/1", {"opening": __file__}, status=404)
        pathlib.Path(own).unlink()
        self.assertIn("take 1 is gone", (await self.call("POST", f"/scenes/{sid}/shoot", {"only_take_index": 1}, status=400))["error"])

    async def test_every_take_of_a_chain_can_be_shown_its_first_frame(self):
        vault = ContinuityVault(self.data)
        self.patch(orchestrator, get_default_vault=lambda: vault)
        sid = await self.scene(5)
        await self.call("PATCH", f"/scenes/{sid}/takes/4", {"transition": "cut"})

        async def shown(**body):
            self.compiled.clear()
            takes = (await self.shoot(sid, **body))["takes"]
            return [c["chain_picture"] for c in self.compiled], [f"Crafty/{pathlib.Path(t['video_path']).name} [output]" for t in takes]

        self.assertEqual((await shown())[0], [""] * 5, "only when you ask for it")
        await self.call("PUT", f"/scenes/{sid}", {"chain_picture": True})
        pictures, videos = await shown(take_indices=[1, 2, 3, 4, 5])
        self.assertEqual(pictures, ["", videos[0], videos[0], "", videos[3]])

        # The Hi-Res pass of a saved draft sees the picture that the draft was made with, also when take 1 has another video by now.
        third = (await self.get(sid))["takes"][2]
        vault.save_checkpoint(sid, torch.zeros(1, 24, 2, 4, 4), clip_id=third["checkpoint_id"])
        await self.shoot(sid, only_take_index=1)
        self.assertEqual((await shown(take_indices=[3], finish="hires"))[0], [videos[0]])
        (self.output / "mine.png").write_bytes(b"png")
        await self.call("PATCH", f"/scenes/{sid}/takes/4", {"opening": str(self.output / "mine.png")})
        self.assertEqual((await shown(take_indices=[4, 5]))[0], ["", f"Crafty/Showrunner/{sid}/mine.png [output]"], "a chain that begins with a picture")

        # It is one more picture for H3 and for the text encoder, if there is a place left for it.
        cast = [{"type": "image", "filename": f"{n}.png", "width": 640, "height": 640} for n in range(9)]
        takes = [{"uid": "one", "transition": "new"}, {"uid": "two", "transition": "continue"}]
        for people, extra in ((8, 2 * 43 * 24), (9, 0)):
            body = {"width": 1376, "height": 768, "cast_items": cast[:people], "takes": takes}
            off, on = [(await self.call("POST", "/token-estimate", {**body, "chain_picture": wanted}))["per_take"] for wanted in (False, True)]
            self.assertEqual([on[uid]["total_tokens"] - off[uid]["total_tokens"] for uid in ("one", "two")], [0, extra], people)

    # ── Privacy ─────────────────────────────────────────────────────────────────

    async def test_the_api_key_never_leaves_the_server(self):
        key = "not-a-real-key"
        for got in (await self.call("POST", "/config", {"llm_api_key": key}), await self.call("GET", "/config"),
                    await self.call("POST", "/preset", {"preset_id": "ollama"})):
            self.assertNotIn(key, json.dumps(got))
            self.assertEqual(got["default_system_prompt"], llm.DEFAULT_SYSTEM_PROMPT, "the Studio keeps whichever answer came last")
        self.assertFalse((await self.call("GET", "/config"))["llm_api_key_set"])
        back = await self.call("POST", "/preset", {"preset_id": "local_llama"})
        self.assertTrue(back["llm_api_key_set"])
        await self.call("POST", "/config", {**back, "llm_model": "other"})  # saving the form again must not erase it
        self.assertEqual(routes.load_config()["llm_api_key"], key)
        self.assertEqual(routes.load_config()["llm_presets"]["local_llama"]["llm_api_key"], key)
        await self.call("POST", "/config", {"llm_api_key": ""})
        self.assertEqual(routes.load_config()["llm_api_key"], "")

    async def test_a_shared_scene_carries_nothing_personal(self):
        sid = await self.scene(1)
        await self.call("PUT", f"/scenes/{sid}", {
            "brief": "A keeper waits.", "system_prompt": "My house style.", "stitched_path": str(self.output / "Crafty" / "final.mp4"),
            "cast_items": [{"type": "image", "filename": "ShowrunnerRefs/my_face.png", "abs_path": str(self.input / "my_face.png"),
                            "label": "Keeper", "notes": "Yellow coat", "enabled": True, "width": 10, "height": 20, "h3_tokens": 5},
                           *({"type": kind, "filename": f"ShowrunnerRefs/{file}", "label": label, "enabled": False} for kind, file, label in (  # named by the Studio
                               ("image", "my_beach_3_.jpg", "my beach (3)"), ("image", "my_beach_3__face.png", "my beach (3)"), ("audio", "voice_take_1.flac", "my beach (3)’s voice")))],
            "refmods": [{"name": "my_private_refmod.safetensors", "label": "Coat", "strength": 0.8, "enabled": True}],
            "engine_overrides": {"steps": 8, "regen_refiner_lora": "my_private_lora.safetensors"}})
        (self.input / "ShowrunnerRefs").mkdir()
        (self.input / "ShowrunnerRefs" / "my_face.png").write_bytes(b"x")
        await self.shoot(sid)
        shared = await self.call("GET", f"/scenes/{sid}/export", params={"mode": "share"})
        text = json.dumps(shared)
        for secret in ("my_face", "my beach", "my_private", str(self.input), str(self.output), str(self.data), "ckpt_", ".mp4", ".jpg", "abs_path", "seed", sid):
            self.assertNotIn(secret, text)
        scene = shared["scene"]
        self.assertEqual((scene["brief"], scene["system_prompt"], scene["engine_overrides"]), ("A keeper waits.", "My house style.", {"steps": 8}))
        self.assertEqual((scene["cast_items"][0]["label"], scene["cast_items"][0]["notes"], scene["takes"][0]["prompt"]), ("Keeper", "Yellow coat", "prompt 1"))
        self.assertEqual([c["label"] for c in scene["cast_items"][1:]], ["Reference 2", "Reference 2", "Reference 2’s voice"])
        backup = await self.call("GET", f"/scenes/{sid}/export", params={"mode": "backup"})
        self.assertIn("my_face", json.dumps(backup))
        copy = await self.call("POST", "/scenes/import", shared)
        self.assertNotEqual(copy["id"], sid)
        self.assertEqual((copy["takes"][0]["status"], copy["takes"][0]["prompt"]), ("planned", "prompt 1"))
        await self.call("POST", "/scenes/import", {"hello": "world"}, status=400)

    async def test_cast_presets_can_be_deleted(self):
        await self.call("POST", "/profiles", {"name": "Crew / night", "cast_items": []})
        got = await self.call("DELETE", "/profiles", params={"name": "Crew / night"})
        self.assertEqual(got["profiles"], [])

    async def test_compare_recipes_pass_scheduler_shift_and_live_engine_choices(self):
        fake_info = {
            "CraftyH3SamplerEngine": {
                "input": {
                    "required": {
                        "sampler_name": [["euler", "er_sde", "lcm"]],
                        "scheduler": [["simple", "beta", "beta57"]],
                    }
                }
            }
        }
        self.patch(compiler, fetch_object_info=lambda _url, node=None: fake_info if node == "CraftyH3SamplerEngine" else {})
        sid = await self.scene(1)
        wf = await self.call("GET", f"/scenes/{sid}/loras")
        self.assertEqual(wf["samplers"], ["euler", "er_sde", "lcm"])
        self.assertEqual(wf["schedulers"], ["simple", "beta", "beta57"])
        parsed = routes._recipes(
            [{"model": "sensenova.safetensors", "steps": 6, "sampler_name": "lcm", "scheduler": "beta57", "video_shift": 5}],
            hires=False,
        )
        self.assertEqual(
            parsed[0]["engine"],
            {"steps": 6, "sampler_name": "lcm", "scheduler": "beta57", "video_shift": 5.0},
        )

    async def test_submit_and_wait_comfy_keeps_sampler_avg_step_s_across_video_combine(self):
        """Video-encode frame progress ticks must not overwrite the diffusion sampler's real step average."""
        prompt_id = "p-step-avg"
        api_prompt = {
            "1": {"class_type": "CraftyH3SamplerEngine", "_meta": {"title": "Crafty H3 Engine"}},
            "2": {"class_type": "CraftyVideoCombine", "_meta": {"title": "Save Video (10-bit NVENC)"}},
        }

        async def handle_prompt(_req):
            return web.json_response({"prompt_id": prompt_id})

        async def handle_history(_req):
            return web.json_response({prompt_id: {"status": {"messages": []}, "outputs": {}}})

        async def handle_ws(req):
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            await ws.send_json({"type": "executing", "data": {"prompt_id": prompt_id, "node": "1"}})
            for v in (1, 2, 3):
                await ws.send_json({"type": "progress", "data": {"prompt_id": prompt_id, "value": v, "max": 3}})
                if v < 3:
                    await asyncio.sleep(0.22)
            await ws.send_json({"type": "executing", "data": {"prompt_id": prompt_id, "node": "2"}})
            for v in (1, 2, 3):
                await ws.send_json({"type": "progress", "data": {"prompt_id": prompt_id, "value": v, "max": 158}})
                if v < 3:
                    await asyncio.sleep(0.06)
            await ws.send_json({"type": "executing", "data": {"prompt_id": prompt_id, "node": None}})
            await ws.close()
            return ws

        fake_app = web.Application()
        fake_app.router.add_post("/prompt", handle_prompt)
        fake_app.router.add_get(f"/history/{prompt_id}", handle_history)
        fake_app.router.add_get("/ws", handle_ws)
        logs: list[str] = []
        meta: dict[str, Any] = {}
        async with TestServer(fake_app, host="127.0.0.1") as srv:
            url = str(srv.make_url("/")).rstrip("/")
            await orchestrator.submit_and_wait_comfy(
                url, api_prompt, "2", str(self.output),
                asyncio.Event(),
                lambda msg, _f: logs.append(msg),
                out_meta=meta,
            )
        self.assertGreaterEqual(meta.get("avg_step_s", 0.0), 0.16)
        self.assertFalse(any("Save Video" in m and "s per step" in m for m in logs))

    async def test_failures_always_explain_themselves(self):
        self.patch(compiler, fetch_object_info=mock.Mock(side_effect=OSError("Connection refused")))
        self.assertIn("Connection refused", (await self.call("POST", "/dryrun", {}, status=400))["error"])
        self.assertTrue((await self.call("POST", "/scenes", status=400, data=b"{oops"))["error"])
        self.assertTrue((await self.call("PUT", "/scenes/nope", {}, status=404))["error"])


class StandaloneGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_other_websites_cannot_drive_the_standalone_server(self):
        spec = importlib.util.spec_from_file_location("crafty_standalone_test", REPO / "standalone.py")
        standalone = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(standalone)
        app = web.Application(middlewares=[standalone.same_origin_only])

        async def ok(_request):
            return web.json_response({})

        app.router.add_route("*", "/x", ok)
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            own = str(client.make_url("/")).rstrip("/")
            for headers, status in (({}, 200), ({"Origin": own}, 200), ({"Origin": "https://example.com"}, 403),
                                    ({"Origin": "null"}, 403), ({"Sec-Fetch-Site": "cross-site"}, 403), ({"Host": "evil.example"}, 403)):
                self.assertEqual((await client.post("/x", headers=headers)).status, status, headers)


if __name__ == "__main__":
    unittest.main()
