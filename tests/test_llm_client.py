"""One client for every language model server. Each fake here answers like the real one, going by its docs and source."""

from __future__ import annotations

import base64
import contextvars
import http.server
import importlib
import io
import json
import os
import pathlib
import stat
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest

from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PKG_NAME = "crafty_llm_client_tests"
if _PKG_NAME not in sys.modules:
    package = types.ModuleType(_PKG_NAME)
    package.__path__ = [str(REPO_ROOT)]
    sys.modules[_PKG_NAME] = package
client = importlib.import_module(f"{_PKG_NAME}.llm_client")

HI = [{"role": "user", "content": "Hi"}]
LOOK = [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}]


def sse(*parts):
    return "".join(f"data: {json.dumps(p) if isinstance(p, dict) else p}\n\n" for p in parts)


def words(*texts, finish="stop"):
    return sse(*({"choices": [{"delta": {"content": t}}]} for t in texts), {"choices": [{"delta": {}, "finish_reason": finish}]}, "[DONE]")


class ClientTests(unittest.TestCase):
    def serve(self, answer):
        """Run `answer(path, body)`, which returns a status and a dict, a text, or a generator of texts."""
        asked = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size)) if size else None
                asked.append((self.path, body, self.headers.get("Authorization")))
                code, said = answer(self.path, body)
                self.send_response(code)
                self.end_headers()
                for text in [json.dumps(said)] if isinstance(said, dict) else [said] if isinstance(said, str) else said:
                    self.wfile.write(text.encode())
                    self.wfile.flush()

            do_POST = do_GET

            def log_message(self, *_args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.handle_error = lambda *_args: None  # we hang up on it on purpose
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close()))
        return f"127.0.0.1:{server.server_port}", asked

    def test_addresses(self):
        full = client.normalize_llm_chat_url
        for typed, meant in {
            "localhost:1234": "http://localhost:1234/v1/chat/completions",
            "http://192.0.2.5:8000/v1/": "http://192.0.2.5:8000/v1/chat/completions",
            "https://openrouter.ai/api/v1": "https://openrouter.ai/api/v1/chat/completions",
            "https://generativelanguage.googleapis.com/v1beta/openai/": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        }.items():
            self.assertEqual(full(typed), meant)

    def test_unsloth_frees_the_card_and_gets_its_model_back(self):
        """It wants to be told which model, and it says "unloaded" even when it did nothing."""
        state = {"loaded": True, "stubborn": False}

        def unsloth(path, body):
            if path == "/api/health":
                return 200, {"service": "Unsloth UI Backend"}
            if path == "/v1/models":
                return 200, {"data": [{"id": "org/small", "loaded": False}, {"id": "org/eyes", "loaded": state["loaded"], "context_length": 32768, "capabilities": {"vision": True}}]}
            if path in ("/v1/load", "/v1/unload"):
                if "model_path" not in (body or {}):
                    return 422, {"detail": "Field required: model_path"}
                state["loaded"] = path == "/v1/load" or state["stubborn"]
                return 200, {"status": "ok"}
            return (200, words("Fine", " by me")) if path == "/v1/chat/completions" and state["loaded"] else (404 if path.startswith("/api") else 400, {"detail": "No model loaded."})

        url, asked = self.serve(unsloth)
        server = client.Server({"llm_url": url, "llm_api_key": "sk-made-up"})
        answer = server.ask(HI, schema={"type": "object"})
        self.assertEqual((answer.text, answer.finish, answer.model.id, answer.model.sees), ("Fine by me", "stop", "org/eyes", True))
        path, body, key = asked[-1]
        self.assertEqual((body["enable_thinking"], body["response_format"]["type"], key), (False, "json_schema", "Bearer sk-made-up"))
        self.assertEqual(server.unload(), (True, "Unsloth Studio freed org/eyes."))
        self.assertFalse(state["loaded"])
        self.assertEqual(client.Server({"llm_url": url}).ask(HI).text, "Fine by me", "the same model is loaded again for the next question")
        state["stubborn"] = True
        self.assertFalse(server.unload()[0], "a model that stays in memory must not be called freed")

    def test_ollama_gets_enough_context(self):
        def ollama(path, body):
            return {
                "/api/version": (200, {"version": "0.20.0"}), "/api/ps": (200, {"models": [{"name": "eyes:latest", "context_length": 4096}]}),
                "/api/tags": (200, {"models": [{"name": "eyes:latest"}, {"name": "other:latest"}]}),
                "/api/show": (200, {"capabilities": ["vision"], "model_info": {"x.context_length": 131072}}), "/api/generate": (200, {"done": True}),
                "/api/chat": (200, '{"message": {"content": "A "}}\n{"message": {"content": "boat"}, "done": true, "done_reason": "stop"}\n'),
            }.get(path, (404, "404 page not found"))

        url, asked = self.serve(ollama)
        server = client.Server({"llm_url": url, "llm_model": "eyes"})
        self.assertEqual(server.ask(LOOK).text, "A boat")
        body = asked[-1][1]
        self.assertEqual((body["options"]["num_ctx"], body["options"]["top_k"], body["think"]), (client.CONTEXT, 20, False))
        self.assertEqual((body["messages"][0]["content"], body["messages"][0]["images"]), ("What is this?\n[img]", ["QUJD"]), "else Ollama puts all pictures in front, away from their names")
        server.unload()
        self.assertIn(("/api/generate", {"model": "eyes:latest", "keep_alive": 0}, None), asked)
        with self.assertRaisesRegex(client.LLMError, "no model called llama in Ollama.*eyes"):
            client.Server({"llm_url": url, "llm_model": "llama"}).ask(HI)

    def test_lm_studio_reopens_a_model_with_too_little_context(self):
        state = {"context": 4096}

        def lm_studio(path, body):
            if path == "/api/v1/models/load":
                state["context"] = body["context_length"]
            if path == "/api/v1/models/unload":
                state["context"] = 0
            here = [{"id": "eyes", "config": {"context_length": state["context"]}}] if state["context"] else []
            if path.startswith("/api/v1/models"):
                return 200, {"models": [{"type": "llm", "key": "eyes", "loaded_instances": here, "max_context_length": 65536, "capabilities": {"vision": True}}]}
            return (200, words("Yes")) if path == "/v1/chat/completions" else (200, {"error": f"Unexpected endpoint or method. (GET {path})"})

        url, asked = self.serve(lm_studio)
        server = client.Server({"llm_url": url})
        self.assertEqual((server.ask(HI).text, state["context"]), ("Yes", client.CONTEXT))
        server.ask(HI)
        self.assertEqual(sum(path.endswith("/load") for path, *_ in asked), 1)
        self.assertTrue(server.unload()[0])
        self.assertEqual(state["context"], 0)

    def test_it_leaves_out_only_what_a_server_refuses(self):
        refuses = ["chat_template_kwargs", "max_tokens", "response_format", "top_p"]

        def picky(path, body):
            if path != "/v1/chat/completions":
                return 404, {"error": "no"}
            if state["broken"]:
                return 500, {"error": {"message": "out of memory"}}
            wrong = next((name for name in refuses if name in body), None)
            hint = ", use 'max_completion_tokens' instead" if wrong == "max_tokens" else ""
            return (400, {"error": {"message": f"Unsupported parameter: '{wrong}'{hint}"}}) if wrong else (200, words("Done"))

        state = {"broken": False}
        url, asked = self.serve(picky)
        server = client.Server({"llm_url": url, "llm_model": "cloud"})
        for tries in (5, 1):  # the second time it knows
            asked.clear()
            self.assertEqual(server.ask(HI, schema={"type": "object"}).text, "Done")
            sent = [body for path, body, _ in asked if path == "/v1/chat/completions"]
            self.assertEqual((len(sent), sent[-1]["reasoning_effort"], "max_completion_tokens" in sent[-1]), (tries, "none", True))
            self.assertFalse({"top_k", "min_p", "thinking_budget_tokens"} & set(sent[0]), "OpenAI has none of these")
        state["broken"], known = True, dict(client._refused)
        with self.assertRaisesRegex(client.LLMError, r"500.*out of memory"):
            server.ask(HI)
        self.assertEqual(client._refused, known, "another problem says nothing about what it understands")

    def test_a_model_that_cannot_see_still_plans_but_does_not_review(self):
        def blind(path, body):
            if path == "/props":
                return 200, {"default_generation_settings": {"n_ctx": 8192}, "modalities": {"vision": False}}
            return {"/v1/models": (200, {"data": [{"id": "text-only"}]}), "/v1/chat/completions": (200, words("Plan"))}.get(path, (404, "nope"))

        url, asked = self.serve(blind)
        server = client.Server({"llm_url": url})
        self.assertEqual(server.ask(LOOK).text, "Plan")
        body = asked[-1][1]
        note, question = body["messages"][0]["content"].split("\n")
        self.assertIn("Do not make up what is on them", note)
        self.assertEqual((question, body["chat_template_kwargs"], body["top_k"]), ("What is this?", {"enable_thinking": False}, 20))
        self.assertLess(body["max_tokens"], 8192, "the answer has to fit next to the question")
        thinking = client.Server({"llm_url": url, "disable_thinking": False})
        thinking.ask(HI)
        self.assertEqual(asked[-1][1]["thinking_budget_tokens"], 0, "a review or a small change is not worth the wait")
        thinking.ask(HI, new_shots=True)
        body = asked[-1][1]
        self.assertEqual(("chat_template_kwargs" in body, body["thinking_budget_tokens"]), (False, body["max_tokens"] // 2), "half of a small room is for the answer")
        with self.assertRaisesRegex(client.LLMError, "cannot look at pictures"):
            server.ask(LOOK, needs_pictures=True)
        with self.assertRaisesRegex(client.LLMError, "does not fit"):
            server.ask([{"role": "user", "content": "word " * 9000}])

    def test_odd_answers(self):
        said = {}
        url, _ = self.serve(lambda path, body: (200, said["now"]) if path == "/v1/chat/completions" else (404, "nope"))
        server = client.Server({"llm_url": url, "llm_model": "m"})
        whole = json.dumps({"choices": [{"message": {"content": "All at once"}, "finish_reason": "stop"}]}, indent=2)
        for said["now"], text in (
            (whole, "All at once"), (": keep-alive\n\nevent: x\n" + words("A", "B"), "AB"),
            (words("<think>Let me", " see.</think>", "A"), "A"), (words("Let me see.</think>", "A"), "A"),
        ):
            self.assertEqual(server.ask(HI).text, text)
        for said["now"], why in (
            (sse({"choices": [{"delta": {"reasoning_content": "hm"}, "finish_reason": "length"}]}), "used up its whole answer thinking"),
            (words("<think>Let me see", finish="length"), "used up its whole answer thinking"), (words(), "empty answer"), (sse({"error": {"message": "slot died"}}), "slot died"), ("{oops", "not an answer"),
        ):
            with self.assertRaisesRegex(client.LLMError, why):
                server.ask(HI)
        with self.assertRaisesRegex(client.LLMError, "Nothing answers at"):
            client.Server({"llm_url": "127.0.0.1:9"}).ask(HI)

        # One that thinks although it was asked not to gets more room when it has run out of it, and from then on at once.
        thought = sse({"choices": [{"delta": {"reasoning_content": "hm"}, "finish_reason": "length"}]})
        url, asked = self.serve(lambda path, body: (404, "nope") if path != "/v1/chat/completions" else (200, thought if body["max_tokens"] <= 2048 else words("Well, yes")))
        for _ in range(2):
            self.assertEqual(client.Server({"llm_url": url, "llm_model": "m"}).ask(HI, max_tokens=2048).text, "Well, yes")
        self.assertEqual([body["max_tokens"] for path, body, _ in asked if path == "/v1/chat/completions"], [2048, 2048 + client.THOUGHTS, 2048 + client.THOUGHTS])

    def test_pictures_shrink_until_the_question_fits(self):
        """The eight frames of a review go out as large as they were rendered. In a small context the largest ones give way first."""
        def picture(*size):
            data = io.BytesIO()
            Image.new("RGB", size, (200, 120, 40)).save(data, format="JPEG")
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()}}

        look = [{"role": "user", "content": [{"type": "text", "text": "[A FACE]"}, picture(256, 256), *(picture(1376, 768) for _ in range(8)), {"type": "text", "text": "Judge it."}]}]
        room = {}
        url, asked = self.serve(lambda path, body: {
            "/props": (200, {"default_generation_settings": {"n_ctx": room.get("now")}, "modalities": {"vision": True}}),
            "/v1/models": (200, {"data": [{"id": "eyes"}]}), "/v1/chat/completions": (200, words("Fine")),
        }.get(path, (404, "nope")))
        for room["now"] in (32768, 8192, 4096):
            client.Server({"llm_url": url}).ask(look, max_tokens=3072)
            sent = asked[-1][1]["messages"]
            face, *frames = [Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",")[1]))).size for p in sent[0]["content"] if p["type"] == "image_url"]
            self.assertEqual((face, len(frames), len(set(frames))), ((256, 256), 8, 1))
            self.assertAlmostEqual(frames[0][0] / frames[0][1], 1376 / 768, places=1)
            free = room["now"] - 2048 - client._size(sent)  # 2,048 are for the answer, which may be a whole prompt
            self.assertGreaterEqual(free, 0)
            self.assertTrue(frames[0] == (1376, 768) or free < 50, "smaller than it has to be")

    def test_stop_ends_the_answer_on_the_server_too(self):
        gone, told = threading.Event(), []

        def endless():
            try:
                while True:
                    yield sse({"choices": [{"delta": {"content": "and on "}}]})
                    time.sleep(0.01)
            finally:
                gone.set()

        url, _ = self.serve(lambda path, body: (200, endless()) if path == "/v1/chat/completions" else (404, "nope"))
        stop, problem = threading.Event(), []

        def ask():
            client.CANCELLED.set(stop)
            client.PROGRESS.set(told.append)
            try:
                client.Server({"llm_url": url, "llm_model": "m"}).ask(HI)
            except RuntimeError as exc:
                problem.append(str(exc))

        thread = threading.Thread(target=contextvars.Context().run, args=(ask,))
        thread.start()
        time.sleep(0.2)
        stop.set()
        thread.join(5)
        self.assertEqual(problem, ["Stopped by user"])
        self.assertTrue(gone.wait(5), "the server would go on writing, and keep the graphics card busy")
        self.assertIn("words so far", told[0])

    @unittest.skipIf(os.name == "nt", "the stand-in is a script")
    def test_our_own_llama_server(self):
        """It finds the models in a folder, leaves out what an old build does not know, swaps the model you choose, and starts again when it dies."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for name in ("one/one-Q4.gguf", "two/two-Q4.gguf", "two/mmproj-F16.gguf", "big/Q4/big-00001-of-00002.gguf", "big/Q4/big-00002-of-00002.gguf", "big/mmproj-F16.gguf", "big/mtp-big.gguf"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"GGUF clip.projector_type qwen3vl_merger" if name.startswith("big/mmproj") else b"GGUF")
            program, lives = root / "llama-server", root / "deaths to come"
            program.write_text(textwrap.dedent(f"""\
                #!{sys.executable}
                import http.server, json, os, pathlib, sys
                if "--cache-ram" in sys.argv:
                    sys.exit("error: invalid argument: --cache-ram")
                class H(http.server.BaseHTTPRequestHandler):
                    def do_GET(self):
                        self.send_response(200); self.end_headers()
                        self.wfile.write(json.dumps({{"status": "ok", "args": sys.argv[1:], "data": [{{"id": "m"}}]}}).encode())
                    def do_POST(self):
                        self.send_response(200); self.end_headers()
                        deaths = pathlib.Path({str(lives)!r})
                        if left := int(deaths.read_text()):
                            deaths.write_text(str(left - 1))
                            self.wfile.write({sse({"choices": [{"delta": {"content": "Half"}}]})!r}.encode())
                            print("CUDA error: an illegal memory access was encountered", file=sys.stderr, flush=True)
                            os._exit(1)
                        self.wfile.write({words("A whole answer")!r}.encode())
                    def log_message(self, *a): pass
                http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
                """))
            program.chmod(program.stat().st_mode | stat.S_IXUSR)
            with http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as free:
                port = free.server_port
            config = {"llm_url": f"127.0.0.1:{port}", "llama_port": port, "llama_server_path": str(program), "llama_model_dir": tmp, "llm_model": "two-Q4"}
            self.assertEqual((client.status(config)["standby"], [m["id"] for m in client.status(config)["models"]]), (True, ["big-00001-of-00002", "one-Q4", "two-Q4"]))
            self.addCleanup(client.stop_managed_llama, config)
            client.ensure_managed_llama_running(config)
            args = client.Server(config).call("/health")["args"]
            self.assertEqual((args[args.index("-m") + 1], args[args.index("--mmproj") + 1]), (str(root / "two/two-Q4.gguf"), str(root / "two/mmproj-F16.gguf")))
            self.assertEqual((args[args.index("-c") + 1], args[args.index("-fa") + 1], {"--device", "-ctk", "--image-max-tokens"} & set(args)), (str(client.CONTEXT), "off", set()))
            client.ensure_managed_llama_running({**config, "llm_model": "one-Q4"})
            args = client.Server(config).call("/health")["args"]
            self.assertEqual((args[args.index("-m") + 1], "--mmproj" in args), (str(root / "one/one-Q4.gguf"), False))

            # The files of a large model are often one folder below its mmproj. Your own options come last, and replace ours.
            config |= {"llm_model": "big-00001-of-00002", "llama_extra_options": r'-fa on --lora "..\My files\a b.gguf"'}
            lives.write_text("1")
            self.assertEqual(client.Server(config).ask(HI).text, "A whole answer", "it has died once, was started again and asked again")
            args = client.Server(config).call("/health")["args"]
            self.assertEqual((args[args.index("--mmproj") + 1], args[args.index("--image-max-tokens") + 1]), (str(root / "big/mmproj-F16.gguf"), str(client.PICTURE)))
            self.assertEqual((args.count("-fa"), args[-4:]), (1, ["-fa", "on", "--lora", r"..\My files\a b.gguf"]))
            lives.write_text("9")
            with self.assertRaisesRegex(client.LLMError, "stopped working twice.*illegal memory access"):
                client.Server(config).ask(HI)
            self.assertEqual(lives.read_text(), "7")
            with self.assertRaisesRegex(client.LLMError, "cannot be read: No closing quotation"):
                client.ensure_managed_llama_running({**config, "llama_extra_options": '--lora "a b'})

            client.ensure_managed_llama_running(config)
            self.assertIn("gave its memory back", client.unload(config)[1])
            self.assertFalse(client.managed_llama_is_alive(config))

    def test_mmproj_reserves_vision_fit_margin(self):
        """With an mmproj attached, llama-server reserves headroom for vision graphs so --fit does not pack 12 GB cards to 0 MiB free."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            gguf = root / "model.gguf"
            mmproj = root / "mmproj.gguf"
            gguf.write_bytes(b"GGUF")
            mmproj.write_bytes(b"GGUF clip.projector_type qwen3vl_merger")
            base = {"gguf_path": str(gguf), "port": 8190, "device": "CUDA1", "mmproj_path": "", "template_path": ""}
            no_mm = client._llama_options({}, base)
            self.assertNotIn(["--fit-target", str(client.VISION_FIT_MARGIN_MIB)], no_mm)
            with_mm = client._llama_options({}, {**base, "mmproj_path": str(mmproj)})
            self.assertIn(["--fit-target", str(client.VISION_FIT_MARGIN_MIB)], with_mm)
            self.assertIn(["--image-max-tokens", str(client.PICTURE)], with_mm)


if __name__ == "__main__":
    unittest.main()
