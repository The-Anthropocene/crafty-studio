"""Optional standalone aiohttp runner for Crafty LLM Showrunner on http://127.0.0.1:8199.

Serves the exact same /crafty_showrunner/* REST API routes and web/ UI outside of ComfyUI
(connecting to a running ComfyUI instance at config['comfy_url']).
"""

from __future__ import annotations

import os
import socket
import sys
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web

# Ensure package imports work when launched directly as `python standalone.py`
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

# Support both package name `crafty_studio` and hyphenated folder `crafty-studio`
import importlib.util


def _load_server_routes():
    try:
        from . import server_routes  # type: ignore
        return server_routes
    except ImportError:
        pass
    pkg_name = "crafty_studio"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            str(_HERE / "__init__.py"),
            submodule_search_locations=[str(_HERE)],
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module(f"{pkg_name}.server_routes")


def _is_this_machine(host: str) -> bool:
    """localhost, an IP address or this PC's own name. Any other domain name here means DNS rebinding."""
    name = (urlsplit(f"//{host}").hostname or "").lower()
    try:
        ip_address(name)
        return True
    except ValueError:
        me = socket.gethostname().lower()
        return name in ("localhost", me, f"{me}.local")


@web.middleware
async def same_origin_only(request: web.Request, handler) -> web.StreamResponse:
    """Stop other websites from driving this server through your browser.

    ComfyUI has the same guard for its own routes. It matters here because the settings include the path
    of the llama-server program that gets launched.
    """
    origin = request.headers.get("Origin")
    foreign_origin = origin is not None and urlsplit(origin).netloc.lower() != request.host.lower()
    cross_site = request.headers.get("Sec-Fetch-Site") == "cross-site" and request.headers.get("Sec-Fetch-Mode") != "navigate"
    if foreign_origin or cross_site or not _is_this_machine(request.host):
        return web.json_response({"error": "Requests from other websites are not allowed."}, status=403)
    return await handler(request)


def create_standalone_app() -> web.Application:
    sr = _load_server_routes()
    app = web.Application(client_max_size=512 * 1024 * 1024, middlewares=[same_origin_only])
    sr.register_routes(app)

    web_dir = _HERE / "web"
    studio_file = web_dir / "studio.html"
    index_file = web_dir / "index.html"

    async def _handle_root(_request: web.Request) -> web.Response:
        if studio_file.is_file():
            return web.FileResponse(studio_file, headers={"Cache-Control": "no-cache"})
        if index_file.is_file():
            return web.FileResponse(index_file, headers={"Cache-Control": "no-cache"})
        return web.json_response({
            "service": "Crafty LLM Showrunner (Standalone)",
            "api_prefix": "/crafty_showrunner",
            "ui_url": "/crafty_showrunner/ui",
            "status": "ok",
        })

    app.router.add_get("/", _handle_root)
    if web_dir.is_dir():
        app.router.add_static("/web", web_dir, show_index=False)
    return app


def main() -> None:
    host = os.environ.get("CRAFTY_SHOWRUNNER_HOST", "127.0.0.1")
    port = int(os.environ.get("CRAFTY_SHOWRUNNER_PORT", "8199"))
    print(f"[CraftyLLMShowrunner] Starting standalone server on http://{host}:{port}")
    web.run_app(create_standalone_app(), host=host, port=port)


if __name__ == "__main__":
    main()
