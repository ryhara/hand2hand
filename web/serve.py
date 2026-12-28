"""Serve the hand2hand viewer locally together with your model directory.

    python web/serve.py                    # uses $HAND2HAND_MODEL_DIR or ./models
    python web/serve.py --model-dir PATH

The viewer lists the model files it recognises under "Local models". The server only
listens on localhost, and files are only read by your own browser.

This file only needs the standard library. Other pages are optional extensions: every
``web/<name>/serve.py`` that defines ``extend(handler, model_dir)`` is added to the same
server, and skipped when it cannot be imported (e.g. a missing dependency). An extension
may define ``PAGE`` (a page to link to), ``MODEL_FILES`` (names to list among the model
files, for models that the server evaluates) and ``VIEWER_PLUGINS`` (JavaScript modules that
add controls to the viewer; see ``js/main.js``). Removing such a directory removes it.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import posixpath
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB_DIR = Path(__file__).resolve().parent
MODEL_EXTENSIONS = {".pkl", ".npz", ".npy", ".pt", ".pth", ".json", ".fbx", ".glb", ".obj", ".png"}
MODEL_PREFIX = "/models/"
PAGE = {"name": "Viewer", "href": "/"}


def list_model_files(model_dir: Path) -> list[str]:
    files = []
    for root, dirs, names in os.walk(model_dir, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            if Path(name).suffix.lower() in MODEL_EXTENSIONS:
                files.append((Path(root) / name).relative_to(model_dir).as_posix())
    return files


def load_extensions(handler: type, model_dir: Path) -> type:
    """Add the pages found in ``web/*/serve.py`` to ``handler``; see the module docstring."""
    for path in sorted(WEB_DIR.glob("*/serve.py")):
        name = path.parent.name
        try:
            spec = importlib.util.spec_from_file_location(f"hand2hand_web_{name}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            extended = module.extend(handler, model_dir)
            if hasattr(module, "PAGE"):
                extended.pages = [*handler.pages, module.PAGE]
            extended.extra_files = [*handler.extra_files, *getattr(module, "MODEL_FILES", [])]
            extended.plugins = [*handler.plugins, *getattr(module, "VIEWER_PLUGINS", [])]
            handler = extended
        except Exception as err:  # the other pages still work
            print(f"Extension '{name}' is disabled ({type(err).__name__}: {err})")
    return handler


class Server(ThreadingHTTPServer):
    # A page asks for all its modules at once: with the default of 5 waiting connections,
    # some of them are refused and the page stays empty.
    request_queue_size = 128


class Handler(SimpleHTTPRequestHandler):
    pages = [PAGE]  # served as /pages.json, for the links between the pages
    extra_files: list[str] = []  # listed after the files of the model directory
    plugins: list[str] = []  # served as /plugins.json: modules that the viewer loads

    def __init__(self, *args, model_dir: Path, **kwargs):
        self.model_dir = model_dir
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        # Always revalidate, so that edits to the viewer show up on reload.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == MODEL_PREFIX + "index.json":
            self.send_json(list_model_files(self.model_dir) + self.extra_files)
            return
        if path == "/pages.json":
            self.send_json(self.pages)
            return
        if path == "/plugins.json":
            self.send_json(self.plugins)
            return
        if self.headers.get("Range") and path.startswith(MODEL_PREFIX):
            self._send_range(path)
            return
        super().do_GET()

    def send_json(self, body, status: int = 200) -> None:
        data = json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # The page did not wait for the answer (it was closed or reloaded meanwhile).
            self.close_connection = True

    def _send_range(self, path: str) -> None:
        """Serve ``Range: bytes=a-b`` so the viewer can read parts of large files."""
        file_path = Path(self.translate_path(path))
        if not file_path.is_file():
            self.send_error(404)
            return
        size = file_path.stat().st_size
        try:
            unit, spec = self.headers["Range"].split("=", 1)
            start_s, end_s = spec.split(",")[0].strip().split("-")
            if unit.strip() != "bytes":
                raise ValueError
            if start_s:
                start, end = int(start_s), int(end_s) if end_s else size - 1
            else:
                start, end = max(size - int(end_s), 0), size - 1
            end = min(end, size - 1)
            if start > end:
                raise ValueError
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def translate_path(self, path):
        path = posixpath.normpath(unquote(urlsplit(path).path))
        if path.startswith(MODEL_PREFIX):
            rel = path[len(MODEL_PREFIX) :]
            if any(part in ("", "..") for part in rel.split("/")):
                return str(self.model_dir / "__invalid__")
            return str(self.model_dir / rel)
        return super().translate_path(path)


def main(start: str = "/") -> None:
    """Run the server and open the page at ``start``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("HAND2HAND_MODEL_DIR", "models")),
        help="directory with your model files (default: $HAND2HAND_MODEL_DIR or ./models)",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        print(f"Model directory not found: {model_dir} (put your model files there)")
    handler = load_extensions(Handler, model_dir)
    pages = handler.pages
    if not any(page["href"] == start for page in pages):
        start = "/"
    handler = functools.partial(handler, model_dir=model_dir)
    server = Server(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Model directory: {model_dir}")
    for page in pages:
        print(f"{page['name']}: {url}{page['href']}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url + start)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
