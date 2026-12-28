"""SOMA-X for the hand2hand viewer (needs ``hand2hand[soma]``).

SOMA-X is computed by the official ``soma`` package, in Python, so the pages cannot
evaluate it in the browser like the other models. This extension of ``web/serve.py``
evaluates it on the local server instead: the model adapter ``web/js/models/soma.js`` sends
the parameters and draws the mesh that comes back.

``web/serve.py`` finds this file by itself and skips it when ``soma`` is not installed;
SOMA-X is then shown as not found. Removing this directory has the same effect.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soma  # noqa: F401  (not installed: the extension is skipped)

from hand2hand.models.soma import IDENTITIES, SOMA

# Listed among the model files, to tell the pages that SOMA-X is served.
MODEL_FILES = ["@soma/server"]
API_PREFIX = "/soma/api/"
MAX_BODY = 1 << 20
SIDES = ("left", "right")


class Evaluator:
    """Loads the SOMA models on first use and evaluates them."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._models: dict[tuple, SOMA] = {}
        self._lock = threading.Lock()

    def _model(self, request: dict) -> SOMA:
        part = "body" if request.get("part") == "body" else "hand"
        side = request.get("side") if request.get("side") in SIDES else "right"
        # The model that the shape comes from (after an official conversion), and for a
        # body its gender.
        identity = str(request.get("identity") or "soma")
        if identity not in IDENTITIES[part]:
            raise ValueError(f"A SOMA {part} cannot take its identity from {identity}")
        gender = request.get("gender") if part == "body" and identity != "soma" else None
        key = (part, side if part == "hand" else None, identity, gender)
        if key not in self._models:
            options = {"part": "body"} if part == "body" else {"side": side}
            if gender is not None:
                options["gender"] = str(gender)
            self._models[key] = SOMA(model_dir=self.model_dir, identity=identity, **options)
        return self._models[key]

    def describe(self, request: dict) -> dict:
        with self._lock:
            model = self._model(request)
            return {
                "faces": model.faces.ravel().tolist(),
                "parents": [int(p) for p in model.parents],
                "joint_names": list(model.joint_names),
                "num_vertices": model.num_vertices,
                "num_betas": model.num_betas,
                "pose_size": model.pose_size,
                "pose_name": model.pose_name,
            }

    def forward(self, request: dict) -> bytes:
        """Joints, then vertices, as little-endian float32 (metres)."""
        with self._lock:
            model = self._model(request)
            joints, vertices = model.evaluate(
                _values(request.get("betas"), model.num_betas),
                _values(request.get("pose"), model.pose_size),
                _values(request.get("global_orient"), 3),
            )
            return np.concatenate((joints[0].ravel(), vertices[0].ravel())).astype("<f4").tobytes()


def _values(value, size: int) -> np.ndarray | None:
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if value.size > size or not np.isfinite(value).all():
        raise ValueError(f"Expected at most {size} finite values")
    return value


def extend(handler: type, model_dir: Path) -> type:
    """``handler`` (the request handler of ``web/serve.py``) with the SOMA-X endpoints."""
    evaluator = Evaluator(model_dir)

    class SomaHandler(handler):
        def do_POST(self):
            path = urlsplit(self.path).path
            if not path.startswith(API_PREFIX):
                parent = getattr(super(), "do_POST", None)
                if parent is None:
                    self.send_error(404)
                else:
                    parent()
                return
            action = path[len(API_PREFIX) :]
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(length))
                if action == "model":
                    self.send_json(evaluator.describe(request))
                elif action == "forward":
                    data = evaluator.forward(request)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)
            except Exception as err:  # reported to the page
                self.send_json({"error": f"{type(err).__name__}: {err}"}, 400)

    return SomaHandler
