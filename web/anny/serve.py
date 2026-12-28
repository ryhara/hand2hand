"""Anny for the hand2hand viewer (needs ``hand2hand[anny]``).

Anny is computed by the official ``anny`` package, in Python, so the pages cannot evaluate
it in the browser like most models. This extension of ``web/serve.py`` evaluates it on the
local server instead: the model adapter ``web/js/models/anny.js`` sends the parameters and
draws the mesh that comes back.

Every parameter of ``anny`` is offered: all phenotypes, all local changes and, for the
body, all facial actions.

``web/serve.py`` finds this file by itself and skips it when ``anny`` is not installed;
Anny is then shown as not found. Removing this directory has the same effect.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.parse import urlsplit

import anny  # noqa: F401  (not installed: the extension is skipped)
import numpy as np

from hand2hand.models.anny import Anny

# Listed among the model files, to tell the pages that Anny is served.
MODEL_FILES = ["@anny/server"]
API_PREFIX = "/anny/api/"
MAX_BODY = 1 << 20
SIDES = ("left", "right")


class Evaluator:
    """Loads the Anny models on first use and evaluates them."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir
        self._models: dict[tuple, Anny] = {}
        self._lock = threading.Lock()

    def _model(self, request: dict) -> Anny:
        part = "body" if request.get("part") == "body" else "hand"
        side = request.get("side") if request.get("side") in SIDES else "right"
        key = (part, side if part == "hand" else None)
        if key not in self._models:
            if part == "body":
                options = {"part": "body", "facial_actions": "all"}
            else:
                options = {"side": side}
            self._models[key] = Anny(local_changes="all", **options)
        return self._models[key]

    def describe(self, request: dict) -> dict:
        with self._lock:
            model = self._model(request)
            return {
                "faces": model.faces.ravel().tolist(),
                "parents": [int(p) for p in model.parents],
                "joint_names": list(model.joint_names),
                "num_vertices": model.num_vertices,
                "pose_size": model.pose_size,
                "pose_name": model.pose_name,
                "phenotype_labels": list(model.phenotype_labels),
                "phenotype_ranges": [
                    list(model.phenotype_ranges[n]) for n in model.phenotype_labels
                ],
                "local_change_labels": list(model.local_change_labels),
                # Many local changes act on other parts of the body than a hand.
                "local_changes_in_use": model.local_changes_in_use.tolist(),
                "facial_action_labels": list(model.facial_action_labels),
            }

    def forward(self, request: dict) -> bytes:
        """Joints, then vertices, as little-endian float32 (metres)."""
        with self._lock:
            model = self._model(request)
            joints, vertices = model.evaluate(
                _values(request.get("phenotype"), len(model.phenotype_labels)),
                _values(request.get("local_changes"), len(model.local_change_labels)),
                _values(request.get("facial_actions"), len(model.facial_action_labels)),
                _values(request.get("pose"), model.pose_size),
                _values(request.get("global_orient"), 3),
            )
            return np.concatenate((joints[0].ravel(), vertices[0].ravel())).astype("<f4").tobytes()


def _values(value, size: int) -> np.ndarray | None:
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if value.size != size or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite values")
    return value


def extend(handler: type, model_dir: Path) -> type:
    """``handler`` (the request handler of ``web/serve.py``) with the Anny endpoints."""
    evaluator = Evaluator(model_dir)

    class AnnyHandler(handler):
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

    return AnnyHandler
