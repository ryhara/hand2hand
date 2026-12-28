"""Anny on the viewer's server (web/anny/serve.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

WEB = Path(__file__).resolve().parents[2] / "web"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_anny_is_listed_only_when_it_is_installed(tmp_path):
    serve = _load(WEB / "serve.py", "hand2hand_web_serve")
    handler = serve.load_extensions(serve.Handler, tmp_path)
    assert "Anny" not in [page["name"] for page in handler.pages]
    try:
        import anny  # noqa: F401
    except ImportError:
        assert "@anny/server" not in handler.extra_files
    else:
        assert "@anny/server" in handler.extra_files


def test_anny_is_evaluated_for_the_pages_with_every_parameter():
    pytest.importorskip("anny")
    evaluator = _load(WEB / "anny" / "serve.py", "hand2hand_web_anny").Evaluator()
    request = {"part": "hand", "side": "left"}
    info = evaluator.describe(request)
    assert info["pose_name"] == "hand_pose" and len(info["joint_names"]) == 21
    assert len(info["faces"]) % 3 == 0 and max(info["faces"]) == info["num_vertices"] - 1
    labels = info["phenotype_labels"]
    assert {"age", "gender", "height", "cupsize", "asian"} <= set(labels) and len(labels) == 11
    assert info["phenotype_ranges"][labels.index("age")] == pytest.approx([-1 / 3, 1.0])
    # Every local change is offered; those that move this hand are marked.
    used = dict(zip(info["local_change_labels"], info["local_changes_in_use"]))
    assert len(used) == 256 and used["l-hand-scale-incr"] and not used["r-hand-scale-incr"]
    assert info["facial_action_labels"] == []

    def points(**changes):
        data = evaluator.forward({**request, **changes})
        return np.frombuffer(data, dtype="<f4").reshape(-1, 3)

    rest = points()
    assert rest.shape == (21 + info["num_vertices"], 3)
    np.testing.assert_allclose(rest[0], 0.0, atol=1e-7)  # the root, at the wrist
    young = [0.5] * 11
    young[labels.index("age")] = 0.0
    assert np.abs(points(phenotype=young) - rest).max() > 0.01
    scaled = [0.0] * 256
    scaled[info["local_change_labels"].index("l-hand-scale-incr")] = 1.0
    assert np.abs(points(local_changes=scaled) - rest).max() > 1e-3
    assert np.abs(points(pose=[0.0] * 20 + [0.9] + [0.0] * 39) - rest).max() > 1e-3
    with pytest.raises(ValueError):
        points(pose=[0.0] * 61)
    with pytest.raises(ValueError):
        points(phenotype=[float("nan")] * 11)


def test_anny_body_has_facial_actions_on_the_server():
    pytest.importorskip("anny")
    evaluator = _load(WEB / "anny" / "serve.py", "hand2hand_web_anny").Evaluator()
    request = {"part": "body"}
    info = evaluator.describe(request)
    assert info["pose_name"] == "body_pose" and info["pose_size"] == 309
    actions = info["facial_action_labels"]
    assert "jawOpen" in actions and len(actions) == 52
    rest = np.frombuffer(evaluator.forward(request), dtype="<f4")
    opened = [0.0] * 52
    opened[actions.index("jawOpen")] = 1.0
    moved = np.frombuffer(evaluator.forward({**request, "facial_actions": opened}), dtype="<f4")
    assert np.abs(moved - rest).max() > 5e-3


def test_every_extension_of_the_server_receives_its_own_requests(tmp_path):
    """The extensions are stacked on one handler: each passes on what is not its own."""
    import functools
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    serve = _load(WEB / "serve.py", "hand2hand_web_serve")
    handler = serve.load_extensions(serve.Handler, tmp_path)
    handler.log_message = lambda *args: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, model_dir=tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def status(path: str) -> int:
        request = urllib.request.Request(
            f"http://127.0.0.1:{server.server_port}{path}",
            data=json.dumps({"part": "none"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    try:
        # A request that the extension answers itself (here with an error about the
        # content, 400) and not with "not found".
        assert status("/convert/api/methods") == 400
        if "@anny/server" in handler.extra_files:
            assert status("/anny/api/forward") in (200, 400)
        if "@soma/server" in handler.extra_files:
            assert status("/soma/api/forward") in (200, 400)
        assert status("/nowhere/api/forward") == 404
    finally:
        server.shutdown()
        server.server_close()
