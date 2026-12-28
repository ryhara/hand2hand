"""The conversion viewer's server endpoint (web/convert/serve.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import real_model_dir_or_skip

SERVER = Path(__file__).resolve().parents[2] / "web" / "convert" / "serve.py"


def _load_server():
    spec = importlib.util.spec_from_file_location("hand2hand_convert_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_converter_runs_and_reuses_the_fitted_shape():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    converter = _load_server().Converter(root)
    request = {
        "src": {
            "model": "mano",
            "side": "right",
            "params": {"betas": [1.0, -1.0], "hand_pose": [1.0, 0.5, -0.5], "use_pca": True},
        },
        "dst": {"model": "mhr", "side": "right", "params": {}},
        "fit_shape": True,
    }
    first = converter.run(request)
    assert len(first["errors"]) == 21
    assert first["mean_error"] < 2.5e-3
    assert np.shape(first["params"]["model_parameters"]) == (1, 204)

    # Same source shape, new pose, starting from the previous result: the shape is kept.
    request["src"]["params"]["hand_pose"] = [0.2, 0.0, 1.0]
    request["dst"]["params"] = {"model_parameters": first["params"]["model_parameters"]}
    second = converter.run(request)
    scales = slice(144, 204)
    np.testing.assert_allclose(
        np.array(second["params"]["model_parameters"])[0, scales],
        np.array(first["params"]["model_parameters"])[0, scales],
    )
    assert second["mean_error"] < 2.5e-3


def test_the_priors_are_listed_and_taken_with_a_conversion():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    converter = _load_server().Converter(root)
    spec = {"model": "mano", "side": "right"}
    assert converter.priors({"dst": spec}) == {
        "priors": {"hand_pose": 1e-3, "betas": 1e-3, "twist": 0.02}
    }
    pose = np.zeros(45)
    pose[2] = 0.5
    request = {
        "src": {**spec, "params": {"hand_pose": pose.tolist()}},
        "dst": {**spec, "params": {}},
        "fit_surface": False,
    }
    free = converter.run({**request, "priors": {"twist": 0.0, "hand_pose": 0.0}})
    held = converter.run({**request, "priors": {"hand_pose": 1.0}})
    assert np.abs(held["params"]["hand_pose"]).max() < np.abs(free["params"]["hand_pose"]).max()
    with pytest.raises(ValueError, match="No prior named"):
        converter.run({**request, "priors": {"spine": 0.1}})


def test_converter_converts_bodies_and_uses_the_given_gender():
    root = real_model_dir_or_skip("smplx/SMPLX_MALE.npz")
    real_model_dir_or_skip("SMPL_python_v.1.1.0/smpl/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl")
    converter = _load_server().Converter(root)
    body = {"part": "body", "options": {"gender": "male"}}
    request = {
        "src": {"model": "smpl", **body, "params": {"betas": [1.0], "body_pose": [0.3] * 69}},
        "dst": {"model": "smplx", **body, "params": {}},
        "fit_shape": True,
        "fit_surface": True,
    }
    first = converter.run(request)
    assert converter._adapter(request["dst"]).model.gender == "male"
    assert np.shape(first["params"]["body_pose"]) == (1, 63)
    assert first["surface_error"] < 6e-3  # vertex to vertex, with the official transfer file

    request["dst"]["params"] = first["params"]
    metrics = converter.evaluate(request)["metrics"]
    assert metrics["surface_distance"] < 6e-3 and metrics["volume_iou"] > 0.85

    request["dst"] = {"model": "mano", "side": "right", "params": {}}
    with pytest.raises(ValueError, match="Cannot convert a body to a hand"):
        converter.run(request)


def test_methods_are_listed_for_the_pair_and_run_through_the_same_endpoint():
    pytest.importorskip("soma")
    from tests.models.test_soma import _local_assets

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    if _local_assets() is None:
        pytest.skip("The SOMA-X assets are not on this machine")
    converter = _load_server().Converter(root)
    mano = {"model": "mano", "part": "hand", "side": "right"}
    soma = {"model": "soma", "part": "hand", "side": "right"}
    listed = converter.methods({"src": mano, "dst": soma})["methods"]
    assert listed == [
        {"name": "fit", "available": True},
        {"name": "soma", "available": True},
        {"name": "soma-analytic", "available": True},
    ]
    # The other way round they are the methods of the source; another model has none.
    assert converter.methods({"src": soma, "dst": mano})["methods"] == listed
    ume = {"model": "umetrack", "part": "hand", "side": "right"}
    back = converter.methods({"src": soma, "dst": ume})["methods"]
    assert [m["available"] for m in back] == [True, False, False]
    assert converter.methods({"src": mano, "dst": mano})["methods"] == [listed[0]]

    pose = [0.0] * 45
    pose[5] = 0.6
    source = {**mano, "params": {"betas": [1.0, -0.5], "hand_pose": pose}}
    request = {"src": source, "dst": {**soma, "params": {}}, "method": "soma-analytic"}
    result = converter.run(request)
    assert np.shape(result["params"]["betas"]) == (1, 10)  # the betas of MANO
    np.testing.assert_allclose(result["params"]["betas"][0][:2], [1.0, -0.5])
    assert result["mean_error"] < 0.012
    assert 0.01 < np.linalg.norm(result["root_offset"]) < 0.04  # the wrists are apart
    # The page then evaluates SOMA with the identity of MANO.
    target = {**soma, "options": {"identity": "mano"}, "params": result["params"]}
    metrics = converter.evaluate({"src": source, "dst": target})["metrics"]
    assert metrics["surface_distance"] < 0.003
    # ... and can convert it back by the fit.
    again = converter.run({"src": target, "dst": {**mano, "params": {}}})
    assert again["mean_error"] < 0.006
    official = converter.run({"src": target, "dst": {**mano, "params": {}}, "method": "soma"})
    np.testing.assert_allclose(official["params"]["betas"][0][:2], [1.0, -0.5])


def test_a_conversion_tells_how_far_it_is_and_can_be_stopped():
    import threading
    import time

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    converter = _load_server().Converter(root)
    request = {
        "job": "one",
        "src": {"model": "mano", "side": "right", "params": {"betas": [1.0, -1.0]}},
        "dst": {"model": "mhr", "side": "right", "params": {}},
    }
    assert converter.progress({"job": "one"}) == {"fraction": None, "stage": ""}
    assert converter.cancel({"job": "one"}) == {"stopped": False}

    # Followed from another thread, as the page does, and then stopped.
    answers, seen = [], []
    thread = threading.Thread(target=lambda: answers.append(converter.run(request)))
    thread.start()
    deadline = time.monotonic() + 120
    while thread.is_alive() and time.monotonic() < deadline:
        state = converter.progress({"job": "one"})
        if state["fraction"]:
            seen.append(state)
            assert converter.cancel({"job": "one"}) == {"stopped": True}
            break
        time.sleep(0.005)
    thread.join(120)
    assert seen and 0 < seen[0]["fraction"] < 1 and seen[0]["stage"] in ("shape", "pose")
    assert answers == [{"stopped": True}]
    assert converter.progress({"job": "one"})["fraction"] is None  # forgotten when over

    # Stopped while it waits for another computation: it does not start.
    with converter._lock:
        thread = threading.Thread(target=lambda: answers.append(converter.run(request)))
        thread.start()
        while "one" not in converter._jobs:
            time.sleep(0.005)
        assert converter.progress({"job": "one"}) == {"fraction": None, "stage": "waiting"}
        converter.cancel({"job": "one"})
    thread.join(120)
    assert answers[1] == {"stopped": True}
    # Without stopping it, the same request gives the result.
    assert converter.run(request)["mean_error"] < 2.5e-3


def test_an_answer_that_nobody_waits_for_is_dropped_quietly():
    """A page that is closed or reloaded during a conversion leaves a closed connection."""
    web = SERVER.parents[1]
    spec = importlib.util.spec_from_file_location("hand2hand_web_serve_quiet", web / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)

    class Gone:
        def write(self, data):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    handler = serve.Handler.__new__(serve.Handler)
    handler.wfile, handler.request_version, handler.requestline = (
        Gone(),
        "HTTP/1.1",
        "POST / HTTP/1.1",
    )
    handler.client_address, handler.close_connection = ("127.0.0.1", 0), False
    handler.log_message = lambda *args: None
    handler.send_json({"ok": True})  # does not raise
    assert handler.close_connection


def test_the_viewer_is_told_about_the_plugin_of_this_page():
    """The viewer loads "Match pose" from the list of the server, not by name."""
    web = SERVER.parents[1]
    spec = importlib.util.spec_from_file_location("hand2hand_web_serve_plugins", web / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    assert serve.Handler.plugins == []
    handler = serve.load_extensions(serve.Handler, web.parent / "models")
    assert "/convert/match.js" in handler.plugins
    for plugin in handler.plugins:
        assert (web / plugin.lstrip("/")).is_file()
