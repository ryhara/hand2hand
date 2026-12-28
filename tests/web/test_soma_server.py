"""SOMA-X on the viewer's server (web/soma/serve.py) and the hooks of web/serve.py."""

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


def test_extensions_may_add_model_files_without_a_page(tmp_path):
    serve = _load(WEB / "serve.py", "hand2hand_web_serve")
    handler = serve.load_extensions(serve.Handler, tmp_path)
    names = [page["name"] for page in handler.pages]
    assert names[0] == "Viewer" and "SOMA-X" not in names
    try:
        import soma  # noqa: F401
    except ImportError:
        assert "@soma/server" not in handler.extra_files
    else:
        assert "@soma/server" in handler.extra_files
    assert serve.Handler.extra_files == []


def test_soma_is_evaluated_for_the_pages():
    pytest.importorskip("soma")
    from tests.models.test_soma import _local_assets

    assets = _local_assets()
    if assets is None:
        pytest.skip("The SOMA-X assets are not on this machine")
    evaluator = _load(WEB / "soma" / "serve.py", "hand2hand_web_soma").Evaluator(assets)
    request = {"part": "hand", "side": "left"}
    info = evaluator.describe(request)
    assert info["pose_name"] == "hand_pose" and len(info["joint_names"]) == 25
    assert len(info["faces"]) % 3 == 0 and max(info["faces"]) == info["num_vertices"] - 1
    rest = np.frombuffer(evaluator.forward(request), dtype="<f4").reshape(-1, 3)
    assert rest.shape == (25 + info["num_vertices"], 3)
    np.testing.assert_allclose(rest[0], 0.0, atol=1e-7)  # the wrist
    posed = evaluator.forward({**request, "pose": [0.0] * 20 + [0.9], "betas": [1.0]})
    assert np.abs(np.frombuffer(posed, dtype="<f4").reshape(-1, 3) - rest).max() > 1e-3
    with pytest.raises(ValueError):
        evaluator.forward({**request, "pose": [0.0] * 73})


def test_soma_is_evaluated_with_the_identity_of_another_model():
    pytest.importorskip("soma")
    from tests.conftest import real_model_dir_or_skip
    from tests.models.test_soma import _local_assets

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    if _local_assets() is None:
        pytest.skip("The SOMA-X assets are not on this machine")
    evaluator = _load(WEB / "soma" / "serve.py", "hand2hand_web_soma").Evaluator(root)
    request = {"part": "hand", "side": "right", "identity": "mano"}
    assert evaluator.describe(request)["num_betas"] == 10
    own = np.frombuffer(evaluator.forward({"part": "hand", "side": "right"}), dtype="<f4")
    other = np.frombuffer(evaluator.forward(request), dtype="<f4")
    assert own.shape == other.shape and np.abs(own - other).max() > 1e-4
    with pytest.raises(ValueError, match="identity"):
        evaluator.describe({"part": "hand", "side": "right", "identity": "smplx"})
