"""The viewer launcher (hand2hand.viewer)."""

from __future__ import annotations

import importlib.util

from hand2hand import viewer


def test_web_dir_has_the_viewer_files():
    web = viewer.web_dir()
    assert (web / "index.html").is_file()
    assert (web / "serve.py").is_file()


def test_server_lists_the_files_of_every_format(tmp_path):
    """A model whose file is not listed by the server is never found by the viewer."""
    spec = importlib.util.spec_from_file_location(
        "hand2hand_web_serve_list", viewer.web_dir() / "serve.py"
    )
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    names = ["a/arm.npy", "b.npz", "c.pkl", "d.pth", "e.json", "f.obj", "g.png"]
    (tmp_path / "a").mkdir()
    for name in [*names, "readme.txt"]:
        (tmp_path / name).touch()
    assert sorted(serve.list_model_files(tmp_path)) == names
