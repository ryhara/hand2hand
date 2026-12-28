"""The viewer launcher (hand2hand.viewer)."""

from __future__ import annotations

import functools
import http.client
import importlib.util
import threading

import pytest

from hand2hand import viewer


def _load_serve(name: str):
    spec = importlib.util.spec_from_file_location(name, viewer.web_dir() / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)
    return serve


@pytest.fixture
def server(tmp_path):
    """The viewer's server (without the extensions) on a free port, with one model file."""
    serve = _load_serve("hand2hand_web_serve_host")
    (tmp_path / "model.npz").write_bytes(b"secret")
    allowed = serve.Handler.allowed_hosts | {"gpu01.example"}  # as --allow-host does
    handler = type("Handler", (serve.Handler,), {"allowed_hosts": allowed})
    handler = functools.partial(handler, model_dir=tmp_path)
    httpd = serve.Server(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _request(port: int, method: str = "GET", path: str = "/models/model.npz", **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True)
        for name, value in headers.items():
            connection.putheader(name, value)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def test_web_dir_has_the_viewer_files():
    web = viewer.web_dir()
    assert (web / "index.html").is_file()
    assert (web / "serve.py").is_file()


def test_server_lists_the_files_of_every_format(tmp_path):
    """A model whose file is not listed by the server is never found by the viewer."""
    serve = _load_serve("hand2hand_web_serve_list")
    names = ["a/arm.npy", "b.npz", "c.pkl", "d.pth", "e.json", "f.obj", "g.png"]
    (tmp_path / "a").mkdir()
    for name in [*names, "readme.txt"]:
        (tmp_path / name).touch()
    assert sorted(serve.list_model_files(tmp_path)) == names


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1:{port}",
        "localhost:{port}",
        "LocalHost:{port}",
        "[::1]:{port}",
        "192.168.1.20:{port}",  # with --host 0.0.0.0: an address cannot be rebound
        "gpu01.example:{port}",  # a name given with --allow-host
        "localhost:9000",  # a forwarded port
    ],
)
def test_server_answers_requests_made_for_this_machine(server, host):
    host = host.format(port=server)
    assert _request(server, Host=host) == (200, b"secret")
    assert _request(server, Host=host, Origin=f"http://{host}") == (200, b"secret")
    assert _request(server, path="/models/index.json", Host=host)[1] == b'["model.npz"]'


@pytest.mark.parametrize(
    "headers",
    [
        {},  # no Host
        {"Host": "evil.example:8000"},  # DNS rebinding: another name for this address
        {"Host": "127.0.0.1.evil.example"},
        {"Host": "localhost:x]"},
        {"Host": "127.0.0.1", "Origin": "http://evil.example"},  # a page of another site
        {"Host": "127.0.0.1", "Origin": "http://192.168.1.66"},
        {"Host": "127.0.0.1", "Origin": "null"},
    ],
)
@pytest.mark.parametrize("method", ["GET", "HEAD", "POST"])
def test_server_refuses_requests_of_other_sites(server, method, headers):
    for path in ("/models/model.npz", "/models/index.json", "/", "/convert/api/convert"):
        status, body = _request(server, method, path, **headers)
        assert status == 403
        assert b"secret" not in body
    if method == "GET":
        assert _request(server, Range="bytes=0-2", **headers)[0] == 403
