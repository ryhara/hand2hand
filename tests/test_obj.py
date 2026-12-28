"""The ``.obj`` reader, and the viewer's reader against it (the latter needs node)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hand2hand.io.obj import load_obj, parse_obj

NODE = shutil.which("node")
SCRIPT = Path(__file__).parent / "web" / "obj.mjs"

# A square and a triangle with texture coordinates and normals, written the ways that
# exporters do: comments, blank lines, extra values, a quad, negative indices, CRLF.
TEXTURED = """# a comment
mtllib hand.mtl
o hand
v 0 0 0
v 1 0 0   # trailing comment
v 1.0 1.0 0.0 0.5 0.5 0.5
v 0 1e0 0
v 2 0 -1.5
vt 0 0
vt 1 0 0
vt 1 1
vt 0 1
vt 0.5
vn 0 0 1
vn 0 1 0
g palm
usemtl skin
s 1
f 1/1/1 2/2/1 3/3/1 4/4/1

f -4/2/2 -1/5/2 3/3/2\r
"""


def test_textured_mesh():
    mesh = parse_obj(TEXTURED)
    assert mesh.vertices.shape == (5, 3) and mesh.vertices.dtype == np.float64
    np.testing.assert_array_equal(mesh.vertices[2], [1, 1, 0])  # the colour is dropped
    np.testing.assert_array_equal(mesh.vertices[4], [2, 0, -1.5])
    # The quad becomes two triangles around its first corner.
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    np.testing.assert_array_equal(mesh.uv_faces, [[0, 1, 2], [0, 2, 3], [1, 4, 2]])
    np.testing.assert_array_equal(mesh.normal_faces, [[0, 0, 0], [0, 0, 0], [1, 1, 1]])
    np.testing.assert_array_equal(mesh.uvs, [[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0]])
    np.testing.assert_array_equal(mesh.normals, [[0, 0, 1], [0, 1, 0]])


def test_forms_of_a_face():
    plain = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    np.testing.assert_array_equal(plain.faces, [[0, 1, 2]])
    assert plain.uvs is None and plain.uv_faces is None and plain.normal_faces is None
    only_normals = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n")
    np.testing.assert_array_equal(only_normals.normal_faces, [[0, 0, 0]])
    assert only_normals.uv_faces is None
    only_uvs = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 1\nf 1/1 2/2 3/1\n")
    np.testing.assert_array_equal(only_uvs.uv_faces, [[0, 1, 0]])
    # Texture coordinates on some faces only: they cannot be given per corner.
    mixed = parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\nf 1 2 3\n")
    assert mixed.uvs is None and mixed.uv_faces is None and mixed.faces.shape == (2, 3)
    # On request, the faces without texture coordinates get the point (0, 0).
    text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5 1\nf 1/1 2/1 3/1\nf 1 2 3\n"
    filled = parse_obj(text, fill_uvs=True)
    np.testing.assert_array_equal(filled.uvs, [[0.5, 1], [0, 0]])
    np.testing.assert_array_equal(filled.uv_faces, [[0, 0, 0], [1, 1, 1]])
    assert parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", fill_uvs=True).uvs is None
    points = parse_obj("v 0 0 0\nv 1 2 3\n")
    assert points.vertices.shape == (2, 3) and points.faces.shape == (0, 3)


@pytest.mark.parametrize(
    "text",
    [
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n",  # past the last vertex
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n",  # indices start at one
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -4\n",  # before the first vertex
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n",
        "v 0 0\n",
        "v 0 zero 0\n",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1 2/1 3/1\n",  # no texture coordinates
    ],
)
def test_broken_files_are_rejected(text, tmp_path):
    with pytest.raises(ValueError, match="OBJ"):
        parse_obj(text)
    if NODE:
        path = tmp_path / "broken.obj"
        path.write_text(text)
        result = subprocess.run([NODE, str(SCRIPT), str(path)], capture_output=True, text=True)
        assert result.returncode != 0 and "OBJ" in result.stderr


def test_reads_a_file(tmp_path):
    path = tmp_path / "mesh.obj"
    path.write_text(TEXTURED)
    np.testing.assert_array_equal(load_obj(path).faces, parse_obj(TEXTURED).faces)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("textured", [True, False])
def test_viewer_reader_matches_python(tmp_path, textured):
    rng = np.random.default_rng(0)

    def row(kind, values):
        return kind + " " + " ".join(repr(float(v)) for v in values)

    lines = [row("v", p) for p in rng.normal(size=(40, 3))]
    if textured:
        lines += [row("vt", p) for p in rng.random((55, 2))]
        lines += [row("vn", p) for p in rng.normal(size=(30, 3))]
    for size in rng.integers(3, 6, size=25):  # triangles, quads and pentagons
        v = rng.integers(1, 41, size=size)
        if textured:
            t, n = rng.integers(1, 56, size=size), rng.integers(1, 31, size=size)
            lines.append("f " + " ".join(f"{a}/{b}/{c}" for a, b, c in zip(v, t, n)))
        else:
            lines.append("f " + " ".join(str(a - 41) for a in v))  # counted from the end
    path = tmp_path / "mesh.obj"
    path.write_text("\n".join(lines) + "\n")
    expected = load_obj(path)
    result = subprocess.run(
        [NODE, str(SCRIPT), str(path)], check=True, capture_output=True, text=True
    )
    js = json.loads(result.stdout)
    pairs = {
        "vertices": expected.vertices,
        "faces": expected.faces,
        "uvs": expected.uvs,
        "uvFaces": expected.uv_faces,
        "normals": expected.normals,
        "normalFaces": expected.normal_faces,
    }
    for key, value in pairs.items():
        if value is None:
            assert js[key] is None, key
        else:
            np.testing.assert_array_equal(np.reshape(js[key], value.shape), value, err_msg=key)
    assert (expected.uv_faces is not None) == textured
