"""Reader for Wavefront ``.obj`` meshes: vertices, faces, and texture coordinates and
normals with their own indices. Materials, groups and curves are ignored."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ObjMesh:
    """A mesh read from an ``.obj`` file. Indices start at zero.

    A corner of a face has a vertex and, independently, a texture coordinate and a
    normal: ``uv_faces`` and ``normal_faces`` index ``uvs`` and ``normals`` for the same
    corners as ``faces``. They are None unless every face has them.
    """

    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3)
    uvs: np.ndarray | None = None  # (T, 2)
    uv_faces: np.ndarray | None = None  # (F, 3)
    normals: np.ndarray | None = None  # (N, 3)
    normal_faces: np.ndarray | None = None  # (F, 3)


def _index(token: str, count: int, line: int) -> int:
    """A one-based index, or a negative one counted from the last element read so far."""
    value = int(token)
    index = value - 1 if value > 0 else count + value
    if value == 0 or not 0 <= index < count:
        raise ValueError(f"OBJ line {line}: index {value} is out of range")
    return index


def parse_obj(text: str, *, fill_uvs: bool = False) -> ObjMesh:
    """Parse the text of an ``.obj`` file. Faces with more than three corners are split
    into triangles around their first corner.

    ``fill_uvs``: if only some of the faces have texture coordinates, give the others the
    point (0, 0), added after the coordinates of the file, instead of leaving out all.
    """
    vertices: list[list[float]] = []
    uvs: list[list[float]] = []
    normals: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    uv_faces: list[tuple[int, int, int]] = []
    normal_faces: list[tuple[int, int, int]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        parts = raw.split("#", 1)[0].split()
        if not parts:
            continue
        kind, values = parts[0], parts[1:]
        try:
            if kind == "v":  # x y z, possibly followed by w or a colour
                vertices.append([float(v) for v in values[:3]])
            elif kind == "vt":  # u v, possibly followed by w
                uvs.append([float(v) for v in values[:2]] + [0.0] * (2 - len(values[:2])))
            elif kind == "vn":
                normals.append([float(v) for v in values[:3]])
            elif kind == "f":
                corners = [v.split("/") for v in values]
                if len(corners) < 3:
                    raise ValueError("a face needs three corners")
                v = [_index(c[0], len(vertices), number) for c in corners]
                t = [_index(c[1], len(uvs), number) for c in corners if len(c) > 1 and c[1]]
                n = [_index(c[2], len(normals), number) for c in corners if len(c) > 2 and c[2]]
                for k in range(1, len(corners) - 1):
                    faces.append((v[0], v[k], v[k + 1]))
                    if len(t) == len(corners):
                        uv_faces.append((t[0], t[k], t[k + 1]))
                    elif fill_uvs:
                        uv_faces.append((-1, -1, -1))
                    if len(n) == len(corners):
                        normal_faces.append((n[0], n[k], n[k + 1]))
        except ValueError as err:
            message = str(err)
            if not message.startswith("OBJ line"):
                message = f"OBJ line {number}: {message}"
            raise ValueError(message) from None
    if any(len(v) != 3 for v in vertices) or any(len(n) != 3 for n in normals):
        raise ValueError("OBJ: vertices and normals need three coordinates")

    def indices(rows: list, complete: bool) -> np.ndarray | None:
        return np.array(rows, dtype=np.int64).reshape(-1, 3) if complete else None

    if fill_uvs and any(f[0] < 0 for f in uv_faces):
        if all(f[0] < 0 for f in uv_faces):
            uv_faces = []
        else:
            uv_faces = [(len(uvs),) * 3 if f[0] < 0 else f for f in uv_faces]
            uvs.append([0.0, 0.0])
    has_uv = bool(faces) and len(uv_faces) == len(faces)
    has_normal = bool(faces) and len(normal_faces) == len(faces)
    return ObjMesh(
        vertices=np.array(vertices, dtype=np.float64).reshape(-1, 3),
        faces=np.array(faces, dtype=np.int64).reshape(-1, 3),
        uvs=np.array(uvs, dtype=np.float64).reshape(-1, 2) if has_uv else None,
        uv_faces=indices(uv_faces, has_uv),
        normals=np.array(normals, dtype=np.float64).reshape(-1, 3) if has_normal else None,
        normal_faces=indices(normal_faces, has_normal),
    )


def load_obj(path: str | Path, *, fill_uvs: bool = False) -> ObjMesh:
    """Read an ``.obj`` file (see :func:`parse_obj`)."""
    return parse_obj(Path(path).read_text(encoding="utf-8", errors="replace"), fill_uvs=fill_uvs)
