"""NIMBLE hand model (Li et al., "NIMBLE: A Non-rigid Hand Model with Bones and
Muscles", SIGGRAPH 2022).

Official repository: https://github.com/reyuwei/NIMBLE_model

The model files are not distributed with hand2hand. Download ``NIMBLE_DICT_9137.pkl``
(and, for the MANO topology, ``NIMBLE_MANO_VREG.pkl``) from the link in the official
repository and point hand2hand at them.

The model is one set of vertices in three layers, the bones, the muscles and the skin,
which share a skeleton of 25 joints: the carpal joint (root), then five joints per
finger, of which the last is the fingertip and does not rotate. The 20 rotating joints
are called bones in the official code. The forward pass is that of the official code:
shape blend shapes, joints regressed from the bone vertices, pose blend shapes, and linear
blend skinning. Its last step, which pushes skin vertices out of the muscles
(``handle_collision``), is off by default.

The files hold a right hand in millimetres. The left hand is its mirror image (x is
negated; it is not part of the official release), posed by the same parameters. Outputs
are in metres.

Usage::

    nimble = hand2hand.load_model("nimble", side="right")
    out = nimble(betas=np.zeros(20), hand_pose=np.zeros(57))  # the skin: 5990 vertices, 25 joints
    bones = nimble(mesh="bone")  # also "muscle", and "all" for the three layers together
    nimble.mano_vertices(out.vertices)  # (1, 778, 3): the skin in the topology of MANO

    # The step of the official code that pushes the skin out of the muscles (off by default)
    out = nimble(hand_pose=np.zeros(57), handle_collision=True)

    # The texture: maps of 1024 x 1024 (RGB in [0, 1], the first row at the top)
    tex = nimble.texture(np.zeros(10))  # tex.diffuse, tex.normal, tex.specular
    nimble.uvs, nimble.uv_faces  # UV coordinates and, for each face of the skin, their indices

The collision step runs in NumPy whatever the backend (about a second per pose), and
gradients do not pass through it. The official demo draws the texture coefficients from
[-0.5, 0.5].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse

from hand2hand.backend import backend_of
from hand2hand.geometry import (
    as_rotations,
    axis_angle_to_matrix,
    check_pose_format,
    forward_kinematics,
    linear_blend_skinning,
)
from hand2hand.io.legacy_pickle import load_legacy_object, load_legacy_pickle
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import ModelNotFoundError, PathLike, find_model_file

INFO = ModelInfo(
    name="nimble",
    display_name="NIMBLE",
    url="https://github.com/reyuwei/NIMBLE_model",
    license="Unknown",
    redistributable=False,
)

FILENAME = "NIMBLE_DICT_9137.pkl"
MANO_FILENAME = "NIMBLE_MANO_VREG.pkl"
TEXTURE_FILENAME = "NIMBLE_TEX_DICT.pkl"
UV_FILENAME = "NIMBLE_TEX_FUV.pkl"
TEXTURE_MAPS = {"diffuse": "diffuse", "normal": "normal", "specular": "spec"}  # ours: the file's
_CANDIDATES = ("nimble", "nimble/assets", "NIMBLE_model/assets", "assets")
MM_TO_M = 1e-3

# The 25 joints, named after the bone that starts at each (met: metacarpal, pro / int /
# dis: proximal / intermediate / distal phalanx; 1 is the thumb, 5 the little finger).
JOINT_NAMES = (
    "carpal",
    "met1", "pro1", "dis1", "dis1_end",
    "met2", "pro2", "int2", "dis2", "dis2_end",
    "met3", "pro3", "int3", "dis3", "dis3_end",
    "met4", "pro4", "int4", "dis4", "dis4_end",
    "met5", "pro5", "int5", "dis5", "dis5_end",
)  # fmt: skip
PARENTS = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 8, 0, 10, 11, 12, 13, 0, 15, 16, 17, 18, 0, 20, 21, 22, 23)
# The 21 joints that the model regresses from its skin, placed as those of MANO.
MANO_JOINT_NAMES = ("wrist",) + tuple(
    f"{finger}{k}" for finger in ("thumb", "index", "middle", "ring", "pinky") for k in (1, 2, 3, 4)
)
MANO_JOINT_PARENTS = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19)

NUM_JOINTS = len(JOINT_NAMES)
#: The joints that rotate, in the order of the pose: the root, then the fingers.
BONE_JOINTS = tuple(j for j, name in enumerate(JOINT_NAMES) if not name.endswith("_end"))
NUM_BONES = len(BONE_JOINTS)
NUM_HAND_POSE = 3 * (NUM_BONES - 1)
NUM_BETAS = 20
# For each joint, its rotation among those of the bones; the fingertips take the
# identity, appended after them.
_ROTATION_OF_JOINT = [BONE_JOINTS.index(j) if j in BONE_JOINTS else NUM_BONES for j in range(25)]

MESHES = ("skin", "muscle", "bone", "all")

# The collision step: a skin vertex inside the muscles is moved along its normal to this
# far outside them, and its neighbours on the skin (within the radius, by geodesic
# distance) follow by weights that fall off with the distance.
COLLISION_MARGIN = 2e-3
COLLISION_RADIUS = 30e-3
COLLISION_FALLOFF = 50e-3
COLLISION_HARD = 0.7  # share of the move itself; the rest is the move spread over the neighbours


def _to_2d(x, default_size: int, like):
    """``x`` as a ``(B, N)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, default_size), like=like)
    x = xp.asarray(x, like=like)
    return x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])


def _expand(x, batch: int):
    if x.shape[0] not in (1, batch):
        raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
    return backend_of(x).broadcast_to(x, (batch, *x.shape[1:]))


_SAME_CROSSING = 1e-10  # metres between two crossings of a ray that are one


@dataclass
class NimbleTexture:
    """Texture maps of the skin: ``(B, H, W, 3)`` float32 RGB in [0, 1], the first row at
    the top of the image (at v = 1 of the UV coordinates)."""

    diffuse: np.ndarray
    normal: np.ndarray  # tangent space
    specular: np.ndarray


def parse_uv_lines(lines: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The UV coordinates of ``NIMBLE_TEX_FUV.pkl``: the ``vt`` and ``f`` lines of an OBJ
    file, without the vertices.

    Returns:
        ``(uvs (T, 2), faces (F, 3), uv_faces (F, 3))``, indices from 0.
    """
    uvs, faces, uv_faces = [], [], []
    for line in lines:
        kind, *values = line.split() or [""]
        if kind == "vt":
            uvs.append([float(values[0]), float(values[1])])
        elif kind == "f":
            corners = [value.split("/") for value in values]
            if len(corners) != 3 or any(len(c) < 2 or not c[1] for c in corners):
                raise ValueError(f"Expected a triangle with UV indices, got {line.strip()!r}")
            faces.append([int(c[0]) - 1 for c in corners])
            uv_faces.append([int(c[1]) - 1 for c in corners])
    uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    uv_faces = np.asarray(uv_faces, dtype=np.int64).reshape(-1, 3)
    if uv_faces.size and not (0 <= uv_faces.min() and uv_faces.max() < len(uvs)):
        raise ValueError("A UV index is out of range")
    return uvs, np.asarray(faces, dtype=np.int64).reshape(-1, 3), uv_faces


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals of ``(N, 3)`` vertices: those of their faces, weighted by the areas
    (zero for a vertex of no face)."""
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def _ray_hits(
    origins: np.ndarray, directions: np.ndarray, triangles: np.ndarray, chunk: int = 4_000_000
) -> tuple[np.ndarray, np.ndarray]:
    """Where rays cross triangles (Möller-Trumbore): ``(ray index, distance)`` of every
    crossing ahead of the origin of its ray, sorted by ray and distance.

    Args:
        origins, directions: ``(n, 3)``.
        triangles: ``(m, 3, 3)`` corners.
    """
    v0 = triangles[:, 0]
    e1, e2 = triangles[:, 1] - v0, triangles[:, 2] - v0
    rays, distances = [], []
    step = max(1, chunk // max(len(triangles), 1))
    for start in range(0, len(origins), step):
        o, d = origins[start : start + step, None], directions[start : start + step, None]
        h = np.cross(d, e2)
        a = np.einsum("mc,nmc->nm", e1, h)
        ok = np.abs(a) > 1e-14
        f = 1.0 / np.where(ok, a, 1.0)
        s = o - v0
        u = f * np.einsum("nmc,nmc->nm", s, h)
        q = np.cross(s, e1)
        v = f * np.einsum("nmc,nmc->nm", np.broadcast_to(d, q.shape), q)
        t = f * np.einsum("mc,nmc->nm", e2, q)
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        ray, _ = np.nonzero(hit)
        rays.append(ray + start)
        distances.append(t[hit])
    if not any(len(ray) for ray in rays):
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    ray, distance = np.concatenate(rays), np.concatenate(distances)
    # A ray through an edge crosses both of its triangles at the same place: count it once.
    order = np.lexsort((distance, ray))
    ray, distance = ray[order], distance[order]
    again = (ray[1:] == ray[:-1]) & (distance[1:] - distance[:-1] < _SAME_CROSSING)
    keep = np.concatenate([[True], ~again])
    return ray[keep], distance[keep]


class NIMBLE(HandModel):
    """NIMBLE. Computes with NumPy, or with torch after ``.to("torch")``.

    Args:
        side: ``"right"`` or ``"left"`` (the mirror image of the model).
        model_dir: ``NIMBLE_DICT_9137.pkl``, a directory containing it, or the model
            root. Defaults to ``$HAND2HAND_MODEL_DIR`` or ``./models``. The official
            download (``assets/NIMBLE_DICT_9137.pkl``) can be used as it is.
            ``NIMBLE_MANO_VREG.pkl`` is read from the same directory if it is there
            (only :meth:`mano_vertices` needs it). The texture files
            (``NIMBLE_TEX_DICT.pkl``, ``NIMBLE_TEX_FUV.pkl``) are read from there when
            :meth:`texture` or :attr:`uvs` is first used.
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(self, side: str = "right", model_dir: PathLike | None = None) -> None:
        path = find_model_file(
            FILENAME,
            candidates=_CANDIDATES,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        self.path = Path(path)
        mano_path = self.path.with_name(MANO_FILENAME)
        mano_data = load_legacy_pickle(mano_path) if mano_path.is_file() else None
        self._init_from_dict(load_legacy_pickle(path), side, mano_data)

    @classmethod
    def from_dict(
        cls,
        data: dict,
        side: str = "right",
        mano_data: dict | None = None,
        texture_data: dict | None = None,
        uv_lines: list[str] | None = None,
    ) -> NIMBLE:
        """Build from the contents of ``NIMBLE_DICT_9137.pkl`` and, optionally, of
        ``NIMBLE_MANO_VREG.pkl``, ``NIMBLE_TEX_DICT.pkl`` and ``NIMBLE_TEX_FUV.pkl``
        (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.path = None
        obj._init_from_dict(data, side, mano_data)
        obj._texture_data = texture_data
        if uv_lines is not None:
            obj._set_uv(uv_lines)
        return obj

    def _init_from_dict(self, data: dict, side: str, mano_data: dict | None) -> None:
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        self.side = side
        self._texture_data = None  # the contents of the texture file, once read
        self._uv = None  # (uvs, uv_faces), once read
        f8 = lambda key: np.asarray(data[key], dtype=np.float64)  # noqa: E731
        faces = lambda key: np.asarray(data[key], dtype=np.int64).reshape(-1, 3)  # noqa: E731

        v_template = f8("vert").reshape(-1, 3) * MM_TO_M
        n = v_template.shape[0]
        # The vertices are the bones, then the muscles, then the skin.
        bone_end = int(np.asarray(data["bone_v_sep"])) % n
        skin_start = int(np.asarray(data["skin_v_sep"])) % n
        self.vertex_ranges = {
            "bone": (0, bone_end),
            "muscle": (bone_end, skin_start),
            "skin": (skin_start, n),
            "all": (0, n),
        }
        basis = f8("shape_basis")
        shapedirs = basis.reshape(basis.shape[0], n, 3).transpose(1, 2, 0) * MM_TO_M
        posedirs = f8("all_pbs").reshape(n, 3, -1) * MM_TO_M
        if posedirs.shape[2] != 9 * (NUM_BONES - 1):
            raise ValueError("Unexpected number of pose blend shapes in the NIMBLE model")
        mesh_faces = {
            "bone": faces("bone_f"),
            "muscle": faces("muscle_f"),
            "skin": faces("skin_f"),
            "all": faces("face"),
        }
        # Rotations of the mirrored hand: M R M with M = diag(-1, 1, 1).
        mirror = np.ones((3, 3))
        if side == "left":
            flip = np.array([-1.0, 1.0, 1.0])
            v_template = v_template * flip
            shapedirs = shapedirs * flip[:, None]
            posedirs = posedirs * flip[:, None]
            mesh_faces = {k: np.ascontiguousarray(f[:, ::-1]) for k, f in mesh_faces.items()}
            mirror = np.outer(flip, flip)
        self.v_template = v_template
        self.shapedirs = shapedirs
        self.posedirs = posedirs
        self.mesh_faces = mesh_faces
        self.mirror = mirror
        self.shape_std = f8("shape_pm_std").reshape(-1)
        self.shape_mean = f8("shape_pm_mean").reshape(-1)
        self.weights = f8("all_sw").reshape(n, NUM_JOINTS)
        self.parents = np.array(PARENTS, dtype=np.int64)

        # Rest joints from the bone vertices, as a function of the shape.
        regressor = f8("jreg_bone").reshape(NUM_JOINTS, bone_end)
        self.joint_template = regressor @ v_template[:bone_end]
        self.joint_shapedirs = np.einsum("jv,vcl->jcl", regressor, shapedirs[:bone_end])

        self.pose_basis = f8("pose_basis")
        self.pose_mean = f8("pose_mean").reshape(-1)
        self.pose_std = f8("pose_pm_std").reshape(-1)
        self.pose_pca_mean = f8("pose_pm_mean").reshape(-1)
        if self.pose_mean.shape[0] != NUM_HAND_POSE:
            raise ValueError("Unexpected size of the pose in the NIMBLE model")

        # MANO-like joints: each a combination of a few skin vertices.
        mano_regressor = f8("jreg_mano").reshape(len(MANO_JOINT_NAMES), n - skin_start)
        used = np.nonzero(mano_regressor.any(axis=0))[0]
        self.mano_joint_vertices = used + skin_start  # among all vertices
        self.mano_joint_weights = mano_regressor[:, used]

        # For the collision step: the skin vertices on the outside, and how far a move of
        # one vertex carries its neighbours (from the geodesic distances in millimetres;
        # each column is scaled to unit length, as in the official code).
        skin_count = n - skin_start
        self.skin_surface = np.ones(skin_count, dtype=bool)
        if "skin_v_surface_mask" in data:
            self.skin_surface = np.asarray(data["skin_v_surface_mask"]).reshape(-1) > 0
        self.skin_spread = None
        if data.get("skin_v_gd") is not None:
            distance = np.asarray(data["skin_v_gd"]).reshape(skin_count, skin_count)
            rows, cols = np.nonzero((distance > 0) & (distance <= COLLISION_RADIUS / MM_TO_M))
            weight = np.exp(-distance[rows, cols] * (MM_TO_M / COLLISION_FALLOFF))
            norm = np.sqrt(np.bincount(rows, weights=weight**2, minlength=skin_count))
            self.skin_spread = scipy.sparse.csr_matrix(
                (weight / (norm[cols] + 1e-6), (rows, cols)), shape=(skin_count, skin_count)
            )

        self.mano_vertex_ids = self.mano_vertex_weights = None
        if mano_data is not None:
            # Sets of points on the skin triangles, one per MANO vertex; the official code
            # averages the sets.
            face_ids = np.asarray(mano_data["lmk_faces_idx"], dtype=np.int64)
            coords = np.asarray(mano_data["lmk_bary_coords"], dtype=np.float64)
            sets, count = face_ids.shape
            corners = faces("skin_f")[face_ids]  # (sets, count, 3), official winding
            self.mano_vertex_ids = corners.transpose(1, 0, 2).reshape(count, sets * 3)
            self.mano_vertex_weights = coords.transpose(1, 0, 2).reshape(count, sets * 3) / sets

    @property
    def num_vertices(self) -> int:
        """Number of vertices of the skin."""
        lo, hi = self.vertex_ranges["skin"]
        return hi - lo

    @property
    def faces(self) -> np.ndarray:
        """Triangles of the skin."""
        return self.mesh_faces["skin"]

    @property
    def num_betas(self) -> int:
        return self.shapedirs.shape[-1]

    def output_joint_names(self, mano_joints: bool = False, **_) -> tuple[str, ...]:
        return MANO_JOINT_NAMES if mano_joints else JOINT_NAMES

    # --- pieces of the forward pass (also used by the conversion adapter) ---------------

    def shape_coefficients(self, betas, normalized: bool = True):
        """``(B, n)`` betas as coefficients of the shape blend shapes (given in standard
        deviations if ``normalized``)."""
        n = betas.shape[1]
        if n > self.num_betas:
            raise ValueError(f"At most {self.num_betas} betas are supported")
        return betas * self.shape_std[:n] + self.shape_mean[:n] if normalized else betas

    def pose_from_pca(self, coefficients, normalized: bool = True):
        """``(B, k)`` PCA coefficients -> ``(B, 57)`` axis-angle finger pose, without the
        mean pose."""
        k = coefficients.shape[1]
        if k > self.pose_basis.shape[0]:
            raise ValueError(f"At most {self.pose_basis.shape[0]} PCA coefficients are supported")
        if normalized:
            coefficients = coefficients * self.pose_std[:k] + self.pose_pca_mean[:k]
        return coefficients @ self.pose_basis[:k]

    def skeleton(self, shape, global_rot, finger_rot):
        """Posed joints and skinning transforms.

        Args:
            shape: ``(B, n)`` coefficients of the shape blend shapes.
            global_rot: ``(B, 1, 3, 3)`` rotation of the hand about the carpal joint.
            finger_rot: ``(B, 19, 3, 3)`` rotations of the finger joints (as for the
                right hand, also for the left one).

        Returns:
            ``(joints (B, 25, 3), transforms (B, 25, 4, 4), pose_feature (B, 171))``.
        """
        xp = backend_of(shape, finger_rot)
        like = self.v_template
        batch = finger_rot.shape[0]
        eye = xp.eye(3, like=like)
        tips = xp.broadcast_to(eye, (batch, 1, 3, 3))
        rot = xp.concatenate([global_rot, finger_rot * self.mirror, tips], axis=1)
        rot = rot[:, _ROTATION_OF_JOINT]
        n = shape.shape[1]
        rest = self.joint_template + xp.einsum("jcl,bl->bjc", self.joint_shapedirs[..., :n], shape)
        joints, transforms = forward_kinematics(rot, rest, self.parents)
        return joints, transforms, (finger_rot - eye).reshape(batch, -1)

    def skinned(self, index, shape, pose_feature, transforms):
        """``(B, N, 3)``: the vertices ``index`` (a slice or indices among all vertices)."""
        xp = backend_of(shape, pose_feature)
        n = shape.shape[1]
        rest = (
            self.v_template[index]
            + xp.einsum("vcl,bl->bvc", self.shapedirs[index][..., :n], shape)
            + xp.einsum("vcp,bp->bvc", self.posedirs[index], pose_feature)
        )
        return linear_blend_skinning(rest, self.weights[index], transforms)

    def mano_joints(self, shape, pose_feature, transforms):
        """``(B, 21, 3)``: the joints of ``MANO_JOINT_NAMES``, regressed from the skin."""
        xp = backend_of(shape, pose_feature)
        vertices = self.skinned(self.mano_joint_vertices, shape, pose_feature, transforms)
        return xp.einsum("jv,bvc->bjc", self.mano_joint_weights, vertices)

    def mano_vertices(self, skin_vertices):
        """The skin in the topology of MANO: ``(B, V, 3)`` skin vertices (the output of
        ``forward(mesh="skin")``) -> ``(B, 778, 3)``, in the vertex order of MANO.

        Needs ``NIMBLE_MANO_VREG.pkl`` next to the model file.
        """
        if self.mano_vertex_ids is None:
            raise ModelNotFoundError(
                f"The MANO topology needs '{MANO_FILENAME}' next to '{FILENAME}'. "
                f"Download it from {INFO.url}."
            )
        xp = backend_of(skin_vertices)
        ids = self.mano_vertex_ids
        corners = skin_vertices[:, ids.reshape(-1)].reshape(-1, *ids.shape, 3)
        return xp.einsum("vk,bvkc->bvc", self.mano_vertex_weights, corners)

    # --- texture ---------------------------------------------------------------------

    def _companion(self, filename: str, what: str) -> Path:
        """A file of the official download next to the model file."""
        path = self.path.with_name(filename) if self.path is not None else None
        if path is None or not path.is_file():
            where = f" next to {self.path}" if self.path is not None else ""
            raise ModelNotFoundError(
                f"{what} of NIMBLE needs {filename}{where}. Download it from {INFO.url} "
                "and put it in the same directory as the model file."
            )
        return path

    def _set_uv(self, lines: list[str]) -> None:
        uvs, faces, uv_faces = parse_uv_lines(lines)
        official = (
            self.mesh_faces["skin"][:, ::-1] if self.side == "left" else self.mesh_faces["skin"]
        )
        if not np.array_equal(faces, official):
            raise ValueError("The faces of the UV file are not those of the skin")
        # Like the faces, the UV faces of the mirrored hand are in the opposite order.
        self._uv = (uvs, uv_faces[:, ::-1].copy() if self.side == "left" else uv_faces)

    @property
    def uvs(self) -> np.ndarray:
        """``(T, 2)`` UV coordinates of the skin (v = 0 at the bottom of the image). There
        are more of them than vertices on the surface: the skin is cut along seams."""
        if self._uv is None:
            self._set_uv(load_legacy_object(self._companion(UV_FILENAME, "The UV coordinates")))
        return self._uv[0]

    @property
    def uv_faces(self) -> np.ndarray:
        """``(F, 3)`` indices into :attr:`uvs` of the corners of the faces of the skin."""
        self.uvs  # noqa: B018 (reads the file)
        return self._uv[1]

    @property
    def num_texture_coefficients(self) -> int:
        return int(np.asarray(self._texture()["diffuse"]["basis"]).shape[-1])

    def _texture(self) -> dict:
        if self._texture_data is None:
            path = self._companion(TEXTURE_FILENAME, "The texture")
            self._texture_data = load_legacy_pickle(path)
        return self._texture_data

    def texture(
        self,
        coefficients: np.ndarray | None = None,
        *,
        normalized: bool = True,
        maps: tuple[str, ...] = ("diffuse", "normal", "specular"),
    ) -> NimbleTexture:
        """The texture maps of the skin for coefficients of the texture space (the
        official ``generate_texture``). Computed with NumPy.

        Args:
            coefficients: ``(B, n)`` or ``(n,)``, ``n`` up to 10; the same coefficients
                drive the three maps. ``None`` gives the mean texture.
            normalized: The coefficients are multiplied by the scale of each component
                in the file (``std``), as in the official code; ``False`` if they are
                raw PCA coefficients. The official demo draws them from [-0.5, 0.5];
                at a few units the image saturates.
            maps: The maps to compute; the others are ``None`` in the result.

        Returns:
            :class:`NimbleTexture`. Use it with :attr:`uvs` and :attr:`uv_faces`.
        """
        data = self._texture()
        unknown = set(maps) - set(TEXTURE_MAPS)
        if unknown:
            raise ValueError(f"maps must be among {tuple(TEXTURE_MAPS)}, got {sorted(unknown)}")
        if coefficients is None:
            coefficients = np.zeros((1, 0))
        coefficients = np.atleast_2d(np.asarray(coefficients, dtype=np.float32))
        count = coefficients.shape[1]
        images = {}
        for name in maps:
            part = data[TEXTURE_MAPS[name]]
            basis = np.asarray(part["basis"])
            if count > basis.shape[1]:
                raise ValueError(f"The texture has {basis.shape[1]} coefficients, got {count}")
            mean = np.asarray(part["mean"]).reshape(-1)
            scaled = coefficients
            if normalized:
                scaled = coefficients * np.asarray(part["std"], dtype=np.float32)[:count]
            image = scaled @ basis[:, :count].T + mean
            size = int(round((mean.size // 3) ** 0.5))
            # The file holds the channels in the order of OpenCV (blue first).
            image = image.reshape(-1, size, size, 3)[..., ::-1]
            images[name] = np.clip(image, 0.0, 1.0).astype(np.float32)
        return NimbleTexture(
            diffuse=images.get("diffuse"),
            normal=images.get("normal"),
            specular=images.get("specular"),
        )

    def push_skin_out(self, skin: np.ndarray, muscle: np.ndarray) -> np.ndarray:
        """The collision step of the official code (``handle_collision``), in NumPy.

        Skin vertices on the outside of the hand that lie inside the muscles are moved
        along their normals to ``COLLISION_MARGIN`` beyond where they leave the muscles,
        and the skin around them follows. Nothing changes unless at least two vertices
        are inside.

        Args:
            skin: ``(B, V, 3)`` skin vertices in metres.
            muscle: ``(B, M, 3)`` muscle vertices of the same poses.

        Returns:
            ``(B, V, 3)`` skin vertices.
        """
        if self.skin_spread is None:
            raise ValueError("The collision step needs 'skin_v_gd' of the NIMBLE model file")
        skin, muscle = np.array(skin, dtype=np.float64), np.asarray(muscle, dtype=np.float64)
        skin_faces, muscle_faces = self.mesh_faces["skin"], self.mesh_faces["muscle"]
        for b in range(skin.shape[0]):
            normals = _vertex_normals(skin[b], skin_faces)
            # A vertex is inside if the ray along its normal leaves the muscles an odd
            # number of times; only vertices within their bounding box can be.
            lo, hi = muscle[b].min(axis=0), muscle[b].max(axis=0)
            near = np.nonzero(
                self.skin_surface & np.all((skin[b] >= lo) & (skin[b] <= hi), axis=1)
            )[0]
            ray, distance = _ray_hits(skin[b][near], normals[near], muscle[b][muscle_faces])
            crossings = np.bincount(ray, minlength=len(near))
            inside = crossings % 2 == 1
            if inside.sum() <= 1:
                continue
            # Out of the muscles altogether: beyond the last crossing.
            last = np.zeros(len(near))
            np.maximum.at(last, ray, distance)
            offset = np.zeros_like(skin[b])
            moved = near[inside]
            offset[moved] = (last[inside] + COLLISION_MARGIN)[:, None] * normals[moved]
            spread = self.skin_spread @ offset
            skin[b] += COLLISION_HARD * offset + (1.0 - COLLISION_HARD) * spread
        return skin

    # --- forward ---------------------------------------------------------------------

    def forward(
        self,
        betas: np.ndarray | None = None,
        hand_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        normalized: bool = True,
        mesh: str = "skin",
        mano_joints: bool = False,
        handle_collision: bool = False,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            betas: ``(B, <=20)`` shape coefficients.
            hand_pose: ``(B, 57)`` axis-angle pose of the 19 finger joints (those of
                ``JOINT_NAMES`` but the root and the fingertips), or ``(B, K)`` PCA
                coefficients (``K <= 57``) if ``use_pca``.
            global_orient: ``(B, 3)`` axis-angle rotation of the hand about the carpal
                joint.
            transl: ``(B, 3)`` translation in metres.
            use_pca: Interpret ``hand_pose`` as PCA coefficients.
            flat_hand_mean: If False, the mean pose is added to the finger pose, so a
                zero pose is the mean (relaxed) hand, as the official code does for PCA
                coefficients; if True, zero is the template, as the official code does
                for a full pose.
            normalized: ``betas`` and the PCA coefficients are in standard deviations, as
                in the official code; if False they multiply the bases directly.
            mesh: The vertices and faces to return: ``"skin"``, ``"muscle"``, ``"bone"``
                or ``"all"`` (the bones, then the muscles, then the skin).
            mano_joints: Return the 21 joints of ``MANO_JOINT_NAMES``, which the model
                regresses from its skin, instead of its own 25 joints.
            handle_collision: Push the skin out of the muscles (:meth:`push_skin_out`),
                which the official code does by default. It takes a second or so per
                pose, is computed with NumPy whatever the backend, and gradients do not
                pass through it. The joints do not change.
            pose_format: ``"matrix"`` if ``hand_pose`` ``(B, 19, 3, 3)`` and
                ``global_orient`` ``(B, 3, 3)`` are rotation matrices, or ``"rot6d"`` if
                they are 6D rotations ``(B, 19, 6)`` and ``(B, 6)``. They are used as
                they are: no PCA and no mean pose.

        Returns:
            Vertices of the chosen mesh, the joints, and ``full_pose`` ``(B, 60)``: the
            axis-angle pose of the 20 rotating joints with the mean pose included (None
            for rotation matrices).
        """
        if mesh not in MESHES:
            raise ValueError(f"mesh must be one of {MESHES}, got {mesh!r}")
        xp, like = backend_of(self.v_template), self.v_template
        betas = _to_2d(betas, NUM_BETAS, like)
        transl = _to_2d(transl, 3, like)
        if check_pose_format(pose_format):
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            global_rot = as_rotations(global_orient, 1, "global_orient", like, pose_format)
            finger_rot = as_rotations(hand_pose, NUM_BONES - 1, "hand_pose", like, pose_format)
            batch = max(x.shape[0] for x in (betas, transl, global_rot, finger_rot))
            global_rot, finger_rot = _expand(global_rot, batch), _expand(finger_rot, batch)
            full_pose = None
        else:
            hand_pose = _to_2d(hand_pose, NUM_HAND_POSE, like)
            if use_pca:
                hand_pose = self.pose_from_pca(hand_pose, normalized)
            elif hand_pose.shape[1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values when use_pca=False")
            if not flat_hand_mean:
                hand_pose = hand_pose + self.pose_mean
            global_orient = _to_2d(global_orient, 3, like)
            batch = max(x.shape[0] for x in (betas, hand_pose, global_orient, transl))
            hand_pose, global_orient = _expand(hand_pose, batch), _expand(global_orient, batch)
            full_pose = xp.concatenate([global_orient, hand_pose], axis=1)
            global_rot = axis_angle_to_matrix(global_orient)[:, None]
            finger_rot = axis_angle_to_matrix(hand_pose.reshape(batch, NUM_BONES - 1, 3))
        transl = _expand(transl, batch)
        shape = self.shape_coefficients(_expand(betas, batch), normalized)

        joints, transforms, feature = self.skeleton(shape, global_rot, finger_rot)
        lo, hi = self.vertex_ranges[mesh]
        vertices = self.skinned(slice(lo, hi), shape, feature, transforms)
        if handle_collision and mesh in ("skin", "all"):
            start = self.vertex_ranges["skin"][0] - lo
            skin = xp.to_numpy(vertices[:, start:])
            muscle = self.skinned(slice(*self.vertex_ranges["muscle"]), shape, feature, transforms)
            pushed = xp.asarray(self.push_skin_out(skin, xp.to_numpy(muscle)) - skin, like=like)
            vertices = xp.concatenate([vertices[:, :start], vertices[:, start:] + pushed], axis=1)
        if mano_joints:
            joints = self.mano_joints(shape, feature, transforms)
        return ModelOutput(
            vertices=vertices + transl[:, None],
            joints=joints + transl[:, None],
            faces=self.mesh_faces[mesh],
            full_pose=full_pose,
        )

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)
