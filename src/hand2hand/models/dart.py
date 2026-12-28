"""DART (Gao et al., "DART: Articulated Hand Model with Diverse Accessories and Rich
Textures", NeurIPS 2022 Datasets and Benchmarks).

Project page: https://dart2022.github.io/

DART is the MANO hand with its wrist made longer (842 vertices instead of 778) and
hand-painted texture images for that mesh. The pose and shape are those of MANO, so this
model needs the MANO files as well as the DART download (*raw textures + accessories*).
Neither is distributed with hand2hand.

Usage::

    dart = hand2hand.load_model("dart", side="right")
    out = dart(betas=np.zeros(10), hand_pose=np.zeros(45))  # as MANO; 842 vertices
    out.vertices[:, :778]  # those of MANO, but for a few moved ones at the edge of the wrist

    dart.textures  # {"yellow/basic": ("yellow2_3", ...), ..., "bandage": ..., "glove": ...}
    image = dart.texture("brown3_1")  # (4096, 4096, 3): RGB in [0, 1], first row at the top
    dart.uvs, dart.uv_faces  # UV coordinates and, for each face, their indices

    dart.accessories  # {"bracelet": ("bracelet/man01", ...), "glove": ..., "rings": ..., ...}
    watch = dart.accessory("watch/man02")
    watch(betas=np.zeros(10), hand_pose=np.zeros(45)).vertices  # same arguments as the hand
    watch.texture(), watch.uvs, watch.uv_faces  # its image is RGBA

To convert the hand to another model, convert it as MANO.

Differences from the official code:

- The official model is a right hand of fixed shape. Here ``betas`` also work (the added
  part of the wrist moves with the edge of the MANO mesh), and the left hand is the mirror
  image, with the parameters of the left MANO.
- The joints are regressed from the MANO vertices only. The official code adds a small
  weight on four of the new vertices, which moves the wrist joint by a fraction of a
  millimetre.

The accessories of the download are meshes placed on the hand at rest; how they move with it
is defined here. A watch, ring, bracelet or wristband is rigid: it follows the skin around
it as closely as a rigid body can, and is scaled with it when the shape changes. A glove,
and the bracelet with a chain to a finger (``bracelet/man05``), move like the skin next to
them. On the left hand they are mirror images as well, lettering included.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import scipy.sparse
from PIL import Image
from scipy.spatial import cKDTree

from hand2hand.backend import backend_of
from hand2hand.geometry import nearest_rotation
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.io.obj import ObjMesh, load_obj
from hand2hand.models.base import ModelInfo, ModelOutput
from hand2hand.models.mano import MANO, NUM_VERTICES, _to_2d
from hand2hand.paths import ModelNotFoundError, PathLike, find_model_file

INFO = ModelInfo(
    name="dart",
    display_name="DART",
    url="https://dart2022.github.io/",
    license="Unknown; the mesh is based on MANO (non-commercial research only)",
    redistributable=False,
)

MESH_FILENAME = "hand_01.obj"
_MESH_DIR = "template mesh/mano++ template"
_CANDIDATES = ("dart", f"dart/{_MESH_DIR}", _MESH_DIR)
TEXTURE_DIR = "texture&accessories"

ACCESSORY_KINDS = ("bracelet", "glove", "rings", "watch", "wristband")
# An accessory is rigid if it is a ring or if the skin around it belongs to the wrist by at
# least this share (one of the bracelets has a chain to a ring on the little finger).
_WRIST_SHARE = 0.95
_NEIGHBOURS = 4  # skin vertices that a vertex of a soft accessory follows


def _texture_set(path: str) -> str | None:
    """The set that an image belongs to, from its path in ``texture&accessories``, or None
    if it is not a texture of the hand."""
    match = re.fullmatch(r"(?:basic/([^/]+/[^/]+)|(bandage)|(glove)/basic)/([^/]+)\.png", path)
    if match is None:
        return None
    # Among these, two of every three images are pictures of the rendered hand.
    number = re.fullmatch(r"yellow2_(\d+)", match[4])
    if number and int(number[1]) % 3:
        return None
    return match[1] or match[2] or match[3]


def _accessory(path: str) -> str | None:
    """The name of the accessory that an image belongs to, from its path in
    ``texture&accessories``, or None (also for the pictures of the rendered hand)."""
    match = re.fullmatch(
        r"(?:(bracelet|rings|watch|wristband)/[^/]+/((?:man|women)\d+)"
        r"|(glove)/(?:lace/lace\d+/(lace\d+_\d+)|motor/motor\d+/(motor\d+)))\.png",
        path,
    )
    if match is None:
        return None
    return f"{match[1] or match[3]}/{match[2] or match[4] or match[5]}"


def _natural(name: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


class _TextureFiles:
    """The UV coordinates and where the images are. Kept in one object so that the copies
    of a model (``.to(...)``) share them, and they stay NumPy arrays."""

    def __init__(self, uvs: np.ndarray, uv_faces: np.ndarray, directory: Path | None) -> None:
        self.uvs, self.uv_faces, self.directory = uvs, uv_faces, directory
        self.paths: dict[str, Path] = {}
        # Accessory -> (its mesh, its image)
        self.accessories: dict[str, tuple[Path, Path]] = {}
        sets: dict[str, list[str]] = {}
        if directory is not None:
            for path in directory.rglob("*.png"):
                name = _texture_set(path.relative_to(directory).as_posix())
                if name is not None:
                    sets.setdefault(name, []).append(path.stem)
                    self.paths[path.stem] = path
                name = _accessory(path.relative_to(directory).as_posix())
                if name is not None:
                    lace = name.startswith("glove/lace")  # one mesh, several images
                    mesh = path.parents[1] / "lace.obj" if lace else path.with_suffix(".obj")
                    if mesh.is_file():
                        self.accessories[name] = (mesh, path)
        self.sets = {k: tuple(sorted(sets[k], key=_natural)) for k in sorted(sets)}


class DART(MANO):
    """DART: the MANO hand with a longer wrist and painted textures.

    The forward pass takes the arguments of :class:`~hand2hand.models.mano.MANO`. The
    textures come from :meth:`texture`, to be used with :attr:`uvs` and :attr:`uv_faces`.

    Args:
        side: ``"right"`` or ``"left"`` (the mirror image).
        model_dir: The model root, with both downloads in it. Defaults to
            ``$HAND2HAND_MODEL_DIR`` or ``./models``. The official archive can be used as
            extracted into ``dart/`` (``dart/template mesh/...`` and
            ``dart/texture&accessories/...``).
        mano_dir: Where the MANO files are, if not under ``model_dir`` (as for
            :class:`~hand2hand.models.mano.MANO`).
        fix_left_shapedirs: As for MANO.
    """

    info = INFO

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        mano_dir: PathLike | None = None,
        fix_left_shapedirs: bool = True,
    ) -> None:
        path = find_model_file(
            MESH_FILENAME,
            candidates=_CANDIDATES,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        hand = MANO(
            side,
            mano_dir if mano_dir is not None else model_dir,
            fix_left_shapedirs=fix_left_shapedirs,
        )
        folders = (parent / TEXTURE_DIR for parent in list(path.absolute().parents)[:3])
        self.side, self.path = side, hand.path
        self._init_from_mesh(
            load_legacy_pickle(hand.path),
            load_obj(path),
            next((d for d in folders if d.is_dir()), None),
            fix_left_shapedirs=fix_left_shapedirs,
        )

    @classmethod
    def from_dict(  # type: ignore[override]
        cls,
        data: dict,
        mesh: ObjMesh,
        side: str = "right",
        *,
        texture_dir: PathLike | None = None,
        fix_left_shapedirs: bool = True,
    ) -> DART:
        """Build from the contents of the files (e.g. for tests): ``data`` of the MANO
        model of this side, and ``mesh``, the (right-hand) template of DART."""
        obj = cls.__new__(cls)
        obj.side, obj.path = side, None
        obj._init_from_mesh(
            data,
            mesh,
            Path(texture_dir) if texture_dir is not None else None,
            fix_left_shapedirs=fix_left_shapedirs,
        )
        return obj

    def _init_from_mesh(
        self, data: dict, mesh: ObjMesh, texture_dir: Path | None, *, fix_left_shapedirs: bool
    ) -> None:
        count = len(data["v_template"])
        added = len(mesh.vertices) - count
        if added <= 0 or mesh.uvs is None or mesh.uv_faces is None:
            raise ValueError(
                f"Not the template of DART: {len(mesh.vertices)} vertices (MANO has {count})"
                + ("" if mesh.uvs is not None else ", no UV coordinates")
            )
        self._num_mano_vertices = count
        vertices, faces, uv_faces = mesh.vertices, mesh.faces, mesh.uv_faces
        if self.side == "left":
            vertices = vertices * np.array([-1.0, 1.0, 1.0])
            faces, uv_faces = faces[:, ::-1], uv_faces[:, ::-1]

        def extend(array, rows) -> np.ndarray:
            return np.concatenate([np.asarray(array, dtype=np.float64), rows])

        shapedirs, posedirs = np.asarray(data["shapedirs"]), np.asarray(data["posedirs"])
        weights = np.asarray(data["weights"])
        regressor = data["J_regressor"]
        if scipy.sparse.issparse(regressor):
            regressor = regressor.toarray()
        # The new vertices follow the wrist, without pose correctives.
        at_wrist = np.zeros((added, weights.shape[1]))
        at_wrist[:, 0] = 1.0
        data = {
            **data,
            "v_template": vertices,
            "f": faces.copy(),
            "shapedirs": extend(shapedirs, shapedirs[_edge_vertices(mesh, count)]),
            "posedirs": extend(posedirs, np.zeros((added, *posedirs.shape[1:]))),
            "weights": extend(weights, at_wrist),
            "J_regressor": np.pad(np.asarray(regressor), ((0, 0), (0, added))),
        }
        self._init_from_dict(data, fix_left_shapedirs=fix_left_shapedirs)
        self._files = _TextureFiles(mesh.uvs, uv_faces.copy(), texture_dir)

    @property
    def _has_mano_vertices(self) -> bool:
        return self._num_mano_vertices == NUM_VERTICES

    @property
    def uvs(self) -> np.ndarray:
        """``(T, 2)`` UV coordinates (v = 0 at the bottom of the image). There are more of
        them than vertices: the surface is cut along seams."""
        return self._files.uvs

    @property
    def uv_faces(self) -> np.ndarray:
        """``(F, 3)`` indices into :attr:`uvs` of the corners of ``faces``."""
        return self._files.uv_faces

    @property
    def textures(self) -> dict[str, tuple[str, ...]]:
        """The names of the textures that are there, by set: ``"<skin>/<kind>"`` (e.g.
        ``"brown/tattoo"``), ``"bandage"`` and ``"glove"``."""
        return dict(self._files.sets)

    def texture(self, name: str | None = None) -> np.ndarray:
        """A texture image (default: the first of :attr:`textures`).

        Returns:
            ``(H, W, 3)`` float32: RGB in [0, 1], the first row at the top of the image.
            Most images are 4096 x 4096, those of the gloves 2048 x 2048.
        """
        files = self._files
        if not files.paths:
            raise ModelNotFoundError(
                f"The textures of DART were not found: '{TEXTURE_DIR}' has to be next to "
                f"'template mesh', as in the archive from {INFO.url}"
            )
        if name is None:
            name = next(iter(files.sets.values()))[0]
        if name not in files.paths:
            raise ValueError(f"DART has no texture {name!r}; see `textures` for the names")
        return _read_image(files.paths[name], "RGB")

    @property
    def accessories(self) -> dict[str, tuple[str, ...]]:
        """The names of the accessories that are there, by kind."""
        names = sorted(self._files.accessories, key=_natural)
        groups = {k: tuple(n for n in names if n.startswith(f"{k}/")) for k in ACCESSORY_KINDS}
        return {k: v for k, v in groups.items() if v}

    def accessory(self, name: str) -> DARTAccessory:
        """An accessory on this hand: a model that takes the arguments of the hand and gives
        the vertices of the accessory (with the backend of this model). It has ``uvs``,
        ``uv_faces`` and ``texture()``."""
        if name not in self._files.accessories:
            raise ValueError(f"DART has no accessory {name!r}; see `accessories` for the names")
        mesh, image = self._files.accessories[name]
        model = DARTAccessory(self.to("numpy"), name, load_obj(mesh, fill_uvs=True), image)
        if self.backend == "torch":
            like = self.v_template
            return model.to("torch", device=like.device, dtype=like.dtype)
        return model


class DARTAccessory(MANO):
    """An accessory of DART on the hand (see :meth:`DART.accessory`). Call it with the
    arguments of the hand: the output has the vertices and faces of the accessory, and the
    joints of the hand."""

    info = INFO
    convert_as_parent = False  # its vertices are not those of a hand

    def __init__(self, hand: DART, name: str, mesh: ObjMesh, image: Path | None = None) -> None:
        if mesh.uvs is None or mesh.uv_faces is None:
            raise ValueError(f"The mesh of {name} has no UV coordinates")
        for key, value in vars(hand).items():
            setattr(self, key, copy.copy(value))
        self._hand, self._image = hand, image
        self.name = name
        vertices, self.faces, self.uv_faces = mesh.vertices, mesh.faces, mesh.uv_faces
        self.uvs = mesh.uvs
        if self.side == "left":
            vertices = vertices * np.array([-1.0, 1.0, 1.0])
            self.faces, self.uv_faces = self.faces[:, ::-1].copy(), self.uv_faces[:, ::-1].copy()
        nearest = cKDTree(hand.v_template).query(vertices)[1]
        skin = np.unique(nearest)  # the skin that it is worn on
        self.rigid = name.startswith("rings/") or bool(hand.weights[skin, 0].mean() >= _WRIST_SHARE)
        self._num_vertices = len(vertices)
        if self.rigid:
            around = hand.v_template[skin]
            origin = around.mean(axis=0)
            self._skin, self._around = skin.tolist(), around - origin
            self._coordinates = vertices - origin
            # How much each shape coefficient enlarges the skin around it.
            self._scales = np.einsum("vc,vcl->l", self._around, hand.shapedirs[skin])
            self._scales = self._scales / (self._around**2).sum()
        else:  # its vertices are skinned with the hand, after those of the hand
            for key, rows in _soft_points(hand, vertices).items():
                setattr(self, key, np.concatenate([getattr(hand, key), rows]))
            self.J_regressor = np.pad(hand.J_regressor, ((0, 0), (0, len(vertices))))

    def fingertip_vertices(self, convention: str | None = None) -> tuple[int, ...]:
        return self._hand.fingertip_vertices(convention)

    @property
    def num_vertices(self) -> int:
        return self._num_vertices

    def forward(self, betas=None, *args, **kwargs) -> ModelOutput:
        """As :meth:`MANO.forward <hand2hand.models.mano.MANO.forward>`."""
        out = super().forward(betas, *args, **kwargs)
        if not self.rigid:
            out.vertices = out.vertices[:, self._hand.num_vertices :]
            return out
        # The rigid motion that brings the skin around it closest to where it is now.
        xp = backend_of(self.v_template)
        skin = out.vertices[:, self._skin]
        origin = xp.einsum("bvc->bc", skin)[:, None] / len(self._skin)
        rotation = nearest_rotation(xp.einsum("bvc,vd->bcd", skin - origin, self._around))
        vertices = xp.einsum("bcd,vd->bvc", rotation, self._coordinates)
        if betas is not None:
            betas = _to_2d(betas, 0, self.v_template)
            vertices = vertices * (1.0 + betas @ self._scales[: betas.shape[1]])[:, None, None]
        out.vertices = origin + vertices
        return out

    def texture(self) -> np.ndarray:
        """The image: ``(H, W, 4)`` float32, RGBA in [0, 1], the first row at the top. The
        lace gloves are partly transparent. The coordinates of some watches go beyond 1:
        the image repeats."""
        if self._image is None:
            raise ModelNotFoundError(f"The image of {self.name} was not found")
        return _read_image(self._image, "RGBA")


def _read_image(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert(mode), dtype=np.float32) / 255.0


def _soft_points(hand: DART, vertices: np.ndarray) -> dict:
    """The vertices of a soft accessory, moving as the skin next to them."""
    distance, index = cKDTree(hand.v_template).query(vertices, k=_NEIGHBOURS)
    share = 1.0 / np.maximum(distance, 1e-6) ** 2
    share /= share.sum(axis=1, keepdims=True)

    def follow(rows: np.ndarray) -> np.ndarray:
        return sum(
            share[:, k].reshape(-1, *[1] * (rows.ndim - 1)) * rows[index[:, k]]
            for k in range(index.shape[1])
        )

    return {
        "v_template": vertices,
        "shapedirs": follow(hand.shapedirs),
        "posedirs": follow(hand.posedirs),
        "weights": follow(hand.weights),
    }


def _edge_vertices(mesh: ObjMesh, count: int) -> np.ndarray:
    """For each vertex after the first ``count``, the one among these that it continues:
    going from the edge of the hand outwards, that of its nearest neighbour."""
    neighbours: list[set[int]] = [set() for _ in mesh.vertices]
    for face in mesh.faces.tolist():
        for a in face:
            neighbours[a].update(b for b in face if b != a)
    source = {v: v for v in range(count)}
    left = list(range(count, len(mesh.vertices)))
    while left:
        reached = {}
        for v in left:
            near = [n for n in sorted(neighbours[v]) if n in source]
            if near:
                distance = np.linalg.norm(mesh.vertices[near] - mesh.vertices[v], axis=1)
                reached[v] = source[near[int(np.argmin(distance))]]
        if not reached:
            raise ValueError("The template of DART has vertices that are not joined to the hand")
        source.update(reached)
        left = [v for v in left if v not in reached]
    return np.array([source[v] for v in range(count, len(mesh.vertices))], dtype=np.int64)
