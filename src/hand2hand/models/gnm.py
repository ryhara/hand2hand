"""GNM (Google, 2026), hand and body.

Official repository: https://github.com/google/GNM

hand2hand evaluates GNM Body v4.0 from its official file (``gnm_body.npz``). The forward
pass follows the published model: linear identity and expression blend shapes, forward
kinematics, and linear blend skinning with helper joints that spread the twist of the
limbs. There are no pose correctives.

The hand is the part of the body from a wrist on. GNM Head (``gnm_head.npz``), a separate
model of the head alone, is not supported.

Usage::

    hand = hand2hand.load_model("gnm", side="right")  # 2641 vertices, 21 joints
    body = hand2hand.load_model("gnm", part="body")  # 37105 vertices, 64 joints
    out = body(identity=np.zeros(352), expression=np.zeros(383), body_pose=np.zeros(189))
    body.identity_names, body.expression_names  # what each coefficient is

The ``skel_*`` identity coefficients are relative changes of the bone lengths (0.1: 10 %
longer); the others are in standard deviations. The joint rotations are about the axes of
each bone, with z along the bone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.geometry import (
    axis_angle_to_matrix,
    forward_kinematics,
    linear_blend_skinning,
    make_transform,
)
from hand2hand.io.npz import load_npz
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="gnm",
    display_name="GNM",
    url="https://github.com/google/GNM",
    license="Apache-2.0",
    redistributable=True,
)

SIDES = ("right", "left")
PARTS = ("hand", "body")
MODEL_FILE = "gnm_body.npz"
_MODEL_DIRS = ("gnm/v4_0", "gnm", "v4_0")

_RIG = "deformation_rig/"
_ARRAYS = [
    "variant",
    "rotation_frame",
    "template_vertex_positions",
    "template_joint_positions",
    "vertex_identity_basis",
    "joint_identity_basis",
    "identity_names",
    "joint_names",
    "joint_parent_indices",
    "triangles",
    "bone_aligned_template_joint_orientations",
    "vertex_groups",
    "vertex_group_names",
    "skeletal_pca_mapping",
    f"{_RIG}skinning_weights",
    f"{_RIG}control_joint_indices",
    f"{_RIG}twist_driver_indices",
    f"{_RIG}twist_fractions",
]
_EXPRESSION_ARRAYS = ["expression_basis", "expression_names"]
_IN_GROUP = 1e-4  # weight from which a vertex counts as a member of a vertex group
_HAND_WEIGHT = 0.5  # a vertex belongs to the hand if this much of its skinning does


class GNM(HandModel):
    """GNM: ``GNM(side=...)`` is a hand, ``GNM(part="body")`` the whole body.

    Args:
        side: ``"right"`` or ``"left"`` for a hand.
        model_dir: The file ``gnm_body.npz``, its directory, or the model root
            (``<root>/gnm/v4_0`` and ``<root>/gnm`` are searched).
        part: ``"hand"`` (default) or ``"body"``.

    ``forward`` takes

    * ``identity``: ``(B, I)`` coefficients, named by ``identity_names``. The ``skel_*``
      ones are changes of the length of a bone relative to the template (0.1: 10 %
      longer); the others are in standard deviations. ``identity_std`` holds the standard
      deviation of each.
    * ``expression``: ``(B, 383)`` coefficients (body), named by ``expression_names``.
    * ``hand_pose`` / ``body_pose``: ``(B, (J - 1) * 3)`` axis-angle rotations of the
      joints after the root, in the order of ``joint_names[1:]``. As in the official
      model they are about the axes of the bone (z along the bone, so the z value is the
      twist). The joints at the fingertips (``*_4``) do not move anything.
    * ``global_orient`` and ``transl``: rotation about the root joint, about the world
      axes, and translation in metres.

    It returns vertices and joints in metres. The body stands on the ground along +y and
    faces +z, in an A-pose. The hand has its wrist at the origin (plus ``transl``), in the
    orientation that it has in that A-pose.
    """

    info: ClassVar[ModelInfo] = INFO
    joint_names: tuple[str, ...] = ()
    part: ClassVar[str] = "hand"
    #: Name of the pose argument after ``global_orient``.
    pose_name: ClassVar[str] = "hand_pose"
    side: str | None = None

    def __new__(cls, *args: Any, part: str | None = None, **kwargs: Any):
        if cls is GNM:
            if part is not None and part not in PARTS:
                raise ValueError(f"part must be one of {PARTS}, got {part!r}")
            cls = GNMBody if part == "body" else GNMHand
        return object.__new__(cls)

    @classmethod
    def from_arrays(cls, data: dict, side: str = "right", part: str = "hand") -> GNM:
        """Build from the arrays of the official file (e.g. for tests)."""
        model = object.__new__(GNMBody if part == "body" else GNMHand)
        model.path = None
        if part == "hand":
            model.side = _check_side(side)
            data = _hand_arrays(data, side)
        model._init(data)
        return model

    def _load(self, model_dir: PathLike | None, names: list[str]) -> dict:
        path = find_model_file(
            MODEL_FILE,
            candidates=_MODEL_DIRS,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url="https://huggingface.co/google/gnm-v4",
        )
        self.path = Path(path)
        return load_npz(path, names)

    def _init(self, data: dict) -> None:
        f64 = lambda name: np.asarray(data[name], dtype=np.float64)  # noqa: E731
        ints = lambda name: np.asarray(data[name], dtype=np.int64)  # noqa: E731
        _check_format(data)
        self.joint_names = tuple(str(n) for n in data["joint_names"])
        self.parents = ints("joint_parent_indices")
        if any(p >= j for j, p in enumerate(self.parents)):
            raise ValueError("GNM joints must be topologically sorted")
        self.faces = ints("triangles")
        self.v_template = f64("template_vertex_positions")
        self.joint_template = f64("template_joint_positions")
        #: ``(I, J, 3)``: what the identity coefficients do to the joints.
        self.joint_identity_basis = f64("joint_identity_basis")
        #: ``(J, 3, 3)``: the axes of the bones in the template (columns; z along the bone).
        self.bone_axes = f64("bone_aligned_template_joint_orientations")
        self.identity_names = tuple(str(n) for n in data["identity_names"])
        #: ``(I,)`` standard deviation of each identity coefficient.
        self.identity_std = _identity_std(data)
        self.expression_names = tuple(str(n) for n in data.get("expression_names", ()))
        # The blend shapes act on parts of the mesh: only those are kept.
        self._identity_blocks = _blocks(self.identity_names, data["vertex_identity_basis"])
        self._expression_blocks = (
            _blocks(self.expression_names, data["expression_basis"])
            if self.expression_names
            else {}
        )
        #: name -> indices of the vertices of each vertex group of the official model.
        self.vertex_groups = {
            str(name): np.nonzero(np.asarray(weights) > _IN_GROUP)[0]
            for name, weights in zip(data["vertex_group_names"], data["vertex_groups"])
        }

        # The joints of the skinning: each follows a joint of the skeleton, and some turn
        # by a part of the twist of a joint about the bone.
        weights = f64(f"{_RIG}skinning_weights").T  # (V, D)
        # They sum to one in single precision; exactly so, moving the root is rigid.
        self.weights = weights / weights.sum(axis=1, keepdims=True)
        self._followed = ints(f"{_RIG}control_joint_indices")
        driver = ints(f"{_RIG}twist_driver_indices")
        self._twisted = np.nonzero(driver >= 0)[0]
        self._driver = driver[self._twisted]
        followed = self._followed[self._twisted]
        # What a joint follows already has the whole twist of its own rotation.
        self._twist_scale = f64(f"{_RIG}twist_fractions")[self._twisted] - (
            self._driver == followed
        )
        self._twist_axis = self.bone_axes[followed, :, 2]
        #: ``(V,)`` index into ``joint_names`` of the joint each vertex mainly follows.
        per_joint = np.zeros((self.num_vertices, len(self.joint_names)))
        np.add.at(per_joint.T, self._followed, self.weights.T)
        self.dominant_joint = per_joint.argmax(axis=1)

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    @property
    def pose_size(self) -> int:
        """Size of the pose argument: three values for every joint after the root."""
        return (len(self.joint_names) - 1) * 3

    def forward(
        self,
        identity: Any = None,
        expression: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        **pose: Any,
    ) -> ModelOutput:
        """See :class:`GNM` for the arguments; missing ones are zero."""
        unknown = set(pose) - {self.pose_name}
        if unknown:
            raise TypeError(f"Unexpected arguments for GNM ({self.part}): {sorted(unknown)}")
        joints, vertices = self.evaluate(
            identity, expression, pose.get(self.pose_name), global_orient, transl
        )
        return ModelOutput(vertices=vertices, joints=joints, faces=self.faces)

    def evaluate(
        self,
        identity: Any = None,
        expression: Any = None,
        pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        vertices: bool = True,
        index: Any = None,
    ) -> tuple[Any, Any]:
        """``(joints, vertices)`` for ``pose`` after the root. Without ``vertices`` the
        second value is None; with ``index``, only those vertices are computed."""
        like = self.v_template
        xp = backend_of(like)
        sizes = (len(self.identity_names), len(self.expression_names), self.pose_size, 3, 3)
        values = (identity, expression, pose, global_orient, transl)
        rows = [_rows(value, size, like) for value, size in zip(values, sizes)]
        batch = max(r.shape[0] for r in rows)
        identity, expression, pose, global_orient, transl = (
            xp.broadcast_to(r, (batch, r.shape[1])) for r in rows
        )

        # The pose about the world axes, as the skeleton uses it.
        local = xp.einsum("jmn,bjn->bjm", self.bone_axes[1:], pose.reshape(batch, -1, 3))
        rotations = xp.concatenate((global_orient[:, None], local), axis=1)
        rest_joints = self.joint_template + xp.einsum(
            "bi,ijc->bjc", identity, self.joint_identity_basis
        )
        joints, skin = forward_kinematics(
            axis_angle_to_matrix(rotations), rest_joints, self.parents
        )
        shift = transl[:, None]
        if not vertices:
            return joints + shift, None

        skin = self._skinning_transforms(skin, rotations, rest_joints)
        select = slice(None) if index is None else np.asarray(index, dtype=np.int64)
        rest = xp.broadcast_to(self.v_template[select], (batch, *self.v_template[select].shape))
        for blocks, coefficients in (
            (self._identity_blocks, identity),
            (self._expression_blocks, expression),
        ):
            rest = _displace(rest, blocks, coefficients, select)
        return joints + shift, linear_blend_skinning(rest, self.weights[select], skin) + shift

    def _skinning_transforms(self, skin, rotations, rest_joints):
        """``(B, D, 4, 4)`` transforms of the joints of the skinning, from those of the
        skeleton: the same, but for the ones that twist about the bone at their joint."""
        if self._twisted.size == 0:
            return skin[:, self._followed]
        xp = backend_of(skin)
        angle = self._twist_scale * _twist_angle(rotations[:, self._driver], self._twist_axis)
        twist = axis_angle_to_matrix(self._twist_axis * angle[..., None])
        followed = self._followed[self._twisted]
        base = skin[:, followed]
        rot, shift = base[..., :3, :3], base[..., :3, 3]
        centre = rest_joints[:, followed][..., None]
        # x -> rot (centre + twist (x - centre)) + shift
        moved = shift + (rot @ (centre - twist @ centre))[..., 0]
        twisted = make_transform(rot @ twist, moved)
        order = self._followed.copy()  # where each transform is among skeleton + twisted
        order[self._twisted] = len(self.parents) + np.arange(len(self._twisted))
        return xp.concatenate((skin, twisted), axis=1)[:, order]


class GNMHand(GNM):
    """The GNM hand (see :class:`GNM`): the joints and the vertices of the body from the
    wrist on. ``hand_pose`` has 60 values (four joints for each finger), and ``identity``
    the 129 coefficients that act on the hand: the lengths of its bones (and of the
    forearm), the build of the body and the shape of the hands. ``body_identity_index``
    are their places in the identity of the body.
    """

    def __init__(
        self, side: str = "right", model_dir: PathLike | None = None, *, part: str | None = None
    ) -> None:
        self.side = _check_side(side)
        self._init(_hand_arrays(self._load(model_dir, _ARRAYS), side))

    def _init(self, data: dict) -> None:
        super()._init(data)
        self.body_identity_index = np.asarray(data["body_identity_index"])


class GNMBody(GNM):
    """The GNM body (see :class:`GNM`): ``body_pose`` has 189 values (63 joints, the
    fingers and the eyes included) and ``identity`` 352.

    ``skeletal_pca_mapping`` is that of the official model: ``z @ skeletal_pca_mapping``,
    with ``z`` standard normal, are 61 bone lengths (the first identity coefficients) that
    go together as in real people.
    """

    part: ClassVar[str] = "body"
    pose_name: ClassVar[str] = "body_pose"

    def __init__(
        self,
        side: str | None = None,
        model_dir: PathLike | None = None,
        *,
        part: str | None = None,
    ) -> None:
        self._init(self._load(model_dir, _ARRAYS + _EXPRESSION_ARRAYS))

    def _init(self, data: dict) -> None:
        super()._init(data)
        self.skeletal_pca_mapping = np.asarray(data["skeletal_pca_mapping"], dtype=np.float64)

    def split_rotations(self, rotations: Any) -> dict[str, Any]:
        """The ``rotations`` of the official model, ``(B, 64, 3)``, as the arguments
        ``global_orient`` and ``body_pose`` (the official root rotation is about the axes
        of its bone, ``global_orient`` about those of the world)."""
        xp = backend_of(self.v_template)
        rotations = xp.asarray(rotations, like=self.v_template)
        rotations = rotations.reshape(-1, len(self.joint_names), 3)
        return {
            "global_orient": rotations[:, 0] @ self.bone_axes[0].T,
            "body_pose": rotations[:, 1:].reshape(-1, self.pose_size),
        }


def _check_side(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return side


def _check_format(data: dict) -> None:
    variant, frame = str(data["variant"]), str(data["rotation_frame"])
    if variant != "body" or frame != "bone_aligned":
        raise ValueError(
            f"Expected GNM Body ({MODEL_FILE}) with bone-aligned rotations, got the variant "
            f"{variant!r} with {frame!r} rotations"
        )


def _identity_std(data: dict) -> np.ndarray:
    if "identity_std" in data:
        return data["identity_std"]
    std = np.ones(len(data["identity_names"]))
    mapping = np.asarray(data["skeletal_pca_mapping"], dtype=np.float64)
    std[: mapping.shape[1]] = np.linalg.norm(mapping, axis=0)
    return std


def _hand_arrays(data: dict, side: str) -> dict:
    """The arrays of one hand, in the layout of the official file: its wrist is the root,
    at the origin whatever the identity is."""
    names = [str(n) for n in data["joint_names"]]
    parents = np.asarray(data["joint_parent_indices"])
    wrist = names.index(f"{side}_hand")
    in_hand = np.zeros(len(names), dtype=bool)
    in_hand[wrist] = True
    for j, p in enumerate(parents):  # parents come before their children
        in_hand[j] |= p >= 0 and in_hand[p]
    joints = np.nonzero(in_hand)[0]

    # What little of the skinning is on the forearm goes to the wrist.
    followed = np.asarray(data[f"{_RIG}control_joint_indices"])
    all_weights = np.asarray(data[f"{_RIG}skinning_weights"], dtype=np.float64)
    weights = np.stack([all_weights[followed == j].sum(axis=0) for j in joints])
    vertices = np.nonzero(weights.sum(axis=0) >= _HAND_WEIGHT)[0]
    weights = weights[:, vertices]
    weights[0] += 1.0 - weights.sum(axis=0)

    identity_names = [str(n) for n in data["identity_names"]]
    prefixes = (f"skel_{side}_hand", "body_", "hand_")
    kept = np.array([i for i, n in enumerate(identity_names) if n.startswith(prefixes)])
    local = np.full(all_weights.shape[1], -1)
    local[vertices] = np.arange(len(vertices))
    faces = local[np.asarray(data["triangles"])]
    joint_template = np.asarray(data["template_joint_positions"], dtype=np.float64)
    joint_basis = np.asarray(data["joint_identity_basis"], dtype=np.float64)[kept]
    vertex_basis = np.asarray(data["vertex_identity_basis"])[kept][:, vertices]
    template = np.asarray(data["template_vertex_positions"], dtype=np.float64)[vertices]
    return {
        "variant": data["variant"],
        "rotation_frame": data["rotation_frame"],
        "template_vertex_positions": template - joint_template[wrist],
        "template_joint_positions": joint_template[joints] - joint_template[wrist],
        "vertex_identity_basis": vertex_basis - joint_basis[:, wrist, None],
        "joint_identity_basis": joint_basis[:, joints] - joint_basis[:, wrist, None],
        "identity_names": [identity_names[i] for i in kept],
        "identity_std": _identity_std(data)[kept],
        "body_identity_index": kept,
        "joint_names": [names[j] for j in joints],
        "joint_parent_indices": [
            -1 if j == wrist else int(np.searchsorted(joints, parents[j])) for j in joints
        ],
        "triangles": faces[(faces >= 0).all(axis=1)],
        "bone_aligned_template_joint_orientations": np.asarray(
            data["bone_aligned_template_joint_orientations"]
        )[joints],
        "vertex_groups": np.asarray(data["vertex_groups"])[:, vertices],
        "vertex_group_names": data["vertex_group_names"],
        f"{_RIG}skinning_weights": weights,
        f"{_RIG}control_joint_indices": np.arange(len(joints)),
        f"{_RIG}twist_driver_indices": np.full(len(joints), -1),
        f"{_RIG}twist_fractions": np.zeros(len(joints)),
    }


def _blocks(names: tuple[str, ...], basis: np.ndarray) -> dict[str, dict]:
    """Blend shapes ``(K, V, 3)`` in blocks of components that act on the same part of the
    mesh (told by the first word of their names).

    Each block has ``columns`` (its components), ``basis (n, 3, k)`` for the ``n`` vertices
    that it moves, and ``local (V,)``: where a vertex is among those, or -1.
    """
    basis = np.asarray(basis)
    words = [name.split("_")[0] for name in names]
    out = {}
    for word in dict.fromkeys(words):
        columns = np.array([i for i, w in enumerate(words) if w == word])
        block = basis[columns]
        moved = np.nonzero((block != 0).any(axis=(0, 2)))[0]
        local = np.full(basis.shape[1], -1)
        local[moved] = np.arange(len(moved))
        values = np.ascontiguousarray(block[:, moved].transpose(1, 2, 0), dtype=np.float64)
        out[word] = {"columns": columns, "basis": values, "local": local}
    return out


def _displace(rest, blocks: dict[str, dict], coefficients, select):
    """``rest (B, N, 3)``, the vertices ``select``, moved by blend shapes (:func:`_blocks`)."""
    xp = backend_of(rest)
    batch = rest.shape[0]
    for block in blocks.values():
        values = coefficients[:, block["columns"]]
        if xp.name == "numpy" and not values.any():
            continue
        local = block["local"][select]
        inside = local >= 0
        count = int(inside.sum())
        if count == 0:
            continue
        basis = block["basis"]
        if not isinstance(select, slice):
            basis = basis[local[inside]]
        offsets = (values @ basis.reshape(3 * count, -1).T).reshape(batch, count, 3)
        if count < len(local):
            # The vertices that the block does not move take the zeros at the end.
            offsets = xp.concatenate((offsets, xp.zeros((batch, 1, 3), like=rest)), axis=1)
            offsets = offsets[:, np.where(inside, np.cumsum(inside) - 1, count)]
        rest = rest + offsets
    return rest


def _twist_angle(rotations, axes):
    """Angle ``(..., K)`` of the twist of axis-angle rotations ``(..., K, 3)`` about unit
    axes ``(K, 3)`` (swing-twist decomposition).

    Not wrapped to half a turn: it is the angle itself for a rotation about the axis, up
    to a whole turn either way. Differentiable at the zero rotation.
    """
    xp = backend_of(rotations)
    squared = xp.sum(rotations * rotations, axis=-1)
    small = squared < 1e-12
    angle = xp.sqrt(xp.where(small, 1.0, squared))
    # The unit quaternion of the rotation: (cos(angle / 2), scale * rotation).
    scale = xp.where(small, 0.5 - squared / 48.0, xp.sin(angle / 2) / angle)
    real = xp.where(small, 1.0 - squared / 8.0, xp.cos(angle / 2))
    return 2.0 * xp.arctan2(scale * xp.sum(rotations * axes, axis=-1), real)


def _rows(value: Any, size: int, like):
    """``value`` as a ``(B, size)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if value is None:
        return xp.zeros((1, size), like=like)
    value = xp.asarray(value, like=like)
    if value.ndim != 2 or value.shape[1] != size:
        count = 1
        for n in value.shape:
            count *= int(n)
        if size == 0 or count % size != 0 or int(value.shape[-1]) not in (3, size):
            raise ValueError(f"Expected {size} values, got shape {tuple(value.shape)}")
        value = value.reshape(-1, size)
    return value
