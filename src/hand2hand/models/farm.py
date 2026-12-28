"""FARM, the forearm model of EgoForce (Millerdurai et al., SIGGRAPH 2026), alone or with a
MANO hand.

Official repository: https://github.com/dfki-av/EgoForce

The forearm is a surface of revolution about the line from the wrist to the elbow: 13
values (the radii of its two ends, its length and an offset of the radius at 10 rings)
that come from a PCA space. It has no pose of its own beyond a rigid motion. Following the
official ``LimbModel``, ``part="limb"`` puts it on the wrist of a MANO hand, moved towards
the elbow by 3 % of its length.

The model is the file ``models/arm_model_param_data.npy`` of the official repository
(CC BY-NC 4.0, non-commercial). It is not distributed with hand2hand; the hand also needs
the MANO files. Values are in metres.

Usage::

    arm = hand2hand.load_model("farm")  # the forearm: 502 vertices, 3 joints
    out = arm(arm_shape=np.zeros(5), global_orient=np.zeros(3))  # wrist at the origin, elbow on +z

    limb = hand2hand.load_model("farm", part="limb", side="right")  # with the MANO hand
    out = limb(betas=np.zeros(10), hand_pose=np.zeros(45), arm_shape=np.zeros(5))
    out = limb(wrist_pose=np.array([0, 0, 0.5]))  # the forearm bent against the hand
    out = limb(arm_orient=np.zeros(3))  # or its rotation in the world, as in the official code

``arm_shape`` holds raw PCA coefficients (the file does not give their variances); values
of a few units keep the shape of a forearm. The official code uses 5 components; up to 13
can be given. There is no conversion to other models: convert the hand as MANO.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.geometry import as_rotations, axis_angle_to_matrix, check_pose_format
from hand2hand.io.legacy_pickle import load_legacy_npy
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.models.mano import MANO
from hand2hand.models.mano import _filename as mano_filename
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="farm",
    display_name="FARM",
    url="https://github.com/dfki-av/EgoForce",
    license="CC BY-NC 4.0 (non-commercial)",
    redistributable=True,
)

FILENAME = "arm_model_param_data.npy"
PARTS = ("arm", "limb")
NUM_ARM_SHAPE = 5  # components used by the official code
#: Joints of the forearm, on its axis.
ARM_JOINT_NAMES = ("arm_elbow", "arm_middle", "arm_wrist")
#: Distance between the wrist of the hand and that of the forearm, over the forearm's length.
WRIST_GAP = 0.03
#: The axis of the forearm (+z, towards the elbow) in the frame of a flat MANO hand: away
#: from the fingers, which point to -x on the right hand and to +x on the left one.
REST_ROTATION = {
    "right": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    "left": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
}


def _arm_geometry(n_theta: int, n_z: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The forearm as a linear function of its values ``(r1, r2, length, offsets...)``.

    Returns ``(V, 3, 3 + n_z)`` for the vertices (``n_theta`` columns of ``n_z`` rings from
    the wrist to the elbow, then the centres of the elbow and wrist ends), ``(3, 3, 3 + n_z)``
    for the joints, and the ``(F, 3)`` faces. The first and the last column coincide.
    """
    along = np.linspace(0.0, 1.0, n_z)
    radius = np.concatenate([np.stack([1 - along, along, 0 * along], axis=1), np.eye(n_z)], axis=1)
    height = np.zeros_like(radius)
    height[:, 2] = along
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    rings = np.stack(
        [
            np.cos(theta)[:, None, None] * radius,
            np.sin(theta)[:, None, None] * radius,
            np.broadcast_to(height, (n_theta, *height.shape)),
        ],
        axis=2,
    ).reshape(n_theta * n_z, 3, -1)
    joints = np.zeros((3, 3, 3 + n_z))
    joints[:, 2, 2] = 1.0, 0.5, 0.0  # elbow, middle, wrist
    vertices = np.concatenate([rings, joints[[0, 2]]])

    a, b = np.meshgrid(np.arange(n_theta - 1) * n_z, np.arange(n_z - 1), indexing="ij")
    p = (a + b).ravel()
    side = np.stack([p, p + n_z, p + 1, p + n_z, p + n_z + 1, p + 1], axis=1).reshape(-1, 3)
    first = np.arange(n_theta - 1) * n_z
    elbow, wrist = np.full_like(first, n_theta * n_z), np.full_like(first, n_theta * n_z + 1)
    top = np.stack([first + n_z - 1, first + 2 * n_z - 1, elbow], axis=1)
    bottom = np.stack([wrist, first + n_z, first], axis=1)
    return vertices, joints, np.concatenate([side, top, bottom]).astype(np.int64)


def _batched(x, size: int, like):
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, size), like=like)
    x = xp.asarray(x, like=like)
    return x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])


def _expand(x, batch: int):
    if x.shape[0] not in (1, batch):
        raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
    return backend_of(x).broadcast_to(x, (batch, *x.shape[1:]))


def _rotation(x, name: str, like, pose_format: str):
    """``(B, 3, 3)`` rotation of a pose argument (identity if None)."""
    if check_pose_format(pose_format):
        return as_rotations(x, 1, name, like, pose_format)[:, 0]
    return axis_angle_to_matrix(_batched(x, 3, like))


class FARM(HandModel):
    """FARM: ``FARM()`` is the forearm, ``FARM(part="limb", side=...)`` a MANO hand with it.

    Args:
        side: ``"right"`` or ``"left"``. The forearm alone is the same for both.
        model_dir: The model root, a directory containing ``arm_model_param_data.npy`` or,
            for the forearm alone, that file. Defaults to ``$HAND2HAND_MODEL_DIR`` or
            ``./models``. The official repository can be used as cloned.
        part: ``"arm"`` (default) or ``"limb"``.
        mano_dir: With ``part="limb"``: where the MANO files are, if not under
            ``model_dir``.
        fix_left_shapedirs: With ``part="limb"``: as for MANO.
    """

    info = INFO
    part: ClassVar[str] = "arm"
    convert_as_parent = False  # the forearm is not part of what a hand adapter converts

    def __new__(cls, *args: Any, part: str | None = None, **kwargs: Any):
        if cls is FARM:
            if part is not None and part not in PARTS:
                raise ValueError(f"part must be one of {PARTS}, got {part!r}")
            cls = FARMLimb if part == "limb" else FARMArm
        return object.__new__(cls)

    def _init_arm(self, data: dict) -> None:
        n_theta, n_z = int(data["arm_n_theta"]), int(data["arm_n_z"])
        scale = np.asarray(data["scaler_scale"], dtype=np.float64)
        basis = np.asarray(data["pca_components"], dtype=np.float64) * scale
        mean = np.asarray(data["pca_mean"], dtype=np.float64) * scale + data["scaler_mean"]
        if basis.shape[-1] != 3 + n_z or mean.shape != (3 + n_z,):
            raise ValueError(f"Not the parameters of a forearm with {n_z} rings")
        vertices, joints, self.arm_faces = _arm_geometry(n_theta, n_z)
        self.arm_template, self.arm_shapedirs = vertices @ mean, vertices @ basis.T
        self.arm_joint_template, self.arm_joint_shapedirs = joints @ mean, joints @ basis.T

    def _arm(self, arm_shape, rotation, batch: int):
        """Vertices and joints of the forearm, rotated about its wrist, which is at the origin."""
        xp = backend_of(self.arm_template)
        n, most = arm_shape.shape[1], self.arm_shapedirs.shape[-1]
        if n > most:
            raise ValueError(f"At most {most} values of arm_shape are supported, got {n}")
        arm_shape, rotation = _expand(arm_shape, batch), _expand(rotation, batch)

        def posed(template, dirs):
            rest = template + xp.einsum("vcl,bl->bvc", dirs[..., :n], arm_shape)
            return xp.einsum("bij,bvj->bvi", rotation, rest)

        return (
            posed(self.arm_template, self.arm_shapedirs),
            posed(self.arm_joint_template, self.arm_joint_shapedirs),
        )


class FARMArm(FARM):
    """The forearm alone. See :class:`FARM` for the arguments."""

    joint_names = ARM_JOINT_NAMES

    def __init__(
        self, side: str = "right", model_dir: PathLike | None = None, *, part: str | None = None
    ) -> None:
        mano_filename(side)  # checks the side
        self.side = side
        self.path = _find_arm_file(model_dir)
        self._init_arm(load_legacy_npy(self.path))
        self.faces = self.arm_faces

    @classmethod
    def from_dict(cls, data: dict, side: str = "right") -> FARMArm:
        """Build from the contents of ``arm_model_param_data.npy`` (e.g. for tests)."""
        obj = object.__new__(cls)
        obj.side, obj.path = side, None
        obj._init_arm(data)
        obj.faces = obj.arm_faces
        return obj

    @property
    def num_vertices(self) -> int:
        return self.arm_template.shape[0]

    def forward(
        self,
        arm_shape: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            arm_shape: ``(B, <=13)`` shape coefficients.
            global_orient: ``(B, 3)`` axis-angle rotation about the wrist. Without it the
                elbow is on +z. (The official ``ArM`` rotates about the middle of the
                forearm instead; its ``LimbModel`` gives the same result as this.)
            transl: ``(B, 3)`` position of the wrist in metres.
            pose_format: ``"matrix"`` or ``"rot6d"`` if ``global_orient`` is a rotation
                matrix ``(B, 3, 3)`` or a 6D rotation ``(B, 6)``.
        """
        like = self.arm_template
        shape, transl = _batched(arm_shape, NUM_ARM_SHAPE, like), _batched(transl, 3, like)
        rotation = _rotation(global_orient, "global_orient", like, pose_format)
        batch = max(x.shape[0] for x in (shape, transl, rotation))
        vertices, joints = self._arm(shape, rotation, batch)
        offset = _expand(transl, batch)[:, None]
        return ModelOutput(vertices=vertices + offset, joints=joints + offset, faces=self.faces)


class FARMLimb(FARM, MANO):
    """A MANO hand with the forearm on its wrist. See :class:`FARM` for the arguments.

    The vertices, joints and faces are those of the hand, then those of the forearm.
    """

    part: ClassVar[str] = "limb"
    joint_names = MANO.joint_names + ARM_JOINT_NAMES

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        part: str | None = None,
        mano_dir: PathLike | None = None,
        fix_left_shapedirs: bool = True,
    ) -> None:
        MANO.__init__(
            self,
            side,
            mano_dir if mano_dir is not None else model_dir,
            fix_left_shapedirs=fix_left_shapedirs,
        )
        self._init_limb(load_legacy_npy(_find_arm_file(model_dir)))

    @classmethod
    def from_dict(  # type: ignore[override]
        cls, data: dict, mano: dict, side: str = "right", *, fix_left_shapedirs: bool = True
    ) -> FARMLimb:
        """Build from the contents of the files (e.g. for tests): ``data`` of
        ``arm_model_param_data.npy`` and ``mano`` of the MANO model."""
        obj = object.__new__(cls)
        obj.side, obj.path = side, None
        obj._init_from_dict(mano, fix_left_shapedirs=fix_left_shapedirs)
        obj._init_limb(data)
        return obj

    def _init_limb(self, data: dict) -> None:
        self._init_arm(data)
        self.rest_rotation = np.array(REST_ROTATION[self.side])
        self.hand_faces = self.faces
        self.faces = np.concatenate([self.hand_faces, self.arm_faces + self.v_template.shape[0]])

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0] + self.arm_template.shape[0]

    def output_joint_names(self, fingertips: bool | str = False, **_) -> tuple[str, ...]:
        return MANO.output_joint_names(self, fingertips) + ARM_JOINT_NAMES

    def forward(
        self,
        betas: np.ndarray | None = None,
        hand_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        arm_shape: np.ndarray | None = None,
        wrist_pose: np.ndarray | None = None,
        arm_orient: np.ndarray | None = None,
        pose_format: str = "axis_angle",
        **options: Any,
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            betas, hand_pose, global_orient, transl, options: As for
                :meth:`hand2hand.models.mano.MANO.forward`.
            arm_shape: ``(B, <=13)`` shape coefficients of the forearm.
            wrist_pose: ``(B, 3)`` axis-angle rotation of the forearm against the hand, in
                the frame of the hand. At zero the forearm continues a flat hand.
            arm_orient: ``(B, 3)`` axis-angle rotation of the forearm in the world instead
                (from +z towards the elbow), as ``arm_rot`` of the official code: it does
                not follow ``global_orient``.
            pose_format: As for MANO; also of ``wrist_pose`` and ``arm_orient``.

        ``full_pose`` is that of the hand.
        """
        if wrist_pose is not None and arm_orient is not None:
            raise ValueError("Pass either wrist_pose or arm_orient")
        xp, like = backend_of(self.v_template), self.v_template
        shape = _batched(arm_shape, NUM_ARM_SHAPE, like)
        if arm_orient is not None:
            rotation = _rotation(arm_orient, "arm_orient", like, pose_format)
        else:
            root = _rotation(global_orient, "global_orient", like, pose_format)
            wrist = _rotation(wrist_pose, "wrist_pose", like, pose_format)
            rotation = root @ wrist @ self.rest_rotation

        hand = MANO.forward(
            self, betas, hand_pose, global_orient, transl, pose_format=pose_format, **options
        )
        batch = max(x.shape[0] for x in (hand.vertices, shape, rotation))
        vertices, joints = self._arm(shape, rotation, batch)
        hand_vertices, hand_joints = _expand(hand.vertices, batch), _expand(hand.joints, batch)
        # The wrist of the forearm is at the origin: the elbow is along its axis.
        offset = hand_joints[:, :1] + WRIST_GAP * joints[:, :1]
        full_pose = None if hand.full_pose is None else _expand(hand.full_pose, batch)
        return ModelOutput(
            vertices=xp.concatenate([hand_vertices, vertices + offset], axis=1),
            joints=xp.concatenate([hand_joints, joints + offset], axis=1),
            faces=self.faces,
            full_pose=full_pose,
        )


def _find_arm_file(model_dir: PathLike | None) -> Path:
    return Path(
        find_model_file(
            FILENAME,
            candidates=("farm", "farm/models", "EgoForce/models", "models"),
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=f"{INFO.url} (models/{FILENAME})",
        )
    )
