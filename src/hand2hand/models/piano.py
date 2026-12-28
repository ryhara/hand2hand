"""PIANO (Li et al., IJCAI 2021): a parametric model of the bones of the hand.

Official page: https://github.com/reyuwei/PIANO_model

The model is a mesh of the bones of a right hand (3345 vertices) on a skeleton of 25
joints, with a PCA shape space and linear blend skinning; it has no pose blend shapes.
Skeleton, topology and skinning weights are those of the bones of NIMBLE, by the same
authors. The file is in millimetres; the output is in metres. The left hand is the
mirror image, with the pose parameters of the right hand.

The repository states no licence for the model file. It is not bundled: download
``piano_model/PIANO_RIGHT_dict.pkl`` from the official repository.

Usage::

    piano = hand2hand.load_model("piano", side="right")
    out = piano(betas=np.zeros(30), hand_pose=np.zeros(57))  # 3345 vertices, 25 joints

The shape coefficients are raw PCA coefficients, in the hundreds. The model has no skin,
so it is converted to and from other models on keypoints alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.geometry import (
    as_rotations,
    axis_angle_to_matrix,
    check_pose_format,
    forward_kinematics,
    linear_blend_skinning,
)
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="piano",
    display_name="PIANO",
    url="https://github.com/reyuwei/PIANO_model",
    license="Unknown",
    redistributable=False,
)

FILENAME = "PIANO_RIGHT_dict.pkl"
_CANDIDATES = ("piano", "piano/piano_model", "PIANO_model/piano_model", "piano_model")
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
NUM_JOINTS = len(JOINT_NAMES)
#: The joints that rotate, in the order of the pose: the root, then the fingers.
BONE_JOINTS = tuple(j for j, name in enumerate(JOINT_NAMES) if not name.endswith("_end"))
NUM_BONES = len(BONE_JOINTS)
NUM_HAND_POSE = 3 * (NUM_BONES - 1)
# For each joint, its rotation among those of the bones; the fingertips take the
# identity, appended after them.
_ROTATION_OF_JOINT = [
    BONE_JOINTS.index(j) if j in BONE_JOINTS else NUM_BONES for j in range(NUM_JOINTS)
]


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


class PIANO(HandModel):
    """PIANO. Computes with NumPy, or with torch after ``.to("torch")``.

    Args:
        side: ``"right"`` or ``"left"`` (the mirror image of the model).
        model_dir: ``PIANO_RIGHT_dict.pkl``, a directory containing it, or the model
            root. Defaults to ``$HAND2HAND_MODEL_DIR`` or ``./models``. A copy of the
            official repository (``piano_model/PIANO_RIGHT_dict.pkl``) can be used as it is.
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
        self._init_from_dict(load_legacy_pickle(path), side)

    @classmethod
    def from_dict(cls, data: dict, side: str = "right") -> PIANO:
        """Build from the contents of ``PIANO_RIGHT_dict.pkl`` (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.path = None
        obj._init_from_dict(data, side)
        return obj

    def _init_from_dict(self, data: dict, side: str) -> None:
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        self.side = side
        f8 = lambda key: np.asarray(data[key], dtype=np.float64)  # noqa: E731

        v_template = f8("shape_mean").reshape(-1, 3) * MM_TO_M
        n = v_template.shape[0]
        basis = f8("shape_basis")
        shapedirs = basis.reshape(basis.shape[0], n, 3).transpose(1, 2, 0) * MM_TO_M
        faces = np.asarray(data["faces"], dtype=np.int64).reshape(-1, 3)
        if int(data.get("STATIC_JOINT_NUM", NUM_JOINTS)) != NUM_JOINTS:
            raise ValueError("Unexpected number of joints in the PIANO model")
        parents = data.get("JOINT_PARENT_ID_DICT")
        if parents is not None and tuple(parents[j] for j in range(NUM_JOINTS)) != PARENTS:
            raise ValueError("Unexpected skeleton in the PIANO model")
        # Rotations of the mirrored hand: M R M with M = diag(-1, 1, 1).
        mirror = np.ones((3, 3))
        if side == "left":
            flip = np.array([-1.0, 1.0, 1.0])
            v_template = v_template * flip
            shapedirs = shapedirs * flip[:, None]
            faces = np.ascontiguousarray(faces[:, ::-1])
            mirror = np.outer(flip, flip)
        self.v_template = v_template
        self.shapedirs = shapedirs
        self._faces = faces
        self.mirror = mirror
        self.weights = f8("sw").reshape(n, NUM_JOINTS)
        self.parents = np.array(PARENTS, dtype=np.int64)
        # Rest joints from the vertices, as a function of the shape.
        regressor = f8("jreg").reshape(NUM_JOINTS, n)
        self.joint_template = regressor @ v_template
        self.joint_shapedirs = np.einsum("jv,vcl->jcl", regressor, shapedirs)

    # --- HandModel interface ---------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    @property
    def faces(self) -> np.ndarray:
        return self._faces

    @property
    def num_betas(self) -> int:
        return self.shapedirs.shape[2]

    # --- forward ---------------------------------------------------------------------

    def skeleton(self, betas, global_rot, finger_rot):
        """Posed joints and skinning transforms.

        Args:
            betas: ``(B, n)`` shape coefficients.
            global_rot: ``(B, 1, 3, 3)`` rotation of the hand about the carpal joint.
            finger_rot: ``(B, 19, 3, 3)`` rotations of the finger joints (as for the
                right hand, also for the left one).

        Returns:
            ``(joints (B, 25, 3), transforms (B, 25, 4, 4))``.
        """
        xp = backend_of(betas, finger_rot)
        like = self.v_template
        batch = finger_rot.shape[0]
        tips = xp.broadcast_to(xp.eye(3, like=like), (batch, 1, 3, 3))
        rot = xp.concatenate([global_rot, finger_rot * self.mirror, tips], axis=1)
        rot = rot[:, _ROTATION_OF_JOINT]
        n = betas.shape[1]
        rest = self.joint_template + xp.einsum("jcl,bl->bjc", self.joint_shapedirs[..., :n], betas)
        return forward_kinematics(rot, rest, self.parents)

    def forward(
        self,
        betas=None,
        hand_pose=None,
        global_orient=None,
        transl=None,
        *,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Compute the vertices of the bones and the joints.

        Args:
            betas: ``(B, n)`` or ``(n,)`` shape coefficients, ``n`` up to
                :attr:`num_betas` (the official code uses the first 30). They are raw
                PCA coefficients, as in the official code: hundreds, not units.
            hand_pose: ``(B, 57)`` or ``(57,)`` axis-angle rotations of the 19 finger
                joints (the joints of :data:`BONE_JOINTS` after the root). For a left
                hand they are those of the right hand that it mirrors.
            global_orient: ``(B, 3)`` or ``(3,)`` axis-angle rotation of the hand about
                the carpal joint.
            transl: ``(B, 3)`` or ``(3,)`` translation in metres.
            pose_format: ``"matrix"`` if ``hand_pose`` ``(B, 19, 3, 3)`` and
                ``global_orient`` ``(B, 3, 3)`` are rotation matrices, or ``"rot6d"`` if
                they are 6D rotations ``(B, 19, 6)`` and ``(B, 6)``.

        Returns:
            Vertices, the 25 joints, and ``full_pose`` ``(B, 60)``: the axis-angle pose
            of the 20 rotating joints (None for rotation matrices).
        """
        xp, like = backend_of(self.v_template), self.v_template
        betas = _to_2d(betas, 0, like)
        if betas.shape[1] > self.num_betas:
            raise ValueError(f"betas has {betas.shape[1]} values, the model {self.num_betas}")
        transl = _to_2d(transl, 3, like)
        if check_pose_format(pose_format):
            global_rot = as_rotations(global_orient, 1, "global_orient", like, pose_format)
            finger_rot = as_rotations(hand_pose, NUM_BONES - 1, "hand_pose", like, pose_format)
            batch = max(x.shape[0] for x in (betas, transl, global_rot, finger_rot))
            global_rot, finger_rot = _expand(global_rot, batch), _expand(finger_rot, batch)
            full_pose = None
        else:
            hand_pose = _to_2d(hand_pose, NUM_HAND_POSE, like)
            if hand_pose.shape[1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values")
            global_orient = _to_2d(global_orient, 3, like)
            batch = max(x.shape[0] for x in (betas, hand_pose, global_orient, transl))
            hand_pose, global_orient = _expand(hand_pose, batch), _expand(global_orient, batch)
            full_pose = xp.concatenate([global_orient, hand_pose], axis=1)
            global_rot = axis_angle_to_matrix(global_orient)[:, None]
            finger_rot = axis_angle_to_matrix(hand_pose.reshape(batch, NUM_BONES - 1, 3))
        betas, transl = _expand(betas, batch), _expand(transl, batch)

        n = betas.shape[1]
        joints, transforms = self.skeleton(betas, global_rot, finger_rot)
        rest = self.v_template + xp.einsum("vcl,bl->bvc", self.shapedirs[..., :n], betas)
        vertices = linear_blend_skinning(rest, self.weights, transforms)
        return ModelOutput(
            vertices=vertices + transl[:, None],
            joints=joints + transl[:, None],
            faces=self._faces,
            full_pose=full_pose,
        )

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)
