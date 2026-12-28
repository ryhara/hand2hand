"""SMPL body model (Loper et al., "SMPL: A Skinned Multi-Person Linear Model", 2015).

Project page: https://smpl.is.tue.mpg.de/

SMPL has no articulated fingers (one joint per hand), but it shares its body with
SMPL+H and SMPL-X, so it is supported for conversion. The model files are not
distributed with hand2hand.

This module also holds the SMPL-family forward pass (shape and pose blend shapes,
then linear blend skinning), reused by SMPL+H and SMPL-X. It computes with NumPy, or with
torch after ``model.to("torch")``.

Usage::

    smpl = hand2hand.load_model("smpl", gender="neutral")
    out = smpl(betas=np.zeros(10), body_pose=np.zeros(69))  # 6890 vertices, 24 joints
    out = smpl(extra_joints=True)  # + keypoints on the surface: face, feet, fingertips

    # Child template (e.g. the one of the AGORA project). Also for SMPL+H and SMPL-X.
    kid = hand2hand.load_model("smpl", kid_template="smpl_kid_template.npy")
    out = kid(kid=0.8)

``pose_format="matrix"`` and ``"rot6d"`` work as for MANO (see :mod:`hand2hand.models.mano`).
"""

from __future__ import annotations

import re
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
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import ModelNotFoundError, PathLike, resolve_model_dir

INFO = ModelInfo(
    name="smpl",
    display_name="SMPL",
    url="https://smpl.is.tue.mpg.de/",
    license="SMPL license (non-commercial research only)",
    redistributable=False,
)

BODY_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)  # fmt: skip
JOINT_NAMES = BODY_JOINT_NAMES + ("left_hand", "right_hand")

NUM_BETAS = 10
GENDERS = ("neutral", "male", "female")

# Keypoints on the surface that many pipelines use besides the kinematic joints (face,
# feet, fingertips), appended to the joints with ``extra_joints=True``. The order is the
# one in common use for SMPL-family models. Fingertips are named like MANO's (``index4``).
EXTRA_JOINT_NAMES = (
    "nose", "right_eye_surface", "left_eye_surface", "right_ear", "left_ear",
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
    "left_thumb4", "left_index4", "left_middle4", "left_ring4", "left_pinky4",
    "right_thumb4", "right_index4", "right_middle4", "right_ring4", "right_pinky4",
)  # fmt: skip
# Vertex of each extra joint in the SMPL / SMPL+H mesh (6890 vertices).
EXTRA_JOINT_VERTICES = (
    332, 6260, 2800, 4071, 583,
    3216, 3226, 3387,
    6617, 6624, 6787,
    2746, 2319, 2445, 2556, 2673,
    6191, 5782, 5905, 6016, 6133,
)  # fmt: skip

# File names of the official downloads (v1.0.0 / v1.1.0), and the names commonly used
# after renaming (e.g. by the smplx package).
_FILE_PATTERNS = {
    "neutral": (r"basicmodel_neutral_lbs_10_207_0_v1\.\d\.\d\.pkl", r"SMPL_NEUTRAL\.pkl"),
    "male": (r"basicmodel_m_lbs_10_207_0_v1\.\d\.\d\.pkl", r"SMPL_MALE\.pkl"),
    "female": (r"basicmodel_f_lbs_10_207_0_v1\.\d\.\d\.pkl", r"SMPL_FEMALE\.pkl"),
}
_CANDIDATE_DIRS = ("smpl", "smpl/models", "SMPL_python_v.1.1.0/smpl/models", "models")


def _find_smpl_file(gender: str, model_dir: PathLike | None) -> Path:
    """The SMPL file of `gender`, whatever version and naming the user has."""
    patterns = [re.compile(p, re.IGNORECASE) for p in _FILE_PATTERNS[gender]]
    given = Path(model_dir).expanduser() if model_dir is not None else None
    if given is not None and given.is_file():
        return given
    root = resolve_model_dir(model_dir)
    for sub in ("", *_CANDIDATE_DIRS):
        d = root / sub
        if d.is_dir():
            for path in sorted(d.iterdir()):
                if any(p.fullmatch(path.name) for p in patterns):
                    return path
    for path in sorted(root.rglob("*.pkl")) if root.is_dir() else []:
        if any(p.fullmatch(path.name) for p in patterns):
            return path
    raise ModelNotFoundError(
        f"SMPL ({gender}) model file not found under {root}.\n"
        f"Download 'SMPL for Python' from {INFO.url} (registration required, "
        f"non-commercial license) and extract it into {root}, e.g.\n"
        f"  {root}/SMPL_python_v.1.1.0/smpl/models/"
        f"basicmodel_{'neutral' if gender == 'neutral' else gender[0]}_lbs_10_207_0_v1.1.0.pkl\n"
        "or set HAND2HAND_MODEL_DIR / pass model_dir=..."
    )


def _to_2d(x, size: int, name: str, like):
    """``x`` as a ``(B, N)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, size), like=like)
    x = xp.asarray(x, like=like)
    x = x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])
    if name != "betas" and x.shape[1] != size:
        raise ValueError(f"{name} must have {size} values, got {x.shape[1]}")
    return x


class SMPLFamily(HandModel):
    """Shared loading and forward pass of SMPL-like models (pickle with chumpy arrays)."""

    joint_names: tuple[str, ...] = ()
    extra_joint_names: tuple[str, ...] = EXTRA_JOINT_NAMES
    extra_joint_vertices: tuple[int, ...] = EXTRA_JOINT_VERTICES
    # Number of shape (beta) components in ``shapedirs``; the rest, if any, are
    # expression components (SMPL-X). None: all components are shape.
    shape_space_size: int | None = None
    kid_shapedir = None  # set by set_kid_template

    @classmethod
    def from_dict(cls, data: dict, gender: str = "male", kid_template=None):
        """Build from an already-loaded model dict (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.gender = gender
        obj.path = None
        obj._init_from_dict(data)
        obj.set_kid_template(kid_template)
        return obj

    def set_kid_template(self, template) -> None:
        """Use a child template mesh (a ``.npy`` file or ``(V, 3)`` vertices), or None.

        With it, ``forward(kid=w)`` moves the shape towards the child by ``w`` (0-1): one
        more shape direction, the difference between the centred child template and the
        model's template.
        """
        self.kid_shapedir = None
        if template is None:
            return
        if not isinstance(template, np.ndarray):
            template = np.load(Path(template).expanduser())
        template = np.asarray(template, dtype=np.float64)
        v_template = backend_of(self.v_template).to_numpy(self.v_template)
        if template.shape != v_template.shape:
            raise ValueError(
                f"The kid template must have shape {v_template.shape}, got {template.shape}"
            )
        self.kid_shapedir = (template - template.mean(axis=0)) - v_template

    def output_joint_names(self, extra_joints: bool = False, **_) -> tuple[str, ...]:
        return tuple(self.joint_names) + (self.extra_joint_names if extra_joints else ())

    def _init_from_dict(self, data: dict) -> None:
        self.v_template = np.asarray(data["v_template"], dtype=np.float64)
        self.shapedirs = np.asarray(data["shapedirs"], dtype=np.float64)
        self.num_shape_components = self.shape_space_size or self.shapedirs.shape[-1]
        self.num_expression_components = self.shapedirs.shape[-1] - self.num_shape_components
        self.posedirs = np.asarray(data["posedirs"], dtype=np.float64)
        j_reg = data["J_regressor"]
        if scipy.sparse.issparse(j_reg):
            j_reg = j_reg.toarray()
        self.J_regressor = np.asarray(j_reg, dtype=np.float64)
        self.weights = np.asarray(data["weights"], dtype=np.float64)
        self.faces = np.asarray(data["f"], dtype=np.int64)
        kintree = np.asarray(data["kintree_table"], dtype=np.int64)
        id_to_index = {int(i): k for k, i in enumerate(kintree[1])}
        self.parents = np.array(
            [id_to_index.get(int(p), -1) if k > 0 else -1 for k, p in enumerate(kintree[0])],
            dtype=np.int64,
        )
        if len(self.parents) != len(self.joint_names):
            raise ValueError(
                f"{self.info.display_name} expects {len(self.joint_names)} joints, "
                f"got {len(self.parents)}"
            )

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    def _forward(
        self,
        betas: np.ndarray | None,
        pose_parts: list[tuple[np.ndarray | None, int, str]],
        transl: np.ndarray | None,
        expression: np.ndarray | None = None,
        *,
        extra_joints: bool = False,
        with_rotations: bool = False,
        kid=None,
        pose_format: str = "axis_angle",
    ):
        """Forward pass. `pose_parts` are (pose, size, name) in joint order, where the
        poses are axis-angle vectors of `size` values, or `size / 3` rotations with
        ``pose_format="matrix"`` or ``"rot6d"``.

        With ``with_rotations``, also returns the world rotations of the joints
        ``(B, J, 3, 3)``.
        """
        xp, like = backend_of(self.v_template), self.v_template
        betas = _to_2d(betas, NUM_BETAS, "betas", like)
        if betas.shape[1] > self.num_shape_components:
            raise ValueError(f"At most {self.num_shape_components} betas are supported")
        coeffs = [betas]
        if expression is not None:
            expression = _to_2d(expression, 0, "betas", like)
            if expression.shape[1] > self.num_expression_components:
                raise ValueError(
                    f"At most {self.num_expression_components} expression coefficients"
                )
            coeffs.append(expression)
        matrices = check_pose_format(pose_format)
        if matrices:
            parts = [
                as_rotations(x, size // 3, name, like, pose_format) for x, size, name in pose_parts
            ]
        else:
            parts = [_to_2d(x, size, name, like) for x, size, name in pose_parts]
        transl = _to_2d(transl, 3, "transl", like)
        if kid is not None:
            if self.kid_shapedir is None:
                raise ValueError("kid needs a kid template (kid_template=... when loading)")
            kid = xp.asarray(kid, like=like).reshape(-1, 1)
        scalars = (transl, *coeffs, *parts) + ((kid,) if kid is not None else ())
        batch = max(x.shape[0] for x in scalars)
        for x in scalars:
            if x.shape[0] not in (1, batch):
                raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
        transl = xp.broadcast_to(transl, (batch, 3))
        pose = xp.concatenate([xp.broadcast_to(x, (batch, *x.shape[1:])) for x in parts], axis=1)
        full_pose = None if matrices else pose

        # Shape (and expression) blend shapes.
        v_shaped = xp.broadcast_to(self.v_template, (batch, *self.v_template.shape))
        for x, start in zip(coeffs, (0, self.num_shape_components)):
            dirs = self.shapedirs[..., start : start + x.shape[1]]
            x = xp.broadcast_to(x, (batch, x.shape[1]))
            v_shaped = v_shaped + xp.einsum("vcl,bl->bvc", dirs, x)
        if kid is not None:
            v_shaped = v_shaped + kid[:, :, None] * xp.asarray(self.kid_shapedir, like=like)
        rest_joints = xp.einsum("jv,bvc->bjc", self.J_regressor, v_shaped)

        rot = pose if matrices else axis_angle_to_matrix(pose.reshape(batch, -1, 3))
        pose_feature = (rot[:, 1:] - xp.eye(3, like=like)).reshape(batch, -1)
        v_posed = v_shaped + xp.einsum("vcp,bp->bvc", self.posedirs, pose_feature)

        joints, skin = forward_kinematics(rot, rest_joints, self.parents)
        vertices = linear_blend_skinning(v_posed, self.weights, skin)
        if extra_joints:
            if max(self.extra_joint_vertices) >= self.num_vertices:
                raise ValueError(
                    f"extra_joints needs the mesh of {self.info.display_name} "
                    f"(this model has {self.num_vertices} vertices)"
                )
            extra = vertices[:, list(self.extra_joint_vertices)]
            joints = xp.concatenate([joints, extra], axis=1)
        output = ModelOutput(
            vertices=vertices + transl[:, None],
            joints=joints + transl[:, None],
            faces=self.faces,
            full_pose=full_pose,
        )
        return (output, skin[..., :3, :3]) if with_rotations else output

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)


class SMPL(SMPLFamily):
    """SMPL.

    Args:
        gender: ``"neutral"``, ``"male"`` or ``"female"``.
        model_dir: The ``.pkl`` file, a directory containing it, or the model root.
            The official "SMPL for Python" archive can be used as extracted.
        kid_template: A child template mesh (``.npy``, e.g. the SMIL-based template of the
            AGORA project), enabling ``forward(kid=...)``.
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(
        self,
        gender: str = "neutral",
        model_dir: PathLike | None = None,
        *,
        kid_template: PathLike | None = None,
    ) -> None:
        if gender not in GENDERS:
            raise ValueError(f"gender must be one of {GENDERS}, got {gender!r}")
        path = _find_smpl_file(gender, model_dir)
        self.gender = gender
        self.path = Path(path)
        self._init_from_dict(load_legacy_pickle(path))
        self.set_kid_template(kid_template)

    def forward(
        self,
        betas: np.ndarray | None = None,
        body_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        extra_joints: bool = False,
        kid=None,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            betas: ``(B, <=10)`` shape coefficients (more if the model file has them).
            body_pose: ``(B, 69)`` axis-angle of the 23 joints after the pelvis.
            global_orient: ``(B, 3)`` axis-angle pelvis rotation.
            transl: ``(B, 3)`` translation.
            extra_joints: Append the 21 surface keypoints ``extra_joint_names`` (face,
                feet, fingertips) to the 24 joints.
            kid: ``(B,)`` weight of the kid template (needs ``kid_template``).
            pose_format: ``"matrix"`` if the poses are rotation matrices
                ``(B, joints, 3, 3)``, or ``"rot6d"`` if they are 6D rotations
                ``(B, joints, 6)``, instead of axis-angle vectors.
        """
        return self._forward(
            betas,
            [(global_orient, 3, "global_orient"), (body_pose, 69, "body_pose")],
            transl,
            extra_joints=extra_joints,
            kid=kid,
            pose_format=pose_format,
        )
