"""MANO hand model (Romero et al., "Embodied Hands", SIGGRAPH Asia 2017).

Project page: https://mano.is.tue.mpg.de/

The model files are not distributed with hand2hand. Download them from the project
page and point hand2hand at them (see :func:`hand2hand.paths.find_model_file`).

Usage::

    mano = hand2hand.load_model("mano", side="right")
    out = mano(betas=np.zeros(10), hand_pose=np.zeros(45))  # 778 vertices, 16 joints

    # Rotation matrices (B, joints, 3, 3) or 6D rotations (B, joints, 6: the first two
    # columns of the matrix) instead of axis-angle vectors. Also for the SMPL family.
    out = mano(hand_pose=np.tile(np.eye(3), (1, 15, 1, 1)), pose_format="matrix")
    out = mano(hand_pose=np.tile([1.0, 0, 0, 0, 1, 0], (1, 15, 1)), pose_format="rot6d")

    # Select or reorder joints by name
    index = mano.joint_indices(["wrist", "thumb4", "index4"], fingertips=True)
    keypoints = mano(fingertips=True).joints[:, index]

``out.full_pose`` is the axis-angle pose of all joints, the mean hand pose included.

Differences from the smplx package (https://github.com/vchoutas/smplx):

- The left hand is loaded with the x-flip of its shape blend shapes corrected (a known
  issue of the official file); ``fix_left_shapedirs=False`` gives the uncorrected model.
- ``hand_pose`` has all 45 values by default; pass ``use_pca=True`` for PCA coefficients.
- The number of betas and PCA coefficients is the length of what you pass.
- ``fingertips=True`` appends the vertices smplx uses, in the finger order of the joints
  (index, middle, pinky, ring, thumb); ``fingertips="manopth"`` selects those of manopth
  and manotorch.
"""

from __future__ import annotations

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
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="mano",
    display_name="MANO",
    url="https://mano.is.tue.mpg.de/",
    license="MANO license (non-commercial research only)",
    redistributable=False,
)

# Joint order of the MANO kinematic tree.
JOINT_NAMES = (
    "wrist",
    "index1", "index2", "index3",
    "middle1", "middle2", "middle3",
    "pinky1", "pinky2", "pinky3",
    "ring1", "ring2", "ring3",
    "thumb1", "thumb2", "thumb3",
)  # fmt: skip

# Fingertips, appended after the 16 joints when requested (same finger order).
FINGERTIP_NAMES = ("index4", "middle4", "pinky4", "ring4", "thumb4")
FINGERTIP_PARENTS = (3, 6, 9, 12, 15)

# Fingertip vertices of the MANO mesh (778 vertices) in common use, in the order of
# ``FINGERTIP_NAMES``. Two conventions exist, a few vertices apart: the one of the smplx
# package and the one of manopth / manotorch (whose left middle finger differs).
NUM_VERTICES = 778
FINGERTIP_VERTICES = {
    "smplx": {"right": (320, 443, 671, 554, 744), "left": (320, 443, 671, 554, 744)},
    "manopth": {"right": (317, 444, 673, 556, 745), "left": (317, 445, 673, 556, 745)},
}
FINGERTIP_CONVENTIONS = (*FINGERTIP_VERTICES, "model")

NUM_JOINTS = 16
NUM_BETAS = 10
NUM_HAND_POSE = 45


def _filename(side: str) -> str:
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return f"MANO_{side.upper()}.pkl"


def _to_2d(x, default_size: int, like):
    """``x`` as a ``(B, N)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, default_size), like=like)
    x = xp.asarray(x, like=like)
    return x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])


def _checked(x, batch: int):
    if x.shape[0] not in (1, batch):
        raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
    return x


def _expand(x, batch: int):
    return backend_of(x).broadcast_to(_checked(x, batch), (batch, x.shape[1]))


class MANO(HandModel):
    """MANO. Computes with NumPy, or with torch after ``.to("torch")``.

    Args:
        side: ``"right"`` or ``"left"``.
        model_dir: The ``.pkl`` file, a directory containing it, or the model root.
            Defaults to ``$HAND2HAND_MODEL_DIR`` or ``./models``. The official archive
            (``mano_v1_2/models/MANO_RIGHT.pkl``) can be used as extracted.
        fix_left_shapedirs: The official left-hand model has the x-component of its
            shape blend shapes flipped; negate it so that betas behave like the
            mirrored right hand.
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        fix_left_shapedirs: bool = True,
    ) -> None:
        path = find_model_file(
            _filename(side),
            candidates=("mano", "mano/models", "mano_v1_2/models", "models"),
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        self.side = side
        self.path = Path(path)
        self._init_from_dict(load_legacy_pickle(path), fix_left_shapedirs=fix_left_shapedirs)

    @classmethod
    def from_dict(cls, data: dict, side: str = "right", *, fix_left_shapedirs: bool = True) -> MANO:
        """Build from an already-loaded model dict (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.side = side
        obj.path = None
        obj._init_from_dict(data, fix_left_shapedirs=fix_left_shapedirs)
        return obj

    def _init_from_dict(self, data: dict, *, fix_left_shapedirs: bool) -> None:
        self.v_template = np.asarray(data["v_template"], dtype=np.float64)
        shapedirs = np.array(data["shapedirs"], dtype=np.float64)
        if self.side == "left" and fix_left_shapedirs:
            shapedirs[:, 0, :] *= -1.0
        self.shapedirs = shapedirs
        self.posedirs = np.asarray(data["posedirs"], dtype=np.float64)
        j_reg = data["J_regressor"]
        if scipy.sparse.issparse(j_reg):
            j_reg = j_reg.toarray()
        self.J_regressor = np.asarray(j_reg, dtype=np.float64)
        self.weights = np.asarray(data["weights"], dtype=np.float64)
        self.faces = np.asarray(data["f"], dtype=np.int64)
        self.hands_components = np.asarray(data["hands_components"], dtype=np.float64)
        self.hands_mean = np.asarray(data["hands_mean"], dtype=np.float64)

        kintree = np.asarray(data["kintree_table"], dtype=np.int64)
        id_to_index = {int(i): k for k, i in enumerate(kintree[1])}
        self.parents = np.array(
            [id_to_index.get(int(p), -1) if k > 0 else -1 for k, p in enumerate(kintree[0])],
            dtype=np.int64,
        )
        self.fingertip_vertex_ids = self.fingertip_vertices()

    def fingertip_vertices(self, convention: str | None = None) -> tuple[int, ...]:
        """Fingertip vertices, in the order of ``FINGERTIP_NAMES``.

        Args:
            convention: ``"smplx"`` (as the smplx package) or ``"manopth"`` (as manopth and
                manotorch), which need the MANO mesh, or ``"model"`` (found from the model
                itself, for any mesh). Default: ``"smplx"`` for the MANO mesh, else
                ``"model"``.
        """
        is_mano_mesh = self._has_mano_vertices
        if convention is None:
            convention = "smplx" if is_mano_mesh else "model"
        if convention == "model":
            return self._find_fingertips()
        if convention not in FINGERTIP_VERTICES:
            raise ValueError(
                f"fingertips must be one of {FINGERTIP_CONVENTIONS}, got {convention!r}"
            )
        if not is_mano_mesh:
            raise ValueError(f"The {convention!r} fingertips need the MANO mesh")
        return FINGERTIP_VERTICES[convention][self.side]

    def _find_fingertips(self) -> tuple[int, ...]:
        """Fingertip vertices found from the model itself.

        For each last finger joint, the vertex skinned mainly to it that lies furthest
        along the direction of the last bone (in the template).
        """
        rest_joints = self.J_regressor @ self.v_template
        dominant = self.weights.argmax(axis=1)
        ids = []
        for j in FINGERTIP_PARENTS:
            bone = rest_joints[j] - rest_joints[self.parents[j]]
            candidates = np.nonzero(dominant == j)[0]
            if candidates.size == 0:  # degenerate weights: the vertex most bound to j
                candidates = np.array([int(self.weights[:, j].argmax())])
            reach = (self.v_template[candidates] - rest_joints[j]) @ bone
            ids.append(int(candidates[np.argmax(reach)]))
        return tuple(ids)

    @property
    def _has_mano_vertices(self) -> bool:
        """Whether the vertices are (or start with) those of the MANO mesh."""
        return self.v_template.shape[0] == NUM_VERTICES

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    def output_joint_names(self, fingertips: bool | str = False, **_) -> tuple[str, ...]:
        return JOINT_NAMES + (FINGERTIP_NAMES if fingertips else ())

    def forward(
        self,
        betas: np.ndarray | None = None,
        hand_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        fingertips: bool | str = False,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the MANO forward pass.

        Args:
            betas: ``(B, <=10)`` shape coefficients.
            hand_pose: ``(B, 45)`` axis-angle finger pose, or ``(B, K)`` PCA
                coefficients if ``use_pca``.
            global_orient: ``(B, 3)`` axis-angle root rotation.
            transl: ``(B, 3)`` translation.
            use_pca: Interpret ``hand_pose`` as PCA coefficients.
            flat_hand_mean: If False, ``hands_mean`` is added to the finger pose, so a
                zero pose is the mean (relaxed) hand; if True, zero is the flat hand.
            fingertips: Append the 5 fingertips (``FINGERTIP_NAMES``) to the joints,
                giving 21 joints. They are posed vertices: ``fingertip_vertex_ids`` if
                True, or those of a convention (``"smplx"``, ``"manopth"``, ``"model"``;
                see :meth:`fingertip_vertices`).
            pose_format: ``"matrix"`` if ``hand_pose`` ``(B, 15, 3, 3)`` and
                ``global_orient`` ``(B, 3, 3)`` are rotation matrices, or ``"rot6d"`` if
                they are 6D rotations ``(B, 15, 6)`` and ``(B, 6)`` (see
                :func:`hand2hand.geometry.rot6d_to_matrix`). They are used as they are:
                no PCA and no mean pose.

        The output has ``full_pose`` ``(B, 48)``: the axis-angle pose of the 16 joints,
        with the mean pose included (None for rotation matrices).
        """
        xp, like = backend_of(self.v_template), self.v_template
        betas = _to_2d(betas, NUM_BETAS, like)
        if betas.shape[1] > self.shapedirs.shape[-1]:
            raise ValueError(f"At most {self.shapedirs.shape[-1]} betas are supported")
        transl = _to_2d(transl, 3, like)
        if check_pose_format(pose_format):
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            parts = [
                as_rotations(global_orient, 1, "global_orient", like, pose_format),
                as_rotations(hand_pose, NUM_JOINTS - 1, "hand_pose", like, pose_format),
            ]
            batch = max(x.shape[0] for x in (betas, transl, *parts))
            parts = [xp.broadcast_to(_checked(x, batch), (batch, *x.shape[1:])) for x in parts]
            rot, full_pose = xp.concatenate(parts, axis=1), None
        else:
            hand_pose = _to_2d(hand_pose, NUM_HAND_POSE, like)
            if use_pca:
                hand_pose = hand_pose @ self.hands_components[: hand_pose.shape[1]]
            elif hand_pose.shape[1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values when use_pca=False")
            if not flat_hand_mean:
                hand_pose = hand_pose + self.hands_mean
            global_orient = _to_2d(global_orient, 3, like)
            batch = max(x.shape[0] for x in (betas, hand_pose, global_orient, transl))
            hand_pose, global_orient = _expand(hand_pose, batch), _expand(global_orient, batch)
            full_pose = xp.concatenate([global_orient, hand_pose], axis=1)
            rot = axis_angle_to_matrix(full_pose.reshape(batch, NUM_JOINTS, 3))
        betas, transl = _expand(betas, batch), _expand(transl, batch)
        n_betas = betas.shape[1]

        v_shaped = self.v_template + xp.einsum("vcl,bl->bvc", self.shapedirs[..., :n_betas], betas)
        rest_joints = xp.einsum("jv,bvc->bjc", self.J_regressor, v_shaped)
        pose_feature = (rot[:, 1:] - xp.eye(3, like=like)).reshape(batch, -1)
        v_posed = v_shaped + xp.einsum("vcp,bp->bvc", self.posedirs, pose_feature)

        joints, skin = forward_kinematics(rot, rest_joints, self.parents)
        vertices = linear_blend_skinning(v_posed, self.weights, skin)
        if fingertips:
            ids = self.fingertip_vertex_ids if fingertips is True else None
            tips = vertices[:, list(ids or self.fingertip_vertices(fingertips))]
            joints = xp.concatenate([joints, tips], axis=1)
        return ModelOutput(
            vertices=vertices + transl[:, None],
            joints=joints + transl[:, None],
            faces=self.faces,
            full_pose=full_pose,
        )

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)
