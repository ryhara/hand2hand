"""SMPL-X body model with hands and face (Pavlakos et al., "Expressive Body Capture", 2019).

Project page: https://smpl-x.is.tue.mpg.de/

SMPL-X has 55 joints: the 22 SMPL body joints, jaw and eyes, and 15 MANO-style joints
per hand. The model files are not distributed with hand2hand.

Usage::

    smplx = hand2hand.load_model("smplx", gender="neutral")
    out = smplx(betas=np.zeros(10), expression=np.zeros(10), body_pose=np.zeros(63))

    # Surface keypoints after the joints, in the order commonly used for these models
    out = smplx(extra_joints=True, face_landmarks=True, face_contour=True)
    out.joints  # (1, 144, 3): 55 joints, 21 extra (face, feet, fingertips), 51 + 17 landmarks
    names = (
        smplx.joint_names
        + smplx.extra_joint_names
        + smplx.face_landmark_names
        + smplx.face_contour_names
    )

The other options are those of SMPL (see :mod:`hand2hand.models.smpl`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.geometry import check_pose_format
from hand2hand.io.npz import load_npz
from hand2hand.models.base import ModelInfo, ModelOutput
from hand2hand.models.smpl import BODY_JOINT_NAMES, SMPLFamily
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="smplx",
    display_name="SMPL-X",
    url="https://smpl-x.is.tue.mpg.de/",
    license="SMPL-X license (non-commercial research only)",
    redistributable=False,
)

# Same finger order as MANO.
HAND_JOINT_NAMES = tuple(
    f"{finger}{k}" for finger in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)
)
JOINT_NAMES = (
    BODY_JOINT_NAMES
    + ("jaw", "left_eye", "right_eye")
    + tuple(f"left_{n}" for n in HAND_JOINT_NAMES)
    + tuple(f"right_{n}" for n in HAND_JOINT_NAMES)
)

# Vertex of each extra joint (``EXTRA_JOINT_NAMES``) in the SMPL-X mesh (10475 vertices).
EXTRA_JOINT_VERTICES = (
    9120, 9929, 9448, 616, 6,
    5770, 5780, 8846,
    8463, 8474, 8635,
    5361, 4933, 5058, 5169, 5286,
    8079, 7669, 7794, 7905, 8022,
)  # fmt: skip

# Face landmarks, numbered as in the common 68-point annotation: 17-67 (eyebrows, nose,
# eyes, mouth) are fixed on the surface; 0-16 (the jaw line) slide with the head turn.
FACE_LANDMARK_NAMES = tuple(f"face{i}" for i in range(17, 68))
FACE_CONTOUR_NAMES = tuple(f"face{i}" for i in range(17))
NECK = BODY_JOINT_NAMES.index("neck")

NUM_BODY_JOINTS = 21
NUM_HAND_JOINTS = 15
SHAPE_SPACE_SIZE = 300  # shapedirs: 300 shape + 100 expression components (v1.1)
GENDERS = ("neutral", "male", "female")

_ARRAYS = [
    "v_template", "shapedirs", "posedirs", "J_regressor", "weights", "f", "kintree_table",
    "hands_componentsl", "hands_componentsr", "hands_meanl", "hands_meanr",
    "lmk_faces_idx", "lmk_bary_coords", "dynamic_lmk_faces_idx", "dynamic_lmk_bary_coords",
]  # fmt: skip


class SMPLX(SMPLFamily):
    """SMPL-X.

    Args:
        gender: ``"neutral"``, ``"male"`` or ``"female"``.
        model_dir: The ``.npz`` file, a directory containing it, or the model root. The
            official archive (``models_smplx_v1_1.zip``) extracts to
            ``models/smplx/SMPLX_NEUTRAL.npz``, which is found as is.
    """

    info = INFO
    joint_names = JOINT_NAMES
    extra_joint_vertices = EXTRA_JOINT_VERTICES
    face_landmark_names = FACE_LANDMARK_NAMES
    face_contour_names = FACE_CONTOUR_NAMES
    shape_space_size = SHAPE_SPACE_SIZE

    def __init__(
        self,
        gender: str = "neutral",
        model_dir: PathLike | None = None,
        *,
        kid_template: PathLike | None = None,
    ) -> None:
        if gender not in GENDERS:
            raise ValueError(f"gender must be one of {GENDERS}, got {gender!r}")
        path = find_model_file(
            f"SMPLX_{gender.upper()}.npz",
            candidates=("smplx", "models/smplx", "models_smplx_v1_1/models/smplx"),
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        self.gender = gender
        self.path = Path(path)
        self._init_from_dict(load_npz(path, _ARRAYS))
        self.set_kid_template(kid_template)

    def _init_from_dict(self, data: dict) -> None:
        super()._init_from_dict(data)
        self.hands_components = {
            "left": np.asarray(data["hands_componentsl"], dtype=np.float64),
            "right": np.asarray(data["hands_componentsr"], dtype=np.float64),
        }
        self.hands_mean = {
            "left": np.asarray(data["hands_meanl"], dtype=np.float64),
            "right": np.asarray(data["hands_meanr"], dtype=np.float64),
        }

        # Face landmarks: a triangle and barycentric coordinates each (optional in the file).
        self.landmark_faces = self.landmark_weights = None
        self.contour_faces = self.contour_weights = None
        if "lmk_faces_idx" in data:
            self.landmark_faces = np.asarray(data["lmk_faces_idx"], dtype=np.int64)
            self.landmark_weights = np.asarray(data["lmk_bary_coords"], dtype=np.float64)
        if "dynamic_lmk_faces_idx" in data:
            # One row per degree of head turn, see ``_contour_rows``.
            self.contour_faces = np.asarray(data["dynamic_lmk_faces_idx"], dtype=np.int64)
            self.contour_weights = np.asarray(data["dynamic_lmk_bary_coords"], dtype=np.float64)

    def _contour_rows(self, neck_rotation) -> np.ndarray:
        """Row of the contour tables for each batch element, from the head turn.

        The jaw-line landmarks are stored for each whole degree of the yaw of the neck
        (in world space, i.e. including the body): rows ``0..h`` for turns of ``0..h``
        degrees to one side, and the following rows for the other side (``h`` is 39 in
        the official files).
        """
        r = backend_of(neck_rotation).to_numpy(neck_rotation)
        half = (self.contour_faces.shape[0] - 1) // 2
        yaw = np.degrees(np.arctan2(r[:, 2, 0], np.hypot(r[:, 0, 0], r[:, 1, 0])))
        yaw = np.round(np.minimum(yaw, half)).astype(np.int64)
        return np.where(yaw >= 0, yaw, np.where(yaw < -half, 2 * half, half - yaw))

    def _landmarks(self, vertices, faces: np.ndarray, weights):
        """Points on the surface: ``faces (..., L)`` triangle indices, ``weights (..., L, 3)``."""
        xp = backend_of(vertices)
        corners = self.faces[faces]  # (L, 3) or (B, L, 3) vertex indices
        if corners.ndim == 2:
            points = vertices[:, corners]  # (B, L, 3, 3)
        else:
            points = vertices[np.arange(vertices.shape[0])[:, None, None], corners]
        return xp.sum(points * weights[..., None], axis=-2)

    def output_joint_names(
        self,
        extra_joints: bool = False,
        face_landmarks: bool = False,
        face_contour: bool = False,
        **_,
    ) -> tuple[str, ...]:
        names = super().output_joint_names(extra_joints)
        names += self.face_landmark_names if face_landmarks else ()
        return names + (self.face_contour_names if face_contour else ())

    def _hand_pose(
        self, pose, side: str, use_pca: bool, flat_hand_mean: bool, matrices: bool = False
    ):
        if matrices:  # rotation matrices are used as they are
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            return pose
        mean = self.hands_mean[side]
        xp = backend_of(mean)
        if pose is None:
            pose = xp.zeros((NUM_HAND_JOINTS * 3,), like=mean)
        pose = xp.asarray(pose, like=mean)
        pose = pose[None] if pose.ndim == 1 else pose
        if use_pca:
            pose = pose @ self.hands_components[side][: pose.shape[1]]
        if not flat_hand_mean:
            pose = pose + self.hands_mean[side]
        return pose

    def forward(
        self,
        betas: np.ndarray | None = None,
        expression: np.ndarray | None = None,
        body_pose: np.ndarray | None = None,
        left_hand_pose: np.ndarray | None = None,
        right_hand_pose: np.ndarray | None = None,
        jaw_pose: np.ndarray | None = None,
        leye_pose: np.ndarray | None = None,
        reye_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        extra_joints: bool = False,
        face_landmarks: bool = False,
        face_contour: bool = False,
        kid=None,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            betas: ``(B, <=300)`` shape coefficients.
            expression: ``(B, <=100)`` expression coefficients.
            body_pose: ``(B, 63)`` axis-angle of the 21 body joints after the pelvis.
            left_hand_pose, right_hand_pose: ``(B, 45)`` axis-angle finger poses, or
                ``(B, K)`` PCA coefficients if ``use_pca``.
            jaw_pose, leye_pose, reye_pose: ``(B, 3)`` axis-angle.
            global_orient: ``(B, 3)`` axis-angle pelvis rotation.
            transl: ``(B, 3)`` translation.
            use_pca: Interpret the hand poses as PCA coefficients.
            flat_hand_mean: If False (default, as in MANO), the mean hand pose
                (``hands_mean``) is added to the hand poses; if True, zero is the flat hand.
            extra_joints: Append the 21 surface keypoints ``extra_joint_names`` (face,
                feet, fingertips) to the 55 joints.
            face_landmarks: Append the 51 face landmarks ``face_landmark_names``.
            face_contour: Append the 17 jaw-line landmarks ``face_contour_names``, which
                slide over the surface as the head turns.

            kid: ``(B,)`` weight of the kid template (needs ``kid_template``).
            pose_format: ``"matrix"`` if the poses are rotation matrices
                ``(B, joints, 3, 3)``, or ``"rot6d"`` if they are 6D rotations
                ``(B, joints, 6)``, instead of axis-angle vectors.
                Hand poses are then used as they are: no PCA and no mean pose.

        The appended joints come in this order: extra joints, face landmarks, contour.
        """
        hand = NUM_HAND_JOINTS * 3
        matrices = check_pose_format(pose_format)
        output, rotations = self._forward(
            betas,
            [
                (global_orient, 3, "global_orient"),
                (body_pose, 3 * NUM_BODY_JOINTS, "body_pose"),
                (jaw_pose, 3, "jaw_pose"),
                (leye_pose, 3, "leye_pose"),
                (reye_pose, 3, "reye_pose"),
                (
                    self._hand_pose(left_hand_pose, "left", use_pca, flat_hand_mean, matrices),
                    hand,
                    "left_hand_pose",
                ),
                (
                    self._hand_pose(right_hand_pose, "right", use_pca, flat_hand_mean, matrices),
                    hand,
                    "right_hand_pose",
                ),
            ],
            transl,
            expression=expression,
            extra_joints=extra_joints,
            with_rotations=True,
            kid=kid,
            pose_format=pose_format,
        )
        if not (face_landmarks or face_contour):
            return output
        xp = backend_of(output.vertices)
        joints = [output.joints]
        if face_landmarks:
            if self.landmark_faces is None:
                raise ValueError("This SMPL-X file has no face landmarks (lmk_faces_idx)")
            joints.append(
                self._landmarks(output.vertices, self.landmark_faces, self.landmark_weights)
            )
        if face_contour:
            if self.contour_faces is None:
                raise ValueError("This SMPL-X file has no face contour (dynamic_lmk_faces_idx)")
            rows = self._contour_rows(rotations[:, NECK])
            joints.append(
                self._landmarks(
                    output.vertices, self.contour_faces[rows], self.contour_weights[rows]
                )
            )
        return ModelOutput(
            vertices=output.vertices,
            joints=xp.concatenate(joints, axis=1),
            faces=output.faces,
            full_pose=output.full_pose,
        )
