"""SMPL+H body model with articulated hands (Romero et al., "Embodied Hands", 2017).

Project page: https://mano.is.tue.mpg.de/

SMPL+H is SMPL whose hands are MANO hands: 22 body joints and 15 joints per hand.
Its model files (``SMPLH_male.pkl`` / ``SMPLH_female.pkl``) come with the MANO
download and are under the MANO license; they are not distributed with hand2hand.

Usage::

    smplh = hand2hand.load_model("smplh", gender="male")
    out = smplh(body_pose=np.zeros(63), left_hand_pose=np.zeros(45), right_hand_pose=np.zeros(45))

The other options are those of SMPL (see :mod:`hand2hand.models.smpl`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.base import ModelInfo, ModelOutput
from hand2hand.models.smpl import BODY_JOINT_NAMES, SMPLFamily
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="smplh",
    display_name="SMPL+H",
    url="https://mano.is.tue.mpg.de/",
    license="MANO license (non-commercial research only)",
    redistributable=False,
)

# Same finger order as MANO.
HAND_JOINT_NAMES = tuple(
    f"{finger}{k}" for finger in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)
)
JOINT_NAMES = (
    BODY_JOINT_NAMES
    + tuple(f"left_{n}" for n in HAND_JOINT_NAMES)
    + tuple(f"right_{n}" for n in HAND_JOINT_NAMES)
)

NUM_BODY_JOINTS = 21  # excluding the pelvis (global_orient)
NUM_HAND_JOINTS = 15
GENDERS = ("male", "female")


class SMPLH(SMPLFamily):
    """SMPL+H.

    Args:
        gender: ``"male"`` or ``"female"`` (the MANO download has no neutral SMPL+H).
        model_dir: The ``.pkl`` file, a directory containing it, or the model root.
            The MANO archive (``mano_v1_2/models/SMPLH_male.pkl``) can be used as
            extracted.

    Hand poses are axis-angle (45 values per hand) relative to the flat hand.
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(
        self,
        gender: str = "male",
        model_dir: PathLike | None = None,
        *,
        kid_template: PathLike | None = None,
    ) -> None:
        if gender not in GENDERS:
            raise ValueError(f"gender must be one of {GENDERS}, got {gender!r}")
        path = find_model_file(
            f"SMPLH_{gender}.pkl",
            candidates=("smplh", "mano_v1_2/models", "mano/models", "models"),
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        self.gender = gender
        self.path = Path(path)
        self._init_from_dict(load_legacy_pickle(path))
        self.set_kid_template(kid_template)

    def forward(
        self,
        betas: np.ndarray | None = None,
        body_pose: np.ndarray | None = None,
        left_hand_pose: np.ndarray | None = None,
        right_hand_pose: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        *,
        extra_joints: bool = False,
        kid=None,
        pose_format: str = "axis_angle",
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            betas: ``(B, <=10)`` shape coefficients.
            body_pose: ``(B, 63)`` axis-angle of the 21 body joints after the pelvis.
            left_hand_pose, right_hand_pose: ``(B, 45)`` axis-angle finger poses.
            global_orient: ``(B, 3)`` axis-angle pelvis rotation.
            transl: ``(B, 3)`` translation.
            extra_joints: Append the 21 surface keypoints ``extra_joint_names`` (face,
                feet, fingertips) to the 52 joints.
            kid: ``(B,)`` weight of the kid template (needs ``kid_template``).
            pose_format: ``"matrix"`` if the poses are rotation matrices
                ``(B, joints, 3, 3)``, or ``"rot6d"`` if they are 6D rotations
                ``(B, joints, 6)``, instead of axis-angle vectors.
        """
        return self._forward(
            betas,
            [
                (global_orient, 3, "global_orient"),
                (body_pose, 3 * NUM_BODY_JOINTS, "body_pose"),
                (left_hand_pose, 3 * NUM_HAND_JOINTS, "left_hand_pose"),
                (right_hand_pose, 3 * NUM_HAND_JOINTS, "right_hand_pose"),
            ],
            transl,
            extra_joints=extra_joints,
            kid=kid,
            pose_format=pose_format,
        )
