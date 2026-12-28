"""PIANO hand adapter for conversion.

PIANO is a model of the bones: it has joints but no surface of the hand, so it is fitted
on keypoints alone. The keypoints are the joints of the model at the places of those of
MANO (the wrist, and the four joints of each finger down to its tip). The shape is in
units of ``BETA_SCALE`` raw coefficients, which the model takes in the hundreds.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.conversion.base import (
    HandAdapter,
    ParamGroup,
    Params,
    Penalty,
    rotations_to_axis_angle,
)
from hand2hand.geometry import axis_angle_to_matrix, check_pose_format
from hand2hand.models.piano import BONE_JOINTS, JOINT_NAMES, NUM_BONES, NUM_HAND_POSE, PIANO

#: Raw shape coefficients per unit of the fitted shape. The model file gives no scale
#: for them; this one sets how freely the prior on the shape lets the bones change (a
#: unit moves the vertices by 2 to 3 mm). Its weight can be changed with
#: ``convert(..., priors={"betas": ...})``.
BETA_SCALE = 500.0
#: Shape coefficients of the official model file (the group takes those of the model).
NUM_BETAS = 33
#: Weight of the prior on the twist of each finger joint about its bone (see the MANO
#: adapter): the keypoints barely depend on it.
TWIST_PRIOR = 0.02

# For each keypoint (the wrist, then thumb to little finger), the joint of the model: the
# thumb starts at its metacarpal, the other fingers at their proximal phalanx.
_KEYPOINT_JOINTS = tuple(
    JOINT_NAMES.index(name)
    for name in (
        "carpal",
        "met1", "pro1", "dis1", "dis1_end",
        "pro2", "int2", "dis2", "dis2_end",
        "pro3", "int3", "dis3", "dis3_end",
        "pro4", "int4", "dis4", "dis4_end",
        "pro5", "int5", "dis5", "dis5_end",
    )
)  # fmt: skip


def _rows(value: Any, size: int) -> np.ndarray:
    """``value`` as ``(B, size)`` float64, zero-padded (zeros if None)."""
    if value is None:
        return np.zeros((1, size))
    value = np.atleast_2d(np.asarray(value, dtype=np.float64))
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    out = np.zeros((value.shape[0], size))
    out[:, : value.shape[1]] = value
    return out


class PianoHand(HandAdapter):
    model_name = "piano"
    groups = (
        ParamGroup("global_orient", 3, "global", axis_angle=True),
        ParamGroup("transl", 3, "global"),
        ParamGroup("hand_pose", NUM_HAND_POSE, "pose", prior=1e-3, axis_angle=True),
        ParamGroup("betas", NUM_BETAS, "shape", prior=1e-3, prior_keypoints=1e-2),
    )

    def __init__(self, model: PIANO, side: str | None = None) -> None:
        if side is not None and side != model.side:
            raise ValueError(f"The PIANO model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        count = model.num_betas
        twist = {"twist": Penalty(TWIST_PRIOR, self._twist_penalty(model))}
        self.groups = tuple(
            replace(g, penalties=twist)
            if g.name == "hand_pose"
            else replace(g, size=count)
            if g.name == "betas"
            else g
            for g in self.groups
        )
        self._num_betas = count
        self._keypoint_joints = np.array(_KEYPOINT_JOINTS)

    @staticmethod
    def _twist_penalty(model: PIANO) -> np.ndarray:
        """``(19, 57)``: for each finger joint, the part of its axis-angle rotation that is
        about its own bone (towards the next joint), in the template."""
        joints = np.asarray(model.joint_template)
        if model.side == "left":  # the pose is that of the right hand
            joints = joints * np.array([-1.0, 1.0, 1.0])
        penalty = np.zeros((NUM_BONES - 1, NUM_HAND_POSE))
        for k, j in enumerate(BONE_JOINTS[1:]):
            bone = joints[j + 1] - joints[j]
            penalty[k, 3 * k : 3 * k + 3] = bone / np.linalg.norm(bone)
        return penalty

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> PIANO:
        return PIANO(side=side, model_dir=model_dir)

    def from_model_params(
        self,
        betas: Any = None,
        hand_pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        pose_format: str = "axis_angle",
    ) -> Params:
        if check_pose_format(pose_format):
            if hand_pose is not None:
                hand_pose = rotations_to_axis_angle(hand_pose, NUM_BONES - 1, pose_format)
            if global_orient is not None:
                global_orient = rotations_to_axis_angle(global_orient, 1, pose_format)
        if hand_pose is not None and np.shape(hand_pose)[-1] != NUM_HAND_POSE:
            raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values")
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "hand_pose": _rows(hand_pose, NUM_HAND_POSE),
            "betas": _rows(betas, self._num_betas) / BETA_SCALE,
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        out = {g.name: np.array(x[g.name]) for g in self.groups}
        out["betas"] = out["betas"] * BETA_SCALE
        return out

    def keypoints(self, x: Params) -> np.ndarray:
        betas = x["betas"] * BETA_SCALE
        batch = betas.shape[0]
        global_rot = axis_angle_to_matrix(x["global_orient"])[:, None]
        finger_rot = axis_angle_to_matrix(x["hand_pose"].reshape(batch, NUM_BONES - 1, 3))
        joints, _ = self.model.skeleton(betas, global_rot, finger_rot)
        return joints[:, self._keypoint_joints] + x["transl"][:, None]

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient rotates about the carpal joint, which depends on the shape.
        model = self.model
        shapedirs = np.asarray(model.joint_shapedirs)[0, :, : self._num_betas]
        root = (
            np.asarray(model.joint_template)[0] + np.asarray(x["betas"]) * BETA_SCALE @ shapedirs.T
        )
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, root + x["transl"]) + translation - root
        return out
