"""SMPL+H body adapter for conversion (see :mod:`hand2hand.conversion.smpl`)."""

from __future__ import annotations

from hand2hand.conversion.smpl import SmplBody
from hand2hand.models.smplh import GENDERS, SMPLH


class SmplhBody(SmplBody):
    model_name = "smplh"
    model_class = SMPLH
    genders = GENDERS
    pose_parts = (("body_pose", 63), ("left_hand_pose", 45), ("right_hand_pose", 45))
    hand_joints = ("left_middle1", "right_middle1")
    fitted_pose_parts = ("left_hand_pose", "right_hand_pose")
    has_fingers = True
