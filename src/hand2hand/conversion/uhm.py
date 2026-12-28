"""UHM hand adapter for conversion.

The keypoints are joints of the model: the wrist and, for each finger, the joints 1 to 4
(the last one is at the fingertip). The model also has a joint at the base of the thumb
and of the little finger (``thumb0``, ``pinky0``) and one for the forearm; they are
fitted through the others. The shape is the identity code. The surface is the hand
without the forearm, which the other hand models do not have.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.conversion.base import (
    HAND_KEYPOINTS,
    HandAdapter,
    ParamGroup,
    Params,
    Penalty,
    rotations_to_axis_angle,
)
from hand2hand.geometry import axis_angle_to_matrix, check_pose_format
from hand2hand.models.uhm import ID_CODE_DIM, JOINT_NAMES, NUM_HAND_POSE, NUM_POSED, PARENTS, UHM

#: Weight of the prior on the twist of each finger joint about its bone (see the MANO
#: adapter): the keypoints barely depend on it.
TWIST_PRIOR = 0.02
#: A vertex belongs to the hand if this much of its skinning is not to the forearm.
_SURFACE_WEIGHT = 0.5
_KEYPOINT_JOINTS = tuple(JOINT_NAMES.index(name) for name in HAND_KEYPOINTS)
_FOREARM = JOINT_NAMES.index("forearm")


def _rows(value: Any, size: int) -> np.ndarray:
    """``value`` as ``(B, size)`` float64 (zeros if None)."""
    if value is None:
        return np.zeros((1, size))
    value = np.atleast_2d(np.asarray(value, dtype=np.float64))
    if value.shape[1] != size:
        raise ValueError(f"Expected {size} values, got {value.shape[1]}")
    return value


class UhmHand(HandAdapter):
    model_name = "uhm"
    groups = (
        ParamGroup("global_orient", 3, "global", axis_angle=True),
        ParamGroup("transl", 3, "global"),
        ParamGroup("hand_pose", NUM_HAND_POSE, "pose", prior=1e-3, axis_angle=True),
        ParamGroup("id_code", ID_CODE_DIM, "shape", prior=1e-3, prior_keypoints=1e-2),
    )

    def __init__(self, model: UHM, side: str | None = None) -> None:
        if side is not None and side != model.side:
            raise ValueError(f"The UHM model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        # A fit with NumPy takes finite differences of the networks: far slower.
        if importlib.util.find_spec("torch") is not None:
            self.fit_backend = "torch"
        twist = {"twist": Penalty(TWIST_PRIOR, self._twist_penalty(model))}
        self.groups = tuple(
            replace(g, penalties=twist) if g.name == "hand_pose" else g for g in self.groups
        )
        self._keypoint_joints = np.array(_KEYPOINT_JOINTS)
        weights = np.asarray(model.weights)
        ids = np.nonzero(1.0 - weights[:, _FOREARM] >= _SURFACE_WEIGHT)[0]
        local = np.full(model.num_vertices, -1)
        local[ids] = np.arange(len(ids))
        faces = local[model.faces]
        self._surface_ids = ids
        self._surface_faces = faces[(faces >= 0).all(axis=1)]
        self._no_vertices = np.zeros(0, dtype=np.int64)

    @staticmethod
    def _twist_penalty(model: UHM) -> np.ndarray:
        """For each joint with a child, the part of its axis-angle rotation that is about
        its own bone (towards the child, in the frame of the joint), in the template."""
        offsets = np.asarray(model.local_offset)
        rows = []
        for joint in range(1, len(JOINT_NAMES)):
            children = [c for c, parent in enumerate(PARENTS) if parent == joint]
            if len(children) != 1:
                continue
            bone = offsets[children[0]]
            row = np.zeros(NUM_HAND_POSE)
            row[3 * (joint - 1) : 3 * joint] = bone / np.linalg.norm(bone)
            rows.append(row)
        return np.array(rows)

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> UHM:
        return UHM(side=side, model_dir=model_dir)

    def from_model_params(
        self,
        id_code: Any = None,
        hand_pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        pose_format: str = "axis_angle",
        apply_correctives: bool = True,  # the adapter follows the model as it was loaded
    ) -> Params:
        if check_pose_format(pose_format):
            if hand_pose is not None:
                hand_pose = rotations_to_axis_angle(hand_pose, NUM_POSED, pose_format)
            if global_orient is not None:
                global_orient = rotations_to_axis_angle(global_orient, 1, pose_format)
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "hand_pose": _rows(hand_pose, NUM_HAND_POSE),
            "id_code": _rows(id_code, ID_CODE_DIM),
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        return {g.name: np.array(x[g.name]) for g in self.groups}

    def _posed(self, x: Params, index):
        batch = x["id_code"].shape[0]
        global_rot = axis_angle_to_matrix(x["global_orient"])[:, None]
        finger_rot = axis_angle_to_matrix(x["hand_pose"].reshape(batch, NUM_POSED, 3))
        vertices, joints = self.model.posed(x["id_code"], global_rot, finger_rot, index)
        return vertices + x["transl"][:, None], joints + x["transl"][:, None]

    def keypoints(self, x: Params) -> np.ndarray:
        return self._posed(x, self._no_vertices)[1][:, self._keypoint_joints]

    @property
    def surface_faces(self) -> np.ndarray:
        return self._surface_faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        ids = self._surface_ids if index is None else self._surface_ids[np.asarray(index)]
        return self._posed(x, ids)[0]

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient rotates about the wrist, which is at the origin of the model.
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, x["transl"]) + translation
        return out
