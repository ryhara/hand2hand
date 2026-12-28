"""UmeTrack hand adapter for conversion.

The pose is the 20 finger joint angles, and the only shape parameter is the uniform
``hand_scale``: finger proportions and thickness cannot be changed. The model's joint
limits are not enforced by the fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.conversion.base import FINGERS, HandAdapter, ParamGroup, Params
from hand2hand.models.umetrack import (
    FINGER_JOINT_NAMES,
    JOINT_NAMES,
    NUM_FINGER_JOINTS,
    UmeTrack,
    _skin,
)

# The model has no landmark at the base of the thumb: the centre of this joint is used.
_THUMB_BASE = FINGER_JOINT_NAMES.index("thumb1")
_LANDMARKS = [JOINT_NAMES.index("wrist"), -1] + [
    JOINT_NAMES.index(f"{finger}_{part}")
    for finger in FINGERS
    for part in ("proximal", "intermediate", "distal", "tip")
    if (finger, part) != ("thumb", "proximal")
]


def _rows(value: Any, size: int, default: float = 0.0) -> np.ndarray:
    if value is None:
        return np.full((1, size), default)
    return np.array(value, dtype=np.float64).reshape(-1, size)


class UmeTrackHand(HandAdapter):
    model_name = "umetrack"
    groups = (
        ParamGroup("global_orient", 3, "global", axis_angle=True),
        ParamGroup("transl", 3, "global"),
        ParamGroup("joint_angles", NUM_FINGER_JOINTS, "pose", prior=1e-4),
        ParamGroup("hand_scale", 1, "shape"),
    )

    def __init__(self, model: UmeTrack, side: str | None = None) -> None:
        if side is not None and side != model.side:
            raise ValueError(f"The UmeTrack model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        # Rest points of the keypoints and the frames they are skinned to.
        self._points = model.rest_landmarks[_LANDMARKS].copy()
        self._point_weights = model.landmark_weights[_LANDMARKS].copy()
        self._points[1] = model.rest_joints[_THUMB_BASE]
        self._point_weights[1] = 0.0
        self._point_weights[1, model.joint_frames[_THUMB_BASE]] = 1.0

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> UmeTrack:
        return UmeTrack(side=side, model_dir=model_dir)

    def from_model_params(
        self,
        joint_angles: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        hand_scale: Any = None,
        *,
        wrist_transform: Any = None,
    ) -> Params:
        if wrist_transform is not None:
            if global_orient is not None or transl is not None:
                raise ValueError("Pass either wrist_transform or global_orient/transl")
            wrist = np.asarray(wrist_transform, dtype=np.float64).reshape(-1, 4, 4)
            global_orient = Rotation.from_matrix(wrist[:, :3, :3]).as_rotvec()
            transl = wrist[:, :3, 3]
        angles = np.zeros((1, NUM_FINGER_JOINTS))
        if joint_angles is not None:
            angles = np.array(joint_angles, dtype=np.float64)
            angles = angles.reshape(-1, angles.shape[-1])[:, :NUM_FINGER_JOINTS]
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "joint_angles": angles,
            "hand_scale": _rows(hand_scale, 1, self.model.hand_scale),
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        out = {g.name: np.array(x[g.name]) for g in self.groups}
        out["hand_scale"] = out["hand_scale"][:, 0]
        return out

    def keypoints(self, x: Params) -> np.ndarray:
        return self._skin(x, self._points, self._point_weights)

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        index = slice(None) if index is None else np.asarray(index)
        return self._skin(x, self.model.v_template[index], self.model.weights[index])

    def _skin(self, x: Params, points: np.ndarray, weights: np.ndarray) -> np.ndarray:
        scale = x["hand_scale"][:, 0]
        wrist = self.model.wrist_transform(x["global_orient"], x["transl"])
        frames = self.model.frame_transforms(x["joint_angles"], wrist, scale)
        return _skin(scale[:, None, None] * points, weights, frames)

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, x["transl"]) + translation
        return out
