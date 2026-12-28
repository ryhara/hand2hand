"""MANO hand adapter for conversion."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of
from hand2hand.conversion.base import (
    HAND_KEYPOINTS,
    HandAdapter,
    ParamGroup,
    Params,
    Penalty,
    rotations_to_axis_angle,
)
from hand2hand.geometry import (
    axis_angle_to_matrix,
    check_pose_format,
    forward_kinematics,
    linear_blend_skinning,
)
from hand2hand.models.mano import (
    FINGERTIP_NAMES,
    FINGERTIP_PARENTS,
    JOINT_NAMES,
    MANO,
    NUM_BETAS,
    NUM_HAND_POSE,
    NUM_JOINTS,
)

_ORDER = [(JOINT_NAMES + FINGERTIP_NAMES).index(name) for name in HAND_KEYPOINTS]

#: Weight of the prior on the twist of each finger joint about its bone: a twist of one
#: radian costs as much as a keypoint error of this many metres. The keypoints barely
#: depend on the twist, so without it a fit turns the fingers about their own axes.
TWIST_PRIOR = 0.02


def _rows(x: Any, size: int) -> np.ndarray:
    if x is None:
        return np.zeros((1, size))
    x = np.asarray(x, dtype=np.float64)
    x = x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])
    if x.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {x.shape[1]}")
    return np.pad(x, ((0, 0), (0, size - x.shape[1])))


class ManoHand(HandAdapter):
    """MANO: the finger pose is the full axis-angle pose relative to the flat hand."""

    model_name = "mano"
    groups = (
        ParamGroup("global_orient", 3, "global", axis_angle=True),
        ParamGroup("transl", 3, "global"),
        ParamGroup("hand_pose", NUM_HAND_POSE, "pose", prior=1e-3, axis_angle=True),
        ParamGroup("betas", NUM_BETAS, "shape", prior=1e-3, prior_keypoints=1e-2),
    )

    def __init__(self, model: MANO, side: str | None = None) -> None:
        if side is not None and side != model.side:
            raise ValueError(f"The MANO model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        twist = {"twist": Penalty(TWIST_PRIOR, self._twist_penalty(model))}
        self.groups = tuple(
            replace(g, penalties=twist) if g.name == "hand_pose" else g for g in self.groups
        )
        # Keypoints only need the joints and the five fingertip vertices.
        self._tips = np.array(model.fingertip_vertex_ids)
        self._shapedirs = model.shapedirs[..., :NUM_BETAS]
        self._joint_template = model.J_regressor @ model.v_template
        self._joint_shapedirs = np.einsum("jv,vcl->jcl", model.J_regressor, self._shapedirs)

    @staticmethod
    def _twist_penalty(model: MANO) -> np.ndarray:
        """``(15, 45)``: for each finger joint, the part of its axis-angle rotation that
        is about its own bone (towards the next joint, or the fingertip), in the template."""
        joints = model.J_regressor @ model.v_template
        tips = dict(zip(FINGERTIP_PARENTS, model.fingertip_vertex_ids))
        penalty = np.zeros((NUM_JOINTS - 1, NUM_HAND_POSE))
        for j in range(1, NUM_JOINTS):
            end = model.v_template[tips[j]] if j in tips else joints[j + 1]
            bone = end - joints[j]
            penalty[j - 1, 3 * (j - 1) : 3 * j] = bone / np.linalg.norm(bone)
        return penalty

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> MANO:
        return MANO(side=side, model_dir=model_dir)

    def from_model_params(
        self,
        betas: Any = None,
        hand_pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        fingertips: Any = False,  # only changes the joints that the model returns
        pose_format: str = "axis_angle",
    ) -> Params:
        if check_pose_format(pose_format):
            # As in the model: rotations are full poses, without the mean pose.
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            if hand_pose is not None:
                hand_pose = rotations_to_axis_angle(hand_pose, NUM_HAND_POSE // 3, pose_format)
            if global_orient is not None:
                global_orient = rotations_to_axis_angle(global_orient, 1, pose_format)
            flat_hand_mean = True
        if use_pca:
            pca = _rows(hand_pose, NUM_HAND_POSE)
            pose = pca @ self.model.hands_components
        else:
            pose = _rows(hand_pose, NUM_HAND_POSE)
            if hand_pose is not None and np.shape(hand_pose)[-1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values when use_pca=False")
        if not flat_hand_mean:
            pose = pose + self.model.hands_mean
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "hand_pose": pose,
            "betas": _rows(betas, NUM_BETAS),
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        return {g.name: np.array(x[g.name]) for g in self.groups} | {"flat_hand_mean": True}

    def keypoints(self, x: Params) -> np.ndarray:
        """Same joints and fingertips as ``model.forward(..., fingertips=True)``."""
        joints, tips = self._evaluate(x, self._tips)
        return backend_of(joints).concatenate((joints, tips), axis=1)[:, _ORDER]

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        index = np.arange(self.model.num_vertices) if index is None else np.asarray(index)
        return self._evaluate(x, index)[1]

    def _evaluate(self, x: Params, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posed joints ``(B, 16, 3)`` and the vertices ``index``, as in ``model.forward``."""
        model = self.model
        xp = backend_of(*x.values())
        betas = x["betas"][:, : self._shapedirs.shape[-1]]
        batch = betas.shape[0]
        pose = xp.concatenate((x["global_orient"], x["hand_pose"]), axis=1)
        rot = axis_angle_to_matrix(pose.reshape(batch, NUM_JOINTS, 3))
        rest = self._joint_template + xp.einsum("jcl,bl->bjc", self._joint_shapedirs, betas)
        joints, skin = forward_kinematics(rot, rest, model.parents)
        feature = (rot[:, 1:] - xp.eye(3, like=rot)).reshape(batch, -1)
        vertices = (
            model.v_template[index]
            + xp.einsum("vcl,bl->bvc", self._shapedirs[index], betas)
            + xp.einsum("vcp,bp->bvc", model.posedirs[index], feature)
        )
        vertices = linear_blend_skinning(vertices, model.weights[index], skin)
        transl = x["transl"][:, None]
        return joints + transl, vertices + transl

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient rotates about the root joint, so the wrist sits at root + transl.
        root = self.keypoints(x)[:, 0] - x["transl"]
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, root + x["transl"]) + translation - root
        return out
