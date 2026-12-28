"""SMPL-X body adapter for conversion (see :mod:`hand2hand.conversion.smpl`).

Hand poses are full axis-angle poses relative to the flat hand. The first ten expression
coefficients are fitted (group ``expression``); further ones are kept as given
(``expression_rest``), and so are the eyes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.conversion.base import ParamGroup, Params
from hand2hand.conversion.smpl import SmplBody, _rows
from hand2hand.models.smplx import SMPLX

_FITTED_EXPRESSION = 10


class SmplxBody(SmplBody):
    model_name = "smplx"
    model_class = SMPLX
    pose_parts = (
        ("body_pose", 63),
        ("jaw_pose", 3),
        ("leye_pose", 3),
        ("reye_pose", 3),
        ("left_hand_pose", 45),
        ("right_hand_pose", 45),
    )
    hand_joints = ("left_middle1", "right_middle1")
    output_options = ("extra_joints", "face_landmarks", "face_contour")
    fitted_pose_parts = ("left_hand_pose", "right_hand_pose", "jaw_pose")
    has_fingers = True

    def __init__(self, model: SMPLX, side: str | None = None) -> None:
        super().__init__(model, side)
        start = model.num_shape_components
        self._expression_dirs = model.shapedirs[..., start:]
        self._joint_expression_dirs = np.einsum(
            "jv,vcl->jcl", model.J_regressor, self._expression_dirs
        )

    def _extra_groups(self) -> tuple[ParamGroup, ...]:
        fitted = min(_FITTED_EXPRESSION, self.model.num_expression_components)
        return (ParamGroup("expression", fitted, "pose", prior=1e-3, facial=True),)

    def has_expression(self, x: Params) -> bool:
        return super().has_expression(x) or bool(np.any(x["expression_rest"]))

    def _expression(self, x: Params) -> np.ndarray:
        xp = backend_of(x["expression"], x["expression_rest"])
        return xp.concatenate((x["expression"], x["expression_rest"]), axis=1)

    def from_model_params(
        self,
        betas: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        expression: Any = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        **pose: Any,
    ) -> Params:
        if pose.get("pose_format", "axis_angle") != "axis_angle":
            # As in the model: rotations are full poses, without PCA or mean pose.
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            flat_hand_mean = True
        for side in ("left", "right"):
            name = f"{side}_hand_pose"
            # As in the model: PCA coefficients -> axis-angle, then the mean hand pose.
            hand = pose.get(name)
            if pose.get("pose_format", "axis_angle") != "axis_angle":
                continue  # converted with the other poses
            hand = np.zeros((1, 45)) if hand is None else np.asarray(hand, dtype=np.float64)
            hand = hand.reshape(-1, hand.shape[-1])
            if use_pca:
                hand = hand @ np.asarray(self.model.hands_components[side])[: hand.shape[1]]
            if not flat_hand_mean:
                hand = hand + np.asarray(self.model.hands_mean[side])
            pose[name] = hand
        x = super().from_model_params(betas, global_orient, transl, **pose)
        expression = _rows(expression, self._expression_dirs.shape[-1])
        fitted = min(_FITTED_EXPRESSION, expression.shape[1])
        x["expression"], x["expression_rest"] = expression[:, :fitted], expression[:, fitted:]
        return self._broadcast(x)

    def to_model_params(self, x: Params) -> dict[str, Any]:
        out = super().to_model_params(x)
        out["expression"] = self._expression(x)
        out["flat_hand_mean"] = True
        return out

    def _shape_offsets(self, x: Params, index: np.ndarray) -> np.ndarray:
        expression = self._expression(x)
        return backend_of(expression).einsum(
            "vcl,bl->bvc", self._expression_dirs[index], expression
        )

    def _joint_offsets(self, x: Params) -> np.ndarray:
        expression = self._expression(x)
        return backend_of(expression).einsum("jcl,bl->bjc", self._joint_expression_dirs, expression)
