"""GNM adapters for conversion: one hand, or the whole body.

Hand: the fitted parameters are the finger rotations (pose), the lengths of the bones of
the fingers (shape) and, when the surface is matched, the shape of the hand and the first
components of the build of the body, which make a hand thicker or thinner.

Body: the fitted parameters are the rotations of the body and of the fingers and the
first components of the expression (pose), the lengths of the bones (shape) and, when the
surface is matched, the first components of the build and of the face and the shape of
the hands.

What is not fitted is kept as given: the eyes, the teeth, the joints at the fingertips
(which move nothing) and the further components. The identity is fitted in standard
deviations, so that one prior holds for the lengths of the bones and the rest.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of
from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    FINGERS,
    HAND_KEYPOINTS,
    SIDES,
    BodyAdapter,
    HandAdapter,
    ParamGroup,
    Params,
    Penalty,
    extremity_vertices,
)
from hand2hand.models.gnm import GNM, GNMBody, GNMHand

#: Weights of the priors on the twist of a joint about its bone, on the difference between
#: the rotations of successive joints of the spine and on the shoulder joints (what SMPL
#: calls the collars), as for the SMPL family (see :mod:`hand2hand.conversion.smpl`).
TWIST_PRIOR = 0.02
SPINE_PRIOR = 0.02
COLLAR_PRIOR = 0.01
_SPINE = ("spine_1", "spine_2", "spine_3")

# Components that are fitted, of those that are ordered by how much they do.
_HAND_BUILD = 10
_BODY_BUILD = 30
_FACE = 20
_EXPRESSION = {"left_eye_region": 10, "right_eye_region": 10, "lower_face_region": 20}

# Keypoint -> joint. The hips, the root and the spine are left out: GNM places them
# elsewhere in the body than the SMPL family does (its hip joints are further apart and its
# root lies between them), so the trunk is matched on the surface instead.
_BODY_JOINTS = {
    "neck": "neck",
    "head": "head",
    **{
        f"{side}_{name}": f"{side}_{joint}"
        for side in ("left", "right")
        for name, joint in (
            ("knee", "knee"),
            ("ankle", "foot"),
            ("foot", "toe_base"),
            ("shoulder", "arm"),
            ("elbow", "elbow"),
            ("wrist", "hand"),
            ("hand", "hand_middle_1"),
        )
    },
}
_FINGER_JOINTS = {
    f"{side}_{finger}{k}": f"{side}_hand_{finger}_{k}"
    for side in ("left", "right")
    for finger in FINGERS
    for k in (1, 2, 3)
}
_LANDMARKS = {**_BODY_JOINTS, "pelvis": "hips"}  # for ``extremity_vertices``
# GNM places the first joint of the thumb about 2 cm closer to the wrist than the other
# models do: theirs is this far along the bone from there to the next joint.
_THUMB_BASE = 0.4
_SURFACE = "skin_exterior"  # vertex group: the skin without the inside of the mouth


class _Split:
    """An array of ``size`` values as fitted parts and the rest.

    ``parts`` gives the places of the values of each part; the others are kept as
    ``rest``. The parts hold the values divided by ``scale``.
    """

    def __init__(
        self,
        size: int,
        parts: Mapping[str, Sequence[int]],
        rest: str,
        scale: np.ndarray | None = None,
    ) -> None:
        taken = np.concatenate([np.asarray(p, dtype=np.int64) for p in parts.values()])
        left = np.setdiff1d(np.arange(size), taken)
        self.names = (*parts, rest)
        self._index = [*(np.asarray(p, dtype=np.int64) for p in parts.values()), left]
        self._order = np.argsort(np.concatenate(self._index))
        scale = np.ones(size) if scale is None else np.array(scale, dtype=np.float64)
        scale[left] = 1.0
        self._scale = scale

    def split(self, values: np.ndarray) -> Params:
        values = values / self._scale
        return {name: values[:, index] for name, index in zip(self.names, self._index)}

    def join(self, x: Params):
        xp = backend_of(*(x[name] for name in self.names))
        values = xp.concatenate([x[name] for name in self.names], axis=1)[:, self._order]
        return values * xp.asarray(self._scale, like=values)


def _batch(value: Any, size: int) -> np.ndarray:
    if value is None:
        return np.zeros((1, size))
    return np.asarray(value, dtype=np.float64).reshape(-1, size)


def _values(joints: Sequence[int]) -> np.ndarray:
    """Places in the pose argument of the rotations of some joints of the model."""
    return (3 * (np.asarray(joints)[:, None] - 1) + np.arange(3)).ravel()


def _twist_rows(count: int) -> np.ndarray:
    """``(count, 3 * count)``: the twists of ``count`` joints (z is along the bone)."""
    return np.eye(3 * count)[2::3]


def _keypoint_matrix(names: Sequence[str], keypoints: Mapping[str, str]) -> np.ndarray:
    """``(K, J)``: the keypoints (keypoint -> joint) from the joints ``names``."""
    matrix = np.zeros((len(keypoints), len(names)))
    for row, (keypoint, joint) in zip(matrix, keypoints.items()):
        row[names.index(joint)] = 1.0
        if keypoint.endswith("thumb1"):
            following = names.index(joint[: -len("1")] + "2")
            row[names.index(joint)], row[following] = 1.0 - _THUMB_BASE, _THUMB_BASE
    return matrix


class _GnmPart:
    """What the hand and the body share.

    Parameter dict: the groups, ``pose_rest``, ``identity_rest`` and, for the body,
    ``expression_rest``.
    """

    model_name = "gnm"
    model: GNM
    _pose: _Split
    _identity: _Split
    _expression: _Split | None = None

    def from_model_params(
        self,
        identity: Any = None,
        expression: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        **pose: Any,
    ) -> Params:
        model = self.model
        unknown = set(pose) - {model.pose_name}
        if unknown:
            raise TypeError(f"Unexpected arguments for GNM: {sorted(unknown)}")
        x = {
            "global_orient": _batch(global_orient, 3),
            "transl": _batch(transl, 3),
            **self._pose.split(_batch(pose.get(model.pose_name), model.pose_size)),
            **self._identity.split(_batch(identity, len(model.identity_names))),
        }
        if self._expression is not None:
            x.update(self._expression.split(_batch(expression, len(model.expression_names))))
        elif expression is not None and np.size(expression):
            raise ValueError("The hand of GNM has no expression")
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        # The shortest rotations: a fit can leave them whole turns away. (The rest is as it
        # was given: beyond half a turn, the twist of a limb is not that of the shortest.)
        x = dict(x)
        for g in self.groups:
            if g.name == "global_orient" or g.name in self._pose.names:
                vectors = np.asarray(x[g.name], dtype=np.float64).reshape(-1, 3)
                far = np.linalg.norm(vectors, axis=1) > np.pi
                if far.any():
                    vectors = vectors.copy()
                    vectors[far] = Rotation.from_rotvec(vectors[far]).as_rotvec()
                    x[g.name] = vectors.reshape(np.shape(x[g.name]))
        out = {
            "identity": self._identity.join(x),
            "global_orient": np.array(x["global_orient"]),
            "transl": np.array(x["transl"]),
            self.model.pose_name: self._pose.join(x),
        }
        if self._expression is not None:
            out["expression"] = self._expression.join(x)
        return out

    def _evaluate(self, x: Params, vertices: bool, index: Any = None) -> tuple[Any, Any]:
        return self.model.evaluate(
            self._identity.join(x),
            None if self._expression is None else self._expression.join(x),
            self._pose.join(x),
            x["global_orient"],
            x["transl"],
            vertices=vertices,
            index=index,
        )

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient turns the model about its root, which is at its rest place + transl.
        root = self._evaluate(x, False)[0][:, 0]
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        moved = np.einsum("bij,bj->bi", rotation, root) + translation
        out["transl"] = x["transl"] + moved - root
        return out


class GnmHand(_GnmPart, HandAdapter):
    """One hand of GNM: groups ``hand_pose``, ``finger_bones``, ``hand_shape`` and
    ``body_build``."""

    def __init__(self, model: GNMHand, side: str | None = None) -> None:
        if not isinstance(model, GNMHand):
            raise ValueError("The hand of GNM needs a hand model: GNM(side=...)")
        if side is not None and side != model.side:
            raise ValueError(f"The GNM model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        names, identity = model.joint_names, model.identity_names
        root = names[0]
        fingers = [j for j, n in enumerate(names) if j and not n.endswith("_4")]
        self._pose = _Split(model.pose_size, {"hand_pose": _values(fingers)}, "pose_rest")
        parts = {
            "finger_bones": [i for i, n in enumerate(identity) if n.startswith(f"skel_{root}_")],
            "hand_shape": [i for i, n in enumerate(identity) if n.startswith("hand_")],
            "body_build": [i for i, n in enumerate(identity) if n.startswith("body_")][
                :_HAND_BUILD
            ],
        }
        self._identity = _Split(len(identity), parts, "identity_rest", model.identity_std)
        twist = {"twist": Penalty(TWIST_PRIOR, _twist_rows(len(fingers)))}
        self.groups = (
            ParamGroup("global_orient", 3, "global", axis_angle=True),
            ParamGroup("transl", 3, "global"),
            ParamGroup(
                "hand_pose", 3 * len(fingers), "pose", prior=1e-3, penalties=twist, axis_angle=True
            ),
            ParamGroup("finger_bones", len(parts["finger_bones"]), "shape", prior=1e-3),
            # Weaker, the components work against each other and the skin gets uneven.
            ParamGroup("hand_shape", len(parts["hand_shape"]), "surface", prior=1e-2),
            ParamGroup("body_build", len(parts["body_build"]), "surface", prior=1e-2),
        )
        joints = {f"{finger}{k}": f"{root}_{finger}_{k}" for finger in FINGERS for k in range(1, 5)}
        joints["wrist"] = root
        self._joints = _keypoint_matrix(names, {n: joints[n] for n in HAND_KEYPOINTS})

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> GNM:
        return GNM(side=side, model_dir=model_dir)

    def keypoints(self, x: Params) -> np.ndarray:
        joints = self._evaluate(x, False)[0]
        return backend_of(joints).einsum("kj,bjc->bkc", self._joints, joints)

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        return self._evaluate(x, True, index)[1]


class GnmBody(_GnmPart, BodyAdapter):
    """The whole body of GNM: groups ``body_pose``, ``finger_pose``, ``expression``,
    ``skeleton``, ``finger_bones``, ``body_build``, ``face_shape`` and ``hand_shape``."""

    has_fingers = True

    def __init__(self, model: GNMBody, side: str | None = None) -> None:
        if not isinstance(model, GNMBody):
            raise ValueError('The body of GNM needs a body model: GNM(part="body")')
        self.model = model
        # A fit with NumPy takes finite differences: about twice as slow for the body.
        if importlib.util.find_spec("torch") is not None:
            self.fit_backend = "torch"
        names, identity = model.joint_names, model.identity_names
        finger_prefixes = tuple(f"{s}_hand_" for s in SIDES)
        fingers = [
            j for j, n in enumerate(names) if n.startswith(finger_prefixes) and n[-2:] != "_4"
        ]
        body = [
            j
            for j, n in enumerate(names)
            if j and not n.startswith(finger_prefixes) and not n.endswith("_eye")
        ]
        self._pose = _Split(
            model.pose_size,
            {"body_pose": _values(body), "finger_pose": _values(fingers)},
            "pose_rest",
        )

        def of(prefix: str | tuple[str, ...], count: int | None = None) -> list[int]:
            return [i for i, n in enumerate(identity) if n.startswith(prefix)][:count]

        finger_bones = of(tuple(f"skel_{p}" for p in finger_prefixes))
        parts = {
            "skeleton": [i for i in of("skel_") if i not in finger_bones],
            "finger_bones": finger_bones,
            "body_build": of("body_", _BODY_BUILD),
            "face_shape": of("face_", _FACE),
            "hand_shape": of("hand_"),
        }
        self._identity = _Split(len(identity), parts, "identity_rest", model.identity_std)
        expression = [
            i
            for prefix, count in _EXPRESSION.items()
            for i in [i for i, n in enumerate(model.expression_names) if n.startswith(prefix)][
                :count
            ]
        ]
        self._expression = _Split(
            len(model.expression_names), {"expression": expression}, "expression_rest"
        )

        rows = np.eye(3 * len(body))
        rotation = lambda name: rows[3 * body.index(names.index(name)) :][:3]  # noqa: E731
        spine = [rotation(name) for name in _SPINE]
        penalties = {
            "twist": Penalty(TWIST_PRIOR, _twist_rows(len(body))),
            "spine": Penalty(
                SPINE_PRIOR, np.concatenate([a - b for a, b in zip(spine, spine[1:])])
            ),
            "collar": Penalty(
                COLLAR_PRIOR, np.concatenate([rotation(f"{s}_shoulder") for s in SIDES])
            ),
        }
        # The twists of the fingers have the weight of those of the body: one prior.
        finger_twist = {"twist": Penalty(TWIST_PRIOR, _twist_rows(len(fingers)))}
        size = {name: len(index) for name, index in parts.items()}
        self.groups = (
            ParamGroup("global_orient", 3, "global", axis_angle=True),
            ParamGroup("transl", 3, "global"),
            ParamGroup(
                "body_pose", 3 * len(body), "pose", prior=1e-3, penalties=penalties, axis_angle=True
            ),
            ParamGroup(
                "finger_pose",
                3 * len(fingers),
                "pose",
                prior=1e-3,
                penalties=finger_twist,
                fingers=True,
                axis_angle=True,
            ),
            ParamGroup("expression", len(expression), "pose", prior=1e-2, facial=True),
            ParamGroup("skeleton", size["skeleton"], "shape", prior=1e-3),
            ParamGroup("finger_bones", size["finger_bones"], "shape", prior=1e-3, fingers=True),
            ParamGroup("body_build", size["body_build"], "surface", prior=1e-3),
            ParamGroup("face_shape", size["face_shape"], "surface", prior=1e-3),
            ParamGroup("hand_shape", size["hand_shape"], "surface", prior=1e-3, fingers=True),
        )

        joints = {**_BODY_JOINTS, **_FINGER_JOINTS}
        self._joints = _keypoint_matrix(names, joints)
        self._surface = model.vertex_groups[_SURFACE]
        local = np.full(model.num_vertices, -1)
        local[self._surface] = np.arange(len(self._surface))
        faces = local[model.faces]
        self._faces = faces[(faces >= 0).all(axis=1)]
        # Points on the skin, found in the rest pose.
        rest = model()
        landmarks = {
            name: (names.index(joint), rest.joints[0, names.index(joint)].copy())
            for name, joint in _LANDMARKS.items()
        }
        extremities = extremity_vertices(
            rest.vertices[0, self._surface], model.dominant_joint[self._surface], landmarks
        )
        self._extremities = self._surface[[extremities[n] for n in BODY_EXTREMITIES]]
        self.keypoint_names = tuple(joints) + BODY_EXTREMITIES

    @classmethod
    def load_model(cls, side: str | None = None, model_dir: Any = None) -> GNM:
        return GNM(part="body", model_dir=model_dir)

    def has_expression(self, x: Params) -> bool:
        return super().has_expression(x) or bool(np.any(x["expression_rest"]))

    def keypoints(self, x: Params) -> np.ndarray:
        joints, surface = self._evaluate(x, True, self._extremities)
        xp = backend_of(joints)
        joints = xp.einsum("kj,bjc->bkc", self._joints, joints)
        return xp.concatenate((joints, surface), axis=1)

    @property
    def surface_faces(self) -> np.ndarray:
        return self._faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        index = self._surface if index is None else self._surface[np.asarray(index)]
        return self._evaluate(x, True, index)[1]

    def view_frame(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = lambda name: keypoints[self.keypoint_names.index(name)]  # noqa: E731
        up = at("neck") - (at("left_knee") + at("right_knee")) / 2
        front = np.cross(at("left_shoulder") - at("right_shoulder"), up)
        return keypoints.mean(axis=0), front, up
