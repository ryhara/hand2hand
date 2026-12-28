"""Anny adapters for conversion: the hand and the whole body.

The model is the official ``anny`` model (see :mod:`hand2hand.models.anny`), which
computes with torch. The adapters take and return arrays of their own backend, like the
others, so the fits can evaluate them either way.

The shape that is fitted is the build of the person: the phenotypes ``muscle``,
``weight``, ``height`` and ``proportions``. Who the person is stays as given: the age,
the ``african`` / ``asian`` / ``caucasian`` weights and the other phenotypes, the local
changes and the facial actions. The gender is not fitted either: it is that of the source
model when that has one (``male`` or ``female``), and otherwise as given.

From the bodies of SMPL, SMPL+H and SMPL-X there is also the fit of ``anny`` itself
(``method="anny"``, see :meth:`AnnyBodyAdapter.convert_from`).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of
from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    FINGERS,
    HAND_KEYPOINTS,
    BodyAdapter,
    HandAdapter,
    ParamGroup,
    Params,
    extremity_vertices,
)
from hand2hand.models.anny import PHENOTYPE_DEFAULT, Anny, AnnyBody, AnnyHand

#: Phenotypes that are fitted; the others are kept as given.
FITTED_PHENOTYPES = ("muscle", "weight", "height", "proportions")
#: Value of the phenotype ``gender`` for the gender of a source model.
GENDER_VALUES = {"male": 0.0, "female": 1.0}

#: The conversion of the official package, and the topology of Anny that it needs for each
#: source model: Anny with the vertices of that model (SMPL+H has those of SMPL).
OFFICIAL_METHOD = "anny"
OFFICIAL_TOPOLOGIES = {"smplx": "smplx", "smpl": "smpl", "smplh": "smpl"}
# Where the official fit starts and what it leaves alone, as in the example of ``anny``
# that converts AMASS (``examples/amass_to_anny.py``): an adult, whose age is not fitted.
_OFFICIAL_START = {
    "gender": 0.5, "age": 0.8, "muscle": 0.2, "weight": 0.4, "height": 0.3, "proportions": 0.5,
}  # fmt: skip
_OFFICIAL_FRAMES = 16  # fitted together

# Keypoint -> bone (its head). The bones of finger ``n`` are ``finger<n>-1`` to
# ``finger<n>-3``, from the base to the last joint.
#
# The pelvis, the hips and the spine are left out: Anny places them elsewhere in the body
# than the SMPL family does (its root lies between the hip joints, 9 cm below the pelvis of
# SMPL; its hip joints are 4 cm further apart on each side; no bone of its spine is where
# a spine joint of SMPL is). A shape fitted to them comes out distorted; the trunk is
# matched on the surface instead.
_BODY_JOINTS = {
    "neck": "neck01",
    "head": "head",
    **{
        f"{side}_{name}": f"{bone}.{side[0].upper()}"
        for side in ("left", "right")
        for name, bone in (
            ("knee", "lowerleg01"),
            ("ankle", "foot"),
            ("foot", "toe3-1"),
            ("shoulder", "upperarm01"),
            ("elbow", "lowerarm01"),
            ("wrist", "wrist"),
            ("hand", "finger3-1"),
        )
    },
}
# Bones that tell where the points on the surface are (see ``extremity_vertices``).
_LANDMARKS = {**_BODY_JOINTS, "pelvis": "root"}
_FINGER_JOINTS = {
    f"{side}_{finger}{k}": f"finger{n}-{k}.{side[0].upper()}"
    for side in ("left", "right")
    for n, finger in enumerate(FINGERS, 1)
    for k in (1, 2, 3)
}
# Bones that are not fitted (kept as given). Keypoints do not tell where the eyes and the
# toes are. The neck has four bones between two keypoints: fitted together they take
# rotations of several turns that cancel each other, so the first and the last are fitted.
_UNFITTED_BODY_BONES = ("eye.", "toe", "neck02", "neck03")


def _values(value: Any, labels: tuple[str, ...], default: float) -> np.ndarray:
    """``(B, len(labels))`` values from an array (padded with ``default``) or a dict."""
    size = len(labels)
    if value is None:
        return np.full((1, size), default)
    if isinstance(value, dict):
        unknown = set(value) - set(labels)
        if unknown:
            raise ValueError(f"Unknown names {sorted(unknown)}; available: {list(labels)}")
        columns = [np.asarray(value.get(name, default), dtype=np.float64) for name in labels]
        batch = max((c.size for c in columns), default=1)
        return np.stack([np.broadcast_to(c.reshape(-1), (batch,)) for c in columns], axis=1)
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2:
        value = value[None] if value.ndim == 1 else value.reshape(-1, value.shape[-1])
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    return np.pad(value, ((0, 0), (0, size - value.shape[1])), constant_values=default)


def _shortest(pose: np.ndarray) -> np.ndarray:
    """The same rotations by at most half a turn: a fit may leave whole turns in the
    rotations that keypoints hardly determine."""
    vectors = pose.reshape(-1, 3)
    angle = np.linalg.norm(vectors, axis=1)
    far = angle > np.pi
    if not far.any():
        return pose
    out = vectors.copy()
    out[far] = Rotation.from_rotvec(vectors[far]).as_rotvec()
    return out.reshape(pose.shape)


class _AnnyPart:
    """What the hand and the body share: the parameters and how the model is called."""

    model_name = "anny"
    fit_backend = "torch"  # the model computes with torch anyway: exact derivatives
    model: Anny

    def _init_groups(self, model: Anny, fitted_bones: list[int], pose_prior: float) -> None:
        """``fitted_bones``: indices into ``joint_names[1:]`` of the bones whose rotation
        is fitted."""
        self.model = model
        self._pose = model.pose_name
        bones = len(model.joint_names) - 1
        others = [b for b in range(bones) if b not in set(fitted_bones)]
        # Positions of the values of every bone in (fitted, others) put one after the other.
        position = np.argsort(np.array([*fitted_bones, *others]))
        self._order = (3 * position[:, None] + np.arange(3)).ravel()
        self._fitted = (3 * np.array(fitted_bones)[:, None] + np.arange(3)).ravel()
        self._others = (3 * np.array(others, dtype=np.int64)[:, None] + np.arange(3)).ravel()
        labels = model.phenotype_labels
        fitted = [i for i, label in enumerate(labels) if label in FITTED_PHENOTYPES]
        kept = [i for i in range(len(labels)) if i not in fitted]
        self._phenotype_fitted = np.array(fitted, dtype=np.int64)
        self._phenotype_kept = np.array(kept, dtype=np.int64)
        # Positions of the phenotypes in (fitted, kept) put one after the other.
        self._phenotype_order = np.argsort(np.array([*fitted, *kept], dtype=np.int64))
        self._gender = labels.index("gender") if "gender" in labels else None
        ranges = [model.phenotype_ranges[labels[i]] for i in fitted]
        self._range = np.array(ranges).reshape(-1, 2).T
        self._clip = not model._layer.extrapolate_phenotypes
        self.groups = (
            ParamGroup("global_orient", 3, "global", axis_angle=True),
            ParamGroup("transl", 3, "global"),
            ParamGroup(self._pose, self._fitted.size, "pose", prior=pose_prior, axis_angle=True),
            # Relative to the default (0.5): the prior pulls towards the average person.
            ParamGroup("phenotype", len(fitted), "shape", prior=1e-3, prior_keypoints=1e-2),
        )

    def from_model_params(
        self,
        phenotype: Any = None,
        local_changes: Any = None,
        facial_actions: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        **pose: Any,
    ) -> Params:
        unknown = set(pose) - {self._pose}
        if unknown:
            raise TypeError(f"Unexpected arguments for Anny: {sorted(unknown)}")
        model = self.model
        phenotype = _values(phenotype, model.phenotype_labels, PHENOTYPE_DEFAULT)
        full = _values(pose.get(self._pose), ("",) * model.pose_size, 0.0)
        x = {
            "global_orient": _values(global_orient, ("",) * 3, 0.0),
            "transl": _values(transl, ("",) * 3, 0.0),
            self._pose: full[:, self._fitted],
            "pose_rest": full[:, self._others],
            "phenotype": phenotype[:, self._phenotype_fitted] - PHENOTYPE_DEFAULT,
            "phenotype_rest": phenotype[:, self._phenotype_kept],
            "local_changes": _values(local_changes, model.local_change_labels, 0.0),
            "facial_actions": _values(facial_actions, model.facial_action_labels, 0.0),
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        fitted = np.asarray(x["phenotype"]) + PHENOTYPE_DEFAULT
        if self._clip:  # values beyond the range give the same shape
            fitted = np.clip(fitted, self._range[0], self._range[1])
        out = {
            "phenotype": np.concatenate((fitted, x["phenotype_rest"]), axis=1)[
                :, self._phenotype_order
            ],
            "global_orient": np.array(x["global_orient"]),
            "transl": np.array(x["transl"]),
            self._pose: _shortest(
                np.concatenate((x[self._pose], x["pose_rest"]), axis=1)[:, self._order]
            ),
        }
        for name in ("local_changes", "facial_actions"):
            if x[name].shape[1]:
                out[name] = np.array(x[name])
        return out

    def has_expression(self, x: Params) -> bool:
        return bool(np.any(x["facial_actions"]))

    def _evaluate(self, x: Params, vertices: bool, index: Any = None) -> tuple[Any, Any]:
        xp = backend_of(x[self._pose])
        phenotype = xp.concatenate(
            (x["phenotype"] + PHENOTYPE_DEFAULT, x["phenotype_rest"]), axis=1
        )[:, self._phenotype_order]
        pose = xp.concatenate((x[self._pose], x["pose_rest"]), axis=1)[:, self._order]
        return self.model.evaluate(
            phenotype,
            x["local_changes"],
            x["facial_actions"],
            pose,
            x["global_orient"],
            x["transl"],
            vertices=vertices,
            index=index,
        )

    def init_from(self, x: Params, source, sx: Params) -> Params:
        """The gender is that of the source model, if it is a male or a female model."""
        value = GENDER_VALUES.get(getattr(source.model, "gender", None))
        if value is None or self._gender is None:
            return x
        kept = np.array(x["phenotype_rest"])
        kept[:, int(np.nonzero(self._phenotype_kept == self._gender)[0][0])] = value
        return {**x, "phenotype_rest": kept}

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        return self._evaluate(x, True, None if index is None else np.asarray(index))[1]

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient turns the model about its root, which is at transl.
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, x["transl"]) + translation
        return out


class AnnyHandAdapter(_AnnyPart, HandAdapter):
    """Anny hand: the bones of the fingers (those in the palm included) are fitted; the
    wrist bone, which turns the hand like ``global_orient``, is kept as given."""

    def __init__(self, model: AnnyHand, side: str | None = None) -> None:
        if not isinstance(model, AnnyHand):
            raise ValueError("The hand of Anny needs a hand model: Anny(side=...)")
        if side is not None and side != model.side:
            raise ValueError(f"The Anny model is a {model.side} hand, but side={side!r}")
        names = model.joint_names
        letter = "R" if model.side == "right" else "L"
        wrist = names.index(f"wrist.{letter}")
        self._init_groups(model, [b for b in range(len(names) - 1) if b + 1 != wrist], 1e-3)
        self.side = model.side

        # The model has no joint at the fingertips: the vertex of the last bone of each
        # finger that lies furthest along it stands for the fingertip.
        rest = model()
        joints, vertices = rest.joints[0], rest.vertices[0]
        last = [names.index(f"finger{n}-3.{letter}") for n in range(1, 6)]
        before = [names.index(f"finger{n}-2.{letter}") for n in range(1, 6)]
        tips = []
        for a, b in zip(before, last):
            candidates = np.nonzero(model.dominant_joint == b)[0]
            along = (vertices[candidates] - joints[b]) @ (joints[b] - joints[a])
            tips.append(int(candidates[np.argmax(along)]))
        self._tips = np.array(tips)
        joint_of = {"wrist": wrist}
        for n, finger in enumerate(FINGERS, 1):
            for k in (1, 2, 3):
                joint_of[f"{finger}{k}"] = names.index(f"finger{n}-{k}.{letter}")
            joint_of[f"{finger}4"] = len(names) + n - 1  # the fingertips follow the joints
        self._keypoints = np.array([joint_of[name] for name in HAND_KEYPOINTS])

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None, **options: Any) -> Anny:
        return Anny(side=side, model_dir=model_dir, **options)

    def keypoints(self, x: Params) -> np.ndarray:
        joints, tips = self._evaluate(x, True, self._tips)
        return backend_of(joints).concatenate((joints, tips), axis=1)[:, self._keypoints]


class AnnyBodyAdapter(_AnnyPart, BodyAdapter):
    """Anny body: the bones are fitted (fingers included), except the toes, the eyes and
    the two bones in the middle of the neck, which are kept as given."""

    has_fingers = True

    def __init__(self, model: AnnyBody, side: str | None = None) -> None:
        if not isinstance(model, AnnyBody):
            raise ValueError('The body of Anny needs a body model: Anny(part="body")')
        names = model.joint_names
        fitted = [
            b for b, name in enumerate(names[1:]) if not name.startswith(_UNFITTED_BODY_BONES)
        ]
        self._init_groups(model, fitted, 1e-3)
        joints = {**_BODY_JOINTS, **_FINGER_JOINTS}
        self._joints = np.array([names.index(bone) for bone in joints.values()])

        # Points on the surface, found in the rest pose. The vertices of the face count as
        # those of the head, and those of the toes as those of the ball of the foot.
        rest = model()
        dominant = model.dominant_joint.copy()
        parents = model.parents
        for bone, name in enumerate(names):
            target = None
            if name.startswith("toe"):
                target = _LANDMARKS[f"{'left' if name.endswith('.L') else 'right'}_foot"]
            else:
                ancestor = int(parents[bone])
                while ancestor > 0 and names[ancestor] != "head":
                    ancestor = int(parents[ancestor])
                if ancestor > 0:
                    target = "head"
            if target is not None:
                dominant[dominant == bone] = names.index(target)
        landmarks = {
            name: (names.index(bone), rest.joints[0, names.index(bone)].copy())
            for name, bone in _LANDMARKS.items()
        }
        extremities = extremity_vertices(rest.vertices[0], dominant, landmarks)
        self._extremities = np.array([extremities[n] for n in BODY_EXTREMITIES])
        self.keypoint_names = tuple(joints) + BODY_EXTREMITIES

    @classmethod
    def load_model(cls, side: str | None = None, model_dir: Any = None, **options: Any) -> Anny:
        return Anny(part="body", model_dir=model_dir, **options)

    # --- the official conversion ------------------------------------------------------

    methods = (OFFICIAL_METHOD,)

    @classmethod
    def methods_from(cls, source: str) -> tuple[str, ...]:
        """The official fit starts from a model whose vertices Anny can take."""
        return cls.methods if source in OFFICIAL_TOPOLOGIES else ()

    @classmethod
    def convert_from(
        cls, source: Any, sx: Params, method: str, model_dir: Any = None
    ) -> tuple[AnnyBodyAdapter, Params]:
        """Convert with ``anny`` itself (``anny.AnnyInverter``): the pose and the
        phenotypes are found from the posed surface of the source, on Anny in the topology
        of the source, where each vertex has its counterpart.

        As in the example of ``anny``: the fit starts from an adult and does not fit the
        age, the phenotypes ``gender``, ``muscle``, ``weight``, ``height`` and
        ``proportions`` are fitted (frames of one source shape share them), then refined
        by gradient descent. Here the gender of a male or female source model is taken
        over instead of fitted. The other phenotypes keep their default.

        The topologies come from a separate download of ``anny``, for non-commercial use
        only, that ``anny`` fetches when it is first needed.

        Returns the adapter of Anny in its own topology, and the parameters for it.
        """
        import torch

        name = source.model_name
        if method != OFFICIAL_METHOD or name not in OFFICIAL_TOPOLOGIES:
            raise ValueError(
                f"method={method!r} converts a body to Anny from "
                f"{', '.join(OFFICIAL_TOPOLOGIES)} only (not from {name}). Use method='fit'."
            )
        fitter = _official_fitter(OFFICIAL_TOPOLOGIES[name])
        posed = source.model(**source.to_model_params(sx)).vertices
        vertices = torch.as_tensor(np.asarray(posed), dtype=torch.float32)
        count = fitter.model.template_vertices.shape[0]
        if vertices.shape[1] != count:
            raise ValueError(
                f"method={method!r} needs the {count} vertices of {OFFICIAL_TOPOLOGIES[name]}, "
                f"but this {name} model has {vertices.shape[1]}"
            )
        start, excluded = dict(_OFFICIAL_START), ["age"]
        gender = GENDER_VALUES.get(getattr(source.model, "gender", None))
        if gender is not None:
            start["gender"] = gender
            excluded.append("gender")

        model = cls.load_model(None, model_dir)
        target = cls(model)
        target.model_dir, target.given_model = model_dir, model
        labels = model.phenotype_labels
        batch = vertices.shape[0]
        phenotype = np.full((batch, len(labels)), PHENOTYPE_DEFAULT)
        poses = np.zeros((batch, len(model.joint_names), 4, 4))
        # Frames of one source shape are one person: they share the phenotypes.
        shape = [sx[g.name] for g in source.groups_with_role("shape", "surface")]
        inverse = np.zeros(batch, dtype=np.int64)
        if shape:
            _, inverse = np.unique(np.concatenate(shape, axis=1), axis=0, return_inverse=True)
            inverse = inverse.reshape(-1)
        for person in range(int(inverse.max()) + 1):
            frames = np.nonzero(inverse == person)[0]
            for chunk in np.array_split(frames, -(-len(frames) // _OFFICIAL_FRAMES)):
                pose, found, _ = fitter(
                    vertices_target=vertices[chunk],
                    initial_phenotype_kwargs=dict(start),
                    excluded_phenotypes=list(excluded),
                    shared_phenotypes=True,
                    post_gd=True,
                )
                poses[chunk] = pose.detach().double().cpu().numpy()
                for label, values in found.items():
                    phenotype[chunk, labels.index(label)] = values.detach().cpu().numpy()

        # The root of ``anny`` moves in its own frame; here the whole body is moved after.
        frame = model._layer.reference_bone_orientations[0].detach().double().cpu().numpy()
        orient = frame.T @ poses[:, 0, :3, :3] @ frame
        x = target.from_model_params(
            phenotype=phenotype,
            global_orient=Rotation.from_matrix(orient).as_rotvec(),
            transl=poses[:, 0, :3, 3] @ frame,
            body_pose=Rotation.from_matrix(poses[:, 1:, :3, :3].reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(batch, -1),
        )
        return target, x

    def view_frame(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = lambda name: keypoints[self.keypoint_names.index(name)]  # noqa: E731
        up = at("neck") - (at("left_knee") + at("right_knee")) / 2
        front = np.cross(at("left_shoulder") - at("right_shoulder"), up)
        return keypoints.mean(axis=0), front, up

    def keypoints(self, x: Params) -> np.ndarray:
        joints, surface = self._evaluate(x, True, self._extremities)
        return backend_of(joints).concatenate((joints[:, self._joints], surface), axis=1)


@functools.lru_cache(maxsize=2)
def _official_fitter(topology: str) -> Any:
    """``anny.AnnyInverter`` on Anny with the vertices of SMPL or SMPL-X, as ``anny`` sets
    it up by default (single precision). The topology is downloaded by ``anny`` when it is
    first used; that download is for non-commercial use only."""
    import anny
    import torch

    model = anny.Anny(rig="anny", topology=topology).to(dtype=torch.float32)
    return anny.AnnyInverter(model)
