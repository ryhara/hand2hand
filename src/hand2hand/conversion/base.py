"""Common interface for converting between models.

Every model that takes part in conversion provides one :class:`Adapter` per part that it
can convert (a hand, or the whole body). An adapter exposes that part as

* a set of named parameter groups, each with a *role* (``global``, ``pose``, ``shape``
  or ``surface``), and
* named keypoints in metres as a function of those groups: :data:`HAND_KEYPOINTS` for a
  hand, a subset of :data:`BODY_KEYPOINTS` for a body. Two models are fitted on the
  keypoints that both have.

Conversion (:mod:`hand2hand.conversion.fit`) only uses this interface, so supporting a new
model takes one adapter, not one converter per pair of models.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

import numpy as np

from hand2hand.backend import convert_array, get_backend
from hand2hand.models.base import HandModel, _convert

__all__ = [
    "BODY_EXTREMITIES",
    "BODY_FINGER_JOINTS",
    "BODY_JOINTS",
    "BODY_KEYPOINTS",
    "FINGERS",
    "HAND_KEYPOINTS",
    "PARTS",
    "ROLES",
    "SIDES",
    "Adapter",
    "BodyAdapter",
    "HandAdapter",
    "ParamGroup",
    "Params",
    "extremity_vertices",
    "rotations_to_axis_angle",
]

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# Wrist, then four keypoints per finger from the base to the fingertip.
HAND_KEYPOINTS = ("wrist",) + tuple(f"{finger}{k}" for finger in FINGERS for k in (1, 2, 3, 4))
NUM_KEYPOINTS = len(HAND_KEYPOINTS)

# Joints named as in SMPL, then points on the surface that fix the rotations which the
# joints leave open (the head, the feet and, with the hands, the forearms).
BODY_JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
)  # fmt: skip
BODY_EXTREMITIES = ("head_top", "nose", "left_toe", "right_toe", "left_heel", "right_heel")
# The finger joints, for the models that have them.
BODY_FINGER_JOINTS = tuple(
    f"{side}_{finger}{k}" for side in ("left", "right") for finger in FINGERS for k in (1, 2, 3)
)
BODY_KEYPOINTS = BODY_JOINTS + BODY_FINGER_JOINTS + BODY_EXTREMITIES

PARTS = ("hand", "body")
ROLES = ("global", "pose", "shape", "surface")
SIDES = ("right", "left")

Params = dict[str, np.ndarray]


@dataclass(frozen=True)
class Penalty:
    """A named quadratic prior on linear combinations of the values of a group.

    Attributes:
        weight: A combination of 1 costs as much as a keypoint error of ``weight`` metres.
        rows: ``(k, size)``: the combinations, one per row.
    """

    weight: float
    rows: np.ndarray


@dataclass(frozen=True)
class ParamGroup:
    """A block of parameters that the fit may change.

    Attributes:
        name: Key of the ``(B, size)`` array in the adapter's parameter dict.
        size: Number of values.
        role: ``"global"`` (rigid placement), ``"pose"`` (articulation), ``"shape"``
            (identity; constant over a sequence) or ``"surface"`` (identity that moves
            the surface but not the keypoints, so it is only fitted to the surface).
        prior: Weight of the quadratic prior that pulls the values towards zero. A
            value of 1 costs as much as a keypoint error of ``prior`` metres.
        prior_keypoints: The weight of that prior when only keypoints are fitted, if it
            differs: the coefficients of a statistical shape are then kept smaller, or
            they take up how differently two models place their joints.
        penalties: Further priors by name (e.g. ``"twist"``: the twist of a finger joint
            about its bone, which keypoints do not determine).
        facial: Whether the values are a facial expression (the jaw included). They are
            only fitted when the source has an expression: otherwise they would take up
            how differently the two models shape a face.
        fingers: Whether the values are about the fingers of a body (their pose, their
            lengths). They are only fitted when the source can pose its fingers:
            otherwise nothing says where the fingers are, and the values drift.
        axis_angle: Whether the values are axis-angle rotations, three for each joint. A
            fit that leaves one more than half a turn away goes on from the shortest
            vector of the same rotation.
    """

    name: str
    size: int
    role: str
    prior: float = 0.0
    prior_keypoints: float | None = None
    penalties: Mapping[str, Penalty] = field(default_factory=dict, compare=False, repr=False)
    facial: bool = False
    fingers: bool = False
    axis_angle: bool = False

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")

    @property
    def penalty(self) -> np.ndarray | None:
        """``(k, size)``: the rows of all ``penalties`` times their weights (each row,
        times the values, is a residual in metres), or None."""
        if not self.penalties:
            return None
        return np.concatenate([p.weight * p.rows for p in self.penalties.values()])


def prior_weights(groups: Sequence[ParamGroup]) -> dict[str, float]:
    """The weights of the priors of some groups: those on the values of a group, by the
    name of the group, and the further ones (``ParamGroup.penalties``) by their names."""
    weights = {g.name: g.prior for g in groups if g.role != "global"}
    for g in groups:
        weights.update({name: p.weight for name, p in g.penalties.items()})
    return weights


def with_prior_weights(
    groups: Sequence[ParamGroup], weights: Mapping[str, float]
) -> tuple[ParamGroup, ...]:
    """``groups`` with the weights of some priors replaced (names as in
    :func:`prior_weights`). Where the prior of a group differs when only keypoints are
    fitted, that weight changes in proportion."""
    known = prior_weights(groups)
    unknown = sorted(set(weights) - set(known))
    if unknown:
        raise ValueError(f"No prior named {unknown}: the priors are {sorted(known)}")
    if any(not np.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("The weights of the priors must be finite and not negative")
    out = []
    for g in groups:
        if g.name in weights and g.role != "global":
            weight, keypoints = float(weights[g.name]), g.prior_keypoints
            if keypoints is not None:
                keypoints = keypoints * weight / g.prior if g.prior > 0 else None
            g = replace(g, prior=weight, prior_keypoints=keypoints)
        if any(name in weights for name in g.penalties):
            penalties = {
                name: Penalty(float(weights.get(name, p.weight)), p.rows)
                for name, p in g.penalties.items()
            }
            g = replace(g, penalties=penalties)
        out.append(g)
    return tuple(out)


class Adapter(ABC):
    """One part of a model (a hand or the body), in the form that conversion needs.

    The parameter dict holds one ``(B, size)`` array per group, plus any other entries
    that the adapter needs but the fit must not change (e.g. the pose of the rest of a
    body model).
    """

    #: Registry key of the model (``ModelInfo.name``).
    model_name: ClassVar[str]
    #: ``"hand"`` or ``"body"``.
    part: ClassVar[str] = "hand"
    #: Names of the keypoints that :meth:`keypoints` returns, in order.
    keypoint_names: tuple[str, ...] = HAND_KEYPOINTS
    #: Ways to convert to this model other than the fit (``convert(..., method=...)``),
    #: implemented by :meth:`convert_from`.
    methods: ClassVar[tuple[str, ...]] = ()

    # Settings of the surface fit and of the evaluation, by the size of the part.
    surface_tolerance: ClassVar[float] = 0.015  # matches further away than this are dropped
    surface_samples: ClassVar[int] = 500  # points of the source surface that are fitted
    surface_iterations: ClassVar[int] = 4  # rounds of closest-point matching
    surface_max_nfev: ClassVar[int] = 20  # least-squares steps of one round
    # Weight of the surface as a whole, relative to all keypoints together. Two hand
    # models place their joints a few millimetres apart in the same hand, so the surface
    # decides the shape.
    surface_weight: ClassVar[float] = 10.0
    surface_in_pose: ClassVar[bool] = False  # also match the surfaces when fitting the pose
    voxel: ClassVar[float] = 0.002  # voxel size of the volume metrics
    camera_distance: ClassVar[float] = 0.5  # of the default camera of the projection metrics

    model: HandModel
    side: str | None
    groups: tuple[ParamGroup, ...]
    #: Where the models were loaded from (for files that some conversions use).
    model_dir: Any = None
    #: The model as the user gave it (``model`` is a NumPy copy of a torch model).
    given_model: Any = None
    #: The library that :meth:`keypoints` and :meth:`surface_vertices` compute with.
    backend: str = "numpy"
    device: Any = None
    #: A torch copy of this adapter (see :meth:`to`) that the fits evaluate, or None.
    fit_engine: Any = None
    #: The backend that a fit uses when none is asked for; None: that of the model. For
    #: models that compute with torch whatever they return.
    fit_backend: ClassVar[str | None] = None

    def to(self, backend: str, device: Any = None) -> Adapter:
        """A copy whose :meth:`keypoints` and :meth:`surface_vertices` compute with
        ``backend`` (``"torch"``: on ``device``, differentiable), in double precision.

        They take and return arrays of that backend. The other methods, which prepare
        and return parameters, belong to the NumPy adapter.
        """
        dtype = np.float64 if backend == "numpy" else get_backend("torch").torch.float64
        twin = copy.copy(self)
        for name, value in vars(self).items():
            if name == "model":
                value = self._model_for(backend, device, dtype)
            elif name not in ("given_model", "fit_engine"):
                value = _convert(value, backend, device, dtype)
            setattr(twin, name, value)
        twin.backend, twin.device, twin.fit_engine = backend, device, None
        return twin

    def _model_for(self, backend: str, device: Any, dtype: Any) -> HandModel:
        return self.model.to(backend, device=device, dtype=dtype)

    def asarray(self, value: Any) -> Any:
        """``value`` as a double-precision array of this adapter's backend and device."""
        if self.backend == "numpy":
            return np.asarray(value, dtype=np.float64)
        dtype = get_backend("torch").torch.float64
        return convert_array(np.asarray(value, dtype=np.float64), "torch", self.device, dtype)

    @classmethod
    @abstractmethod
    def load_model(cls, side: str | None, model_dir: Any = None, **options: Any) -> HandModel:
        """Load the model that this adapter wraps (only what conversion needs)."""

    @abstractmethod
    def from_model_params(self, **params: Any) -> Params:
        """Arguments of ``model.forward`` -> parameter dict (missing ones default to zero)."""

    @abstractmethod
    def to_model_params(self, x: Params) -> dict[str, Any]:
        """Parameter dict -> arguments of ``model.forward``."""

    @abstractmethod
    def keypoints(self, x: Params) -> np.ndarray:
        """``(B, K, 3)`` keypoints in metres, in the order of ``keypoint_names``."""

    @abstractmethod
    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        """Move the part rigidly: keypoints become ``k @ rotation.T + translation``.

        ``rotation`` is ``(B, 3, 3)`` and ``translation`` is ``(B, 3)`` in metres. Only
        the groups with role ``"global"`` change.
        """

    @classmethod
    def methods_from(cls, source: str) -> tuple[str, ...]:
        """Those of ``methods`` that convert from the model named ``source``."""
        return cls.methods

    @classmethod
    def methods_to(cls, target: str) -> tuple[str, ...]:
        """Ways to convert this model to the model named ``target``, other than the fit,
        implemented by :meth:`convert_to` (for methods that belong to the source)."""
        return ()

    def convert_to(
        self, target: str, sx: Params, method: str, model_dir: Any = None
    ) -> tuple[Adapter, Params]:
        """Convert the parameters ``sx`` of this adapter to the model named ``target``
        with one of ``methods_to(target)``. Returns the target adapter and parameters."""
        raise NotImplementedError(f"{self.model_name} has no conversion method {method!r}")

    @classmethod
    def convert_from(
        cls, source: Adapter, sx: Params, method: str, model_dir: Any = None
    ) -> tuple[Adapter, Params]:
        """Convert the source parameters ``sx`` to this model with one of ``methods``.

        Returns the adapter of the target model and its parameters. The target model may
        be set up for the source (e.g. with its identity), so it is created here.
        """
        raise NotImplementedError(f"{cls.model_name} has no conversion method {method!r}")

    # --- surface (optional; needed for ``convert(..., fit_surface=True)``) -------------

    @property
    def surface_faces(self) -> np.ndarray:
        """``(F, 3)`` triangles of the hand surface, indexing its own vertices."""
        raise NotImplementedError(f"{self.model_name} does not provide a surface for conversion")

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        """``(B, N, 3)`` vertices of the hand surface in metres (only ``index`` if given)."""
        raise NotImplementedError(f"{self.model_name} does not provide a surface for conversion")

    @property
    def has_surface(self) -> bool:
        """Whether the adapter provides a surface (a model of the bones, say, does not)."""
        try:
            self.surface_faces  # noqa: B018
        except NotImplementedError:
            return False
        return True

    # --- optional hooks -----------------------------------------------------------------

    def init_from(self, x: Params, source: Adapter, sx: Params) -> Params:
        """A starting point for the fit, taken from the source parameters where the two
        models share them (e.g. the same skeleton). By default ``x`` as it is."""
        return x

    def has_expression(self, x: Params) -> bool:
        """Whether the parameters ``x`` hold a facial expression. By default: whether any
        value of the groups marked ``facial`` is not zero."""
        return any(bool(np.any(x[g.name])) for g in self.groups if g.facial)

    def vertex_correspondence(self, source: Adapter):
        """Known correspondence between the two surfaces, if any.

        Returns ``None`` or ``(matrix, index)``: ``matrix @ source_vertices`` are the
        source surface in the topology of this adapter's surface, valid at the vertices
        ``index``. With it the surfaces are fitted vertex to vertex instead of by closest
        points.
        """
        return None

    def correspondence_to(self, target: Adapter):
        """The same as ``target.vertex_correspondence(self)``, for an adapter that knows
        the correspondence from its own surface to that of ``target``. Asked when the
        target does not know one."""
        return None

    def view_frame(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(centre, front, up)`` of the part from its ``(K, 3)`` keypoints: where a
        camera should look, from which side, and what should be up in the image."""
        at = lambda name: keypoints[self.keypoint_names.index(name)]  # noqa: E731
        front = np.cross(at("index1") - at("wrist"), at("pinky1") - at("wrist"))
        return keypoints.mean(axis=0), front, at("middle1") - at("wrist")

    def clip_plane(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """``(point, direction)`` of the plane beyond which volumes are compared, or None.

        Hand models cut the forearm off at different places, so hands are compared
        beyond the wrist only.
        """
        at = lambda name: keypoints[self.keypoint_names.index(name)]  # noqa: E731
        return at("wrist"), at("middle1") - at("wrist")

    # --- helpers shared by all adapters ----------------------------------------------

    def default_params(self, batch: int = 1) -> Params:
        x = self.from_model_params()
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def groups_with_role(self, *roles: str) -> tuple[ParamGroup, ...]:
        return tuple(g for g in self.groups if g.role in roles)

    def rest_params(self, x: Params) -> Params:
        """The same hand (shape) in the model's rest pose at its default placement."""
        out = dict(x)
        for g in self.groups_with_role("global", "pose"):
            out[g.name] = np.zeros_like(x[g.name])
        return out


#: Former name of :class:`Adapter`.
HandAdapter = Adapter


class BodyAdapter(Adapter):
    """Base of the adapters of a whole body."""

    part = "body"
    side = None
    surface_tolerance = 0.05
    surface_samples = 1500
    surface_max_nfev = 40
    surface_weight = 1.0
    # The joints of a body leave rotations open (the twist of the limbs), so the surfaces
    # are matched in the pose of each frame as well.
    surface_in_pose = True
    #: Whether the fingers can be posed. The hands are matched on the surface only
    #: between two models that can.
    has_fingers: ClassVar[bool] = False
    voxel = 0.01
    camera_distance = 3.0

    def view_frame(self, keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = lambda name: keypoints[self.keypoint_names.index(name)]  # noqa: E731
        up = at("neck") - at("pelvis")
        front = np.cross(at("left_shoulder") - at("right_shoulder"), up)
        return keypoints.mean(axis=0), front, up

    def clip_plane(self, keypoints: np.ndarray) -> None:
        return None


def extremity_vertices(
    vertices: np.ndarray, dominant: np.ndarray, joints: dict[str, tuple[int, np.ndarray]]
) -> dict[str, int]:
    """Vertices for :data:`BODY_EXTREMITIES`, found from the rest pose of a body model.

    The same geometric rules are used for every model, so the points correspond between
    models without a table of vertex indices.

    Args:
        vertices: ``(V, 3)`` rest-pose vertices.
        dominant: ``(V,)`` index of the joint that each vertex is mainly skinned to.
        joints: ``name -> (joint index, rest position)`` for ``pelvis``, ``neck``,
            ``head``, ``left_shoulder``, ``right_shoulder``, and ``<side>_ankle`` and
            ``<side>_foot`` (the ball of the foot) of both sides.
    """
    position = lambda name: joints[name][1]  # noqa: E731
    up = position("neck") - position("pelvis")
    up /= np.linalg.norm(up)
    front = np.cross(position("left_shoulder") - position("right_shoulder"), up)
    front /= np.linalg.norm(front)

    def furthest(joint: str, direction: np.ndarray) -> int:
        candidates = np.nonzero(dominant == joints[joint][0])[0]
        if candidates.size == 0:
            raise ValueError(f"No vertex is skinned mainly to {joint}")
        return int(candidates[np.argmax(vertices[candidates] @ direction)])

    out = {"head_top": furthest("head", up), "nose": furthest("head", front)}
    for side in ("left", "right"):
        out[f"{side}_toe"] = furthest(f"{side}_foot", front)
        out[f"{side}_heel"] = furthest(f"{side}_ankle", -front - up)
    return out


def rotations_to_axis_angle(value: Any, joints: int, pose_format: str) -> np.ndarray:
    """Rotations in a ``pose_format`` of the models other than axis-angle -> ``(B, joints * 3)``.

    ``"matrix"``: ``(B, joints, 3, 3)``; ``"rot6d"``: ``(B, joints, 6)``; both also without
    the batch.
    """
    from scipy.spatial.transform import Rotation

    from hand2hand.geometry import rot6d_to_matrix

    value = np.asarray(value, dtype=np.float64)
    if pose_format == "rot6d":
        value = rot6d_to_matrix(value.reshape(-1, joints, 6))
    elif pose_format != "matrix":
        raise ValueError(f"Conversion does not support pose_format={pose_format!r}")
    matrices = np.asarray(value).reshape(-1, joints, 3, 3)
    vectors = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec()
    return vectors.reshape(matrices.shape[0], joints * 3)
