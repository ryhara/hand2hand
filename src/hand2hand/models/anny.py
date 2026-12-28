"""Anny (NAVER LABS Europe), hand and body: a wrapper around the official ``anny`` package.

Like SOMA-X, Anny is not reimplemented here: the forward pass is that of ``anny.Anny``
(``pip install hand2hand[anny]``; needs Python 3.10+ and PyTorch). This module only gives
it the interface of the other models: NumPy or torch arrays in and out, axis-angle poses,
and one array per kind of shape parameter.

No model files are needed: the assets (CC0) come with the ``anny`` package. The first time
a model is built, ``anny`` assembles it from them (up to a few minutes for the body) and
keeps the result in its cache (``~/.cache/anny``, or ``ANNY_CACHE_DIR``).

The shape of Anny is described by phenotypes (``gender``, ``age``, ``height``, ... between
0 and 1), by local changes (the MakeHuman sliders, between -1 and 1) and, for the body, by
facial actions. All of them can be set here.

Usage::

    hand = hand2hand.load_model("anny", side="right")  # 1609 vertices, 21 bones
    body = hand2hand.load_model("anny", part="body")  # 13718 vertices, 104 bones
    body.phenotype_labels  # gender, age, muscle, weight, height, proportions, ...
    out = body(phenotype={"age": 0.2, "height": 0.8}, body_pose=np.zeros(309))

    # The other parameters are there when the model is loaded with them
    body = hand2hand.load_model("anny", part="body", local_changes="all", facial_actions="all")
    out = body(local_changes={"r-hand-fingers-length-incr": 1.0}, facial_actions={"jawOpen": 1.0})

Anny stands along +z; the other bodies stand along +y. The cache grows to a few GB when the
hands and the body are used with all their parameters.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import numpy as np

from hand2hand.backend import is_tensor
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike

SIDES = ("right", "left")
PARTS = ("hand", "body")
#: Value of a phenotype that is not given.
PHENOTYPE_DEFAULT = 0.5

_INSTALL = (
    "The Anny model needs the official package: pip install 'hand2hand[anny]' "
    "(Python 3.10 or newer; installs PyTorch)."
)


class Anny(HandModel):
    """Anny: ``Anny(side=...)`` is a hand, ``Anny(part="body")`` the whole body.

    Args:
        side: ``"right"`` or ``"left"`` for a hand.
        model_dir: Not used (the assets come with the ``anny`` package); accepted so that
            every model can be created the same way.
        part: ``"hand"`` (default) or ``"body"``.
        phenotypes: ``"all"`` (default: also ``cupsize``, ``firmness`` and the three
            ``african`` / ``asian`` / ``caucasian`` weights) or ``"default"`` (``gender``,
            ``age``, ``muscle``, ``weight``, ``height``, ``proportions``).
        local_changes: Which local changes can be set: ``"none"`` (default), ``"default"``,
            ``"all"`` or a list of their names.
        facial_actions: Which facial actions can be set (body only): ``"none"`` (default),
            ``"all"`` or a list of their names.
        extrapolate_phenotypes: Let phenotypes go beyond their range (``anny``'s option).
        rig, topology: Passed to ``anny.Anny`` for a body (e.g. ``topology="smplx"``).

    ``forward`` takes

    * ``phenotype``: ``(B, P)`` values in the order of ``phenotype_labels`` (0.5 when not
      given), or a dict ``{label: value}``;
    * ``local_changes``: ``(B, L)`` values in the order of ``local_change_labels`` (0 when
      not given), or a dict;
    * ``facial_actions``: the same for ``facial_action_labels`` (body);
    * ``hand_pose`` / ``body_pose``: axis-angle rotations of every bone after the root, in
      the order of ``joint_names[1:]``, in ``anny``'s default parameterization
      (``"local-ref"``: relative to its reference pose, about world-aligned axes);
    * ``global_orient`` and ``transl``: rotation about the root, and position of the root
      in metres.

    It returns the vertices and the head of every bone (``joint_names``) in metres. With
    no pose the root is at the origin; the body stands along +z and faces -y (the frame
    of ``anny``), and the hand points along +y.

    The model computes with torch internally. As a NumPy model (the default) it takes and
    returns NumPy arrays in double precision; ``model.to("torch")`` takes and returns
    tensors and is differentiable.
    """

    info: ClassVar[ModelInfo] = ModelInfo(
        name="anny",
        display_name="Anny",
        url="https://github.com/naver/anny",
        license="Apache-2.0 (code), CC0-1.0 (assets)",
        redistributable=True,
    )
    joint_names: tuple[str, ...] = ()
    part: ClassVar[str] = "hand"
    #: Name of the pose argument after ``global_orient``.
    pose_name: ClassVar[str] = "hand_pose"

    def __new__(cls, *args: Any, part: str | None = None, **kwargs: Any):
        if cls is Anny:
            if part is not None and part not in PARTS:
                raise ValueError(f"part must be one of {PARTS}, got {part!r}")
            cls = AnnyBody if part == "body" else AnnyHand
        return object.__new__(cls)

    def _setup(self, **options: Any) -> None:
        import torch

        anny = _import_anny()
        # Plain PyTorch skinning: differentiable, in any precision.
        layer = anny.Anny(skinning_method="lbs", **options)
        self._layer = layer.to(torch.float64).eval().requires_grad_(False)
        self._backend = "numpy"
        self._parts: dict = {}  # layers for the sets of vertices that were last asked for
        self.faces = layer.get_triangular_faces().cpu().numpy().astype(np.int64)
        self.num_vertices = int(layer.template_vertices.shape[0])
        self.joint_names = tuple(str(label) for label in layer.bone_labels)
        self.parents = np.array(layer.bone_parents, dtype=np.int64)
        #: Size of the pose argument: three values for every bone after the root.
        self.pose_size = (len(self.joint_names) - 1) * 3
        self.phenotype_labels = tuple(layer.phenotype_labels)
        self.local_change_labels = tuple(layer.local_change_labels)
        self.facial_action_labels = tuple(layer.facial_action_labels)
        #: ``(V,)`` index into ``joint_names`` of the bone each vertex mainly follows.
        strongest = layer.vertex_bone_weights.argmax(dim=1, keepdim=True)
        dominant = layer.vertex_bone_indices.gather(1, strongest)[:, 0]
        self.dominant_joint = dominant.cpu().numpy().astype(np.int64)
        #: ``label -> (lowest, highest)`` value that changes the shape (without
        #: ``extrapolate_phenotypes``, values beyond are the same as these).
        self.phenotype_ranges = {
            label: (float(layer.anchors[label][0]), float(layer.anchors[label][-1]))
            if hasattr(layer.anchors, label)
            else (0.0, 1.0)
            for label in self.phenotype_labels
        }

    @property
    def backend(self) -> str:
        return self._backend

    def to(self, backend: str | None = None, *, device: Any = None, dtype: Any = None) -> Anny:
        import torch

        backend = backend or self._backend
        if backend not in ("numpy", "torch"):
            raise ValueError(f"backend must be 'numpy' or 'torch', got {backend!r}")
        if backend == "numpy":
            device, dtype = "cpu", torch.float64 if dtype is None else _torch_dtype(dtype)
        else:
            dtype = torch.float32 if dtype is None else _torch_dtype(dtype)
        model = copy.copy(self)
        model._layer = copy.deepcopy(self._layer).to(device=device, dtype=dtype)
        model._backend = backend
        model._parts = {}
        return model

    @property
    def local_changes_in_use(self) -> np.ndarray:
        """``(L,)`` whether each local change moves a vertex of this model (many of them
        act on other parts of the body than a hand)."""
        layer, count = self._layer, len(self.local_change_labels)
        if not count:
            return np.zeros(0, dtype=bool)
        # The blendshapes of the local changes come last, two (up and down) for each.
        shapes = layer.blendshapes[layer.blendshapes.shape[0] - 2 * count :]
        return (shapes.abs().reshape(count, 2, -1) > 0).any(dim=2).any(dim=1).cpu().numpy()

    def forward(
        self,
        phenotype: Any = None,
        local_changes: Any = None,
        facial_actions: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        **pose: Any,
    ) -> ModelOutput:
        unknown = set(pose) - {self.pose_name}
        if unknown:
            raise TypeError(f"Unexpected arguments for Anny ({self.part}): {sorted(unknown)}")
        joints, vertices = self.evaluate(
            phenotype,
            local_changes,
            facial_actions,
            pose.get(self.pose_name),
            global_orient,
            transl,
        )
        return ModelOutput(vertices=vertices, joints=joints, faces=self.faces)

    def evaluate(
        self,
        phenotype: Any = None,
        local_changes: Any = None,
        facial_actions: Any = None,
        pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        vertices: bool = True,
        index: Any = None,
    ) -> tuple[Any, Any]:
        """``(joints, vertices)`` in the model's backend, for ``pose`` after the root.

        Without ``vertices`` the second value is None; with ``index``, only those
        vertices are returned.
        """
        import roma
        import torch

        # Without the whole mesh, the model is evaluated for the vertices asked for only.
        partial = not vertices or index is not None
        layer = self._part_of_layer(() if not vertices else index) if partial else self._layer
        like = layer.template_vertices
        given = [phenotype, local_changes, facial_actions, pose, global_orient, transl]
        labels = (self.phenotype_labels, self.local_change_labels, self.facial_action_labels)
        defaults = (PHENOTYPE_DEFAULT, 0.0, 0.0, 0.0, 0.0, 0.0)
        sizes = (*(len(names) for names in labels), self.pose_size, 3, 3)
        named = (*labels, None, None, None)
        rows = [
            None if value is None else _rows(value, like, size, default, names)
            for value, size, default, names in zip(given, sizes, defaults, named)
        ]
        batch = max([r.shape[0] for r in rows if r is not None], default=1)
        phenotype, local_changes, facial_actions, pose, global_orient, transl = (
            like.new_full((batch, size), default) if r is None else r.expand(batch, size)
            for r, size, default in zip(rows, sizes, defaults)
        )
        shape = (phenotype, local_changes, facial_actions)
        if batch > 1 and all(bool((v == v[:1]).all()) for v in shape):
            # One person in many poses (as when a pose is fitted): the rest shape and the
            # rest skeleton are computed once.
            phenotype, local_changes, facial_actions = (v[:1] for v in shape)
        tracked = any(is_tensor(v) and v.requires_grad for v in given)
        with torch.set_grad_enabled(tracked):
            # The root stays where it is (the origin): it is moved afterwards.
            rotations = roma.rotvec_to_rotmat(pose.reshape(batch, -1, 3))
            eye = torch.eye(3, dtype=like.dtype, device=like.device).expand(batch, 1, 3, 3)
            rotations = torch.cat((eye, rotations), dim=1)
            deltas = torch.cat((rotations, like.new_zeros((*rotations.shape[:2], 3, 1))), dim=3)
            bottom = like.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(*rotations.shape[:2], 1, 4)
            out = layer(
                pose_parameters=torch.cat((deltas, bottom), dim=2),
                phenotype_kwargs=phenotype,
                local_changes_kwargs=local_changes,
                facial_actions=facial_actions,
            )
            turn = roma.rotvec_to_rotmat(global_orient).transpose(1, 2)
            joints = out["bone_poses"][:, :, :3, 3] @ turn + transl[:, None]
            verts = out["vertices"] @ turn + transl[:, None] if vertices else None
        if self._backend == "numpy":
            joints = joints.detach().cpu().numpy()
            verts = None if verts is None else verts.detach().cpu().numpy()
        return joints, verts

    def _part_of_layer(self, index: Any):
        """The layer for the vertices ``index`` only (kept for the next calls): a copy that
        shares everything else with the layer."""
        import torch

        index = np.asarray(index.detach().cpu() if is_tensor(index) else index, dtype=np.int64)
        index = index.reshape(-1)
        key = index.tobytes()
        if key not in self._parts:
            layer = self._layer
            if layer.bone_orientation != "cached":
                raise NotImplementedError("Only the default bone orientation of Anny is supported")
            part = copy.copy(layer)
            part._buffers = dict(layer._buffers)  # the copy has its own table of tensors
            rows = torch.as_tensor(index, device=layer.template_vertices.device)
            part.template_vertices = layer.template_vertices[rows]
            part.blendshapes = layer.blendshapes[:, rows]
            part.dense_vertex_bone_weights = layer.dense_vertex_bone_weights[rows]
            if len(self._parts) >= 4:  # a fit asks for a few sets of vertices in turn
                self._parts.pop(next(iter(self._parts)))
            self._parts[key] = part
        return self._parts[key]


class AnnyHand(Anny):
    """The Anny hand (see :class:`Anny`): the bones and the vertices of the body from the
    wrist on. ``hand_pose`` has 60 values: the wrist bone, then the bones of the fingers.
    """

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        part: str | None = None,
        phenotypes: str = "all",
        local_changes: Any = "none",
        extrapolate_phenotypes: bool = False,
    ) -> None:
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        self.side = side
        letter = "R" if side == "right" else "L"
        self._setup(
            rig=f"anny-hand.{letter}",
            topology=f"hand.{letter}",
            phenotypes=phenotypes,
            local_changes=_names(local_changes),
            extrapolate_phenotypes=extrapolate_phenotypes,
        )


class AnnyBody(Anny):
    """The Anny body (see :class:`Anny`). ``body_pose`` has three values for every bone
    after the root (fingers, toes and face included)."""

    part: ClassVar[str] = "body"
    pose_name: ClassVar[str] = "body_pose"
    side = None

    def __init__(
        self,
        side: str | None = None,
        model_dir: PathLike | None = None,
        *,
        part: str | None = None,
        phenotypes: str = "all",
        local_changes: Any = "none",
        facial_actions: Any = "none",
        extrapolate_phenotypes: bool = False,
        rig: str = "anny",
        topology: str = "anny",
    ) -> None:
        self._setup(
            rig=rig,
            topology=topology,
            phenotypes=phenotypes,
            local_changes=_names(local_changes),
            facial_actions=_names(facial_actions),
            extrapolate_phenotypes=extrapolate_phenotypes,
        )


def _import_anny():
    try:
        import anny
        import torch  # noqa: F401
    except ImportError as error:
        raise ImportError(_INSTALL) from error
    return anny


def _names(value: Any) -> Any:
    """A selection of local changes or facial actions, as ``anny`` takes it: a preset, or
    a list of names (which it empties, so it gets its own)."""
    return value if isinstance(value, str) else list(value)


def _torch_dtype(dtype: Any):
    import torch

    return dtype if isinstance(dtype, torch.dtype) else getattr(torch, np.dtype(dtype).name)


def _rows(value: Any, like, size: int, default: float = 0.0, names: Any = None):
    """``value`` as a ``(B, size)`` tensor like ``like``; missing values are ``default``.

    With ``names``, ``value`` may be a dict from some of them to a number or ``(B,)``
    values.
    """
    import torch

    if isinstance(value, dict):
        unknown = set(value) - set(names or ())
        if unknown:
            raise ValueError(f"Unknown names {sorted(unknown)}; available: {list(names or ())}")
        columns = [
            torch.as_tensor(value.get(name, default), dtype=like.dtype, device=like.device)
            for name in names
        ]
        batch = max((c.shape[0] for c in columns if c.ndim), default=1)
        return torch.stack([c.reshape(-1).expand(batch) for c in columns], dim=1)
    if not is_tensor(value):
        value = torch.as_tensor(np.array(value, dtype=np.float64))
    value = value.to(device=like.device, dtype=like.dtype)
    if value.ndim != 2:  # (B, 0) arrays stay as they are
        value = value[None] if value.ndim == 1 else value.reshape(-1, value.shape[-1])
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    if value.shape[1] < size:
        value = torch.nn.functional.pad(value, (0, size - value.shape[1]), value=default)
    return value
