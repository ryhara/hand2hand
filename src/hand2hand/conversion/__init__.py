"""Conversion between models.

The source is evaluated to keypoints, and the parameters of the target model are fitted
to those that both models have. Shape is converted first, from the rest pose, and then
held fixed while the pose of each frame is fitted. Hands and whole bodies are converted
in the same way, with different adapters (see :mod:`hand2hand.conversion.base`).

Usage::

    result = hand2hand.convert({"hand_pose": np.zeros(45)}, src="mano", dst="mhr", side="right")
    out = result.model(**result.params)  # the converted hand
    result.errors  # distance of each keypoint, in metres
    result.evaluate()  # joint, surface, volume and camera-projection metrics

    # Bodies: chosen when the two models have no hand in common, or with part="body"
    body = hand2hand.convert({"body_pose": np.zeros(69)}, src="smpl", dst="smplx")
    body = hand2hand.convert(body.params, src="smplx", dst="mhr", part="body")

What the fit does:

- **Surface.** The shape is also matched on the surface, once per distinct shape; bodies are
  matched on it in every pose as well. ``fit_surface=False`` fits keypoints only.
- **Known vertices.** Where the vertices of two models correspond (SMPL / SMPL+H / SMPL-X,
  those and MHR, MANO and NIMBLE), they are fitted vertex to vertex. Except between SMPL and
  SMPL+H, this needs optional files in the model directory (see the README).
- **What the source does not say.** The expression and the jaw stay as given when the source
  has no expression, and so do the fingers of a body converted from SMPL (except in SOMA-X
  and Anny, whose body pose is fitted as a whole).
- **Anny.** The build is fitted (muscle, weight, height, proportions); age and the rest stay
  as given, and the gender follows a male or female source.
- **Priors** keep small what the data does not determine. ``conversion_priors("smplx",
  part="body")`` lists them, and ``convert(..., priors={"twist": 0.05})`` replaces some.
- **Progress.** ``convert(..., progress=report)`` calls ``report(fraction, stage)``; an
  exception raised by ``report`` ends the conversion.
- **Torch.** With ``backend="torch"`` (the default for a torch target model) all frames are
  fitted at once, on the device of the target model. The fit is not differentiable.

Some pairs have other methods (``conversion_methods("soma", src="mano")`` lists them):

- ``"fit"`` (default): any model to any model, as above.
- ``"soma"``: MANO to and from the SOMA-X hand, and SMPL or SMPL-X to the SOMA-X body, with
  the official ``soma`` conversion. It keeps the shape of the source as it is: the result is
  SOMA-X with the identity of the source model, whose file is needed to evaluate it.
- ``"soma-analytic"``: the same without the refinement (fastest).
- ``"anny"``: SMPL, SMPL+H or SMPL-X to the Anny body, with the official ``AnnyInverter``.
  Much faster than the fit. It starts from an adult (age 0.8, not fitted) and needs the SMPL
  and SMPL-X topologies of Anny, **for non-commercial use only**, which ``anny`` downloads
  into its cache (``~/.cache/anny/noncommercial``) the first time.

The official methods follow the surface more closely, ``"fit"`` the keypoints.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from hand2hand.backend import BACKENDS, backend_of, convert_array, get_backend, is_tensor
from hand2hand.conversion.base import (
    BODY_KEYPOINTS,
    HAND_KEYPOINTS,
    Adapter,
    HandAdapter,
    ParamGroup,
    Params,
    prior_weights,
    with_prior_weights,
)
from hand2hand.conversion.fit import (
    SurfaceMismatch,
    align_rigid,
    fit_keypoints,
    fit_vertices,
    vertex_normals,
)
from hand2hand.conversion.fit import fit_surface as _fit_surface
from hand2hand.conversion.metrics import Camera, Evaluation, common_keypoints, evaluate_adapters
from hand2hand.conversion.progress import reporting, span
from hand2hand.conversion.registry import (
    BODY_ADAPTERS,
    HAND_ADAPTERS,
    adapter_key,
    convertible_models,
    default_part,
    get_adapter_class,
    register_adapter,
)
from hand2hand.models.base import HandModel, _arrays
from hand2hand.models.registry import load_model

__all__ = [
    "BODY_ADAPTERS",
    "BODY_KEYPOINTS",
    "HAND_ADAPTERS",
    "HAND_KEYPOINTS",
    "Adapter",
    "Camera",
    "ConversionResult",
    "Evaluation",
    "HandAdapter",
    "ParamGroup",
    "conversion_methods",
    "conversion_priors",
    "convert",
    "convertible_models",
    "evaluate",
    "get_adapter",
    "register_adapter",
]


# Weight of corresponding vertices together, relative to all keypoints together. Where the
# vertices are known to correspond they say more than the joints, which models of one
# family place differently in the body.
_CORRESPONDENCE_WEIGHT = 100.0


@dataclass
class ConversionResult:
    """Result of :func:`convert`.

    Attributes:
        params: Arguments for the target model: ``dst_model(**result.params)``. NumPy
            arrays, or tensors of the model's device and precision for a torch model.
        source_keypoints: ``(B, K, 3)`` keypoints of the source, in metres.
        keypoints: ``(B, K, 3)`` keypoints of the converted model, in metres.
        keypoint_names: Names of the ``K`` keypoints (those that both models have).
        model: The target model.
        surface_error: With ``fit_surface``: ``(B,)`` mean distance in metres between the
            two surfaces in the rest pose, after fitting the shape. Otherwise None.
        part: ``"hand"`` or ``"body"``.
    """

    params: dict[str, Any]
    source_keypoints: np.ndarray
    keypoints: np.ndarray
    model: HandModel
    surface_error: np.ndarray | None = None
    source_params: dict[str, Any] | None = None
    source_model: HandModel | None = None
    side: str | None = None
    keypoint_names: tuple[str, ...] = ()
    part: str = "hand"

    @property
    def errors(self) -> np.ndarray:
        """``(B, K)`` distance between source and converted keypoints, in metres."""
        return np.linalg.norm(self.keypoints - self.source_keypoints, axis=-1)

    def evaluate(self, camera: Camera | None = None, voxel: float | None = None) -> Evaluation:
        """Compare the converted model with the source (see :func:`evaluate`)."""
        return evaluate(
            self.source_params, self.params, src=self.source_model, dst=self.model,
            side=self.side, part=self.part, camera=camera, voxel=voxel,
        )  # fmt: skip


def _name(model: str | HandModel | Adapter, part: str | None = None) -> str:
    """The name under which the adapter of a model is registered (see ``adapter_key``)."""
    return model.model_name if isinstance(model, Adapter) else adapter_key(model, part)


def _part(src, dst, part: str | None) -> str:
    """The part to convert: as asked, else that of a given adapter, else ``default_part``."""
    for model in (src, dst):
        if part is None and isinstance(model, Adapter):
            part = model.part
    return part or default_part(_name(src), _name(dst))


def get_adapter(
    model: str | HandModel | Adapter,
    side: str | None = None,
    model_dir: Any = None,
    part: str = "hand",
    **options: Any,
) -> Adapter:
    """Adapter for a model given by name (loaded from ``model_dir``) or as an instance.

    ``options`` are passed to the model when it is loaded by name (e.g. ``gender``).

    The result can be given to :func:`convert` and :func:`evaluate` in place of the model,
    e.g. after changing how it is fitted (``adapter.surface_samples = 2000``, or the
    priors of ``adapter.groups``). An adapter given here is copied; the other arguments
    are then only checked against it.
    """
    if isinstance(model, Adapter):
        if model.part != part:
            raise ValueError(f"The adapter is for a {model.part}, but part={part!r}")
        if side is not None and model.side is not None and side != model.side:
            raise ValueError(f"The adapter is for a {model.side} hand, but side={side!r}")
        adapter = copy.copy(model)  # the fit changes its groups
        if adapter.given_model is None:
            adapter.given_model = adapter.model
        return adapter
    cls = get_adapter_class(_name(model, part), part)
    if isinstance(model, str):
        load_side = side or ("right" if part == "hand" else None)
        if _name(model, part) == model.lower():
            model = cls.load_model(load_side, model_dir, **options)
        else:  # converted as the model that it derives from: loaded as itself
            options = {"side": load_side, **options} if load_side else options
            model = load_model(model, model_dir=model_dir, **options)
    given = model
    if model.backend != "numpy":
        # The fit runs in NumPy, in double precision, on a copy of the model.
        model = model.to("numpy", dtype=np.float64)
    adapter = cls(model, side)
    adapter.model_dir = model_dir
    adapter.given_model = given
    return adapter


def _fit_backend(
    model: HandModel, backend: str | None, device: Any, preferred: str | None = None
) -> tuple[str, Any]:
    """The backend and the torch device of a fit of ``model`` (``preferred``: the backend
    that its adapter fits best with, when none is asked for)."""
    backend = backend or preferred or model.backend
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "numpy":
        return backend, None
    torch = get_backend("torch").torch
    if device is None and model.backend == "torch":
        device = next(v for v in _arrays(vars(model)) if is_tensor(v)).device
    device = torch.device(device or "cpu")
    if device.type == "mps":  # no double precision there
        device = torch.device("cpu")
    return backend, device


def _numpy_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Model arguments with torch tensors (on any device) as NumPy arrays."""
    return {
        k: backend_of(v).to_numpy(v).astype(np.float64) if is_tensor(v) else v
        for k, v in (params or {}).items()
    }


def _params_for(model: HandModel, params: dict[str, Any]) -> dict[str, Any]:
    """Model arguments in the backend of ``model``: tensors of its device and precision for
    a torch model."""
    if model.backend == "numpy":
        return params
    like = next(v for v in _arrays(vars(model)) if is_tensor(v) and v.is_floating_point())
    return {
        k: convert_array(v, "torch", like.device, like.dtype) if isinstance(v, np.ndarray) else v
        for k, v in params.items()
    }


class _Common:
    """An adapter restricted to the keypoints that it shares with another one."""

    def __init__(self, adapter: Adapter, index: list[int]) -> None:
        self._adapter, self._index = adapter, index

    def keypoints(self, x: Params) -> np.ndarray:
        return self._adapter.keypoints(x)[:, self._index]

    @property
    def fit_engine(self) -> _Common | None:
        engine = self._adapter.fit_engine
        return None if engine is None else _Common(engine, self._index)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


def _adapters(src, dst, side, part, model_dir) -> tuple[Adapter, Adapter]:
    part = _part(src, dst, part)
    source = get_adapter(src, side, model_dir, part)
    target = get_adapter(dst, side or source.side, model_dir, part)
    if source.side != target.side:
        raise ValueError(f"Cannot convert a {source.side} hand to a {target.side} hand")
    return source, target


def _repeat(x: Params, batch: int) -> Params:
    x = {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else np.array(v) for k, v in x.items()}
    if any(v.shape[0] != batch for v in x.values()):
        raise ValueError("init must have one frame or as many frames as params")
    return x


def convert(
    params: dict[str, Any] | None = None,
    *,
    src: str | HandModel | Adapter,
    dst: str | HandModel | Adapter,
    side: str | None = None,
    part: str | None = None,
    fit_shape: bool = True,
    fit_surface: bool | None = None,
    init: dict[str, Any] | None = None,
    model_dir: Any = None,
    backend: str | None = None,
    device: Any = None,
    method: str = "fit",
    progress: Callable[[float, str], None] | None = None,
    priors: Mapping[str, float] | None = None,
) -> ConversionResult:
    """Convert parameters from one model to another.

    Args:
        params: Arguments of the source model's ``forward`` (e.g. for MANO:
            ``betas``, ``hand_pose``, ``global_orient``, ``transl``). Batched or not.
        src, dst: Model names (see :func:`convertible_models`) or loaded models. Torch
            models and tensors are accepted, and the result is returned for the given
            target model. A model without an adapter of its own is converted as the
            model that it derives from (DART and HTML as MANO, as is a subclass of
            yours). An adapter from :func:`get_adapter` is accepted as well, to change
            how a model is fitted; :func:`register_adapter` adds adapters.
        side: For hands, ``"right"`` or ``"left"``. Defaults to the side of the given
            hand model, or to the right hand.
        part: ``"hand"`` or ``"body"``. By default the hand if both models have one
            (e.g. MANO and MHR), otherwise the body (e.g. SMPL and SMPL-X).
        fit_shape: Also convert the shape. If False, the target keeps its own shape
            (or that of ``init``).
        fit_surface: Also match the surfaces of the two models, not only the keypoints:
            the thickness of a hand, the build of a body. On by default: two models place
            their joints differently in the same hand or body, so a shape fitted to
            keypoints alone comes out too thin or too thick. The shape is matched once
            per distinct source shape; bodies are also matched on the surface in the
            pose of each frame, which takes longer. Where the vertices of the two models
            are known to correspond (SMPL, SMPL+H and SMPL-X, with the official transfer
            files in the model directory), the surfaces are fitted vertex to vertex.
            With False only keypoints are fitted: faster, and closest in the joints.
            That is also what a hand falls back to by default when its surfaces cannot
            be matched (a model without a surface, or surfaces that do not overlap);
            with True that is an error.
        init: Arguments of the target model's ``forward`` to start from. Parameters that
            are not fitted (e.g. the body pose of a full-body model when a hand is
            converted) keep these values.
        model_dir: Where to look for model files when ``src`` / ``dst`` are names.
        backend: ``"numpy"`` or ``"torch"``: the library that evaluates the target model
            during the fit. By default that of the target model (NumPy for a name; torch
            for SOMA-X and Anny, which compute with torch anyway). With
            torch the derivatives are exact (automatic differentiation) instead of
            finite differences. Either way the fit is in double precision, its solver
            runs on the CPU, and the result is not differentiable.
        device: torch device of the fit. By default that of the target model.
        method: ``"fit"`` (default): the fit described above, between any two models.
            Other methods belong to a target model (see :func:`conversion_methods`). For
            SOMA-X, ``"soma"`` and ``"soma-analytic"`` are the conversion of the official
            ``soma`` package, from MANO (hand) and from SMPL and SMPL-X (body): SOMA takes
            the shape of the source as it is and the pose is solved from the posed
            surface, without iterating (``"soma-analytic"``) or with a few Gauss-Newton
            steps after that (``"soma"``). The result has the same form; its model
            (``result.model``) is SOMA with the identity of the source model, so ``dst``
            is given by name. For Anny, ``"anny"`` is the fit of the official ``anny``
            package (``AnnyInverter``), from the bodies of SMPL and SMPL-X: it finds the
            pose and the phenotypes from the posed surface, on Anny in the topology of
            the source. That topology is a separate download of ``anny`` for
            non-commercial use only, fetched when the method is first used.
            ``fit_shape``, ``fit_surface``, ``init``, ``backend``, ``device``,
            ``progress`` and ``priors`` are for ``"fit"`` only.
        progress: Called as ``progress(fraction, stage)`` while the fit runs: ``fraction``
            goes from 0 to 1 (an estimate: the fits do not know how many steps they will
            take) and ``stage`` is ``"shape"``, ``"pose"`` or ``"surface"``. An exception
            raised by it stops the conversion and is passed on.
        priors: Weights of the priors of the fit to use instead of the defaults of the
            target model, by name (see :func:`conversion_priors`): ``{"betas": 3e-3,
            "twist": 0.05}``. The priors keep what the data does not determine small
            (shape coefficients, the twist of a joint about its bone). A value of 1 of
            what a prior is on costs as much as a keypoint error of its weight in
            metres; 0 turns a prior off.

    Returns:
        A :class:`ConversionResult`; ``result.params`` are the target model's arguments.
    """
    if method != "fit":
        if priors:
            raise ValueError('priors are for method="fit" only')
        return _convert_with(method, params, src, dst, side, part, model_dir)
    with reporting(progress):
        return _fit(params, src, dst, side, part, fit_shape, fit_surface, init, model_dir,
                    backend, device, priors)  # fmt: skip


def _fit(
    params, src, dst, side, part, fit_shape, fit_surface, init, model_dir, backend, device,
    priors=None,
) -> ConversionResult:  # fmt: skip
    """The conversion by fitting (``convert`` with ``method="fit"``)."""
    source, target = _adapters(src, dst, side, part, model_dir)
    if priors:
        target.groups = with_prior_weights(target.groups, priors)
    sx = source.from_model_params(**_numpy_params(params))
    if not source.has_expression(sx):  # a face at rest: nothing to fit an expression to
        target.groups = tuple(g for g in target.groups if not g.facial)
    if target.part == "body" and not source.has_fingers:  # nothing says where they are
        target.groups = tuple(g for g in target.groups if not g.fingers)
    backend, device = _fit_backend(target.given_model, backend, device, target.fit_backend)
    if backend == "torch":
        target.fit_engine = target.to("torch", device)
    # By default a hand whose surfaces cannot be matched is fitted to keypoints only.
    optional = fit_surface is None and target.part == "hand"
    if fit_surface is None:
        fit_surface = True
    index_s, index_t, names = common_keypoints(source, target)
    common_s, common_t = _Common(source, index_s), _Common(target, index_t)

    init = _numpy_params(init) if init is not None else None
    goal = common_s.keypoints(sx)
    batch = goal.shape[0]
    x = target.from_model_params(**(init or {}))
    if init is None:
        x = target.init_from(x, source, sx)
    x = _repeat(x, batch)
    correspondence = None
    if fit_surface:
        correspondence = target.vertex_correspondence(source) or source.correspondence_to(target)

    # The shares of the whole, for the progress: the shape, then the pose on keypoints,
    # then each frame on the surface.
    in_pose = fit_surface and (correspondence is not None or target.surface_in_pose)
    shaped = 0.5 if fit_shape else 0.0
    posed = shaped
    if correspondence is None:
        posed += (1 - shaped) * (0.2 if in_pose else 1.0)

    def frame_span(b: int):
        left = 1 - posed
        return span(posed + left * b / batch, posed + left * (b + 1) / batch, "surface")

    surface_error = None
    if fit_shape:
        with span(0.0, shaped, "shape"):
            try:
                surface_error = _convert_shape(
                    common_s, sx, common_t, x, fit_surface, correspondence
                )
            except (SurfaceMismatch, NotImplementedError):
                if not optional:
                    raise
                _convert_shape(common_s, sx, common_t, x, False, None)
    x = align_rigid(common_t, x, goal)
    if correspondence is None:
        with span(shaped, posed, "pose"):
            x = fit_keypoints(common_t, x, goal, ("global", "pose"))
        if fit_surface and target.surface_in_pose:
            vertices = source.surface_vertices(sx)
            step = max(1, int(np.ceil(vertices.shape[1] / source.surface_samples)))
            for b in range(batch):
                normals = vertex_normals(vertices[b], source.surface_faces)
                frame = {k: v[b : b + 1] for k, v in x.items()}
                with frame_span(b):
                    frame, _ = _fit_surface(
                        common_t,
                        frame,
                        goal[b : b + 1],
                        vertices[b, ::step],
                        normals[::step],
                        ("global", "pose"),
                    )
                for g in target.groups:
                    x[g.name][b] = frame[g.name][0]
    else:
        points, index = _corresponding_points(source, sx, target, correspondence)
        for b in range(batch):
            frame = {k: v[b : b + 1] for k, v in x.items()}
            with frame_span(b):
                frame, _ = fit_vertices(
                    common_t,
                    frame,
                    goal[b : b + 1],
                    points[b],
                    index,
                    ("global", "pose"),
                    weight=_CORRESPONDENCE_WEIGHT,
                )
            for g in target.groups:
                x[g.name][b] = frame[g.name][0]
    return ConversionResult(
        params=_params_for(target.given_model, target.to_model_params(x)),
        source_keypoints=goal,
        keypoints=common_t.keypoints(x),
        model=target.given_model,
        surface_error=surface_error,
        source_params=dict(params or {}),
        source_model=source.given_model,
        side=source.side,
        keypoint_names=names,
        part=target.part,
    )


def conversion_priors(
    dst: str | HandModel | Adapter,
    part: str = "hand",
    side: str | None = None,
    model_dir: Any = None,
) -> dict[str, float]:
    """The priors of the fit to a target model and their default weights: what the
    argument ``priors`` of :func:`convert` takes. Those on the values of a group of
    parameters have the name of the group (``"betas"``, ``"body_pose"``); the others
    have their own (``"twist"``: the rotation of a joint about its bone)."""
    if isinstance(dst, Adapter):
        return prior_weights(dst.groups)
    return prior_weights(get_adapter(dst, side, model_dir, part).groups)


def conversion_methods(
    dst: str | HandModel, part: str = "hand", src: str | HandModel | None = None
) -> tuple[str, ...]:
    """The values of ``method`` that :func:`convert` takes for a target model: all of
    them, or with ``src`` those that convert from that model."""
    dst_name = _name(dst, part)
    cls = get_adapter_class(dst_name, part)
    if src is None:
        return ("fit", *cls.methods)
    src_name = _name(src, part)
    source = get_adapter_class(src_name, part)
    return ("fit", *cls.methods_from(src_name), *source.methods_to(dst_name))


def _convert_with(method: str, params, src, dst, side, part, model_dir) -> ConversionResult:
    """Convert with a method of the target model (``Adapter.convert_from``) or of the
    source model (``Adapter.convert_to``)."""
    part = _part(src, dst, part)
    cls = get_adapter_class(_name(dst, part), part)
    if not isinstance(dst, str):
        raise ValueError(f"method={method!r} sets the target model up itself: give dst by name")
    if method not in conversion_methods(dst, part, src):
        raise ValueError(
            f"method must be one of {conversion_methods(dst, part, src)} from "
            f"{_name(src, part)} to {_name(dst, part)}, got {method!r}"
        )
    source = get_adapter(src, side, model_dir, part)
    sx = source.from_model_params(**_numpy_params(params))
    if method in cls.methods_from(source.model_name):
        target, x = cls.convert_from(source, sx, method, model_dir)
    else:
        target, x = source.convert_to(_name(dst, part), sx, method, model_dir)
    index_s, index_t, names = common_keypoints(source, target)
    return ConversionResult(
        params=target.to_model_params(x),
        source_keypoints=source.keypoints(sx)[:, index_s],
        keypoints=target.keypoints(x)[:, index_t],
        model=target.given_model,
        source_params=dict(params or {}),
        source_model=source.given_model,
        side=source.side,
        keypoint_names=names,
        part=target.part,
    )


def evaluate(
    source_params: dict[str, Any] | None,
    target_params: dict[str, Any] | None,
    *,
    src: str | HandModel | Adapter,
    dst: str | HandModel | Adapter,
    side: str | None = None,
    part: str | None = None,
    camera: Camera | None = None,
    voxel: float | None = None,
    model_dir: Any = None,
) -> Evaluation:
    """Measure how well one model matches another, e.g. a converted hand and its source.

    Joint errors, the distance and the thickness difference between the two surfaces, the
    overlap of the two volumes, and the difference seen by a camera (reprojection error of
    the keypoints and overlap of the silhouettes). See :class:`Evaluation`.

    Args:
        source_params, target_params: Arguments of the two models' ``forward``, with the
            same number of frames. The source is the reference.
        src, dst, side, part, model_dir: As in :func:`convert`.
        camera: Camera for the projection metrics. By default each frame uses a camera
            in front of the source (0.5 m from a hand, 3 m from a body;
            :meth:`Camera.facing`).
        voxel: Voxel size in metres for the volume metrics (default: 2 mm for hands,
            1 cm for bodies).
    """
    source, target = _adapters(src, dst, side, part, model_dir)
    sx = source.from_model_params(**_numpy_params(source_params))
    tx = target.from_model_params(**_numpy_params(target_params))
    return evaluate_adapters(source, sx, target, tx, camera=camera, voxel=voxel)


def _corresponding_points(source, sx: Params, target, correspondence) -> tuple:
    """Where some vertices of the target surface should be: ``(points (B, n, 3), index)``."""
    matrix, index = correspondence
    step = max(1, int(np.ceil(len(index) / target.surface_samples)))
    index = index[::step]
    vertices = source.surface_vertices(sx)
    return np.stack([matrix[index] @ v for v in vertices]), index


def _convert_shape(source, sx: Params, target, x: Params, surface: bool, correspondence):
    """Fit the target's shape groups to the source in its rest pose (in place).

    The shape does not depend on the pose, so it is fitted once per distinct source shape.
    With ``surface``, a second fit also matches the surfaces; returns its error per frame.
    """
    roles = ("shape", "surface") if surface else ("shape",)
    src_shape = source.groups_with_role("shape", "surface")
    dst_shape = target.groups_with_role(*roles)
    if not dst_shape:
        return None
    key = np.concatenate([sx[g.name] for g in src_shape], axis=1) if src_shape else None
    if key is None:
        first, inverse = np.array([0]), np.zeros(len(next(iter(sx.values()))), dtype=np.int64)
    else:
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)

    rest = source.rest_params({k: v[first] for k, v in sx.items()})
    goal = source.keypoints(rest)
    y = target.rest_params({k: v[first] for k, v in x.items()})
    y = align_rigid(target, y, goal)
    # Vertices that are known to correspond say where everything is: they are fitted
    # from the rest pose as it is. Keypoints alone leave much open (the twist of the
    # limbs, the scales of a skeleton), and a fit to them can end far from where the
    # vertices then have to bring it back.
    known = surface and correspondence is not None
    on_keypoints = 0.0 if known else 0.25 if surface else 1.0
    if not known:
        with span(0.0, on_keypoints):
            y = fit_keypoints(target, y, goal, ("global", "pose", "shape"))

    errors = None
    if surface:
        all_roles = ("global", "pose", "shape", "surface")
        errors = np.zeros(len(first))
        if correspondence is not None:
            points, index = _corresponding_points(source, rest, target, correspondence)
        else:
            faces = source.surface_faces
            vertices = source.surface_vertices(rest)
            step = max(1, int(np.ceil(vertices.shape[1] / source.surface_samples)))
        rest_of = 1.0 - on_keypoints
        for i in range(len(first)):
            frame = {k: v[i : i + 1] for k, v in y.items()}
            share = span(
                on_keypoints + rest_of * i / len(first),
                on_keypoints + rest_of * (i + 1) / len(first),
            )
            if correspondence is not None:
                with share:
                    frame, errors[i] = fit_vertices(
                        target,
                        frame,
                        goal[i : i + 1],
                        points[i],
                        index,
                        all_roles,
                        weight=_CORRESPONDENCE_WEIGHT,
                    )
            else:
                normals = vertex_normals(vertices[i], faces)
                with share:
                    frame, errors[i] = _fit_surface(
                        target, frame, goal[i : i + 1], vertices[i, ::step], normals[::step]
                    )
            for g in target.groups:
                y[g.name][i] = frame[g.name][0]
        errors = errors[inverse]
    for g in dst_shape:
        x[g.name] = y[g.name][inverse]
    return errors
