"""Model-independent fitting of a hand adapter to target keypoints."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of, get_backend
from hand2hand.conversion import progress
from hand2hand.conversion.base import Adapter as HandAdapter
from hand2hand.conversion.base import ParamGroup, Params
from hand2hand.geometry import rigid_align

_FD_STEP = 1e-6
# A round of closest-point matching ends when a step lowers its cost by less than this,
# relatively: the next one matches the points again, so more steps are lost on old matches.
_ROUND_TOLERANCE = 1e-3
_BATCH_ROWS = 16384  # parameter sets evaluated in one call (bounds the memory)


class SurfaceMismatch(ValueError):
    """The surfaces of two models are too far apart to be matched."""


def align_rigid(adapter: HandAdapter, x: Params, target: np.ndarray) -> Params:
    """Place the hand so that its keypoints best match ``target`` without changing its pose."""
    rotation, translation = rigid_align(adapter.keypoints(x), target)
    return adapter.apply_rigid(x, rotation, translation)


def shortest_rotations(groups: tuple[ParamGroup, ...], x: Params) -> tuple[Params, np.ndarray]:
    """``x`` with the axis-angle rotations of ``groups`` within half a turn (the same
    rotations), and the frames in which one was not."""
    x, frames = dict(x), np.zeros(len(next(iter(x.values()))), dtype=bool)
    for g in groups:
        if not g.axis_angle:
            continue
        vectors = np.array(x[g.name], dtype=np.float64).reshape(len(frames), -1, 3)
        far = np.linalg.norm(vectors, axis=2) > np.pi
        if far.any():
            vectors[far] = Rotation.from_rotvec(vectors[far]).as_rotvec()
            x[g.name] = vectors.reshape(len(frames), g.size)
            frames |= far.any(axis=1)
    return x, frames


def fit_keypoints(
    adapter: HandAdapter,
    x: Params,
    target: np.ndarray,
    roles: tuple[str, ...] = ("global", "pose"),
    *,
    weights: np.ndarray | None = None,
    extra: Callable[[Params], Any] | None = None,
    max_nfev: int = 200,
    tolerance: float = 1e-8,
) -> Params:
    """Least-squares fit of the groups with the given roles to ``(B, 21, 3)`` keypoints.

    Frames are fitted independently, starting from ``x``. ``weights`` are those of the
    keypoints (by default all the same). ``extra`` maps a batch of M
    parameter sets (arrays of the engine, see :func:`engine_of`) to ``(M, k)`` further
    residuals; with it, ``x`` must be a single frame.

    A step of the solver can turn a joint by more than half a turn, where the priors on
    its rotation vector hold it in the wrong place. Such frames are fitted again from the
    shortest vectors of the same rotations.

    A fit ends after ``max_nfev`` steps, or when one lowers the cost by less than
    ``tolerance``, relatively.
    """
    groups = adapter.groups_with_role(*roles)
    options = dict(weights=weights, extra=extra, max_nfev=max_nfev, tolerance=tolerance)
    out = _solve(adapter, x, target, groups, **options)
    out, far = shortest_rotations(groups, out)
    if far.any():
        again = _solve(adapter, {k: v[far] for k, v in out.items()}, target[far], groups, **options)
        again, _ = shortest_rotations(groups, again)
        for g in groups:
            out[g.name][far] = again[g.name]
    return out


def _solve(
    adapter: HandAdapter,
    x: Params,
    target: np.ndarray,
    groups: tuple[ParamGroup, ...],
    *,
    weights: np.ndarray | None,
    extra: Callable[[Params], Any] | None,
    max_nfev: int,
    tolerance: float,
) -> Params:
    """One run of the solver for :func:`fit_keypoints`.

    The Jacobian is taken by
    forward differences, evaluated in one batched call of the adapter. The residuals are
    evaluated by the adapter's fit engine (:func:`engine_of`): in NumPy, one frame after
    the other, or in torch, all frames at once on the engine's device.
    """
    if not groups:
        return dict(x)
    engine = engine_of(adapter)
    target = np.asarray(target, dtype=np.float64)
    batch = target.shape[0]
    sqrt_w = engine.asarray(np.ones(target.shape[1]) if weights is None else np.sqrt(weights))
    # Without further residuals (the surface), only keypoints are fitted.
    priors = [
        g.prior if extra is not None or g.prior_keypoints is None else g.prior_keypoints
        for g in groups
    ]
    prior = np.concatenate([np.full(g.size, p) for g, p in zip(groups, priors)])
    with_prior = np.nonzero(prior > 0)[0]
    prior = engine.asarray(prior[with_prior])
    size = sum(g.size for g in groups)
    # Linear penalties of the groups (ParamGroup.penalty), as one matrix over all values.
    blocks, start = [], 0
    for g in groups:
        if g.penalty is not None:
            block = np.zeros((len(g.penalty), size))
            block[:, start : start + g.size] = g.penalty
            blocks.append(block)
        start += g.size
    penalty = engine.asarray(np.concatenate(blocks)) if blocks else None
    out = {k: np.array(v, dtype=np.float64) for k, v in x.items()}

    def problem(frames: slice):
        """Residuals of some frames: ``(F, M, n)`` parameter vectors -> ``(F, M, m)``;
        with ``which``, for those of the frames only."""
        frame = {k: engine.asarray(v[frames]) for k, v in out.items()}
        goal = engine.asarray(target[frames])[:, None]
        if extra is not None and goal.shape[0] != 1:
            raise ValueError("Further residuals are for one frame at a time")

        def residuals(flat, which=slice(None)):
            xp = backend_of(flat)
            count, rows = flat.shape[:2]
            params = _unpack({k: v[which] for k, v in frame.items()}, groups, flat)
            kp = engine.keypoints(params).reshape(count, rows, -1, 3)
            parts = [((kp - goal[which]) * sqrt_w[:, None]).reshape(count, rows, -1)]
            if extra is not None:
                parts.append(extra(params).reshape(count, rows, -1))
            parts.append(flat[..., with_prior] * prior)
            if penalty is not None:
                parts.append(xp.einsum("frn,kn->frk", flat, penalty))
            return xp.concatenate(parts, axis=2)

        return residuals

    if engine.backend == "numpy":
        for b in range(batch):
            residuals = problem(slice(b, b + 1))
            steps = [0]

            def value(flat: np.ndarray, residuals=residuals) -> np.ndarray:
                return residuals(flat[None, None])[0, 0]

            def jacobian(flat: np.ndarray, residuals=residuals, steps=steps) -> np.ndarray:
                steps[0] += 1  # one Jacobian for each step of the solver
                progress.step(steps[0])
                stacked = np.concatenate((flat[None], flat[None] + _FD_STEP * np.eye(flat.size)))
                res = residuals(stacked[None])[0]
                return (res[1:] - res[0]).T / _FD_STEP

            x0 = np.concatenate([out[g.name][b] for g in groups])
            with progress.span(b / batch, (b + 1) / batch):
                sol = least_squares(
                    value,
                    x0,
                    jac=jacobian,
                    method="lm" if value(x0).size >= x0.size else "trf",
                    x_scale="jac",
                    max_nfev=max_nfev,
                    ftol=tolerance,
                )
            for name, values in _split(groups, sol.x[None]).items():
                out[name][b] = values[0]
        return out

    # All frames at once, as many as fit in one batch with their Jacobians.
    step = max(1, _BATCH_ROWS // (size + 1))
    for start in range(0, batch, step):
        frames = slice(start, start + step)
        x0 = np.concatenate([out[g.name][frames] for g in groups], axis=1)
        with progress.span(start / batch, min(start + step, batch) / batch):
            solution = levenberg_marquardt(
                problem(frames), engine.asarray(x0), max_nfev, cost_tolerance=tolerance
            )
        for name, values in _split(groups, backend_of(solution).to_numpy(solution)).items():
            out[name][frames] = values
    return out


def engine_of(adapter: HandAdapter) -> HandAdapter:
    """What a fit evaluates: the adapter's torch copy if it has one, else the adapter."""
    return getattr(adapter, "fit_engine", None) or adapter


def levenberg_marquardt(
    residuals: Callable,
    x,
    max_steps: int = 200,
    tolerance: float = 1e-8,
    cost_tolerance: float | None = None,
):
    """Minimise the squared residuals of many independent problems at once, in torch.

    Args:
        residuals: ``(F, M, n)`` parameter vectors -> ``(F, M, m)`` residuals: M points
            for each of the F problems. With a second argument, an index of problems,
            the first one holds those problems only.
        x: ``(F, n)`` starting points.
        max_steps: Most steps tried for one problem.
        tolerance: A problem is done when a step changes its cost or its parameters by
            less than this, relatively.
        cost_tolerance: The same for the change of its cost only (default: ``tolerance``).

    Returns:
        ``(F, n)`` solutions.

    The Jacobians are forward differences, each evaluated in the same batched call. The
    damping is scaled by the columns of the Jacobian (Marquardt) and adapted to how well
    the linear model predicted each step (Nielsen).
    """
    torch = get_backend("torch").torch
    cost_tolerance = tolerance if cost_tolerance is None else cost_tolerance
    with torch.no_grad():
        x = x.clone()
        count, size = x.shape
        eye = torch.eye(size, dtype=x.dtype, device=x.device)
        res = residuals(x[:, None])[:, 0]
        cost = 0.5 * (res * res).sum(dim=1)
        normal = x.new_zeros((count, size, size))  # J^T J
        gradient = x.new_zeros((count, size))  # J^T r
        scale = x.new_zeros((count, size))
        damping = x.new_full((count,), 1e-3)
        growth = x.new_full((count,), 2.0)
        active = torch.ones(count, dtype=torch.bool, device=x.device)
        stale = active.clone()  # the Jacobian is for an earlier point
        for taken in range(max_steps):
            if not bool(active.any()):
                break
            progress.step(taken + 1)
            todo = torch.nonzero(active & stale)[:, 0]
            if len(todo):
                moved = residuals(x[todo, None] + _FD_STEP * eye, todo)  # (f, n, m)
                jac = ((moved - res[todo, None]) / _FD_STEP).transpose(1, 2)
                normal[todo] = jac.transpose(1, 2) @ jac
                gradient[todo] = (jac.transpose(1, 2) @ res[todo, :, None])[..., 0]
                diagonal = torch.diagonal(normal[todo], dim1=1, dim2=2)
                scale[todo] = torch.maximum(scale[todo], torch.sqrt(diagonal))
                stale[todo] = False
            now = torch.nonzero(active)[:, 0]
            width = torch.where(scale[now] > 0, scale[now], torch.ones_like(scale[now]))
            lhs = normal[now] + damping[now, None, None] * torch.diag_embed(width * width)
            step = torch.linalg.solve(lhs, -gradient[now])
            trial = x[now] + step
            trial_res = residuals(trial[:, None], now)[:, 0]
            trial_cost = 0.5 * (trial_res * trial_res).sum(dim=1)
            curvature = (normal[now] @ step[..., None])[..., 0]
            predicted = -(gradient[now] * step).sum(dim=1) - 0.5 * (step * curvature).sum(dim=1)
            gain = (cost[now] - trial_cost) / predicted.clamp_min(1e-300)
            better = torch.isfinite(trial_cost) & (trial_cost < cost[now])
            small = (step * width).norm(dim=1) <= tolerance * (
                tolerance + (x[now] * width).norm(dim=1)
            )
            done = small | (better & (cost[now] - trial_cost <= cost_tolerance * cost[now]))

            won, lost = now[better], now[~better]
            x[won], res[won], cost[won] = trial[better], trial_res[better], trial_cost[better]
            shrink = (1.0 - (2.0 * gain[better] - 1.0) ** 3).clamp(1.0 / 3.0, 1.0)
            damping[won], growth[won], stale[won] = damping[won] * shrink, 2.0, True
            damping[lost], growth[lost] = damping[lost] * growth[lost], growth[lost] * 2.0
            active[now[done]] = False
        return x


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit normals of ``(N, 3)`` vertices."""
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def boundary_vertices(faces: np.ndarray, num_vertices: int) -> np.ndarray:
    """Mask of the vertices on an open edge of the mesh (e.g. where a hand is cut off)."""
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    mask = np.zeros(num_vertices, dtype=bool)
    mask[unique[counts == 1].ravel()] = True
    return mask


def match_surface(
    points: np.ndarray,
    point_normals: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    max_distance: float = 0.015,
    min_normal_dot: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest surface vertex for each point.

    Matches are dropped when they are far away, face the other way (the other side of a
    finger), or land on the open edge of the surface (the two hands are cut off at
    different places).

    Returns:
        ``(kept (n,) mask over points, index (k,) of the matched vertices, their
        normals (k, 3))``.
    """
    normals = vertex_normals(vertices, faces)
    distance, index = cKDTree(vertices).query(points)
    kept = (
        (distance < max_distance)
        & (np.einsum("ij,ij->i", point_normals, normals[index]) > min_normal_dot)
        & ~boundary_vertices(faces, len(vertices))[index]
    )
    return kept, index[kept], normals[index[kept]]


def fit_surface(
    adapter: HandAdapter,
    x: Params,
    target: np.ndarray,
    points: np.ndarray,
    point_normals: np.ndarray,
    roles: tuple[str, ...] = ("global", "pose", "shape", "surface"),
    *,
    weight: float | None = None,
    iterations: int | None = None,
) -> tuple[Params, float]:
    """Fit one frame to keypoints and to points on the surface of the source.

    Iterated closest points: each round matches the points to the closest vertices of the
    adapter's surface and minimises their point-to-plane distances together with the
    keypoint errors. The surface term as a whole weighs ``weight`` times the keypoints
    (by default the adapter's ``surface_weight``).

    Args:
        target: ``(1, 21, 3)`` keypoints.
        points, point_normals: ``(n, 3)`` points on the source surface and their normals.

    Returns:
        The fitted parameters and the mean distance of the points to the surface (metres).
    """
    faces = adapter.surface_faces
    engine = engine_of(adapter)

    def matches(current: Params):
        kept, index, normals = match_surface(
            points,
            point_normals,
            adapter.surface_vertices(current)[0],
            faces,
            max_distance=adapter.surface_tolerance,
        )
        if not kept.any():
            raise SurfaceMismatch("The two surfaces do not overlap; cannot fit the surface")
        return points[kept], index, normals

    def distances(evaluator, current: Params, matched, index, normals):
        moved = evaluator.surface_vertices(current, index)
        return backend_of(moved).einsum("mij,ij->mi", moved - matched, normals)

    iterations = adapter.surface_iterations if iterations is None else iterations
    weight = adapter.surface_weight if weight is None else weight
    for done in range(iterations):
        matched, index, normals = matches(x)
        scale = np.sqrt(weight * target.shape[1] / len(index))
        wanted, scaled = engine.asarray(matched), engine.asarray(normals * scale)
        with progress.span(done / iterations, (done + 1) / iterations):
            x = fit_keypoints(
                adapter, x, target, roles, max_nfev=adapter.surface_max_nfev,
                tolerance=_ROUND_TOLERANCE,
                extra=lambda p, m=wanted, i=index, n=scaled: distances(engine, p, m, i, n),
            )  # fmt: skip
    matched, index, normals = matches(x)
    return x, float(np.abs(distances(adapter, x, matched, index, normals)).mean())


def fit_vertices(
    adapter: HandAdapter,
    x: Params,
    target: np.ndarray,
    points: np.ndarray,
    index: np.ndarray,
    roles: tuple[str, ...],
    *,
    weight: float = 1.0,
) -> tuple[Params, float]:
    """Fit one frame to keypoints and to known positions of some of its surface vertices.

    Args:
        target: ``(1, K, 3)`` keypoints.
        points: ``(n, 3)`` where the vertices ``index`` of the adapter's surface should be.
        weight: Weight of all vertices together, relative to all keypoints together.

    Returns:
        The fitted parameters and the mean distance of the vertices to ``points`` (metres).
    """
    scale = np.sqrt(weight * target.shape[1] / len(index))
    engine = engine_of(adapter)
    wanted = engine.asarray(points)

    def residuals(current: Params):
        moved = engine.surface_vertices(current, index)
        return ((moved - wanted) * scale).reshape(moved.shape[0], -1)

    x = fit_keypoints(adapter, x, target, roles, extra=residuals, max_nfev=adapter.surface_max_nfev)
    return x, float(np.linalg.norm(adapter.surface_vertices(x, index)[0] - points, axis=1).mean())


def _split(groups: tuple[ParamGroup, ...], flat: np.ndarray) -> Params:
    out, start = {}, 0
    for g in groups:
        out[g.name] = flat[:, start : start + g.size]
        start += g.size
    return out


def _unpack(frame: Params, groups: tuple[ParamGroup, ...], flat) -> Params:
    """``flat (F, M, n)`` written into the fitted groups of the F frames: a batch of F * M."""
    xp = backend_of(flat)
    count, rows, size = flat.shape
    x = {
        k: xp.broadcast_to(v[:, None], (count, rows, *v.shape[1:])).reshape(
            count * rows, *v.shape[1:]
        )
        for k, v in frame.items()
    }
    x.update(_split(groups, flat.reshape(count * rows, size)))
    return x
